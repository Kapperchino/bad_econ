use super::demand::{ProducerReplenishment, ReplenishmentMargin};
use super::staple_households::amount;
use crate::simulation::system::Partitioning;
use crate::{
    domain::{
        Market,
        enterprise::{EnterpriseModel, EnterpriseState},
    },
    simulation::{
        Simulation,
        economy::*,
        gpu::control::{ControlBuffer, ControlWords},
        system::{Kernel, Tiling},
    },
};
use anyhow::Result;

#[repr(usize)]
enum FlourDemand {
    Bakeries,
    Cash,
    PurchasingPower,
    Flour,
    FlourInTransit,
    GapBeforeMargin,
    GapAfterMargin,
    BakeriesBlockedByMargin,
    GapWithNoBudget,
    RequestedWithBudget,
    BakeriesBelowBatchBudget,
}

const METRICS: usize = FlourDemand::BakeriesBelowBatchBudget as usize + 1;

impl Simulation {
    pub(in crate::simulation) fn report_bakery_flour_demand(&mut self) -> Result<()> {
        let firms = (self.economy.config.actors - self.economy.config.first_firm) as usize;
        if firms > 0 {
            let parameters = self.parameters(
                Phase::ProvisionPurchase,
                Market::Input(Good::Flour),
                0,
                self.economy.config.actors as usize,
            )?;
            let output = self.device.empty(2 * METRICS * firms);
            let faults = ControlBuffer::new(&self.device);
            BakeryFlourDemand::launch_tiled(
                &self.device,
                Tiling::whole(ITEMS, firms, self.device.workgroup),
                |_| FlourDemandInputLaunch {
                    state: self.economy.state.buffer_arg(),
                    actors: self.economy.actors.buffer_arg(),
                    config: self.economy.config.launch(),
                    tables: self.economy.config.tables(),
                    spatial: self.economy.spatial.buffer_arg(),
                    control: faults.tensor().buffer_arg(),
                    parameters: parameters.launch(),
                    output: output.buffer_arg(),
                },
            );
            let [words, faults] = self.device.read_prefixes([
                (&output, 2 * METRICS * firms),
                (faults.tensor(), CONTROL_WORDS),
            ])?;
            ControlWords::from(faults).faults()?;
            let totals = words.chunks_exact(TICK_WORDS).enumerate().fold(
                [0u128; METRICS],
                |mut totals, (word, pair)| {
                    totals[word % METRICS] += u128::from(amount(pair));
                    totals
                },
            );
            let [
                bakeries,
                cash,
                purchasing_power,
                flour,
                flour_in_transit,
                gap_before_margin,
                gap_after_margin,
                bakeries_blocked_by_margin,
                gap_with_no_budget,
                requested_with_budget,
                bakeries_below_batch_budget,
            ] = totals;
            eprintln!(
                "STAPLE_PROCUREMENT day={} bakeries={bakeries} cash={cash} purchasing_power={purchasing_power} flour={flour} flour_in_transit={flour_in_transit} gap_before_margin={gap_before_margin} gap_after_margin={gap_after_margin} bakeries_blocked_by_margin={bakeries_blocked_by_margin} gap_with_no_budget={gap_with_no_budget} requested_with_budget={requested_with_budget} bakeries_below_batch_budget={bakeries_below_batch_budget}",
                self.clock.day + 1
            );
        }
        Ok(())
    }
}

#[derive(CubeType, CubeLaunch)]
struct FlourDemandInput {
    state: Box<[u32]>,
    actors: Box<[u32]>,
    config: EconomySettings,
    tables: MarketTables,
    spatial: Box<[u32]>,
    control: Box<[u32]>,
    parameters: EconomyParameters,
    output: Box<[u32]>,
}

#[derive(CubeType)]
struct FlourDemandTiles {
    state: Words,
    actors: ActorTable,
    config: EconomyConfig,
    tables: MarketTables,
    spatial: Words,
    control: Box<[u32]>,
    parameters: EconomyParameters,
    output: Words,
}

#[cube]
impl FlourDemandTiles {
    fn of(input: FlourDemandInput) -> FlourDemandTiles {
        FlourDemandTiles {
            state: Words::buffer(&input.state),
            actors: ActorTable::buffer(&input.actors),
            config: EconomyConfig::of(input.config),
            tables: input.tables,
            spatial: Words::buffer(&input.spatial),
            control: input.control,
            parameters: input.parameters,
            output: Words::buffer(&input.output),
        }
    }
}

struct BakeryFlourDemand;

#[cube]
impl Kernel for BakeryFlourDemand {
    type Input = FlourDemandInput;

    fn execute(input: FlourDemandInput, space: &Partitioning) {
        let mut input = FlourDemandTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let config = &input.config;
                let tables = &input.tables;
                let spatial = &input.spatial;
                let control = &mut input.control;
                let parameters = &input.parameters;
                let output = &mut input.output;
                let index = members.item;
                let baker = config.first_firm + index;
                if baker < config.actors {
                    let mut economy = EconomyView::new(&input.state, &input.actors, config);
                    let bread = good_word(Good::Bread);
                    let flour = good_word(Good::Flour);
                    let start = index * comptime!(METRICS as u32);
                    for field in 0..comptime!(METRICS as u32) {
                        output.set_wide(2 * (start + field), 0);
                    }
                    if economy.actors.kind(baker).output() == bread
                        && economy
                            .ledger
                            .code::<EnterpriseModel>(baker)
                            .is(EnterpriseModel::Producer)
                        && economy
                            .ledger
                            .code::<EnterpriseState>(baker)
                            .is(EnterpriseState::Operating)
                        && economy.ledger.number(Field::FirstInput, baker) == flour
                    {
                        let order = PurchaseRequest::new(
                            tables,
                            &mut economy,
                            spatial,
                            control,
                            parameters,
                            baker,
                            comptime!(pricing::QuoteSource::FromLedger),
                        );
                        let ledger = &economy.ledger;
                        let held = ledger.stock_with_transit(flour, baker).record(control);
                        let policy = ProducerReplenishment::new(control, &economy, baker, bread);
                        let unrestrained =
                            policy.units(control, comptime!(ReplenishmentMargin::Ignore));
                        let without_margin = positive(unrestrained, held);
                        let budget = positive(
                            enterprises::FirmPolicy::new(baker)
                                .purchasing_power(tables, control, &economy),
                            ledger.value(Field::CartagePayable, baker),
                        );
                        let batch_price = times32(
                            ledger.number(Field::InputTicks, baker),
                            max(ledger.number(Field::FirstInputCost, baker), 1),
                        );
                        output.set_wide(2 * (start + comptime!(FlourDemand::Bakeries as u32)), 1);
                        output.set_wide(
                            2 * (start + comptime!(FlourDemand::Cash as u32)),
                            native(ledger.value(Field::Cash, baker)),
                        );
                        output.set_wide(
                            2 * (start + comptime!(FlourDemand::PurchasingPower as u32)),
                            native(budget),
                        );
                        output.set_wide(
                            2 * (start + comptime!(FlourDemand::Flour as u32)),
                            native(ledger.value(Field::Flour, baker)),
                        );
                        output.set_wide(
                            2 * (start + comptime!(FlourDemand::FlourInTransit as u32)),
                            native(ledger.good_value(GoodAccount::Transit, flour, baker)),
                        );
                        output.set_wide(
                            2 * (start + comptime!(FlourDemand::GapBeforeMargin as u32)),
                            native(without_margin),
                        );
                        output.set_wide(
                            2 * (start + comptime!(FlourDemand::GapAfterMargin as u32)),
                            native(order.wanted),
                        );
                        output.set_wide(
                            2 * (start + comptime!(FlourDemand::BakeriesBlockedByMargin as u32)),
                            u64::cast_from(lt(order.wanted, without_margin)),
                        );
                        output.set_wide(
                            2 * (start + comptime!(FlourDemand::GapWithNoBudget as u32)),
                            select(equal(budget, zero()), native(order.wanted), 0),
                        );
                        output.set_wide(
                            2 * (start + comptime!(FlourDemand::RequestedWithBudget as u32)),
                            select(order.search, native(order.wanted), 0),
                        );
                        output.set_wide(
                            2 * (start + comptime!(FlourDemand::BakeriesBelowBatchBudget as u32)),
                            u64::cast_from(!equal(order.wanted, zero()) && lt(budget, batch_price)),
                        );
                    }
                }
            }
        }
    }
}
