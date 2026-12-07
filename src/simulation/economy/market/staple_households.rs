use super::{demand::PurchaseRequest, pricing::QuoteSource};
use crate::runtime::ProfileChannel;
use crate::{
    domain::{Field, Market, Phase},
    simulation::{
        Simulation,
        economy::{
            configuration::{EconomyConfig, EconomySettings, MarketTables},
            parameters::EconomyParameters,
        },
        gpu::control::{ControlBuffer, ControlWords},
        market::Provisioning,
        storage::{
            flags::CONTROL_WORDS,
            layout::{HIGH_WORD, LOW_WORD, TICK_WORDS},
            rows::{RecordViewMut, word_layout},
            state::{ActorTable, EconomyView, ReadLedger, ReadLedgerExpand},
            tiles::Words,
        },
        system::{AsBufferArg, ITEMS, Kernel, Members, Partitioning, System, Tiling},
    },
};
use anyhow::{Context, Result};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

word_layout!(
    struct OpeningOrder {
        living: u32 => LIVING,
        minimum: u32 => MINIMUM,
        searching: u32 => SEARCHING,
        bread: [u32; TICK_WORDS] => BREAD,
        wanted: [u32; TICK_WORDS] => WANTED,
        budget: [u32; TICK_WORDS] => BUDGET,
        purchased: [u32; TICK_WORDS] => PURCHASED,
    }
);

pub(in crate::simulation) struct HouseholdMarketOpen {
    orders: CubeTensor,
    faults: ControlBuffer,
}

#[derive(Default)]
struct HouseholdMarketTotals {
    households: usize,
    residents: u128,
    minimum: u128,
    immediate_minimum_gap: u128,
    bread_stock: u128,
    zero_budget_gap: u128,
    positive_budget_gap: u128,
    searching_gap: u128,
    searching_budget: u128,
    searchers: usize,
    bought: u128,
    buyers: usize,
}

impl HouseholdMarketOpen {
    pub(in crate::simulation) fn capture(sim: &Simulation) -> Result<Self> {
        let count = sim.actors().len();
        let parameters = sim.parameters(Phase::ProvisionPurchase, Market::Household, 0, count)?;
        let orders = sim.device.tensor(&vec![0; OpeningOrder::WORDS * count]);
        let faults = ControlBuffer::new(&sim.device);
        CaptureOrders::launch_tiled(
            &sim.device,
            Tiling::whole(ITEMS, count, sim.device.workgroup),
            |_| CaptureInputLaunch {
                state: sim.economy.state.buffer_arg(),
                actors: sim.economy.actors.buffer_arg(),
                spatial: sim.economy.spatial.buffer_arg(),
                faults: faults.tensor().buffer_arg(),
                output: orders.buffer_arg(),
                config: sim.economy.config.launch(),
                tables: sim.economy.config.tables(),
                parameters: parameters.launch(),
            },
        );
        Ok(Self { orders, faults })
    }

    pub(in crate::simulation) fn report(self, sim: &mut Simulation) -> Result<()> {
        let count = sim.actors().len();
        let purchased = sim.state_field_range(Field::Purchased);
        let [words, closed_purchases, faults] = sim.device.read_ranges([
            (&self.orders, 0, OpeningOrder::WORDS * count),
            purchased,
            (self.faults.tensor(), 0, CONTROL_WORDS),
        ])?;
        ControlWords::from(faults).faults()?;
        let orders: &[OpeningOrder] = bytemuck::cast_slice(&words);
        let totals = orders
            .iter()
            .zip(closed_purchases.chunks_exact(TICK_WORDS))
            .zip(sim.actors().iter())
            .filter(|(_, actor)| actor.kind.is_household())
            .try_fold(
                HouseholdMarketTotals::default(),
                |mut totals, ((order, closed), _)| {
                    let bread = amount(&order.bread);
                    let minimum = u64::from(order.minimum);
                    let wanted = u128::from(amount(&order.wanted));
                    let budget = u128::from(amount(&order.budget));
                    let bought = amount(closed)
                        .checked_sub(amount(&order.purchased))
                        .context("household purchases decreased during bread checkout")?;
                    totals.households += usize::from(order.living > 0);
                    totals.residents += u128::from(order.living);
                    totals.minimum += u128::from(minimum);
                    totals.immediate_minimum_gap += u128::from(minimum.saturating_sub(bread));
                    totals.bread_stock += u128::from(bread);
                    match budget {
                        0 => totals.zero_budget_gap += wanted,
                        _ => totals.positive_budget_gap += wanted,
                    }
                    if order.searching != 0 {
                        totals.searching_gap += wanted;
                        totals.searching_budget += budget;
                        totals.searchers += 1;
                    }
                    totals.bought += u128::from(bought);
                    totals.buyers += usize::from(bought > 0);
                    Ok::<_, anyhow::Error>(totals)
                },
            )?;
        let stage = match sim.modes.provisioning {
            Provisioning::Minimum => "minimum",
            Provisioning::Choice => "choice",
            Provisioning::Standard | Provisioning::Nonfuel { .. } => "standard",
        };
        eprintln!(
            "STAPLE_HOUSEHOLDS day={} stage={stage} households={} residents={} minimum={} immediate_minimum_gap={} bread_stock={} zero_budget_gap={} positive_budget_gap={} searching_gap={} searching_budget={} searchers={} bought={} buyers={}",
            sim.clock.day + 1,
            totals.households,
            totals.residents,
            totals.minimum,
            totals.immediate_minimum_gap,
            totals.bread_stock,
            totals.zero_budget_gap,
            totals.positive_budget_gap,
            totals.searching_gap,
            totals.searching_budget,
            totals.searchers,
            totals.bought,
            totals.buyers,
        );
        Ok(())
    }
}

#[derive(Default)]
struct NutritionTotals {
    minimum: u128,
    desired: u128,
    eaten: u128,
    nutritional_shortfall: u128,
    short_households: usize,
    short_residents: u128,
}

impl Simulation {
    fn state_field_range(&self, field: Field) -> (&CubeTensor, usize, usize) {
        (
            &self.economy.state,
            field as usize * self.economy.config.state_stride as usize * TICK_WORDS,
            self.actors().len() * TICK_WORDS,
        )
    }

    pub(in crate::simulation) fn profile_staple_household_nutrition(&mut self) -> Result<()> {
        if self.profiling(ProfileChannel::StapleHouseholds) {
            let [minimum, desired, shortage, living] = self.device.read_ranges(
                [
                    Field::NutritionNeed,
                    Field::FoodNeed,
                    Field::Shortage,
                    Field::LivingMembers,
                ]
                .map(|field| self.state_field_range(field)),
            )?;
            let totals = self
                .actors()
                .iter()
                .enumerate()
                .filter(|(_, actor)| actor.kind.is_household())
                .try_fold(NutritionTotals::default(), |mut totals, (row, _)| {
                    let at = row * TICK_WORDS;
                    let field = |words: &[u32]| amount(&words[at..at + TICK_WORDS]);
                    let minimum = field(&minimum);
                    let desired = field(&desired);
                    let eaten = desired
                        .checked_sub(field(&shortage))
                        .context("household bread shortage exceeded desired consumption")?;
                    let shortfall = minimum.saturating_sub(eaten);
                    totals.minimum += u128::from(minimum);
                    totals.desired += u128::from(desired);
                    totals.eaten += u128::from(eaten);
                    totals.nutritional_shortfall += u128::from(shortfall);
                    totals.short_households += usize::from(shortfall > 0);
                    totals.short_residents +=
                        u128::from(field(&living)) * u128::from(shortfall > 0);
                    Ok::<_, anyhow::Error>(totals)
                })?;
            eprintln!(
                "STAPLE_NUTRITION day={} minimum={} desired={} eaten={} nutritional_shortfall={} short_households={} short_residents={}",
                self.clock.day + 1,
                totals.minimum,
                totals.desired,
                totals.eaten,
                totals.nutritional_shortfall,
                totals.short_households,
                totals.short_residents,
            );
        }
        Ok(())
    }
}

pub(super) fn amount(words: &[u32]) -> u64 {
    u64::from(words[LOW_WORD]) | (u64::from(words[HIGH_WORD]) << u32::BITS)
}

#[derive(CubeType, CubeLaunch)]
struct CaptureInput {
    state: Box<[u32]>,
    actors: Box<[u32]>,
    spatial: Box<[u32]>,
    faults: Box<[u32]>,
    output: Box<[u32]>,
    config: EconomySettings,
    tables: MarketTables,
    parameters: EconomyParameters,
}

#[derive(CubeType)]
struct CaptureTiles {
    state: Words,
    actors: ActorTable,
    spatial: Words,
    faults: Box<[u32]>,
    output: Words,
    config: EconomyConfig,
    tables: MarketTables,
    parameters: EconomyParameters,
}

#[cube]
impl CaptureTiles {
    fn of(input: CaptureInput) -> CaptureTiles {
        CaptureTiles {
            state: Words::buffer(&input.state),
            actors: ActorTable::buffer(&input.actors),
            spatial: Words::buffer(&input.spatial),
            faults: input.faults,
            output: Words::buffer(&input.output),
            config: EconomyConfig::of(input.config),
            tables: input.tables,
            parameters: input.parameters,
        }
    }
}

struct CaptureOrders;

#[cube]
impl Kernel for CaptureOrders {
    type Input = CaptureInput;

    fn execute(input: CaptureInput, space: &Partitioning) {
        let mut input = CaptureTiles::of(input);
        let tables = &input.tables;
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let actor = members.item;
                if actor < input.parameters.count {
                    let mut economy = EconomyView::new(&input.state, &input.actors, &input.config);
                    if economy.actors.kind(actor).is_household() {
                        let order = PurchaseRequest::new(
                            tables,
                            &mut economy,
                            &input.spatial,
                            &mut input.faults,
                            &input.parameters,
                            actor,
                            comptime!(QuoteSource::FromLedger),
                        );
                        let mut record = RecordViewMut::at(
                            &mut input.output,
                            actor as usize * comptime!(OpeningOrder::WORDS),
                        );
                        record.set_number(
                            OpeningOrder::LIVING,
                            economy.ledger.number(Field::LivingMembers, actor),
                        );
                        record.set_number(
                            OpeningOrder::MINIMUM,
                            economy.ledger.number(Field::NutritionNeed, actor),
                        );
                        record.set_number(OpeningOrder::SEARCHING, u32::cast_from(order.search));
                        record.set_amount(
                            OpeningOrder::BREAD,
                            economy.ledger.value(Field::Bread, actor),
                        );
                        record.set_amount(OpeningOrder::WANTED, order.wanted);
                        record.set_amount(OpeningOrder::BUDGET, order.purchasing_power);
                        record.set_amount(
                            OpeningOrder::PURCHASED,
                            economy.ledger.value(Field::Purchased, actor),
                        );
                    }
                }
            }
        }
    }
}
