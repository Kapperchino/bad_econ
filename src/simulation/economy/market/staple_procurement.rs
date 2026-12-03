use super::demand::{ProducerReplenishment, ReplenishmentMargin};
use crate::{
    domain::{
        Market,
        enterprise::{EnterpriseModel, EnterpriseState},
    },
    simulation::{Simulation, economy::*},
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
        let firms = (self.config.actors - self.config.first_firm) as usize;
        if firms > 0 {
            let parameters = self.parameters(
                Phase::ProvisionPurchase,
                Market::Input(Good::Flour),
                0,
                self.config.actors as usize,
            )?;
            let output = self.device.empty(2 * METRICS * firms);
            let faults = self.device.tensor(&[0; CONTROL_WORDS]);
            bakery_flour_demand::launch(
                &self.device.client,
                self.device.count(firms),
                CubeDim::new_1d(self.device.workgroup),
                self.state.buffer_arg(),
                self.actors.buffer_arg(),
                self.config.launch(),
                self.spatial.buffer_arg(),
                faults.buffer_arg(),
                parameters.launch(),
                output.buffer_arg(),
            );
            let [words, faults] = self
                .device
                .read_prefixes([(&output, 2 * METRICS * firms), (&faults, CONTROL_WORDS)])?;
            self.readback_bytes +=
                size_of_val(words.as_slice()) as u64 + size_of_val(faults.as_slice()) as u64;
            FaultFlags::read(&faults)?.into_result()?;
            let mut totals = [0u128; METRICS];
            for row in words.chunks_exact(2 * METRICS) {
                for (total, pair) in totals.iter_mut().zip(row.chunks_exact(2)) {
                    *total += u128::from(u64::from(pair[0]) | (u64::from(pair[1]) << 32));
                }
            }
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
                self.day + 1
            );
        }
        Ok(())
    }
}

#[cube(launch)]
fn bakery_flour_demand(
    state: &mut [u32],
    actors: &[u32],
    config: EconomyConfig,
    spatial: &[u32],
    control: &[Atomic<u32>],
    parameters: EconomyParameters,
    output: &mut [u64],
) {
    let index = grid_position();
    let baker = config.first_firm + index as u32;
    if baker < config.actors {
        let mut economy = EconomyView::new(state, actors, &config);
        let bread = comptime!(Good::Bread as u32);
        let flour = comptime!(Good::Flour as u32);
        let start = index * comptime!(METRICS);
        for field in 0..comptime!(METRICS) {
            output[start + field] = 0;
        }
        if economy.actors.kind(baker).output() == bread
            && economy.ledger.number(Field::EnterpriseModel, baker)
                == comptime!(EnterpriseModel::Producer as u32)
            && economy.ledger.number(Field::EnterpriseStatus, baker)
                == comptime!(EnterpriseState::Operating as u32)
            && economy.ledger.number(Field::FirstInput, baker) == flour
        {
            let order = PurchaseRequest::new(
                &mut economy,
                spatial,
                control,
                &parameters,
                baker,
                comptime!(pricing::QuoteSource::FromLedger),
            );
            let ledger = &economy.ledger;
            let held = ledger.stock_with_transit(flour, baker).record(control);
            let policy = ProducerReplenishment::new(&economy, control, baker, bread);
            let unrestrained = policy.units(comptime!(ReplenishmentMargin::Ignore));
            let without_margin = positive(unrestrained, held);
            let budget = positive(
                enterprises::FirmPolicy::new(baker, control).purchasing_power(&economy),
                ledger.value(Field::CartagePayable, baker),
            );
            let batch_price = times32(
                ledger.number(Field::InputTicks, baker),
                max(ledger.number(Field::FirstInputCost, baker), 1),
            );
            output[start + comptime!(FlourDemand::Bakeries as usize)] = 1;
            output[start + comptime!(FlourDemand::Cash as usize)] =
                native(ledger.value(Field::Cash, baker));
            output[start + comptime!(FlourDemand::PurchasingPower as usize)] = native(budget);
            output[start + comptime!(FlourDemand::Flour as usize)] =
                native(ledger.value(Field::Flour, baker));
            output[start + comptime!(FlourDemand::FlourInTransit as usize)] =
                native(ledger.value_at(comptime!(TRANSIT_FIELDS as u32) + flour - 1, baker));
            output[start + comptime!(FlourDemand::GapBeforeMargin as usize)] =
                native(without_margin);
            output[start + comptime!(FlourDemand::GapAfterMargin as usize)] = native(order.wanted);
            output[start + comptime!(FlourDemand::BakeriesBlockedByMargin as usize)] =
                u64::cast_from(lt(order.wanted, without_margin));
            output[start + comptime!(FlourDemand::GapWithNoBudget as usize)] =
                select(equal(budget, zero()), native(order.wanted), 0);
            output[start + comptime!(FlourDemand::RequestedWithBudget as usize)] =
                select(order.search, native(order.wanted), 0);
            output[start + comptime!(FlourDemand::BakeriesBelowBatchBudget as usize)] =
                u64::cast_from(!equal(order.wanted, zero()) && lt(budget, batch_price));
        }
    }
}
