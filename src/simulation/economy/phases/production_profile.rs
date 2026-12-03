use crate::{
    domain::{
        Field, Good,
        enterprise::{EnterpriseModel, EnterpriseState},
    },
    ledger::TickLayout,
    simulation::{
        Simulation,
        storage::layout::{TICK_WORDS, WORD_BYTES},
    },
};
use anyhow::Result;
use burn_wgpu::CubeTensor;
use bytemuck::{Pod, Zeroable};
use std::mem::offset_of;

pub(in crate::simulation) const PRODUCTION_PROFILE: &str = "BAD_ECON_PROFILE_STAPLE_PRODUCTION";
const ENTERPRISE_STATES: usize = EnterpriseState::Closed as usize + 1;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(in crate::simulation) struct ProducerPlanRecord {
    pub input_loss: TickLayout,
    pub bakery_status: u32,
    pub output_per_shift: u32,
    pub capacity_shifts: u32,
    pub demand_shifts: u32,
    pub funded_shifts: u32,
    pub input_shifts: u32,
    pub stocked_shifts: u32,
    pub shift_payroll: u32,
    pub active_method: u32,
    pub equipped: u32,
    pub flour_stock: TickLayout,
    pub flour_transit: TickLayout,
    pub opening_cash: TickLayout,
    pub cash_after_rent: TickLayout,
}

impl ProducerPlanRecord {
    pub const WORDS: usize = size_of::<Self>() / WORD_BYTES;
    pub const INPUT_LOSS: usize = offset_of!(Self, input_loss) / WORD_BYTES;
    pub const BAKERY_STATUS: usize = offset_of!(Self, bakery_status) / WORD_BYTES;
    pub const OUTPUT_PER_SHIFT: usize = offset_of!(Self, output_per_shift) / WORD_BYTES;
    pub const CAPACITY_SHIFTS: usize = offset_of!(Self, capacity_shifts) / WORD_BYTES;
    pub const DEMAND_SHIFTS: usize = offset_of!(Self, demand_shifts) / WORD_BYTES;
    pub const FUNDED_SHIFTS: usize = offset_of!(Self, funded_shifts) / WORD_BYTES;
    pub const INPUT_SHIFTS: usize = offset_of!(Self, input_shifts) / WORD_BYTES;
    pub const STOCKED_SHIFTS: usize = offset_of!(Self, stocked_shifts) / WORD_BYTES;
    pub const SHIFT_PAYROLL: usize = offset_of!(Self, shift_payroll) / WORD_BYTES;
    pub const ACTIVE_METHOD: usize = offset_of!(Self, active_method) / WORD_BYTES;
    pub const EQUIPPED: usize = offset_of!(Self, equipped) / WORD_BYTES;
    pub const FLOUR_STOCK: usize = offset_of!(Self, flour_stock) / WORD_BYTES;
    pub const FLOUR_TRANSIT: usize = offset_of!(Self, flour_transit) / WORD_BYTES;
    pub const OPENING_CASH: usize = offset_of!(Self, opening_cash) / WORD_BYTES;
    pub const CASH_AFTER_RENT: usize = offset_of!(Self, cash_after_rent) / WORD_BYTES;
}

#[derive(Default)]
struct BakeryPlan {
    bakeries: u64,
    equipped: u64,
    active_upgraded_method: u64,
    capacity: u128,
    demand: u128,
    payroll_only_loss: u128,
    inputs_only_loss: u128,
    payroll_and_inputs_loss: u128,
    planned: u128,
    planned_payroll: u128,
    flour: u128,
    flour_in_transit: u128,
    opening_cash: u128,
    cash_after_rent: u128,
}

impl BakeryPlan {
    fn record(&mut self, row: &ProducerPlanRecord) {
        let output = u128::from(row.output_per_shift);
        self.bakeries += 1;
        self.equipped += u64::from(row.equipped);
        self.active_upgraded_method += u64::from(row.active_method > 0);
        self.capacity += u128::from(row.capacity_shifts) * output;
        self.demand += u128::from(row.demand_shifts) * output;
        self.payroll_only_loss += u128::from(row.input_shifts - row.stocked_shifts) * output;
        self.inputs_only_loss += u128::from(row.funded_shifts - row.stocked_shifts) * output;
        self.payroll_and_inputs_loss +=
            u128::from(row.demand_shifts - row.funded_shifts.max(row.input_shifts)) * output;
        self.planned += u128::from(row.stocked_shifts) * output;
        self.planned_payroll += u128::from(row.stocked_shifts) * u128::from(row.shift_payroll);
        self.flour += u128::from(u64::from(row.flour_stock));
        self.flour_in_transit += u128::from(u64::from(row.flour_transit));
        self.opening_cash += u128::from(u64::from(row.opening_cash));
        self.cash_after_rent += u128::from(u64::from(row.cash_after_rent));
    }

    fn report(&self, day: u64, state: EnterpriseState) {
        eprintln!(
            "STAPLE_PRODUCTION day={day} stage=Proposal state={state:?} bakeries={} equipped={} active_upgraded_method={} capacity={} demand={} payroll_only_loss={} inputs_only_loss={} payroll_and_inputs_loss={} feasible_before_status={} payroll_at_posted_wage={} flour={} flour_in_transit={} opening_cash={} cash_after_rent={}",
            self.bakeries,
            self.equipped,
            self.active_upgraded_method,
            self.capacity,
            self.demand,
            self.payroll_only_loss,
            self.inputs_only_loss,
            self.payroll_and_inputs_loss,
            self.planned,
            self.planned_payroll,
            self.flour,
            self.flour_in_transit,
            self.opening_cash,
            self.cash_after_rent,
        );
    }
}

impl Simulation {
    pub(in crate::simulation) fn report_producer_plans(
        &mut self,
        buffer: &CubeTensor,
    ) -> Result<()> {
        let words = self.device.read(buffer)?;
        self.readback_bytes += size_of_val(words.as_slice()) as u64;
        let rows: &[ProducerPlanRecord] = bytemuck::cast_slice(&words);
        let day = self.day + 1;
        if self.market_profiling("BAD_ECON_PROFILE_COMMERCIAL") {
            let mut totals = [0u128; Good::COUNT];
            let actors = self.actors().iter_from(self.config.first_firm as usize);
            for (row, good) in rows
                .iter()
                .zip(actors)
                .filter_map(|(row, actor)| actor.kind.good().map(|good| (row, good)))
            {
                totals[good.index()] += u128::from(u64::from(row.input_loss));
            }
            for (good, total) in Good::ALL.into_iter().zip(totals) {
                eprintln!("INPUT_LIMIT day={day} good={good:?} output_units={total}");
            }
        }
        if self.market_profiling(PRODUCTION_PROFILE) {
            let mut totals: [BakeryPlan; ENTERPRISE_STATES] = Default::default();
            for row in rows.iter().filter(|row| row.bakery_status > 0) {
                let state = EnterpriseState::try_from(row.bakery_status - 1)?;
                totals[state as usize].record(row);
            }
            for (state, total) in totals
                .iter()
                .enumerate()
                .filter(|(_, total)| total.bakeries > 0)
            {
                total.report(day, EnterpriseState::try_from(state as u64)?);
            }
        }
        Ok(())
    }

    pub(in crate::simulation) fn report_bakery_production(&mut self) -> Result<()> {
        let first_firm = self.config.first_firm as usize;
        let count = self.metadata.actors.len() - first_firm;
        if self.market_profiling(PRODUCTION_PROFILE) && count > 0 {
            let stride = self.config.state_stride as usize;
            let [models, plans, slots, per_shift, finished] = self.device.read_ranges(
                [
                    Field::EnterpriseModel,
                    Field::Plan,
                    Field::Slots,
                    Field::OutputTicks,
                    Field::FinishedToday,
                ]
                .map(|field| {
                    (
                        &self.state,
                        (field as usize * stride + first_firm) * TICK_WORDS,
                        count * TICK_WORDS,
                    )
                }),
            )?;
            self.readback_bytes += (5 * count * size_of::<TickLayout>()) as u64;
            let value = |column: &[u32], index: usize| {
                u64::from(bytemuck::cast_slice::<u32, TickLayout>(column)[index])
            };
            let mut planned = 0u128;
            let mut vacant = 0u128;
            let mut finished_units = 0u128;
            for (index, actor) in self.actors().iter_from(first_firm).enumerate() {
                if actor.kind == crate::domain::ActorKind::Firm(Good::Bread)
                    && value(&models, index) == EnterpriseModel::Producer as u64
                {
                    let output = u128::from(value(&per_shift, index));
                    planned += u128::from(value(&plans, index)) * output;
                    vacant += u128::from(value(&slots, index)) * output;
                    finished_units += u128::from(value(&finished, index));
                }
            }
            eprintln!(
                "STAPLE_PRODUCTION day={} stage=PhysicalClose planned={planned} labor_unfilled={vacant} finished={finished_units}",
                self.day + 1,
            );
        }
        Ok(())
    }
}
