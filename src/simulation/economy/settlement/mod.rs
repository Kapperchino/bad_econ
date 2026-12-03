use cubecl::prelude::*;

pub(in crate::simulation) mod batch;
pub(in crate::simulation::economy) mod clearing;
pub(in crate::simulation::economy) mod events;
pub(in crate::simulation::economy) mod groups;
pub(in crate::simulation) mod ledger;
pub(in crate::simulation) mod payroll;
pub(in crate::simulation) mod scheduler;

pub(in crate::simulation::economy) const INPUT_SLOTS: u32 = 2;

#[cube]
pub(in crate::simulation::economy) fn input_good_field(slot: u32) -> u32 {
    comptime!(crate::domain::Field::FirstInput as u32) + slot
}

#[cube]
pub(in crate::simulation::economy) fn input_cost_field(slot: u32) -> u32 {
    comptime!(crate::domain::Field::FirstInputCost as u32) + slot
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::simulation::economy) enum OrderScratch {
    Statuses = 4,
    RangeStarts = 5,
    RangeLengths = 6,
    Remainders = 7,
}

#[cube]
pub(in crate::simulation::economy) fn order_slot(
    #[comptime] region: OrderScratch,
    count: u32,
    row: u32,
) -> u32 {
    comptime!(region as u32) * count + row
}
