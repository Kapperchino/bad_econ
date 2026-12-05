use crate::simulation::economy::*;
use crate::simulation::system::{Kernel, Partitioning};

#[derive(CubeType, CubeLaunch)]
pub(in crate::simulation) struct OpeningReferenceInput {
    pub state: Box<[u32]>,
    pub config: EconomySettings,
    pub control: Box<[Atomic<u32>]>,
    pub day: u32,
}

#[derive(CubeType)]
pub(in crate::simulation) struct OpeningReferenceTiles {
    pub state: Words,
    pub config: EconomyConfig,
    pub control: Box<[Atomic<u32>]>,
    pub day: u32,
}

#[cube]
impl OpeningReferenceTiles {
    pub(in crate::simulation) fn of(input: OpeningReferenceInput) -> OpeningReferenceTiles {
        OpeningReferenceTiles {
            state: Words::buffer(&input.state),
            config: EconomyConfig::of(input.config),
            control: input.control,
            day: input.day,
        }
    }
}

pub(in crate::simulation) struct OpeningReference;

#[cube]
impl Kernel for OpeningReference {
    type Input = OpeningReferenceInput;

    fn execute(input: OpeningReferenceInput, space: &Partitioning) {
        let input = OpeningReferenceTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let id = members.item;
                let mut ledger = Ledger::new(&input.state, &input.config);
                if id < input.config.actors {
                    open_day(&mut ledger, &input.control, id, input.day);
                }
            }
        }
    }
}

#[cube]
fn open_day(ledger: &mut Ledger<'_>, control: &[Atomic<u32>], id: u32, day: u32) {
    let config = ledger.config;
    for good in 1u32..Good::COUNT as u32 + 1 {
        let slot = ledger.delivery_slot(good - 1, day % config.ring);
        let delivery = ledger.value_at(slot, id);
        ledger.increase_good(control, GoodAccount::Inventory, good, id, delivery);
        let available = ledger.good_value(GoodAccount::Transit, good, id);
        if lt(available, delivery) {
            KernelFaults::new(comptime!(FaultFlags::TRANSIT_UNDERFLOW)).record(control);
        }
        ledger.set_good(GoodAccount::Transit, good, id, minus(available, delivery));
        let total = ledger.value(Field::Transit, id);
        ledger.set(Field::Transit, id, minus(total, delivery));
        ledger.set_number_at(slot, id, 0u32);
    }
    ledger.set_number(Field::Employed, id, 0u32);
    ledger.set_number(Field::Employer, id, 0u32);
    ledger.set_number(Field::Sales, id, 0u32);
    ledger.set_number(Field::OutboundFreight, id, 0);
    ledger.set_number(Field::GrainSales, id, 0u32);
    ledger.set_number(Field::Unfilled, id, 0u32);
    ledger.set_number(Field::Shortage, id, 0u32);
    ledger.set_number(Field::Purchased, id, 0u32);
    ledger.set_number(Field::Hours, id, 0u32);
    ledger.set_number(Field::CartageIncome, id, 0);
    ledger.set_number(Field::HomeMinutes, id, 0u32);
    ledger.set_number(Field::ResearchMinutes, id, 0u32);
}
