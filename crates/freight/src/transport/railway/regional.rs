use super::*;
use bad_econ_core::table::At;
use bad_econ_world::tables::{Actor, ActorRow, ActorView, RailBlock, RailLedger};

#[value]
pub struct RegionalCapacity {
    block: u32,
    row: u32,
}

#[calculation]
impl RegionalCapacity {
    pub(super) fn new(terms: &RailTerms, region: u32) -> Self {
        RegionalCapacity {
            block: region / terms.block_rows,
            row: region % terms.block_rows,
        }
    }

    pub(super) fn holder(&self) -> Ref<Actor> {
        Ref::<Actor>::new(self.row)
    }

    pub(super) fn value(&self, holder: &ActorView, #[fixed] field: RailCapacityField) -> Ticks {
        holder.rail_ledger[At::<RailLedger>::new(const { field as u32 })]
            [At::<RailBlock>::new(self.block)]
    }

    pub(super) fn level(&self, holder: &ActorView) -> u32 {
        self.value(holder, const { RailCapacityField::Level })
            .extract(LOW_WORD)
    }

    pub(super) fn set(
        &self,
        holder: &mut ActorRow,
        #[fixed] field: RailCapacityField,
        value: Ticks,
    ) {
        holder.rail_ledger[At::<RailLedger>::new(const { field as u32 })]
            [At::<RailBlock>::new(self.block)] = value;
    }
}
