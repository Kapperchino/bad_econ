use super::market::pricing;
use crate::state::{ActorTable, Ledger, ReadLedger, ReadLedgerExpand};
use bad_econ_compute::storage::codes::field_word;
use bad_econ_compute::storage::words::Ticks;
use bad_econ_domain::Field;
use cubecl::prelude::*;

pub mod batch;
pub mod clearing;
pub(crate) mod events;
pub mod groups;
pub(crate) mod withholding;

pub const INPUT_SLOTS: u32 = 2;

#[cube]
pub fn input_good_field(slot: u32) -> u32 {
    field_word(Field::FirstInput) + slot
}

#[cube]
pub fn input_cost_field(slot: u32) -> u32 {
    field_word(Field::FirstInputCost) + slot
}

#[derive(CubeType, Clone, Copy)]
pub struct InputGoods {
    pub first: u32,
    pub second: u32,
}

#[cube]
impl InputGoods {
    pub(crate) fn load(ledger: &Ledger<'_>, peer: u32) -> InputGoods {
        InputGoods {
            first: ledger.number(Field::FirstInput, peer),
            second: ledger.number(Field::SecondInput, peer),
        }
    }

    pub(crate) fn record_cost(
        ledger: &mut Ledger<'_>,
        actors: &ActorTable,
        buyer: u32,
        good: u32,
        cost: Ticks,
    ) {
        for input in 0u32..INPUT_SLOTS {
            if ledger.number_at(input_good_field(input), buyer) == good {
                ledger.set_at(input_cost_field(input), buyer, cost);
            }
        }
        if pricing::merchant(&*ledger, buyer) {
            let field = pricing::cost_field(ledger.config, actors.kind(buyer).bits(), good);
            ledger.set_at(field, buyer, cost);
        }
    }
}
