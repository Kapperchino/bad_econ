use super::market::pricing;
use crate::domain::Field;
use crate::simulation::economy::state::{ActorTable, Ledger, ReadLedger, ReadLedgerExpand};
use crate::simulation::storage::codes::field_word;
use crate::simulation::storage::words::Ticks;
use cubecl::prelude::*;

pub(in crate::simulation) mod batch;
pub(in crate::simulation::economy) mod clearing;
pub(in crate::simulation::economy) mod events;
pub(in crate::simulation::economy) mod groups;
pub(in crate::simulation) mod withholding;

pub(in crate::simulation::economy) const INPUT_SLOTS: u32 = 2;

#[cube]
pub(in crate::simulation::economy) fn input_good_field(slot: u32) -> u32 {
    field_word(Field::FirstInput) + slot
}

#[cube]
pub(in crate::simulation::economy) fn input_cost_field(slot: u32) -> u32 {
    field_word(Field::FirstInputCost) + slot
}

#[derive(CubeType, Clone, Copy)]
pub(in crate::simulation::economy) struct InputGoods {
    pub first: u32,
    pub second: u32,
}

#[cube]
impl InputGoods {
    pub(in crate::simulation::economy) fn load(ledger: &Ledger<'_>, peer: u32) -> InputGoods {
        InputGoods {
            first: ledger.number(Field::FirstInput, peer),
            second: ledger.number(Field::SecondInput, peer),
        }
    }

    pub(in crate::simulation::economy) fn record_cost(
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
