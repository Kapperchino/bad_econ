use crate::*;
use bad_econ_domain::RetailAccount;

#[cube]
pub fn retail_field(config: &EconomyConfig, good: u32, #[comptime] account: RetailAccount) -> u32 {
    config.fields - comptime!(RetailAccount::FIELDS as u32)
        + comptime!(account as u32 * Good::COUNT as u32)
        + good
        - 1
}

#[cube]
pub fn cost_field(config: &EconomyConfig, output: u32, good: u32) -> u32 {
    select(
        output == good,
        field_word(Field::ReplacementCost),
        retail_field(config, good, comptime!(RetailAccount::Cost)),
    )
}

#[derive(CubeType)]
pub struct TradeFields {
    pub stock: u32,
    pub price: u32,
    pub sales: u32,
}

#[cube]
impl TradeFields {
    pub fn new(actors: &ActorTable, config: &EconomyConfig, seller: u32, good: u32) -> Self {
        let grain = good == good_word(Good::Grain) && actors.kind(seller).is_household();
        TradeFields {
            stock: trade_stock_field(good),
            price: select(
                grain,
                field_word(Field::GrainQuote),
                select(
                    good > 0
                        && !actors.kind(seller).is_household()
                        && actors.kind(seller).bits() != good,
                    crate::columns::retail_field(config, good, comptime!(RetailAccount::Quote)),
                    field_word(Field::Price),
                ),
            ),
            sales: select(
                grain,
                field_word(Field::GrainSales),
                field_word(Field::Sales),
            ),
        }
    }
}

#[cube]
pub fn trade_stock_field(good: u32) -> u32 {
    select(
        good == good_word(Good::Construction),
        field_word(Field::Pipeline),
        good,
    )
}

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
    pub fn load(ledger: &Ledger<'_>, peer: u32) -> InputGoods {
        InputGoods {
            first: ledger.number(Field::FirstInput, peer),
            second: ledger.number(Field::SecondInput, peer),
        }
    }

    pub fn record_cost(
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
        if crate::firms::merchant(&*ledger, buyer) {
            let field = crate::columns::cost_field(ledger.config, actors.kind(buyer).bits(), good);
            ledger.set_at(field, buyer, cost);
        }
    }
}
