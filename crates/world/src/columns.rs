use crate::*;
use bad_econ_core::table::Reading;
use bad_econ_domain::RetailAccount;

#[cube]
pub fn by_product(output: u32) -> u32 {
    select(
        output == good_word(Good::Grain),
        good_word(Good::Fodder),
        0u32,
    )
}

#[cube]
pub fn cost_field(config: &EconomyConfig, output: u32, good: u32) -> LedgerField {
    LedgerField::either(
        output == good,
        LedgerField::of(config, Field::ReplacementCost),
        LedgerField::retail(config, good, comptime!(RetailAccount::Cost)),
    )
}

#[derive(CubeType)]
pub struct TradeFields {
    pub stock: LedgerField,
    pub price: LedgerField,
    pub sales: LedgerField,
}

#[cube]
impl TradeFields {
    pub fn new(
        profiles: &Profiles<Reading>,
        config: &EconomyConfig,
        seller: u32,
        good: u32,
    ) -> Self {
        let kind = profiles.at(Ref::new(seller)).kind();
        let grain = good == good_word(Good::Grain) && kind.is_household();
        TradeFields {
            stock: trade_stock_field(config, good),
            price: LedgerField::either(
                grain,
                LedgerField::of(config, Field::GrainQuote),
                LedgerField::either(
                    good > 0
                        && kind.bits() != good
                        && (!kind.is_household() || good == good_word(Good::Fodder)),
                    LedgerField::retail(config, good, comptime!(RetailAccount::Quote)),
                    LedgerField::of(config, Field::Price),
                ),
            ),
            sales: LedgerField::either(
                grain,
                LedgerField::of(config, Field::GrainSales),
                LedgerField::of(config, Field::Sales),
            ),
        }
    }
}

#[cube]
pub fn trade_stock_field(config: &EconomyConfig, good: u32) -> LedgerField {
    LedgerField::either(
        good == good_word(Good::Construction),
        LedgerField::of(config, Field::Pipeline),
        LedgerField::good(config, GoodAccount::Inventory, good),
    )
}

pub const INPUT_SLOTS: u32 = 2;

#[cube]
pub fn input_good_field(config: &EconomyConfig, slot: u32) -> LedgerField {
    LedgerField::member(config, Field::FirstInput, slot)
}

#[cube]
pub fn input_cost_field(config: &EconomyConfig, slot: u32) -> LedgerField {
    LedgerField::member(config, Field::FirstInputCost, slot)
}

#[cube]
pub fn input_ticks_field(config: &EconomyConfig, slot: u32) -> LedgerField {
    LedgerField::member(config, Field::FirstInputTicks, slot)
}

#[cube]
pub fn input_ticks_of(ledger: &Ledger<'_>, firm: u32, good: u32) -> u32 {
    let mut amount = 0u32;
    for slot in 0u32..INPUT_SLOTS {
        if ledger.number_at(input_good_field(ledger.config, slot), firm) == good {
            amount += ledger.number_at(input_ticks_field(ledger.config, slot), firm);
        }
    }
    amount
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

    pub fn lower_cost(
        ledger: &mut Ledger<'_>,
        profiles: &Profiles<Reading>,
        buyer: u32,
        good: u32,
        saving: Ticks,
    ) {
        for input in 0u32..INPUT_SLOTS {
            if ledger.number_at(input_good_field(ledger.config, input), buyer) == good {
                let field = input_cost_field(ledger.config, input);
                let cost = ledger.value_at(field, buyer);
                ledger.set_at(field, buyer, positive(cost, saving));
            }
        }
        if crate::firms::merchant(&*ledger, buyer) {
            let field = crate::columns::cost_field(
                ledger.config,
                profiles.at(Ref::new(buyer)).kind().bits(),
                good,
            );
            let cost = ledger.value_at(field, buyer);
            ledger.set_at(field, buyer, positive(cost, saving));
        }
    }

    pub fn record_cost(
        ledger: &mut Ledger<'_>,
        profiles: &Profiles<Reading>,
        buyer: u32,
        good: u32,
        cost: Ticks,
    ) {
        for input in 0u32..INPUT_SLOTS {
            if ledger.number_at(input_good_field(ledger.config, input), buyer) == good {
                ledger.set_at(input_cost_field(ledger.config, input), buyer, cost);
            }
        }
        if crate::firms::merchant(&*ledger, buyer) {
            let field = crate::columns::cost_field(
                ledger.config,
                profiles.at(Ref::new(buyer)).kind().bits(),
                good,
            );
            ledger.set_at(field, buyer, cost);
        }
    }
}
