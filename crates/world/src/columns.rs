use crate::sidelines::sells_on_the_side;
use crate::tables::{ActorRow, ActorView, FirmView, actor, firm};
use crate::*;
use bad_econ_core::table::{ColumnMarker, Pick, Reading};
use bad_econ_domain::food::WheatHusbandry;

#[cube]
pub fn by_product(output: u32) -> u32 {
    select(
        output == good_word(Good::Grain),
        good_word(Good::Fodder),
        0u32,
    )
}

#[cube]
pub fn fodder_price(wheat: u32) -> u32 {
    max(
        wheat * comptime!(WheatHusbandry::FODDER_PRICE_THIRDS) / 3,
        1u32,
    )
}

#[cube]
pub fn cost_cell(buyer: &ActorView, retail: &FirmView, output: u32, good: u32) -> Pick {
    retail.pick(firm::retail_cost::ID, good - 1).or(
        output == good,
        &buyer.pick(actor::replacement_cost::ID, 0u32),
    )
}

#[cube]
pub fn replacement_cell(buyer: &ActorView, input: u32) -> Pick {
    buyer
        .pick(actor::replacement_cost::ID, 0u32)
        .or(input == 0, &buyer.pick(actor::first_input_cost::ID, 0u32))
        .or(input == 1, &buyer.pick(actor::second_input_cost::ID, 0u32))
}

#[cube]
pub fn quote_cell(seller: &ActorView, retail: &FirmView, output: u32, good: u32) -> Pick {
    retail
        .pick(firm::retail_quote::ID, good - 1)
        .or(good == output, &seller.pick(actor::price::ID, 0u32))
}

#[cube]
pub fn book_delivery(
    buyer: &mut ActorRow,
    shelf: u32,
    days: u32,
    slot: u32,
    quantity: Ticks,
    control: &mut [u32],
) {
    let mut booked = buyer
        .pick(actor::awaiting_cartage::ID, shelf + max(days, 1))
        .or(days == 0, &buyer.pick(actor::shipments::ID, shelf + slot));
    let total = plus(booked.get::<Ticks>(), quantity).record(control);
    booked.set::<Ticks>(total);
}

#[derive(CubeType)]
pub struct TradeCells {
    stock: Pick,
    quote: Pick,
    sales: Pick,
    home_fodder: bool,
}

#[cube]
impl TradeCells {
    pub fn of(
        profiles: &Profiles<Reading>,
        seller: &ActorView,
        retail: &FirmView,
        good: u32,
    ) -> Self {
        let kind = profiles.at(Ref::beside(seller.id())).kind();
        let home_grain = kind.is_household() && good == good_word(Good::Grain);
        let home_fodder = kind.is_household() && good == good_word(Good::Fodder);
        TradeCells {
            stock: stock_cell(seller, good),
            quote: seller
                .pick(actor::price::ID, 0u32)
                .or(
                    good > 0 && kind.bits() != good && !kind.is_household(),
                    &retail.pick(firm::retail_quote::ID, good - 1),
                )
                .or(
                    home_grain || home_fodder,
                    &seller.pick(actor::grain_quote::ID, 0u32),
                ),
            sales: seller
                .pick(actor::sales::ID, 0u32)
                .or(home_grain, &seller.pick(actor::grain_sales::ID, 0u32))
                .or(
                    sells_on_the_side(profiles, seller, good),
                    &retail.pick(firm::retail_sold::ID, good - 1),
                ),
            home_fodder,
        }
    }

    pub fn available(&self) -> Ticks {
        self.stock.get::<Ticks>()
    }

    pub fn price(&self) -> u32 {
        let quote = self.quote.get::<Ticks>().extract(LOW_WORD);
        select(self.home_fodder, fodder_price(quote), quote)
    }

    pub fn sell(&mut self, units: Ticks, control: &mut [u32]) {
        let held = self.stock.get::<Ticks>();
        self.stock.set::<Ticks>(minus(held, units));
        let counted = select(self.home_fodder, zero(), units);
        let total = plus(self.sales.get::<Ticks>(), counted).record(control);
        self.sales.set::<Ticks>(total);
    }
}

#[cube]
pub fn stock_on_hand(seller: &ActorView, good: u32) -> Ticks {
    stock_cell(seller, good).get::<Ticks>()
}

#[cube]
fn stock_cell(seller: &ActorView, good: u32) -> Pick {
    seller.pick(actor::inventory::ID, good - 1).or(
        good == good_word(Good::Construction),
        &seller.pick(actor::pipeline::ID, 0u32),
    )
}

pub const INPUT_SLOTS: u32 = 2;
