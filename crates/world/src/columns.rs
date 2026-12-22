use crate::business::merchant;
use crate::tables::{ActorView, FirmView, actor, firm};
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
pub fn sells_by_product(kind: Code<ActorKind>, seller: &ActorView, good: u32) -> bool {
    by_product(kind.bits()) == good && !merchant(seller)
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

#[derive(CubeType)]
pub struct TradeCells {
    pub stock: Pick,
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
                    sells_by_product(kind, seller, good),
                    &retail.pick(firm::retail_sold::ID, good - 1),
                ),
            home_fodder,
        }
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
pub fn stock_cell(seller: &ActorView, good: u32) -> Pick {
    seller.pick(actor::inventory::ID, good - 1).or(
        good == good_word(Good::Construction),
        &seller.pick(actor::pipeline::ID, 0u32),
    )
}

pub const INPUT_SLOTS: u32 = 2;
