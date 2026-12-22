use crate::tables::{ActorView, FirmView, actor, firm};
use crate::*;
use bad_econ_core::table::{ColumnMarker, Pick, Reading};

#[cube]
pub fn by_product(output: u32) -> u32 {
    select(
        output == good_word(Good::Grain),
        good_word(Good::Fodder),
        0u32,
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
    pub price: Pick,
    pub sales: Pick,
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
        let grain = good == good_word(Good::Grain) && kind.is_household();
        TradeCells {
            stock: stock_cell(seller, good),
            price: seller
                .pick(actor::price::ID, 0u32)
                .or(
                    good > 0
                        && kind.bits() != good
                        && (!kind.is_household() || good == good_word(Good::Fodder)),
                    &retail.pick(firm::retail_quote::ID, good - 1),
                )
                .or(grain, &seller.pick(actor::grain_quote::ID, 0u32)),
            sales: seller
                .pick(actor::sales::ID, 0u32)
                .or(grain, &seller.pick(actor::grain_sales::ID, 0u32)),
        }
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
