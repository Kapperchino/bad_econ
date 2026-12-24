use crate::{
    business::merchant,
    columns::by_product,
    tables::{ActorView, Profiles},
    *,
};
use bad_econ_core::table::Reading;

pub const WOOD_KEPT: u32 = 5;
pub const TOOLS_KEPT: u32 = 2;

#[cube]
pub fn practises_crafts(profiles: &Profiles<Reading>, farm: &ActorView) -> bool {
    profiles.at(Ref::beside(farm.id())).woodland() && !merchant(farm)
}

#[cube]
pub fn sells_handmade(profiles: &Profiles<Reading>, seller: &ActorView, good: u32) -> bool {
    (good == good_word(Good::Wood) || good == good_word(Good::Tools))
        && practises_crafts(profiles, seller)
}

#[cube]
pub fn sells_on_the_side(profiles: &Profiles<Reading>, seller: &ActorView, good: u32) -> bool {
    let kind = profiles.at(Ref::beside(seller.id())).kind();
    (by_product(kind.bits()) == good && !merchant(seller)) || sells_handmade(profiles, seller, good)
}

#[cube]
pub fn kept_back(profiles: &Profiles<Reading>, firm: &ActorView, good: u32) -> Ticks {
    let units = select(
        good == good_word(Good::Tools),
        comptime!(TOOLS_KEPT),
        comptime!(WOOD_KEPT),
    );
    times32(profiles.at(Ref::beside(firm.id())).firms(), units)
}
