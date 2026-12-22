use crate::*;
use bad_econ_core::table::Reading;
use bad_econ_world::tables::ActorView;

#[cube]
pub(crate) fn wealth_bin(household: &ActorView, members: u32) -> u32 {
    let cash = divide(household.cash(), max(members, 1));
    let high = cash.extract(HIGH_WORD);
    let bits = select(
        high > 0,
        TICK_BITS - high.leading_zeros(),
        WORD_BITS - cash.extract(LOW_WORD).leading_zeros(),
    );
    min(bits, comptime!(HistogramLayout::REGION_BINS - 1))
}

#[cube]
pub(crate) fn histogram_region(
    profiles: &Profiles<Reading>,
    config: &EconomyConfig,
    household: &ActorView,
) -> u32 {
    let side = comptime!(regions::SIDE as u32);
    let place = profiles.at(Ref::beside(household.id())).location();
    let x = place.x * side / config.map_size;
    let y = place.y * side / config.map_size;
    y * side + x
}
