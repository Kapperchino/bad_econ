use super::*;
use bad_econ_core::{gift::Give, table, table::Ref};
use bad_econ_world::tables::{ActorRow, ActorView};

#[table]
pub struct HistogramBin {
    count: Ticks,
}

pub(super) fn bin_table(device: &Device) -> TableStore {
    TableStore::cleared::<HistogramBin>(device, HistogramLayout::TICKS)
}

#[system(over = Actor)]
pub(super) fn count_households(
    household: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    mut bins: Give<histogram_bin::count>,
) {
    let household = household.view();
    if profiles
        .at(Ref::beside(household.id()))
        .kind()
        .is_household()
    {
        let living = select(
            comptime!(config.household_members == HouseholdMembers::Multiple),
            household.living_members().extract(LOW_WORD),
            1,
        );
        let shortage = household.shortage().extract(LOW_WORD);
        bins.give(
            Ref::<HistogramBin>::new(wealth_bin(&household, living)),
            ticks(living, 0),
        );
        if shortage > 0 {
            let region = histogram_region(&profiles, &config, &household);
            bins.give(
                Ref::<HistogramBin>::new(comptime!(HistogramLayout::REGION_BINS) + region),
                ticks(shortage, 0),
            );
        }
    }
}

#[cube]
fn wealth_bin(household: &ActorView, members: u32) -> u32 {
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
fn histogram_region(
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
