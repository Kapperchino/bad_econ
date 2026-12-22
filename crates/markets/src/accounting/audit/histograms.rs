use super::*;
use bad_econ_core::{gift::Give, table, table::Ref};
use bad_econ_world::tables::ActorRow;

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
            Ref::<HistogramBin>::new(observation::wealth_bin(&household, living)),
            ticks(living, 0),
        );
        if shortage > 0 {
            let region = observation::histogram_region(&profiles, &config, &household);
            bins.give(
                Ref::<HistogramBin>::new(comptime!(HistogramLayout::REGION_BINS) + region),
                ticks(shortage, 0),
            );
        }
    }
}
