use super::*;
use bad_econ_core::{gift::Give, table, table::Ref};

#[table]
pub struct HistogramBin {
    count: Ticks,
}

pub(super) fn bin_table(device: &Device) -> TableStore {
    TableStore::vacant::<HistogramBin>(device).sized(device, HistogramLayout::TICKS)
}

#[system(over = Actor)]
pub(super) fn count_households(
    household: RowId,
    books: Books,
    mut bins: Give<histogram_bin::count>,
) {
    let household = household.row;
    let config = &books.config;
    let EconomyView { ledger, actors } = EconomyView::of(&books);
    if actors.kind(household).is_household() {
        let living = select(
            comptime!(config.household_members == HouseholdMembers::Multiple),
            ledger.number(Field::LivingMembers, household),
            1,
        );
        let shortage = ledger.number(Field::Shortage, household);
        bins.give(
            Ref::<HistogramBin>::new(observation::wealth_bin(&ledger, household, living)),
            ticks(living, 0),
        );
        if shortage > 0 {
            let region = observation::histogram_region(&actors, config, household);
            bins.give(
                Ref::<HistogramBin>::new(comptime!(HistogramLayout::REGION_BINS) + region),
                ticks(shortage, 0),
            );
        }
    }
}
