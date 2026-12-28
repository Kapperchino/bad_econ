use super::*;
use bad_econ_core::{gift::Give, system::Clock, table, table::Ref};
use bad_econ_world::{
    purses::Means,
    tables::{ActorRow, ActorView},
};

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
    means: Means,
    clock: Clock,
    mut bins: Give<histogram_bin::count>,
) {
    let household = household.view();
    let profile = profiles.at(Ref::beside(household.id()));
    if profile.kind().is_household() {
        let living = select(
            comptime!(config.household_members == HouseholdMembers::Multiple),
            household.living_members().extract(LOW_WORD),
            1,
        );
        let shortage = household.shortage().extract(LOW_WORD);
        let row = household.id().row();
        if living > 0 && household.move_due().extract(LOW_WORD) == clock.day() + 1 {
            bins.give(
                Ref::<HistogramBin>::new(comptime!(HistogramLayout::ARRIVALS)),
                ticks(living, 0),
            );
        }
        let fortune = means.look(&household);
        let mut counted = 0u32;
        #[comptime]
        match &fortune.spread {
            ComptimeOption::Some(cash) => {
                if cash.members() == living && cash.amount() == native(household.cash()) {
                    for rank in 0..comptime!(bad_econ_domain::HOUSEHOLD_BANDS as u32) {
                        let layer = cash.band(rank);
                        if layer.members > 0 {
                            let bin = wealth_bin(narrowed(layer.amount), layer.members);
                            bins.give(Ref::<HistogramBin>::new(bin), ticks(layer.members, 0));

                            bins.give(
                                Ref::<HistogramBin>::new(
                                    comptime!(HistogramLayout::MEAL_BINS) + bin,
                                ),
                                ticks(means.eaten(row, rank), 0),
                            );
                            let earnings = wealth_bin(means.forecast(row, rank), layer.members);
                            bins.give(
                                Ref::<HistogramBin>::new(
                                    comptime!(HistogramLayout::INCOME_BINS) + earnings,
                                ),
                                ticks(layer.members, 0),
                            );
                            counted += layer.members;
                        }
                    }
                }
            }
            ComptimeOption::None => (),
        }
        if counted < living {
            let bin = wealth_bin(household.cash(), living);
            bins.give(Ref::<HistogramBin>::new(bin), ticks(living, 0));

            let eaten = positive(household.food_need(), household.shortage());
            bins.give(
                Ref::<HistogramBin>::new(comptime!(HistogramLayout::MEAL_BINS) + bin),
                eaten,
            );
            let earnings = wealth_bin(household.income_forecast(), living);
            bins.give(
                Ref::<HistogramBin>::new(comptime!(HistogramLayout::INCOME_BINS) + earnings),
                ticks(living, 0),
            );
        }
        if shortage > 0 {
            let region = histogram_region(&profiles, &config, &household);
            bins.give(
                Ref::<HistogramBin>::new(comptime!(HistogramLayout::REGION_BINS) + region),
                ticks(shortage, 0),
            );
        }
    } else if household
        .code::<EnterpriseState>()
        .is_not(EnterpriseState::Closed)
    {
        let firms = profile.firms();
        let revenue = household.business_revenue();
        let size = wealth_bin(revenue, firms);
        bins.give(
            Ref::<HistogramBin>::new(comptime!(HistogramLayout::BUSINESS_BINS) + size),
            ticks(firms, 0),
        );
        bins.give(
            Ref::<HistogramBin>::new(comptime!(HistogramLayout::REVENUE_BINS) + size),
            revenue,
        );
    }
}

#[cube]
fn wealth_bin(amount: Ticks, members: u32) -> u32 {
    let cash = divide(amount, max(members, 1));
    let high = cash.extract(HIGH_WORD);
    let bits = select(
        high > 0,
        TICK_BITS - high.leading_zeros(),
        WORD_BITS - cash.extract(LOW_WORD).leading_zeros(),
    );
    min(bits, comptime!(u64::BITS - 1))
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
