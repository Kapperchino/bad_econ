use super::{DemographyParameters, kernels::*, systems::Life, tables::*};
use bad_econ_agents::households::freezing_need;
use bad_econ_compute::{
    gpu::random::mix,
    storage::{codes::code_word, layout::LOW_WORD, words::*},
};
use bad_econ_core::table::{At, Reading, Ref};
use bad_econ_core::{groups::binomial, lookup::Lookup, proven, system::Draw};
use bad_econ_domain::{
    Economy, HousingState,
    demography::{ADOLESCENCE_DAYS, DAYS_PER_YEAR, PROBABILITY_SCALE, WORKFORCE_DITHER},
};
use bad_econ_world::{
    configuration::EconomyConfig,
    hardship::{COLD, HUNGER, Ordeal},
    policy::POLICY_SCALE,
    purses::{Fortune, Wallets},
    tables::{Actor, ActorRow, ActorView, Actors, Ages, Deaths, FemaleAges, Profiles},
};
use cubecl::prelude::*;

const CAUSES: usize = 4;
const _: () = {
    assert!(Ages::RUN.columns.len() == AGE_BANDS as usize);
    assert!(FemaleAges::RUN.columns.len() == AGE_BANDS as usize);
    assert!(AgeBand::Infant as u32 == 0);
    assert!(AgeBand::Elder as u32 + 1 == AGE_BANDS);
};

#[derive(CubeType)]
struct CohortFlow {
    staying: Ticks,
    onward: Ticks,
}

#[proven(
    survivors + incoming == result.staying + result.onward,
    result.onward <= advancing
)]
fn cohort_flow(
    survivors: u32,
    incoming: Ticks,
    advancing: Ticks,
    control: &mut [u32],
) -> CohortFlow {
    let present = widen(survivors);
    let joined = checked_add(present, incoming, control);
    let onward = minimum(advancing, joined);
    let staying = minus(joined, onward);
    CohortFlow { staying, onward }
}

#[cube]
fn lot(seed: u32, stream: u32) -> u32 {
    mix(seed + stream * 0x9e3779b9u32)
}

#[cube]
fn rounded(count: u32, probability: u64, seed: u32, stream: u32) -> u32 {
    let draw = lot(seed, stream);
    let scale = comptime!(PROBABILITY_SCALE);
    let threshold = (u64::cast_from(draw) * (scale >> 16)) >> 16;
    let expected = u64::cast_from(count) * min(probability, scale);
    let mut certain = 0u64;
    if expected >= scale {
        certain = quotient(expected, scale);
    }
    u32::cast_from(certain) + u32::cast_from(threshold < expected - certain * scale)
}

#[cube]
fn events(fortune: &Fortune, count: u32, probability: u64, seed: u32, stream: u32) -> u32 {
    #[comptime]
    match &fortune.spread {
        ComptimeOption::None => rounded(count, probability, seed, stream),
        ComptimeOption::Some(_) => binomial::sample(
            count,
            probability,
            comptime!(PROBABILITY_SCALE),
            lot(seed, stream),
        ),
    }
}

#[cube]
fn share(amount: u32, subgroup: u32, population: u32, seed: u32, stream: u32) -> u32 {
    let fewest = amount - min(amount, population - subgroup);
    let most = min(amount, subgroup);
    let mut shared = fewest;
    if fewest < most {
        let whole = u64::cast_from(population);
        let expected = u64::cast_from(amount) * u64::cast_from(subgroup);
        let certain = quotient(expected, whole);
        let draw = (u64::cast_from(lot(seed, stream)) * whole) >> comptime!(u32::BITS as u64);
        shared = u32::cast_from(certain) + u32::cast_from(draw < expected - certain * whole);
    }
    shared
}

#[cube]
fn dithered(people: u32, days: u32, dither: u64, span: u32) -> u32 {
    let span = u64::cast_from(span);
    let days = u64::cast_from(people) * u64::cast_from(days);
    u32::cast_from(quotient(days + remainder(dither, span), span))
}

#[cube]
fn spread(hazard: Ticks, affected: u32, count: u32) -> u64 {
    native(ratio(hazard, affected, max(count, 1)).value)
}

#[derive(CubeType)]
pub(super) struct CohortWorkforce {
    children: u32,
    young: u32,
    older: u32,
}

#[cube]
impl CohortWorkforce {
    pub fn of(household: &ActorView, parameters: &DemographyParameters) -> Self {
        let adolescence = comptime!(ADOLESCENCE_DAYS);
        let middle = min(FERTILITY_END, parameters.retirement_age);
        let early = adolescence - min(parameters.working_age, adolescence);
        let late = min(
            max(parameters.working_age, adolescence) - adolescence,
            middle - adolescence,
        );
        let children = household.children().extract(LOW_WORD);
        let young = household.young_adults().extract(LOW_WORD);
        let child_span = comptime!(ADOLESCENCE_DAYS - DAYS_PER_YEAR);
        let adult_span = max(middle - adolescence, 1);
        let dither = u64::cast_from(household.id().row()) * comptime!(WORKFORCE_DITHER);
        let excluded = dithered(young, late, dither, adult_span);
        CohortWorkforce {
            children: dithered(children, early, dither, child_span),
            young: young - excluded,
            older: household.older_adults().extract(LOW_WORD),
        }
    }

    pub fn total(&self) -> u32 {
        self.children + self.young + self.older
    }

    fn in_band(&self, band: u32) -> u32 {
        let mut workers = 0u32;
        if band == code_word::<AgeBand>(AgeBand::Child) {
            workers = self.children;
        }
        if band == code_word::<AgeBand>(AgeBand::YoungAdult) {
            workers = self.young;
        }
        if band == code_word::<AgeBand>(AgeBand::OlderAdult) {
            workers = self.older;
        }
        workers
    }
}

#[cube]
fn secure_members(
    config: &EconomyConfig,
    actors: &Actors,
    household: &ActorView,
    fortune: &Fortune,
    wallets: &Wallets,
    food: u32,
    sick: u32,
) -> u32 {
    let living = household.living_members().extract(LOW_WORD);
    let infant = config.household_need;
    #[comptime]
    match &fortune.spread {
        ComptimeOption::Some(_) => match comptime!(config.economy) {
            Economy::Agrarian => living,
            Economy::Industrial => {
                let upkeep = family_budget(config, actors, household, food + infant * living);
                let housed = household.code::<HousingState>().is(HousingState::Housed);
                let homes = select(
                    config.rental_businesses > 0 && native(household.land_plots()) == 0,
                    household.housing_available().extract(LOW_WORD),
                    living,
                );
                select(
                    housed,
                    min(homes, wallets.supported(fortune, &upkeep)),
                    0u32,
                )
            }
        },
        ComptimeOption::None => {
            let support = family_support(config, actors, household, food + infant);
            select(
                support.is(FamilySupport::Secure),
                living - min(sick, living),
                0u32,
            )
        }
    }
}

#[derive(CubeType)]
struct Affliction {
    people: u32,
    severity: u32,
    mean: u32,
}

#[cube]
impl Affliction {
    fn shared(exposure: u32, living: u32) -> Affliction {
        Affliction {
            people: select(exposure > 0, living, 0),
            severity: exposure,
            mean: exposure,
        }
    }

    fn carried(ordeal: &Ordeal, living: u32) -> Affliction {
        Affliction {
            people: ordeal.people,
            severity: ordeal.severity(),
            mean: ordeal.mean(living),
        }
    }

    fn of_hunger(
        household: &ActorView,
        fortune: &Fortune,
        wallets: &Wallets,
        food: u32,
        eaten: u32,
        recovery: u32,
        seed: u32,
    ) -> Affliction {
        let living = household.living_members().extract(LOW_WORD);
        #[comptime]
        match &fortune.spread {
            ComptimeOption::None => {
                let before = household.cohort_famine_exposure().extract(LOW_WORD);
                let deficit = deficit_per_mille(food, eaten);
                Affliction::shared(famine_exposure(before, deficit, recovery), living)
            }
            ComptimeOption::Some(_) => {
                let ordeal = wallets.hunger(household.id().row(), food, eaten, recovery, seed);
                Affliction::carried(&ordeal, living)
            }
        }
    }

    fn of_cold(
        household: &ActorView,
        fortune: &Fortune,
        wallets: &Wallets,
        heat: u32,
        supplied: u32,
        recovery: u32,
        seed: u32,
    ) -> Affliction {
        let living = household.living_members().extract(LOW_WORD);
        #[comptime]
        match &fortune.spread {
            ComptimeOption::None => {
                let before = household.cohort_cold_exposure().extract(LOW_WORD);
                let deficit = deficit_per_mille(heat, supplied);
                Affliction::shared(cold_exposure(before, deficit, recovery), living)
            }
            ComptimeOption::Some(_) => {
                let ordeal = wallets.cold(household.id().row(), heat, supplied, recovery, seed);
                Affliction::carried(&ordeal, living)
            }
        }
    }

    fn among(&self, risk: Ticks, living: u32) -> u64 {
        spread(risk, self.people, living)
    }
}

#[cube]
pub(super) fn advance(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    actors: &Actors,
    household: &mut ActorRow,
    life: &Draw<Life>,
    wallets: &Wallets,
    policy: &PolicyTables,
    samples: &Lookup<Fates>,
    control: &mut [u32],
) {
    let row = household.id().row();
    let living = household.living_members().extract(LOW_WORD);
    if living > 0 {
        let fortune = wallets.look(&household.view());
        let seed = #[comptime]
        match &fortune.spread {
            ComptimeOption::None => u32::cast_from(samples.at(row) * DRAW_SCALE),
            ComptimeOption::Some(_) => {
                let identity = profiles.at(Ref::beside(household.id())).identity();
                life.for_subject(
                    identity.extract(LOW_WORD) ^ mix(config.checkout_seed),
                    identity.extract(bad_econ_compute::storage::layout::HIGH_WORD),
                )
            }
        };
        let food = household.nutrition_need().extract(LOW_WORD);
        let eaten = consumed_food(&household.view(), control);
        let heat = freezing_need(config, living);
        let supplied = household.heating_served().extract(LOW_WORD);
        let recovery = policy.parameters.recovery;
        let hunger = Affliction::of_hunger(
            &household.view(),
            &fortune,
            wallets,
            food,
            eaten,
            recovery,
            lot(seed, 60),
        );
        let cold = Affliction::of_cold(
            &household.view(),
            &fortune,
            wallets,
            heat,
            supplied,
            recovery,
            lot(seed, 61),
        );
        household.set_cohort_famine_exposure(ticks(hunger.mean, 0));
        household.set_cohort_cold_exposure(ticks(cold.mean, 0));

        let paid = household.employed().extract(LOW_WORD);
        let employer = household.employer().extract(LOW_WORD);
        let adults =
            household.young_adults().extract(LOW_WORD) + household.older_adults().extract(LOW_WORD);
        let workforce = CohortWorkforce::of(&household.view(), &policy.parameters);
        let care = medical_care(&household.view());
        let fatigue = household.fatigue().extract(LOW_WORD);
        let mut workplace = 0u64;
        if employer > 0 && paid > 0 {
            let shift = household.hours().extract(LOW_WORD) / paid;
            let firm = actors.at(Ref::<Actor>::new(employer - 1));
            workplace = spread(
                policy.workplace_risk(profiles, &firm, shift, fatigue),
                paid,
                workforce.total(),
            );
        }
        let officers = household.medical_officers().extract(LOW_WORD);
        let practice = household.medical_minutes().extract(LOW_WORD) / max(officers, 1);
        workplace += spread(
            policy.medical_risk(practice, fatigue),
            officers,
            workforce.total(),
        );
        let home = household.home_minutes().extract(LOW_WORD) / max(adults, 1);
        let cartage = household.cartage_minutes().extract(LOW_WORD) / max(adults, 1);
        let domestic = native(policy.cartage_risk(cartage, fatigue))
            + native(policy.household_risk(home, fatigue));
        let sick = select(
            comptime!(config.economy == Economy::Agrarian),
            0,
            max(hunger.people, cold.people),
        );
        let secure = secure_members(
            config,
            actors,
            &household.view(),
            &fortune,
            wallets,
            food,
            sick,
        );
        let mut survivors = zero();
        let mut births = 0u32;
        let mut incoming = zero();
        let mut incoming_female = zero();
        let minimum = comptime!(ADOLESCENCE_DAYS);
        let retirement = policy.parameters.retirement_age;
        let middle = min(FERTILITY_END, retirement);
        let young_adults = code_word::<AgeBand>(AgeBand::YoungAdult);
        let older_adults = code_word::<AgeBand>(AgeBand::OlderAdult);
        let elders = code_word::<AgeBand>(AgeBand::Elder);
        let mut marked = household.marked_workers().extract(LOW_WORD);
        let mut dead = Array::<u32>::new(CAUSES);
        let mut violent = 0u32;
        for cause in 0..CAUSES {
            dead[cause] = 0u32;
        }
        for band in 0..AGE_BANDS {
            let ages = At::<Ages>::new(band);
            let count = household.ages(ages).extract(LOW_WORD);
            let mut remaining = count;
            let mut cumulative = 0u64;
            let mut allocated = 0u32;
            for cause in 0..CAUSES as u32 {
                let probability = match cause {
                    0 => {
                        native(ratio_fixed(rate(policy.background(band)), care, POLICY_SCALE).value)
                    }
                    1 => {
                        spread(narrowed(workplace), workforce.in_band(band), count)
                            + select(band == young_adults || band == older_adults, domestic, 0u64)
                    }
                    2 => hunger.among(
                        famine_risk(
                            hunger.severity,
                            policy.parameters.famine,
                            policy.vulnerability(band),
                        ),
                        living,
                    ),
                    _ => cold.among(
                        cold_risk(
                            cold.severity,
                            policy.parameters.cold,
                            policy.cold_vulnerability(band),
                        ),
                        living,
                    ),
                };
                let died = #[comptime]
                match &fortune.spread {
                    ComptimeOption::None => {
                        let total = rounded(count, cumulative + probability, seed, band);
                        total - allocated
                    }
                    ComptimeOption::Some(_) => {
                        let scale = comptime!(PROBABILITY_SCALE);
                        let surviving = scale - min(cumulative, scale);
                        let stream = 32u32 + band * comptime!(CAUSES as u32) + cause;
                        binomial::sample(
                            remaining,
                            probability,
                            max(surviving, 1u64),
                            lot(seed, stream),
                        )
                    }
                };
                cumulative += probability;
                allocated += died;
                dead[cause as usize] += died;
                remaining -= died;
            }
            let killed = min(marked, min(remaining, workforce.in_band(band)));
            marked -= killed;
            remaining -= killed;
            violent += killed;
            let female_ages = At::<FemaleAges>::new(band);
            let female = household.female_ages(female_ages).extract(LOW_WORD);
            let surviving_female = share(remaining, female, count, seed, band + 12);
            let duration = match band {
                0 => DAYS_PER_YEAR,
                1 => minimum - DAYS_PER_YEAR,
                2 => middle - minimum,
                _ => max(retirement - middle, 1),
            };
            let aging = select(
                band < elders,
                events(
                    &fortune,
                    remaining,
                    quotient(comptime!(PROBABILITY_SCALE), u64::cast_from(duration)),
                    seed,
                    band + 5,
                ),
                0,
            );
            let aging_female = share(aging, surviving_female, remaining, seed, band + 17);
            let retained_female = surviving_female - aging_female;
            if band == young_adults {
                let recovering = household.recovering_mothers().extract(LOW_WORD);
                let retained = share(retained_female, recovering, female, seed, 22);
                let recovered = events(
                    &fortune,
                    retained,
                    quotient(
                        comptime!(PROBABILITY_SCALE),
                        u64::cast_from(policy.parameters.spacing),
                    ),
                    seed,
                    23,
                );
                let waiting = retained - recovered;
                let fertile_days = middle - max(minimum, ADULTHOOD);
                let fertility = quotient(
                    native(rate(policy.parameters.births)) * u64::cast_from(fertile_days),
                    u64::cast_from(middle - minimum),
                );
                let able = share(retained_female - waiting, secure, living, seed, 29);
                births = events(&fortune, able, fertility, seed, 11);
                household.set_recovering_mothers(ticks(waiting + births, 0));
            }
            let bypass = band == older_adults && retirement == middle;
            let everyone = ticks(u32::MAX, u32::MAX);
            let residents = cohort_flow(
                remaining,
                incoming,
                select(bypass, everyone, ticks(aging, 0)),
                control,
            );
            let women = cohort_flow(
                surviving_female,
                incoming_female,
                select(bypass, everyone, ticks(aging_female, 0)),
                control,
            );
            household.set_ages(ages, residents.staying);
            household.set_female_ages(female_ages, women.staying);
            incoming_female = women.onward;
            incoming = residents.onward;
            survivors = plus(survivors, residents.staying).record(control);
        }
        for cause in 0..CAUSES as u32 {
            let deaths = At::<Deaths>::new(cause);
            let total = plus(household.deaths(deaths), ticks(dead[cause as usize], 0)).value;
            household.set_deaths(deaths, total);
        }
        let killed = plus(household.violent_deaths(), ticks(violent, 0)).value;
        household.set_violent_deaths(killed);
        let born = ticks(births, 0);
        household.add_infants(born);
        let daughters = events(&fortune, births, comptime!(PROBABILITY_SCALE / 2), seed, 24);
        household.add_female_infants(ticks(daughters, 0));
        household.add_cohort_births(born);
        let lost = living - survivors.extract(LOW_WORD);
        let [starved, frozen] = [dead[2], dead[3]];
        wallets.mourn(row, comptime!(HUNGER), starved, lost - starved, living);
        wallets.mourn(row, comptime!(COLD), frozen, lost - frozen, living);
        household.set_living_members(plus(survivors, born).record(control));
        let workers = CohortWorkforce::of(&household.view(), &policy.parameters).total();
        household.set_cohort_delegate(ticks(u32::cast_from(workers > 0), 0));
        Bereavement {
            workers: workforce.total(),
            lost: workforce.total() - min(workforce.total(), workers),
            murdered: violent,
        }
        .leave_union(household, lot(seed, 26));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Result;
    use bad_econ_compute::testing::device;
    use bad_econ_core::{system, table, testing::run_cases};

    #[table]
    pub struct Population {
        living: u32,
        affected: u32,
        chosen: u32,
        selected: u32,
        hazard: Ticks,
    }

    #[system(over = Population)]
    fn assess(mut row: PopulationRow) {
        let living = row.living();
        let affected = row.affected();
        let risk = narrowed(comptime!(PROBABILITY_SCALE));
        row.set_hazard(narrowed(spread(risk, affected, living)));
        row.set_selected(share(row.chosen(), affected, living, 42, 0));
    }

    #[test]
    fn demographic_shares_and_risks_scale_to_large_groups_on_gpu() -> Result<()> {
        let cases = [
            (1_000_000_000, 500_000_000, 600_000_000),
            (u32::MAX, u32::MAX / 3, 3_000_000_000),
            (u32::MAX, u32::MAX, u32::MAX),
            (3, 2, 1),
        ];
        let rows = run_cases::<Population, _>(
            &device(64)?,
            cases,
            |rows, row, (living, affected, chosen)| {
                rows.set_living(row, living);
                rows.set_affected(row, affected);
                rows.set_chosen(row, chosen);
            },
            assess,
        )?;
        for (row, (living, affected, chosen)) in cases.into_iter().enumerate() {
            let hazard = u128::from(PROBABILITY_SCALE) * u128::from(affected) / u128::from(living);
            assert_eq!(rows.hazard(row), hazard as u64);
            let expected = u64::from(chosen) * u64::from(affected);
            let total = u64::from(living);
            let bounds = expected / total..=expected.div_ceil(total);
            assert!(bounds.contains(&u64::from(rows.selected(row))));
        }
        Ok(())
    }
}
