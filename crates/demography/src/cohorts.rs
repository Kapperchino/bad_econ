use super::{DemographyParameters, kernels::*, tables::*};
use bad_econ_agents::households::freezing_need;
use bad_econ_compute::{
    gpu::random::mix,
    storage::{codes::code_word, layout::LOW_WORD, words::*},
};
use bad_econ_core::lookup::Lookup;
use bad_econ_core::table::{At, Reading, Ref};
use bad_econ_domain::{
    Economy,
    demography::{ADOLESCENCE_DAYS, DAYS_PER_YEAR, PROBABILITY_SCALE, WORKFORCE_DITHER},
};
use bad_econ_world::{
    configuration::EconomyConfig,
    tables::{Actor, ActorRow, ActorView, Actors, Ages, Deaths, FemaleAges, Profiles},
};
use cubecl::prelude::*;

#[cube]
fn events(count: u32, probability: u64, seed: u32, stream: u32) -> u32 {
    let draw = mix(seed + stream * 0x9e3779b9u32);
    let scale = comptime!(PROBABILITY_SCALE);
    let threshold = (u64::cast_from(draw) * (scale >> 16)) >> 16;
    let expected = u64::cast_from(count) * min(probability, scale);
    (expected / scale) as u32 + u32::cast_from(threshold < expected % scale)
}

#[cube]
fn share(amount: u32, subgroup: u32, population: u32, seed: u32, stream: u32) -> u32 {
    let proportion = u64::cast_from(subgroup) * comptime!(PROBABILITY_SCALE)
        / u64::cast_from(max(population, 1));
    clamp(
        events(amount, proportion, seed, stream),
        amount - min(amount, population - subgroup),
        min(amount, subgroup),
    )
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
        let child_span = comptime!((ADOLESCENCE_DAYS - DAYS_PER_YEAR) as u64);
        let adult_span = u64::cast_from(max(middle - adolescence, 1));
        let dither = u64::cast_from(household.id().row()) * comptime!(WORKFORCE_DITHER);
        let excluded =
            (u64::cast_from(young) * u64::cast_from(late) + dither % adult_span) / adult_span;
        CohortWorkforce {
            children: u32::cast_from(
                (u64::cast_from(children) * u64::cast_from(early) + dither % child_span)
                    / child_span,
            ),
            young: young - u32::cast_from(excluded),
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
pub(super) fn advance(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    actors: &Actors,
    household: &mut ActorRow,
    policy: &PolicyTables,
    samples: &Lookup<Fates>,
    control: &mut [u32],
) {
    let row = household.id().row();
    let living = household.living_members().extract(LOW_WORD);
    if living > 0 {
        let seed = u32::cast_from(samples.at(row) * DRAW_SCALE);
        let food = household.nutrition_need().extract(LOW_WORD);
        let eaten = consumed_food(&household.view(), control);
        let deficit = deficit_per_mille(food, eaten);
        let heat = freezing_need(config, living);
        let supplied = household.heating_served().extract(LOW_WORD);
        let freezing = deficit_per_mille(heat, supplied);
        let hunger = famine_exposure(
            household.cohort_famine_exposure().extract(LOW_WORD),
            deficit,
            policy.parameters.recovery,
        );
        let cold = cold_exposure(
            household.cohort_cold_exposure().extract(LOW_WORD),
            freezing,
            policy.parameters.recovery,
        );
        household.set_cohort_famine_exposure(ticks(hunger, 0));
        household.set_cohort_cold_exposure(ticks(cold, 0));

        let paid = household.employed().extract(LOW_WORD);
        let employer = household.employer().extract(LOW_WORD);
        let adults =
            household.young_adults().extract(LOW_WORD) + household.older_adults().extract(LOW_WORD);
        let workforce = CohortWorkforce::of(&household.view(), &policy.parameters);
        let care = u64::cast_from(medical_care(&household.view()));
        let fatigue = household.fatigue().extract(LOW_WORD);
        let mut workplace = 0u64;
        if employer > 0 && paid > 0 {
            let shift = household.hours().extract(LOW_WORD) / paid;
            let firm = actors.at(Ref::<Actor>::new(employer - 1));
            workplace = native(policy.workplace_risk(profiles, &firm, shift, fatigue))
                * u64::cast_from(paid)
                / u64::cast_from(max(workforce.total(), 1));
        }
        let officers = household.medical_officers().extract(LOW_WORD);
        let practice = household.medical_minutes().extract(LOW_WORD) / max(officers, 1);
        workplace += native(policy.medical_risk(practice, fatigue)) * u64::cast_from(officers)
            / u64::cast_from(max(workforce.total(), 1));
        let home = household.home_minutes().extract(LOW_WORD) / max(adults, 1);
        let cartage = household.cartage_minutes().extract(LOW_WORD) / max(adults, 1);
        let domestic = native(policy.cartage_risk(cartage, fatigue))
            + native(policy.household_risk(home, fatigue));
        let supported = family_support(
            config,
            actors,
            &household.view(),
            food + config.household_need,
        )
        .is(FamilySupport::Secure)
            && (comptime!(config.economy == Economy::Agrarian) || max(hunger, cold) == 0);
        let mut survivors = 0u32;
        let mut births = 0u32;
        let mut incoming = 0u32;
        let mut incoming_female = 0u32;
        let minimum = comptime!(ADOLESCENCE_DAYS);
        let retirement = policy.parameters.retirement_age;
        let middle = min(FERTILITY_END, retirement);
        let young_adults = code_word::<AgeBand>(AgeBand::YoungAdult);
        let older_adults = code_word::<AgeBand>(AgeBand::OlderAdult);
        let elders = code_word::<AgeBand>(AgeBand::Elder);
        let mut marked = household.marked_workers().extract(LOW_WORD);
        for band in 0..AGE_BANDS {
            let ages = At::<Ages>::new(band);
            let count = household.ages(ages).extract(LOW_WORD);
            let mut remaining = count;
            let mut cumulative = 0u64;
            let mut allocated = 0u32;
            for cause in 0..4u32 {
                let probability = match cause {
                    0 => {
                        native(rate(policy.background(band))) * care
                            / comptime!(bad_econ_world::policy::POLICY_SCALE as u64)
                    }
                    1 => {
                        workplace * u64::cast_from(workforce.in_band(band))
                            / u64::cast_from(max(count, 1))
                            + select(band == young_adults || band == older_adults, domestic, 0u64)
                    }
                    2 => native(famine_risk(
                        hunger,
                        policy.parameters.famine,
                        policy.vulnerability(band),
                    )),
                    _ => native(cold_risk(
                        cold,
                        policy.parameters.cold,
                        policy.cold_vulnerability(band),
                    )),
                };
                cumulative += probability;
                let total = events(count, cumulative, seed, band);
                let died = total - allocated;
                allocated = total;
                let deaths = At::<Deaths>::new(cause);
                let total_deaths = plus(household.deaths(deaths), ticks(died, 0)).value;
                household.set_deaths(deaths, total_deaths);
                remaining -= died;
            }
            let killed = min(marked, min(remaining, workforce.in_band(band)));
            marked -= killed;
            remaining -= killed;
            let violent = plus(household.violent_deaths(), ticks(killed, 0)).value;
            household.set_violent_deaths(violent);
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
                    remaining,
                    comptime!(PROBABILITY_SCALE) / u64::cast_from(duration),
                    seed,
                    band + 5,
                ),
                0,
            );
            let aging_female = share(aging, surviving_female, remaining, seed, band + 17);
            let retained_female = surviving_female - aging_female;
            let female_occupants = retained_female + incoming_female;
            if band == young_adults {
                let recovering = household.recovering_mothers().extract(LOW_WORD);
                let retained = share(retained_female, recovering, female, seed, 22);
                let recovered = events(
                    retained,
                    comptime!(PROBABILITY_SCALE) / u64::cast_from(policy.parameters.spacing),
                    seed,
                    23,
                );
                let waiting = retained - recovered;
                let fertile_days = middle - max(minimum, ADULTHOOD);
                let fertility = native(rate(policy.parameters.births))
                    * u64::cast_from(fertile_days)
                    / u64::cast_from(middle - minimum);
                births = select(
                    supported,
                    events(retained_female - waiting, fertility, seed, 11),
                    0,
                );
                household.set_recovering_mothers(ticks(waiting + births, 0));
            }
            let occupants = remaining - aging + incoming;
            let bypass = band == older_adults && retirement == middle;
            household.set_ages(ages, ticks(select(bypass, 0, occupants), 0));
            household.set_female_ages(female_ages, ticks(select(bypass, 0, female_occupants), 0));
            incoming_female = select(bypass, aging_female + female_occupants, aging_female);
            incoming = select(bypass, aging + occupants, aging);
            survivors += remaining;
        }
        let infants = household.infants().extract(LOW_WORD) + births;
        household.set_infants(ticks(infants, 0));
        let female_infants = household.female_infants().extract(LOW_WORD)
            + events(births, comptime!(PROBABILITY_SCALE / 2), seed, 24);
        household.set_female_infants(ticks(female_infants, 0));
        let born = plus(household.cohort_births(), ticks(births, 0)).value;
        household.set_cohort_births(born);
        household.set_living_members(ticks(survivors + births, 0));
        let workers = CohortWorkforce::of(&household.view(), &policy.parameters).total();
        household.set_cohort_delegate(ticks(u32::cast_from(workers > 0), 0));
    }
}
