use super::{DemographyParameters, kernels::*, read_record, tables::*};
use anyhow::{Context, Result};
use bad_econ_agents::households::freezing_need;
use bad_econ_compute::gpu::random::mix;
use bad_econ_compute::{
    parallel::crew::{Chunk, Tally, one_crew},
    storage::{
        codes::{assigned_row, code_word},
        layout::TICK_WORDS,
        rows::tick_layout,
        tiles::Words,
        words::*,
    },
    system::{AsBufferArg, HOUSEHOLD, Members, Tiling},
};
use bad_econ_core::{system, system::Config};
use bad_econ_domain::ledger::TickLayout;
use bad_econ_domain::{
    Economy, Field,
    demography::{
        ADOLESCENCE_DAYS, DAYS_PER_YEAR, DeathCause, Occupation, PROBABILITY_SCALE,
        PopulationObservation, WORKFORCE_DITHER,
    },
    enterprise::EnterpriseState,
};
use bad_econ_world::{
    field::LedgerField,
    host::{Books, EconomyHost},
    state::*,
    tables::actor,
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

tick_layout!(
    struct CohortTotals {
        living: TickLayout => LIVING,
        dependents: TickLayout => DEPENDENTS,
        births: TickLayout => BIRTHS,
        deaths: [TickLayout; DeathCause::ALL.len()] => DEATHS,
        work_minutes: TickLayout => WORK_MINUTES,
        famine_exposure: TickLayout => FAMINE_EXPOSURE,
        cold_exposure: TickLayout => COLD_EXPOSURE,
        occupations: [TickLayout; Occupation::ALL.len()] => OCCUPATIONS,
    }
);

const _: () = assert!(CohortTotals::DEATHS == CohortTotals::BIRTHS + 1);

const LIVING: usize = CohortTotals::LIVING as usize;
const DEPENDENTS: usize = CohortTotals::DEPENDENTS as usize;
const BIRTHS: usize = CohortTotals::BIRTHS as usize;
const WORK_MINUTES: usize = CohortTotals::WORK_MINUTES as usize;
const FAMINE_EXPOSURE: usize = CohortTotals::FAMINE_EXPOSURE as usize;
const COLD_EXPOSURE: usize = CohortTotals::COLD_EXPOSURE as usize;
const FARMERS: usize = CohortTotals::OCCUPATIONS as usize + Occupation::Farmer as usize;
const WAGE_WORKERS: usize = CohortTotals::OCCUPATIONS as usize + Occupation::WageWorker as usize;
const OWNERS: usize = CohortTotals::OCCUPATIONS as usize + Occupation::Owner as usize;
const UNEMPLOYED: usize = CohortTotals::OCCUPATIONS as usize + Occupation::Unemployed as usize;
const MEDICAL_OFFICERS: usize =
    CohortTotals::OCCUPATIONS as usize + Occupation::MedicalOfficer as usize;
const DEPENDENT_OCCUPATION: usize =
    CohortTotals::OCCUPATIONS as usize + Occupation::Dependent as usize;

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
    pub fn of(ledger: &Ledger<'_>, row: u32, parameters: &DemographyParameters) -> Self {
        let adolescence = comptime!(ADOLESCENCE_DAYS);
        let middle = min(FERTILITY_END, parameters.retirement_age);
        let early = adolescence - min(parameters.working_age, adolescence);
        let late = min(
            max(parameters.working_age, adolescence) - adolescence,
            middle - adolescence,
        );
        let children = ledger.number(Field::Children, row);
        let young = ledger.number(Field::YoungAdults, row);
        let child_span = comptime!((ADOLESCENCE_DAYS - DAYS_PER_YEAR) as u64);
        let adult_span = u64::cast_from(max(middle - adolescence, 1));
        let dither = u64::cast_from(row) * comptime!(WORKFORCE_DITHER);
        let excluded =
            (u64::cast_from(young) * u64::cast_from(late) + dither % adult_span) / adult_span;
        CohortWorkforce {
            children: u32::cast_from(
                (u64::cast_from(children) * u64::cast_from(early) + dither % child_span)
                    / child_span,
            ),
            young: young - u32::cast_from(excluded),
            older: ledger.number(Field::OlderAdults, row),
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
    ledger: &mut Ledger<'_>,
    actors: &ActorTable,
    policy: &PolicyTables,
    samples: &Samples,
    control: &mut [u32],
    row: u32,
) {
    let config = ledger.config;
    let living = ledger.number(Field::LivingMembers, row);
    if living > 0 {
        let seed = u32::cast_from(samples.value(row) * DRAW_SCALE);
        let food = ledger.number(Field::NutritionNeed, row);
        let eaten = consumed_food(&*ledger, row, control);
        let deficit = deficit_per_mille(food, eaten);
        let heat = freezing_need(config, living);
        let supplied = ledger.number(Field::HeatingServed, row);
        let freezing = deficit_per_mille(heat, supplied);
        let hunger = famine_exposure(
            ledger.number(Field::CohortFamineExposure, row),
            deficit,
            policy.parameters.recovery,
        );
        let cold = cold_exposure(
            ledger.number(Field::CohortColdExposure, row),
            freezing,
            policy.parameters.recovery,
        );
        ledger.set_number(Field::CohortFamineExposure, row, hunger);
        ledger.set_number(Field::CohortColdExposure, row, cold);

        let paid = ledger.number(Field::Employed, row);
        let employer = ledger.number(Field::Employer, row);
        let adults =
            ledger.number(Field::YoungAdults, row) + ledger.number(Field::OlderAdults, row);
        let workforce = CohortWorkforce::of(&*ledger, row, &policy.parameters);
        let care = u64::cast_from(medical_care(&*ledger, row));
        let fatigue = ledger.number(Field::Fatigue, row);
        let mut workplace = 0u64;
        if employer > 0 && paid > 0 {
            let shift = ledger.number(Field::Hours, row) / paid;
            workplace =
                native(policy.workplace_risk(&*ledger, actors, employer - 1, shift, fatigue))
                    * u64::cast_from(paid)
                    / u64::cast_from(max(workforce.total(), 1));
        }
        let officers = ledger.number(Field::MedicalOfficers, row);
        let practice = ledger.number(Field::MedicalMinutes, row) / max(officers, 1);
        workplace += native(policy.medical_risk(practice, fatigue)) * u64::cast_from(officers)
            / u64::cast_from(max(workforce.total(), 1));
        let home = ledger.number(Field::HomeMinutes, row) / max(adults, 1);
        let cartage = ledger.number(Field::CartageMinutes, row) / max(adults, 1);
        let domestic = native(policy.cartage_risk(cartage, fatigue))
            + native(policy.household_risk(home, fatigue));
        let supported = family_support(&*ledger, row, food + config.household_need)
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
        let mut marked = ledger.number(Field::MarkedWorkers, row);
        for band in 0..AGE_BANDS {
            let field = LedgerField::member(config, Field::Infants, band);
            let count = ledger.number_at(field, row);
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
                let field = LedgerField::member(config, Field::BackgroundDeaths, cause);
                let deaths = plus(ledger.value_at(field, row), ticks(died, 0)).value;
                ledger.set_at(field, row, deaths);
                remaining -= died;
            }
            let killed = min(marked, min(remaining, workforce.in_band(band)));
            marked -= killed;
            remaining -= killed;
            let violent = plus(ledger.value(Field::ViolentDeaths, row), ticks(killed, 0)).value;
            ledger.set(Field::ViolentDeaths, row, violent);
            let female_field = LedgerField::member(config, Field::FemaleInfants, band);
            let female = ledger.number_at(female_field, row);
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
                let recovering = ledger.number(Field::RecoveringMothers, row);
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
                ledger.set_number(Field::RecoveringMothers, row, waiting + births);
            }
            let occupants = remaining - aging + incoming;
            let bypass = band == older_adults && retirement == middle;
            ledger.set_number_at(field, row, select(bypass, 0, occupants));
            ledger.set_number_at(female_field, row, select(bypass, 0, female_occupants));
            incoming_female = select(bypass, aging_female + female_occupants, aging_female);
            incoming = select(bypass, aging + occupants, aging);
            survivors += remaining;
        }
        let infants = ledger.number(Field::Infants, row) + births;
        ledger.set_number(Field::Infants, row, infants);
        let female_infants = ledger.number(Field::FemaleInfants, row)
            + events(births, comptime!(PROBABILITY_SCALE / 2), seed, 24);
        ledger.set_number(Field::FemaleInfants, row, female_infants);
        let born = plus(ledger.value(Field::CohortBirths, row), ticks(births, 0)).value;
        ledger.set(Field::CohortBirths, row, born);
        ledger.set_number(Field::LivingMembers, row, survivors + births);
        let workers = CohortWorkforce::of(&*ledger, row, &policy.parameters).total();
        ledger.set_number(Field::CohortDelegate, row, u32::cast_from(workers > 0));
    }
}

#[derive(CubeType, CubeLaunch)]
struct CohortPartials {
    partials: Words,
    parameters: DemographyParameters,
    #[cube(comptime)]
    lanes: PartialLanes,
}

#[system(threads)]
#[access(reads(
    Actor::background_deaths,
    Actor::cartage_minutes,
    Actor::children,
    Actor::cohort_births,
    Actor::cohort_cold_exposure,
    Actor::cohort_famine_exposure,
    Actor::cold_deaths,
    Actor::employed,
    Actor::enterprise_status,
    Actor::famine_deaths,
    Actor::home_minutes,
    Actor::hours,
    Actor::household_budget,
    Actor::inventory,
    Actor::investment_firm,
    Actor::land_plots,
    Actor::living_members,
    Actor::medical_minutes,
    Actor::medical_officers,
    Actor::occupational_deaths,
    Actor::older_adults,
    Actor::violent_deaths,
    Actor::young_adults
))]
fn count_cohorts(books: Books, mut input: Config<CohortPartials>, members: Members) {
    let row = members.item;
    let actors = books.config.actors;
    let totals = cohort_totals(
        &Ledger::new(&books.words, &books.config),
        &input.value.parameters,
        row,
        actors,
    );
    let partial = PartialRow::of(row, &members, input.value.lanes);
    for metric in 0..CohortTotals::TICKS {
        let total = lane_sum_wide(totals[metric], &members, input.value.lanes);
        if partial.leader && row < actors {
            input.value.partials.set_amount(
                (partial.index * comptime!(CohortTotals::TICKS as u32) + metric as u32)
                    * comptime!(TICK_WORDS as u32),
                ticks(u32::cast_from(total), u32::cast_from(total >> 32)),
            );
        }
    }
}

#[cube]
fn cohort_totals(
    ledger: &Ledger<'_>,
    parameters: &DemographyParameters,
    row: u32,
    actors: u32,
) -> Array<u64> {
    let mut totals = Array::<u64>::new(CohortTotals::TICKS);
    #[unroll]
    for metric in 0..CohortTotals::TICKS {
        totals[metric] = 0;
    }
    if row < actors {
        let living = ledger.number(Field::LivingMembers, row);
        let adults = CohortWorkforce::of(ledger, row, parameters).total();
        let investment = ledger.number(Field::InvestmentFirm, row);
        let officers = min(adults, ledger.number(Field::MedicalOfficers, row));
        let adults = adults - officers;
        let owner = u32::cast_from(
            adults > 0
                && investment > 0
                && ledger
                    .code::<EnterpriseState>(assigned_row(investment))
                    .before(EnterpriseState::Closed),
        );
        let farmers = select(ledger.number(Field::LandPlots, row) > 0, adults - owner, 0);
        let paid = min(
            ledger.number(Field::Employed, row),
            adults - owner - farmers,
        );
        totals[LIVING] = u64::cast_from(living);
        totals[DEPENDENTS] = u64::cast_from(living - adults - officers);
        for metric in 0..comptime!(DeathCause::ALL.len() as u32 + 1) {
            totals[BIRTHS + metric as usize] = native(ledger.value_at(
                LedgerField::member(ledger.config, Field::CohortBirths, metric),
                row,
            ));
        }
        totals[WORK_MINUTES] = u64::cast_from(ledger.number(Field::Hours, row))
            + u64::cast_from(ledger.number(Field::MedicalMinutes, row))
            + u64::cast_from(select(
                ledger.number(Field::HouseholdBudget, row) > 0,
                ledger.number(Field::CartageMinutes, row),
                0,
            ))
            + u64::cast_from(ledger.number(Field::HomeMinutes, row));
        totals[FAMINE_EXPOSURE] = u64::cast_from(living)
            * u64::cast_from(ledger.number(Field::CohortFamineExposure, row));
        totals[COLD_EXPOSURE] =
            u64::cast_from(living) * u64::cast_from(ledger.number(Field::CohortColdExposure, row));
        totals[FARMERS] = u64::cast_from(farmers);
        totals[WAGE_WORKERS] = u64::cast_from(paid);
        totals[OWNERS] = u64::cast_from(owner);
        totals[UNEMPLOYED] = u64::cast_from(adults - owner - farmers - paid);
        totals[DEPENDENT_OCCUPATION] = u64::cast_from(living - adults - officers);
        totals[MEDICAL_OFFICERS] = u64::cast_from(officers);
    }
    totals
}

pub(super) fn totals(
    host: &EconomyHost<'_>,
    parameters: DemographyParameters,
) -> Result<CubeTensor> {
    let device = host.device();
    let rows = host.config().actors as usize;
    let lanes = PartialLanes::new(device);
    let partials = lanes.partials(device, rows);
    let totals = device.empty(partials * CohortTotals::WORDS);
    host.dispatch::<_, CohortPartials>(
        count_cohorts,
        Tiling::whole(HOUSEHOLD, rows, device.workgroup()),
        |_| CohortPartialsLaunch {
            partials: totals.buffer_arg(),
            parameters: parameters.launch(),
            lanes,
        },
    );
    let sums = device.empty(CohortTotals::WORDS);
    host.dispatch::<_, CohortSumInput>(sum_cohorts, one_crew(), |_| CohortSumInputLaunch {
        partials: totals.buffer_arg(),
        rows: partials as u32,
        totals: sums.buffer_arg(),
    });
    Ok(sums)
}

#[derive(CubeType, CubeLaunch)]
struct CohortSumInput {
    partials: Words,
    rows: u32,
    totals: Words,
}

#[system(threads)]
fn sum_cohorts(mut input: Config<CohortSumInput>, members: Members) {
    let mut tally = Tally::<u64>::idle();
    let chunk = Chunk::of(input.value.rows, &members);
    for metric in 0..comptime!(CohortTotals::TICKS as u32) {
        let mut total = 0u64;
        for row in chunk.start..chunk.end {
            total += input.value.partials.wide(
                (row * comptime!(CohortTotals::TICKS as u32) + metric)
                    * comptime!(TICK_WORDS as u32),
            );
        }
        let total = tally.prefix(total, &members).total;
        if members.unit == 0 {
            input.value.totals.set_amount(
                metric * comptime!(TICK_WORDS as u32),
                ticks(u32::cast_from(total), u32::cast_from(total >> 32)),
            );
        }
    }
}

pub(super) fn observation(words: &[u32], initial_population: u64) -> Result<PopulationObservation> {
    let totals = read_record::<CohortTotals>(words)?;
    let observation = PopulationObservation {
        living: totals.living.into(),
        dependents: totals.dependents.into(),
        births: totals.births.into(),
        deaths: totals.deaths.map(u64::from).into(),
        work_minutes: totals.work_minutes.into(),
        famine_exposure: totals.famine_exposure.into(),
        cold_exposure: totals.cold_exposure.into(),
        occupations: totals.occupations.map(u64::from).into(),
    };
    let classified = observation.living + observation.deaths.total();
    (initial_population + observation.births == classified
        && observation.occupations.total() == observation.living)
        .then_some(observation)
        .context("cohort population does not balance")
}
