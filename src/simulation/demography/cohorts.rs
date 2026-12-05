use super::{kernels::*, read_record, tiles::*};
use crate::domain::{
    Economy, Field,
    demography::{DAYS_PER_YEAR, Occupation, PROBABILITY_SCALE, PopulationObservation},
    enterprise::EnterpriseState,
};
use crate::ledger::TickLayout;
use crate::simulation::{
    Device,
    economy::configuration::{Configuration, EconomySettings},
    storage::{
        codes::{assigned_row, code_word, field_word},
        layout::TICK_WORDS,
        rows::tick_layout,
        state::*,
        tiles::Words,
        words::*,
    },
    system::{AsBufferArg, Kernel, Members, Partitioning, System, Tiling},
};
use anyhow::{Context, Result};
use cubecl::tile::TileTensor;

tick_layout!(
    struct CohortTotals {
        living: TickLayout => LIVING,
        dependents: TickLayout => DEPENDENTS,
        births: TickLayout => BIRTHS,
        deaths: [TickLayout; 4] => DEATHS,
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
const DEPENDENT_OCCUPATION: usize =
    CohortTotals::OCCUPATIONS as usize + Occupation::Dependent as usize;
const OTHER_ADULTS: usize = CohortTotals::OCCUPATIONS as usize + Occupation::OtherAdult as usize;
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

#[cube]
fn wide(value: Ticks) -> u64 {
    u64::cast_from(value.extract(0usize)) | (u64::cast_from(value.extract(1usize)) << 32)
}

#[cube]
fn events(count: u32, probability: u64, seed: u32, stream: u32) -> u32 {
    let mut draw = seed + stream * 0x9e3779b9u32;
    draw = (draw ^ (draw >> 16)) * 0x85ebca6bu32;
    draw = (draw ^ (draw >> 13)) * 0xc2b2ae35u32;
    draw ^= draw >> 16;
    let scale = comptime!(PROBABILITY_SCALE);
    let threshold = u64::cast_from(draw) * (scale >> 16) >> 16;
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

#[cube]
pub(super) fn advance(
    ledger: &mut Ledger<'_>,
    actors: &ActorKinds,
    policy: &PolicyTables,
    samples: &Samples,
    row: u32,
) {
    let config = ledger.config;
    let living = ledger.number(Field::LivingMembers, row);
    if living > 0 {
        let seed = u32::cast_from(samples.value(row) * DRAW_SCALE);
        let food = ledger.number(Field::NutritionNeed, row);
        let eaten = ledger.number(Field::FoodNeed, row) - ledger.number(Field::Shortage, row);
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
        let fatigue = ledger.number(Field::Fatigue, row);
        let mut occupational = 0u64;
        if employer > 0 && paid > 0 {
            let firm = employer - 1;
            let good = actors.kind(firm).bits();
            let shift = ledger.number(Field::Hours, row) / paid;
            occupational = wide(
                OccupationalExposure {
                    minutes: shift,
                    condition: ledger.number(Field::EquipmentCondition, firm),
                    safety: ledger.number(Field::SafetyProvision, firm),
                    fatigue,
                    method: ledger.number(Field::ActiveMethod, firm),
                }
                .risk(
                    policy.occupational(good - 1),
                    policy.parameters.reference_minutes,
                ),
            ) * u64::cast_from(paid)
                / u64::cast_from(max(adults, 1));
        }
        let home = ledger.number(Field::HomeMinutes, row) / max(adults, 1);
        let cartage = ledger.number(Field::CartageMinutes, row) / max(adults, 1);
        occupational += wide(policy.cartage_risk(cartage, fatigue));
        occupational += wide(policy.household_risk(home, fatigue));
        let supported = family_support(&*ledger, row, food + config.household_need)
            .is(FamilySupport::Secure)
            && (comptime!(config.economy == Economy::Agrarian) || max(hunger, cold) == 0);
        let mut survivors = 0u32;
        let mut births = 0u32;
        let mut incoming = 0u32;
        let mut incoming_female = 0u32;
        let minimum = policy.parameters.minimum_age;
        let retirement = policy.parameters.retirement_age;
        let middle = min(FERTILITY_END, retirement);
        let young_adults = code_word::<AgeBand>(AgeBand::YoungAdult);
        let older_adults = code_word::<AgeBand>(AgeBand::OlderAdult);
        let elders = code_word::<AgeBand>(AgeBand::Elder);
        for band in 0..AGE_BANDS {
            let field = field_word(Field::Infants) + band;
            let count = ledger.number_at(field, row);
            let mut remaining = count;
            let mut cumulative = 0u64;
            let mut allocated = 0u32;
            for cause in 0..4u32 {
                let probability = match cause {
                    0 => wide(rate(policy.background(band))),
                    1 => select(
                        band == young_adults || band == older_adults,
                        occupational,
                        0u64,
                    ),
                    2 => wide(famine_risk(
                        hunger,
                        policy.parameters.famine,
                        policy.vulnerability(band),
                    )),
                    _ => wide(cold_risk(
                        cold,
                        policy.parameters.cold,
                        policy.cold_vulnerability(band),
                    )),
                };
                cumulative += probability;
                let total = events(count, cumulative, seed, band);
                let died = total - allocated;
                allocated = total;
                let field = field_word(Field::BackgroundDeaths) + cause;
                let deaths = plus(ledger.value_at(field, row), ticks(died, 0)).value;
                ledger.set_at(field, row, deaths);
                remaining -= died;
            }
            let female_field = field_word(Field::FemaleInfants) + band;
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
                let fertility = wide(rate(policy.parameters.births)) * u64::cast_from(fertile_days)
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
        let workers =
            ledger.number(Field::YoungAdults, row) + ledger.number(Field::OlderAdults, row);
        ledger.set_number(Field::CohortDelegate, row, u32::cast_from(workers > 0));
    }
}

#[derive(CubeType, CubeLaunch)]
struct CohortObservationInput {
    state: TileTensor<'static>,
    config: EconomySettings,
    partials: Box<[u32]>,
    #[cube(comptime)]
    lanes: PartialLanes,
}

struct CohortObservation;

#[cube]
impl Kernel for CohortObservation {
    type Input = CohortObservationInput;

    fn execute(input: CohortObservationInput, space: &Partitioning) {
        let state = StateTiles::of(&input.state.tile(space), input.config.state_stride);
        let mut partials = Words::buffer(&input.partials);
        for group in space {
            for unit in &group {
                let row = unit.origin(HOUSEHOLD) as u32;
                let members = Members::of(space, &unit);
                let totals = cohort_totals(&state, row, input.config.actors);
                let partial = PartialRow::of(row, &members, input.lanes);
                for metric in 0..CohortTotals::TICKS {
                    let total = lane_sum_wide(totals[metric], &members, input.lanes);
                    if partial.leader && row < input.config.actors {
                        partials.set_amount(
                            (partial.index * comptime!(CohortTotals::TICKS as u32) + metric as u32)
                                * comptime!(TICK_WORDS as u32),
                            ticks(u32::cast_from(total), u32::cast_from(total >> 32)),
                        );
                    }
                }
            }
        }
    }
}

#[cube]
fn cohort_totals(ledger: &StateTiles, row: u32, actors: u32) -> Array<u64> {
    let mut totals = Array::<u64>::new(CohortTotals::TICKS);
    #[unroll]
    for metric in 0..CohortTotals::TICKS {
        totals[metric] = 0;
    }
    if row < actors {
        let living = ledger.number(Field::LivingMembers, row);
        let adults =
            ledger.number(Field::YoungAdults, row) + ledger.number(Field::OlderAdults, row);
        let investment = ledger.number(Field::InvestmentFirm, row);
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
        totals[DEPENDENTS] = u64::cast_from(living - adults);
        for metric in 0..5u32 {
            totals[BIRTHS + metric as usize] =
                wide(ledger.value_at(field_word(Field::CohortBirths) + metric, row));
        }
        totals[WORK_MINUTES] = u64::cast_from(ledger.number(Field::Hours, row))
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
        totals[DEPENDENT_OCCUPATION] = u64::cast_from(living - adults);
        totals[OTHER_ADULTS] = 0u64;
    }
    totals
}

pub(super) fn totals(
    device: &Device,
    state: &CubeTensor,
    config: &Configuration,
) -> Result<CubeTensor> {
    let rows = config.actors as usize;
    let lanes = PartialLanes::new(device);
    let partials = lanes.partials(device, rows);
    let words = partials * CohortTotals::WORDS;
    let state_words = state.meta.num_elements();
    let totals = device.empty(words);
    CohortObservation::launch_tiled(
        device,
        Tiling::over(
            HOUSEHOLD,
            rows.max(1).next_multiple_of(device.workgroup as usize),
            device.workgroup,
        )
        .axis(WORD, state_words.max(words)),
        |binder| CohortObservationInputLaunch {
            state: binder.bind(state, &[WORD], &[state_words]),
            config: config.launch(),
            partials: totals.buffer_arg(),
            lanes,
        },
    );
    let dtype = <u64 as Scalar>::elem_type_native();
    let input = cubecl::std::tensor::TensorHandle::new_contiguous(
        [partials, CohortTotals::TICKS],
        totals.handle,
        dtype,
    );
    let sums = crate::simulation::reduction::reduce(
        device,
        &input,
        0,
        cubek::reduce::ReduceOperation::Sum,
        dtype,
    )?;
    Ok(CubeTensor::new_contiguous(
        device.client.clone(),
        device.cube.clone(),
        burn::tensor::Shape::new([CohortTotals::WORDS]),
        sums.handle,
        burn::tensor::DType::U32,
    ))
}

pub(super) fn observation(words: &[u32], initial_population: u64) -> Result<PopulationObservation> {
    let totals = read_record::<CohortTotals>(words)?;
    let observation = PopulationObservation {
        living: totals.living.into(),
        dependents: totals.dependents.into(),
        births: totals.births.into(),
        deaths: totals.deaths.map(u64::from),
        work_minutes: totals.work_minutes.into(),
        famine_exposure: totals.famine_exposure.into(),
        cold_exposure: totals.cold_exposure.into(),
        occupations: totals.occupations.map(u64::from),
    };
    let classified = observation.living + observation.deaths.iter().sum::<u64>();
    (initial_population + observation.births == classified
        && observation.occupations.iter().sum::<u64>() == observation.living)
        .then_some(observation)
        .context("cohort population does not balance")
}
