use super::{DemographyParameters, LIVING, cohorts::CohortWorkforce, tables::*};
use anyhow::{Context, Result};
use bad_econ_compute::storage::{
    codes::{assigned_row, code_word},
    layout::LOW_WORD,
    rows::tick_layout,
    words::*,
};
use bad_econ_core::{
    system,
    table::{At, Ref},
    tally::{Fill, Sheet},
};
use bad_econ_domain::{
    demography::{DeathCause, Occupation, PopulationObservation},
    enterprise::EnterpriseState,
    ledger::TickLayout,
};
use bad_econ_world::{
    configuration::{EconomyConfig, HouseholdMembers},
    kinds::{Trading, TradingExpand},
    tables::{Actor, ActorRow, Actors, CohortMetrics},
};
use cubecl::prelude::*;

tick_layout!(
    struct CensusLayout {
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

const _: () = assert!(CensusLayout::DEATHS == CensusLayout::BIRTHS + 1);

pub(super) struct Census;

impl Sheet for Census {
    const COLUMNS: usize = CensusLayout::TICKS;
}

#[cube]
fn fill(census: &mut Fill<Census>, column: u32, count: u64) {
    census.fill(column, narrowed(count));
}

#[cube]
fn fill_occupation(census: &mut Fill<Census>, #[comptime] occupation: Occupation, count: u32) {
    fill(
        census,
        comptime!(CensusLayout::OCCUPATIONS + occupation as u32),
        u64::cast_from(count),
    );
}

#[system(over = Actor)]
pub(super) fn count_cohorts(
    row: ActorRow,
    actors: Actors,
    parameters: DemographyParameters,
    mut census: Fill<Census>,
) {
    let household = row.view();
    let living = household.living_members().extract(LOW_WORD);
    let workforce = CohortWorkforce::of(&household, &parameters).total();
    let investment = household.investment_firm().extract(LOW_WORD);
    let officers = min(workforce, household.medical_officers().extract(LOW_WORD));
    let adults = workforce - officers;
    let owner = u32::cast_from(
        adults > 0
            && investment > 0
            && actors
                .at(Ref::<Actor>::new(assigned_row(investment)))
                .code::<EnterpriseState>()
                .before(EnterpriseState::Closed),
    );
    let farmers = select(
        household.land_plots().extract(LOW_WORD) > 0,
        adults - owner,
        0,
    );
    let paid = min(
        household.employed().extract(LOW_WORD),
        adults - owner - farmers,
    );
    let dependents = living - workforce;
    fill(&mut census, CensusLayout::LIVING, u64::cast_from(living));
    fill(
        &mut census,
        CensusLayout::DEPENDENTS,
        u64::cast_from(dependents),
    );
    for metric in 0..comptime!(DeathCause::ALL.len() as u32 + 1) {
        let recorded = household.cohort_metrics(At::<CohortMetrics>::new(metric));
        census.fill(CensusLayout::BIRTHS + metric, recorded);
    }
    let work = u64::cast_from(household.hours().extract(LOW_WORD))
        + u64::cast_from(household.medical_minutes().extract(LOW_WORD))
        + u64::cast_from(select(
            household.household_budget().extract(LOW_WORD) > 0,
            household.cartage_minutes().extract(LOW_WORD),
            0,
        ))
        + u64::cast_from(household.home_minutes().extract(LOW_WORD));
    fill(&mut census, CensusLayout::WORK_MINUTES, work);
    let famine = household.cohort_famine_exposure().extract(LOW_WORD);
    let cold = household.cohort_cold_exposure().extract(LOW_WORD);
    fill(
        &mut census,
        CensusLayout::FAMINE_EXPOSURE,
        u64::cast_from(living) * u64::cast_from(famine),
    );
    fill(
        &mut census,
        CensusLayout::COLD_EXPOSURE,
        u64::cast_from(living) * u64::cast_from(cold),
    );
    fill_occupation(&mut census, Occupation::Farmer, farmers);
    fill_occupation(&mut census, Occupation::WageWorker, paid);
    fill_occupation(&mut census, Occupation::Owner, owner);
    fill_occupation(
        &mut census,
        Occupation::Unemployed,
        adults - owner - farmers - paid,
    );
    fill_occupation(&mut census, Occupation::Dependent, dependents);
    fill_occupation(&mut census, Occupation::MedicalOfficer, officers);
}

#[cube]
fn occupation(
    config: &EconomyConfig,
    actors: &Actors,
    resident: &ResidentRow,
    parameters: &DemographyParameters,
) -> u32 {
    let household = actors.at(resident.household());
    let selected = household.worker().extract(LOW_WORD) == resident.id().row();
    let firm = household.investment_firm().extract(LOW_WORD);
    let owner = firm > 0
        && actors
            .at(Ref::<Actor>::new(assigned_row(firm)))
            .code::<EnterpriseState>()
            .before(EnterpriseState::Closed);
    let farmer = household.land_plots().extract(LOW_WORD) > 0;
    let participant = selected || comptime!(config.household_members == HouseholdMembers::Multiple);
    let mut category = select(
        participant,
        code_word::<Occupation>(Occupation::Unemployed),
        code_word::<Occupation>(Occupation::OtherAdult),
    );
    category = select(
        resident.employer().is_some(),
        code_word::<Occupation>(Occupation::WageWorker),
        category,
    );
    category = select(
        participant && farmer,
        code_word::<Occupation>(Occupation::Farmer),
        category,
    );
    category = select(
        selected && owner,
        code_word::<Occupation>(Occupation::Owner),
        category,
    );
    category = select(
        selected && household.medical_officers().extract(LOW_WORD) > 0,
        code_word::<Occupation>(Occupation::MedicalOfficer),
        category,
    );
    select(
        parameters.is_dependent(resident.age()),
        code_word::<Occupation>(Occupation::Dependent),
        category,
    )
}

#[system(over = Resident)]
pub(super) fn count_residents(
    resident: ResidentRow,
    config: EconomyConfig,
    actors: Actors,
    parameters: DemographyParameters,
    mut census: Fill<Census>,
) {
    let one = ticks(1, 0);
    let cause = resident.cause();
    if cause == LIVING {
        let dependent = parameters.is_dependent(resident.age());
        let category = occupation(&config, &actors, &resident, &parameters);
        census.fill(CensusLayout::LIVING, one);
        census.fill(
            CensusLayout::DEPENDENTS,
            ticks(u32::cast_from(dependent), 0),
        );
        census.fill(CensusLayout::OCCUPATIONS + category, one);
    } else {
        census.fill(CensusLayout::DEATHS + cause - 1, one);
    }
    census.fill(CensusLayout::WORK_MINUTES, ticks(resident.work(), 0));
    census.fill(
        CensusLayout::FAMINE_EXPOSURE,
        ticks(resident.famine_exposure(), 0),
    );
    census.fill(
        CensusLayout::COLD_EXPOSURE,
        ticks(resident.cold_exposure(), 0),
    );
}

#[derive(Clone, Copy)]
pub(super) enum Births {
    Recorded,
    Registered(u64),
}

pub(super) fn observation(
    words: &[u32],
    initial_population: u64,
    births: Births,
) -> Result<PopulationObservation> {
    let record = words
        .get(..CensusLayout::WORDS)
        .context("population totals are incomplete")?;
    let totals = bytemuck::pod_read_unaligned::<CensusLayout>(bytemuck::cast_slice(record));
    let observation = PopulationObservation {
        living: totals.living.into(),
        dependents: totals.dependents.into(),
        births: match births {
            Births::Recorded => totals.births.into(),
            Births::Registered(births) => births,
        },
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
        .context("counted population does not balance")
}
