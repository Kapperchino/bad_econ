use super::{DemographyParameters, LIVING, cohorts::CohortWorkforce, tables::*};
use anyhow::{Context, Result};
use bad_econ_compute::storage::{
    codes::{assigned_row, code_word},
    rows::tick_layout,
    words::*,
};
use bad_econ_core::{
    system,
    system::RowId,
    tally::{Fill, Sheet},
};
use bad_econ_domain::{
    Field,
    demography::{DeathCause, Occupation, PopulationObservation},
    enterprise::EnterpriseState,
    ledger::TickLayout,
};
use bad_econ_world::{
    configuration::HouseholdMembers,
    field::LedgerField,
    host::Books,
    kinds::{Trading, TradingExpand},
    state::Ledger,
    tables::Actor,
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
    id: RowId,
    books: Books,
    parameters: DemographyParameters,
    mut census: Fill<Census>,
) {
    let row = id.row;
    let ledger = Ledger::new(&books.words, &books.config);
    let living = ledger.number(Field::LivingMembers, row);
    let workforce = CohortWorkforce::of(&ledger, row, &parameters).total();
    let investment = ledger.number(Field::InvestmentFirm, row);
    let officers = min(workforce, ledger.number(Field::MedicalOfficers, row));
    let adults = workforce - officers;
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
    let dependents = living - workforce;
    fill(&mut census, CensusLayout::LIVING, u64::cast_from(living));
    fill(
        &mut census,
        CensusLayout::DEPENDENTS,
        u64::cast_from(dependents),
    );
    for metric in 0..comptime!(DeathCause::ALL.len() as u32 + 1) {
        let recorded = ledger.value_at(
            LedgerField::member(ledger.config, Field::CohortBirths, metric),
            row,
        );
        census.fill(CensusLayout::BIRTHS + metric, recorded);
    }
    let work = u64::cast_from(ledger.number(Field::Hours, row))
        + u64::cast_from(ledger.number(Field::MedicalMinutes, row))
        + u64::cast_from(select(
            ledger.number(Field::HouseholdBudget, row) > 0,
            ledger.number(Field::CartageMinutes, row),
            0,
        ))
        + u64::cast_from(ledger.number(Field::HomeMinutes, row));
    fill(&mut census, CensusLayout::WORK_MINUTES, work);
    let famine = ledger.number(Field::CohortFamineExposure, row);
    let cold = ledger.number(Field::CohortColdExposure, row);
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
    resident: &ResidentRow,
    ledger: &Ledger<'_>,
    parameters: &DemographyParameters,
) -> u32 {
    let household = resident.household().row();
    let selected = ledger.number(Field::Worker, household) == resident.id().row();
    let firm = ledger.number(Field::InvestmentFirm, household);
    let owner = firm > 0
        && ledger
            .code::<EnterpriseState>(assigned_row(firm))
            .before(EnterpriseState::Closed);
    let farmer = ledger.number(Field::LandPlots, household) > 0;
    let participant =
        selected || comptime!(ledger.config.household_members == HouseholdMembers::Multiple);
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
        selected && ledger.number(Field::MedicalOfficers, household) > 0,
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
    books: Books,
    parameters: DemographyParameters,
    mut census: Fill<Census>,
) {
    let one = ticks(1, 0);
    let cause = resident.cause();
    if cause == LIVING {
        let ledger = Ledger::new(&books.words, &books.config);
        let dependent = parameters.is_dependent(resident.age());
        let category = occupation(&resident, &ledger, &parameters);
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
