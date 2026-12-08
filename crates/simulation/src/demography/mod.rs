use crate::economy::buffers::DeviceEconomy;
use bad_econ_compute::system::{
    DRAW, HOUSEHOLD, METRIC, PEOPLE, PERSON, PERSON_WORD, RANGE_WORD, TABLE, WORD,
};
mod cohorts;
mod households;
mod kernels;
#[cfg(test)]
mod remapping_tests;
mod runtime;
mod systems;
mod tiles;
use super::economy::configuration::FoodRationing;
use super::registry::records::PendingRecord;
use anyhow::{Context, Result};
use bad_econ_compute::{
    Device,
    storage::{
        layout::{TICK_WORDS, WORD_BYTES},
        rows::word_layout,
        segments::Segment,
    },
    system::{AsBufferArg, Binder, System, Tiling},
};
use bad_econ_domain::ledger::TickLayout;
use bad_econ_domain::{
    ActorKind, ActorRows, Field, Identity, NextIdentity, Phase, Scenario, ScenarioConfig, State,
    codes::WordCode, demography::*,
};
use burn_wgpu::CubeTensor;
use bytemuck::Pod;
use cubecl::prelude::*;
use cubecl::tile::{TileTensor, TileTensorLaunch};
pub use runtime::DemographyRuntime;
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};
use systems::*;
use tiles::*;

const LIVING: u32 = 0;
const NO_WORKER: u32 = u32::MAX;
const PERSON_DRAWS: usize = 5;

word_layout!(
    struct PersonLayout {
        identity: TickLayout => IDENTITY,
        household: u32 => HOUSEHOLD,
        age: u32 => AGE,
        sex_and_cold_exposure: u32 => SEX_AND_COLD_EXPOSURE,
        cause: u32 => CAUSE,
        death_day: u32 => DEATH_DAY,
        employer: u32 => EMPLOYER,
        work: u32 => WORK,
        fatigue: u32 => FATIGUE,
        exposure: u32 => EXPOSURE,
        cooldown: u32 => COOLDOWN,
    }
);

impl PersonLayout {
    const fn pack_sex(sex: Sex, cold_exposure: u32) -> u32 {
        sex as u32 | (cold_exposure << 1)
    }

    fn encode(person: &Person, rows: &HashMap<Identity, u32>) -> Result<Self> {
        let household = *rows
            .get(&person.household)
            .context("unknown person household")?;
        let (cause, death_day) = match person.state {
            LivingState::Living => (LIVING, 0),
            LivingState::Deceased { cause, day } => (cause.word(), u32::try_from(day)?),
        };
        Ok(Self {
            identity: person.identity.0.into(),
            household,
            age: person.age_days,
            sex_and_cold_exposure: Self::pack_sex(person.sex, person.cold_exposure),
            cause,
            death_day,
            employer: person
                .employer
                .map(|employer| rows.get(&employer).copied().context("unknown employer"))
                .transpose()?
                .map_or(0, |row| row + 1),
            work: person.work_minutes,
            fatigue: person.fatigue,
            exposure: person.famine_exposure,
            cooldown: person.birth_cooldown,
        })
    }

    fn identity(&self) -> PersonIdentity {
        PersonIdentity(self.identity.into())
    }

    fn living(&self) -> bool {
        self.cause == LIVING
    }

    fn sex(&self) -> Sex {
        match self.sex_and_cold_exposure & 1 {
            0 => Sex::Female,
            _ => Sex::Male,
        }
    }

    fn cold_exposure(&self) -> u32 {
        self.sex_and_cold_exposure >> 1
    }

    fn living_state(&self) -> Result<LivingState> {
        let cause = DeathCause::optional(self.cause.into()).context("invalid mortality cause")?;
        Ok(
            cause.map_or(LivingState::Living, |cause| LivingState::Deceased {
                day: self.death_day.into(),
                cause,
            }),
        )
    }

    fn person(&self, actors: &ActorRows) -> Result<Person> {
        Ok(Person {
            identity: self.identity(),
            household: actors.at(self.household as usize).identity,
            age_days: self.age,
            sex: self.sex(),
            state: self.living_state()?,
            employer: self
                .employer
                .checked_sub(1)
                .map(|row| actors.at(row as usize).identity),
            work_minutes: self.work,
            fatigue: self.fatigue,
            famine_exposure: self.exposure,
            cold_exposure: self.cold_exposure(),
            birth_cooldown: self.cooldown,
        })
    }
}

word_layout!(
    struct HouseholdRange {
        start: u32 => START,
        count: u32 => COUNT,
    }
);

impl From<Segment> for HouseholdRange {
    fn from(segment: Segment) -> Self {
        Self {
            start: segment.first,
            count: segment.count,
        }
    }
}

impl HouseholdRange {
    fn contiguous(counts: &[u32]) -> Vec<Self> {
        Segment::consecutive(counts.iter().copied())
            .map(Self::from)
            .collect()
    }

    fn occupied(people: &[PersonLayout], households: usize) -> Vec<Self> {
        people.iter().enumerate().fold(
            vec![Self { start: 0, count: 0 }; households],
            |mut ranges, (index, person)| {
                let range = &mut ranges[person.household as usize];
                if range.count == 0 {
                    range.start = index as u32;
                }
                range.count += 1;
                ranges
            },
        )
    }
}

word_layout!(
    struct PersonTotals {
        living: u32 => LIVING,
        dependents: u32 => DEPENDENTS,
        deaths: [u32; 3] => DEATHS,
        work: u32 => WORK,
        famine_exposure: TickLayout => FAMINE_EXPOSURE,
        occupations: [u32; Occupation::ALL.len()] => OCCUPATIONS,
        cold_exposure: TickLayout => COLD_EXPOSURE,
    }
);

impl PersonTotals {
    const fn deaths(cause: DeathCause) -> usize {
        Self::DEATHS + cause as usize - DeathCause::Background as usize
    }
}

fn read_record<T: Pod>(words: &[u32]) -> Result<T> {
    let record = words
        .get(..size_of::<T>() / WORD_BYTES)
        .context("population totals are incomplete")?;
    Ok(bytemuck::pod_read_unaligned(bytemuck::cast_slice(record)))
}

fn admit_people(device: &Device, people: usize, households: usize) -> Result<()> {
    let growth = people as u64 * ((PersonLayout::WORDS * 2 + PERSON_DRAWS) * WORD_BYTES) as u64
        + households as u64 * (HouseholdRange::WORDS * WORD_BYTES) as u64;
    device.admit("person registry capacity exhausted", growth)?;
    u32::try_from(people)
        .map(drop)
        .context("person registry capacity exhausted: too many people")
}

#[derive(CubeType, CubeLaunch, Clone)]
#[expand(derive(Clone))]
struct DemographyParameters {
    minimum_age: u32,
    retirement_age: u32,
    births: u32,
    spacing: u32,
    work_food: u32,
    reference_minutes: u32,
    famine: u32,
    recovery: u32,
    cold: u32,
}
impl DemographyParameters {
    fn new(policy: &DemographicPolicy) -> Self {
        let mortality = &policy.mortality;
        Self {
            minimum_age: policy.minimum_work_age_years * DAYS_PER_YEAR,
            retirement_age: policy.retirement_age_years * DAYS_PER_YEAR,
            births: policy.annual_births_per_million_fertile_women,
            spacing: policy.birth_spacing_days,
            work_food: policy.work_food_per_mille.get(),
            reference_minutes: mortality.reference_work_minutes_per_year,
            famine: mortality.famine_daily_ppm_at_thirty_days,
            recovery: mortality.exposure_recovery_per_day,
            cold: mortality.cold_daily_ppm_at_seven_days,
        }
    }

    fn working_age(&self, age: u32) -> bool {
        age >= self.minimum_age && age < self.retirement_age
    }

    fn launch(&self) -> DemographyParametersLaunch {
        DemographyParametersLaunch {
            minimum_age: self.minimum_age,
            retirement_age: self.retirement_age,
            births: self.births,
            spacing: self.spacing,
            work_food: self.work_food,
            reference_minutes: self.reference_minutes,
            famine: self.famine,
            recovery: self.recovery,
            cold: self.cold,
        }
    }
}

#[cube]
impl DemographyParameters {
    pub(super) fn is_working_age(&self, age: u32) -> bool {
        age >= self.minimum_age && age < self.retirement_age
    }

    pub(super) fn is_dependent(&self, age: u32) -> bool {
        age < self.minimum_age || age >= self.retirement_age
    }
}
#[derive(CubeType, CubeLaunch)]
struct DemographyPolicy {
    parameters: DemographyParameters,
    food: TileTensor<'static>,
    background: TileTensor<'static>,
    occupational: TileTensor<'static>,
    vulnerability: TileTensor<'static>,
    cold_vulnerability: TileTensor<'static>,
}
#[derive(Clone)]
struct Policy {
    parameters: DemographyParameters,
    food: CubeTensor,
    background: CubeTensor,
    occupational: CubeTensor,
    vulnerability: CubeTensor,
    cold_vulnerability: CubeTensor,
}
impl Policy {
    fn new(device: &Device, policy: &DemographicPolicy) -> Self {
        let mortality = &policy.mortality;
        Self {
            parameters: DemographyParameters::new(policy),
            food: device.tensor(&policy.food_requirement_per_mille),
            background: device.tensor(&mortality.background_annual_ppm),
            occupational: device.tensor(&mortality.occupational_annual_ppm),
            vulnerability: device.tensor(&mortality.famine_vulnerability_per_mille),
            cold_vulnerability: device.tensor(&mortality.cold_vulnerability_per_mille),
        }
    }

    fn tables(&self) -> [&CubeTensor; 5] {
        [
            &self.food,
            &self.background,
            &self.occupational,
            &self.vulnerability,
            &self.cold_vulnerability,
        ]
    }

    fn table_extent(&self) -> usize {
        self.tables()
            .iter()
            .map(|table| table.meta.num_elements())
            .max()
            .unwrap_or(1)
    }

    fn launch(&self, binder: &Binder<'_>) -> DemographyPolicyLaunch {
        let [
            food,
            background,
            occupational,
            vulnerability,
            cold_vulnerability,
        ] = self
            .tables()
            .map(|table| binder.bind(table, &[TABLE], &[table.meta.num_elements()]));
        DemographyPolicyLaunch {
            parameters: self.parameters.launch(),
            food,
            background,
            occupational,
            vulnerability,
            cold_vulnerability,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum PopulationModel {
    Cohorts,
    Individuals,
}

impl PopulationModel {
    fn of(config: &ScenarioConfig) -> Self {
        match config.people {
            Some(_) => Self::Cohorts,
            None => Self::Individuals,
        }
    }

    fn mortality_draws(self, people: usize, households: usize) -> [usize; 2] {
        match self {
            Self::Individuals => [people, PERSON_DRAWS],
            Self::Cohorts => [households, 1],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Stage {
    Observation,
    Requirements,
    Diet,
    Mortality,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PersonSnapshot {
    Current,
    Dirty,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum WorkerRemapping {
    Births,
    Formations,
}

#[derive(Clone, Copy)]
enum PersonOrder {
    Registered,
    Reordered,
}

struct EncodedPeople {
    records: Vec<PersonLayout>,
    order: PersonOrder,
}

impl EncodedPeople {
    fn new(state: &State, rows: &HashMap<Identity, u32>) -> Result<Self> {
        let mut records = state
            .people
            .iter()
            .map(|person| PersonLayout::encode(person, rows))
            .collect::<Result<Vec<_>>>()?;
        records.sort_by_key(|person| (person.household, person.identity()));
        let order = match records
            .iter()
            .zip(&state.people)
            .any(|(person, original)| person.identity() != original.identity)
        {
            true => PersonOrder::Reordered,
            false => PersonOrder::Registered,
        };
        Ok(Self { records, order })
    }

    fn restore_order(&self, state: &mut State, rows: &HashMap<Identity, u32>) {
        match self.order {
            PersonOrder::Reordered => state
                .people
                .sort_by_key(|person| (rows[&person.household], person.identity)),
            PersonOrder::Registered => (),
        }
    }
}

#[derive(Clone, Copy)]
enum WorkerSelection {
    Identity(PersonIdentity),
    Eligible,
    Inactive,
}

impl WorkerSelection {
    fn of(
        state: &State,
        rows: &HashMap<Identity, u32>,
        order: PersonOrder,
        household: usize,
    ) -> Self {
        let selected = state.get(Field::Worker, household);
        match (state.actors.kind(household), selected) {
            (ActorKind::Household, selected) if selected != u64::from(NO_WORKER) => {
                Self::recorded(state, rows, order, household, selected as usize)
            }
            _ => Self::Inactive,
        }
    }

    fn recorded(
        state: &State,
        rows: &HashMap<Identity, u32>,
        order: PersonOrder,
        household: usize,
        selected: usize,
    ) -> Self {
        let identity = state.actors.at(household).identity;
        match state
            .people
            .get(selected)
            .filter(|person| person.household == identity)
        {
            Some(person) => Self::Identity(person.identity),
            None if Self::reselects(state, rows, order, household, selected) => Self::Eligible,
            None => Self::Inactive,
        }
    }

    fn reselects(
        state: &State,
        rows: &HashMap<Identity, u32>,
        order: PersonOrder,
        household: usize,
        selected: usize,
    ) -> bool {
        let identity = state.actors.at(household).identity.0;
        matches!(order, PersonOrder::Reordered)
            || state.day > 0
            || state.get(Field::ParentHousehold, household) > 0
            || state
                .people
                .get(selected)
                .and_then(|person| rows.get(&person.household))
                .is_some_and(|&parent| {
                    state.get(Field::ParentHousehold, parent as usize) == identity
                })
    }

    fn chooses(
        self,
        person: &PersonLayout,
        chosen: Option<u64>,
        parameters: &DemographyParameters,
    ) -> bool {
        match self {
            Self::Identity(expected) => person.identity() == expected,
            Self::Eligible => {
                chosen.is_none() && person.living() && parameters.working_age(person.age)
            }
            Self::Inactive => false,
        }
    }

    fn assign(
        state: &mut State,
        rows: &HashMap<Identity, u32>,
        people: &EncodedPeople,
        parameters: &DemographyParameters,
    ) {
        let selections = (0..state.actors.len())
            .map(|household| Self::of(state, rows, people.order, household))
            .collect::<Vec<_>>();
        let chosen = people.records.iter().enumerate().fold(
            vec![None; selections.len()],
            |mut chosen, (index, person)| {
                let household = person.household as usize;
                if selections[household].chooses(person, chosen[household], parameters) {
                    chosen[household] = Some(index as u64);
                }
                chosen
            },
        );
        selections.into_iter().zip(chosen).enumerate().for_each(
            |(household, (selection, worker))| match selection {
                Self::Inactive => (),
                _ => state.set(
                    Field::Worker,
                    household,
                    worker.unwrap_or(u64::from(NO_WORKER)),
                ),
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Simulation;
    use bad_econ_domain::Experiment;

    #[derive(Clone, Copy, Debug)]
    enum RecordedShortage {
        Wide,
        AboveNeed,
    }

    #[test]
    fn mortality_reads_whole_shortages_and_faults_shortages_above_food_need_on_gpu() -> Result<()> {
        use bad_econ_compute::storage::flags::FaultFlags;
        use bad_econ_domain::{CohortSizes, Economy};
        let device = bad_econ_compute::testing::device(64)?;
        for scenario in [
            Scenario::baseline(4, 42, Experiment::Baseline)?,
            Scenario::for_people(
                40,
                CohortSizes::default(),
                Economy::Industrial,
                11,
                Experiment::Baseline,
            )?,
        ] {
            for case in [RecordedShortage::Wide, RecordedShortage::AboveNeed] {
                let (need, shortage, faults, famine) = match case {
                    RecordedShortage::Wide => ((1u64 << 32) + 5, 3, FaultFlags::empty(), false),
                    RecordedShortage::AboveNeed => (5, 10, FaultFlags::ARITHMETIC_OVERFLOW, true),
                };
                let mut state = scenario.initial()?;
                state.set(Field::FoodNeed, 0, need);
                state.set(Field::Shortage, 0, shortage);
                state.set(Field::NutritionNeed, 0, 1000);
                let mut simulation =
                    Simulation::from_state(scenario.clone(), state, device.clone())?;
                simulation.runtimes.demography.after(
                    simulation.gpu(),
                    &simulation.economy.control,
                    Phase::PhysicalClose,
                    0,
                )?;
                let model = simulation.runtimes.demography.model;
                let context = format!("{model:?}, {case:?}");
                assert_eq!(
                    FaultFlags::read(&device.read(&simulation.economy.control)?)?,
                    faults,
                    "{context}"
                );
                let exposure = match model {
                    PopulationModel::Cohorts => {
                        simulation.download()?.get(Field::CohortFamineExposure, 0)
                    }
                    PopulationModel::Individuals => {
                        let words = device.read(&simulation.runtimes.demography.people)?;
                        bytemuck::cast_slice::<u32, PersonLayout>(&words)
                            .iter()
                            .take(simulation.runtimes.demography.count)
                            .filter(|person| person.household == 0)
                            .map(|person| u64::from(person.exposure))
                            .max()
                            .context("household 0 has members")?
                    }
                };
                assert_eq!(exposure > 0, famine, "{context}, exposure {exposure}");
            }
        }
        Ok(())
    }

    #[test]
    fn fused_person_growth_snapshots_preserve_shared_mutations_formations_and_restore_on_gpu()
    -> Result<()> {
        use crate::{enterprise::HouseholdFormation, runtime::checkpoint::CopyDirection};
        use bad_econ_compute::MemoryBudget;

        let scenario = Scenario::baseline(97, 42, Experiment::Baseline)?;
        for workgroup in [32, 256] {
            let simulation = Simulation::new(
                scenario.clone(),
                bad_econ_compute::testing::device(workgroup)?,
            )?;
            let actors = simulation.actors().len();
            let mut births = vec![0; actors];
            births[0] = 1;
            births[31] = 2;
            births[96] = 1;
            let records = births
                .iter()
                .enumerate()
                .filter(|(_, birth)| **birth > 0)
                .map(|(actor, &birth)| PendingRecord {
                    actor: actor as u32,
                    request: crate::registry::request::RequestWord::NONE,
                    birth: crate::registry::records::BirthCode::new(birth),
                })
                .collect::<Vec<_>>();
            simulation
                .device
                .write(simulation.runtimes.demography.birth_buffer(), &births);
            let fused = simulation.runtimes.demography.grow_births(
                &simulation.device,
                &records,
                simulation.metadata.next_identity,
                &simulation.market.work.scratch,
            )?;
            assert!(!Arc::ptr_eq(
                &simulation.runtimes.demography.snapshot,
                &fused.snapshot
            ));
            assert_eq!(
                *fused.snapshot.lock().expect("person snapshot state"),
                PersonSnapshot::Current,
            );
            let grown = simulation.device.read(&fused.people)?;
            assert_eq!(grown, simulation.device.read(&fused.audited)?);
            let shared = fused.clone();
            assert!(Arc::ptr_eq(&shared.snapshot, &fused.snapshot));
            fused.before(
                simulation.gpu(),
                &simulation.economy.control,
                Phase::Observation,
                0,
            )?;
            assert_eq!(
                *shared.snapshot.lock().expect("person snapshot state"),
                PersonSnapshot::Dirty,
            );
            assert_eq!(
                *simulation
                    .runtimes
                    .demography
                    .snapshot
                    .lock()
                    .expect("person snapshot state"),
                PersonSnapshot::Current,
            );
            shared.copy(&simulation.device, CopyDirection::Save);
            assert_eq!(
                *fused.snapshot.lock().expect("person snapshot state"),
                PersonSnapshot::Current,
            );
            let observed = simulation.device.read(&fused.people)?;
            assert_eq!(observed, simulation.device.read(&fused.audited)?);
            let person = bytemuck::cast_slice::<u32, PersonLayout>(&observed)[0];
            let formations = [HouseholdFormation {
                parent: 0,
                household: actors,
                person: person.identity(),
            }];
            let formed = fused.form_households(&simulation.device, &formations, actors + 1)?;
            assert!(!Arc::ptr_eq(&formed.snapshot, &fused.snapshot));
            assert_eq!(
                *formed.snapshot.lock().expect("person snapshot state"),
                PersonSnapshot::Dirty,
            );
            formed.copy(&simulation.device, CopyDirection::Save);
            let households = simulation.device.read(&formed.people)?;
            assert_eq!(households, simulation.device.read(&formed.audited)?);
            let mut corrupted = households.clone();
            corrupted[PersonLayout::AGE] ^= 0x1234_5678;
            simulation.device.write(&formed.people, &corrupted);
            formed.copy(&simulation.device, CopyDirection::Restore);
            assert_eq!(households, simulation.device.read(&formed.people)?);
            let mut constrained = simulation.device.clone();
            constrained.memory_budget = MemoryBudget::Reported { available_bytes: 2 };
            assert!(
                fused
                    .grow_births(
                        &constrained,
                        &records,
                        simulation
                            .metadata
                            .next_identity
                            .advanced(3)
                            .context("identity capacity exhausted")?,
                        &simulation.market.work.scratch,
                    )
                    .is_err()
            );
            assert_eq!(observed, simulation.device.read(&fused.people)?);
            assert_eq!(observed, simulation.device.read(&fused.audited)?);
            assert_eq!(
                *fused.snapshot.lock().expect("person snapshot state"),
                PersonSnapshot::Current,
            );
        }
        Ok(())
    }
}
