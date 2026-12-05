use crate::simulation::DeviceEconomy;
mod cohorts;
mod households;
mod kernels;
#[cfg(test)]
mod remapping_tests;
mod systems;
mod tiles;
use super::registry::records::PendingRecord;
use super::{
    Device,
    storage::{
        layout::{ActorLayout, TICK_WORDS, WORD_BYTES},
        rows::word_layout,
        segments::Segment,
    },
    system::{AsBufferArg, Binder, System, Tiling},
};
use crate::domain::{
    ActorKind, ActorRows, Field, Phase, Scenario, State, codes::WordCode, demography::*,
};
use crate::ledger::TickLayout;
use anyhow::{Context, Result};
use burn_wgpu::CubeTensor;
use bytemuck::Pod;
use cubecl::prelude::*;
use cubecl::tile::{TileTensor, TileTensorLaunch};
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

    fn encode(person: &Person, rows: &HashMap<u64, u32>) -> Result<Self> {
        let household = *rows
            .get(&person.household)
            .context("unknown person household")?;
        let (cause, death_day) = match person.state {
            LivingState::Living => (LIVING, 0),
            LivingState::Deceased { cause, day } => (cause.word(), u32::try_from(day)?),
        };
        Ok(Self {
            identity: person.identity.into(),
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

    fn identity(&self) -> u64 {
        self.identity.into()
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

#[derive(CubeType, CubeLaunch, Clone, Copy)]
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

    fn launch(self) -> DemographyParametersLaunch {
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
    fn new(state: &State, rows: &HashMap<u64, u32>) -> Result<Self> {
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

    fn restore_order(&self, state: &mut State, rows: &HashMap<u64, u32>) {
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
    Identity(u64),
    Eligible,
    Inactive,
}

impl WorkerSelection {
    fn of(state: &State, rows: &HashMap<u64, u32>, order: PersonOrder, household: usize) -> Self {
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
        rows: &HashMap<u64, u32>,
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
        rows: &HashMap<u64, u32>,
        order: PersonOrder,
        household: usize,
        selected: usize,
    ) -> bool {
        let identity = state.actors.at(household).identity;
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
        rows: &HashMap<u64, u32>,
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

#[derive(Clone)]
pub struct DemographyRuntime {
    people: CubeTensor,
    audited: CubeTensor,
    snapshot: Arc<Mutex<PersonSnapshot>>,
    ranges: CubeTensor,
    policy: Policy,
    births: CubeTensor,
    count: usize,
    range_counts: Vec<u32>,
    initial_population: u64,
    seed: u64,
}
impl DemographyRuntime {
    pub fn new(device: &Device, scenario: &Scenario, state: &mut State) -> Result<Self> {
        let rows = state
            .actors
            .iter()
            .enumerate()
            .map(|(row, actor)| (actor.identity, row as u32))
            .collect::<HashMap<_, _>>();
        let people = EncodedPeople::new(state, &rows)?;
        let policy = Policy::new(device, &scenario.config().demography);
        WorkerSelection::assign(state, &rows, &people, &policy.parameters);
        people.restore_order(state, &rows);
        let ranges = HouseholdRange::occupied(&people.records, state.actors.len());
        Ok(Self {
            people: device.record_tensor(&people.records),
            audited: device.record_tensor(&people.records),
            snapshot: Arc::new(Mutex::new(PersonSnapshot::Current)),
            ranges: device.tensor(bytemuck::cast_slice(&ranges)),
            policy,
            births: device.tensor(&vec![0; state.actors.len()]),
            count: people.records.len(),
            range_counts: ranges.iter().map(|range| range.count).collect(),
            initial_population: state.initial_population,
            seed: scenario.config().seed,
        })
    }

    fn bind_ranges(&self, binder: &Binder<'_>) -> TileTensorLaunch {
        binder.bind(
            &self.ranges,
            &[HOUSEHOLD, RANGE_WORD],
            &[self.range_counts.len(), HouseholdRange::WORDS],
        )
    }

    fn model(&self) -> PopulationModel {
        match self.count {
            0 => PopulationModel::Cohorts,
            _ => PopulationModel::Individuals,
        }
    }

    fn successor(
        &self,
        device: &Device,
        count: usize,
        ranges: CubeTensor,
        range_counts: Vec<u32>,
        births: CubeTensor,
        snapshot: PersonSnapshot,
    ) -> Self {
        Self {
            people: device.empty(count.max(1) * PersonLayout::WORDS),
            audited: device.empty(count.max(1) * PersonLayout::WORDS),
            snapshot: Arc::new(Mutex::new(snapshot)),
            ranges,
            policy: self.policy.clone(),
            births,
            count,
            range_counts,
            initial_population: self.initial_population,
            seed: self.seed,
        }
    }

    fn launch(
        &self,
        DeviceEconomy {
            device,
            state,
            actors,
            config,
        }: DeviceEconomy<'_>,
        day: u64,
        stage: Stage,
    ) -> Result<()> {
        let count = self.range_counts.len();
        let model = self.model();
        let samples = match stage {
            Stage::Mortality => super::gpu::random::samples(
                device,
                self.seed,
                day,
                super::gpu::random::Stream::Demography,
                model.mortality_draws(self.count, count),
            )?,
            _ => super::gpu::tensor::empty(device, [0]),
        };
        *self.snapshot.lock().expect("person snapshot state") = PersonSnapshot::Dirty;
        let day = u32::try_from(day)?;
        let people = self.people.meta.num_elements();
        let draws = samples.meta.num_elements();
        let actor_words = actors.meta.num_elements();
        HouseholdDemography::launch_tiled(
            device,
            Tiling::over(HOUSEHOLD, count, device.workgroup)
                .axis(RANGE_WORD, HouseholdRange::WORDS)
                .axis(PEOPLE, people)
                .axis(DRAW, draws)
                .axis(TABLE, self.policy.table_extent())
                .axis(WORD, actor_words),
            |binder| DemographyInputLaunch {
                state: state.buffer_arg(),
                actors: binder.bind(actors, &[WORD], &[actor_words]),
                actor_stride: (actor_words / ActorLayout::WORDS) as u32,
                config: config.launch(),
                people: binder.bind(&self.people, &[PEOPLE], &[people]),
                ranges: self.bind_ranges(binder),
                policy: self.policy.launch(binder),
                births: binder.bind(&self.births, &[HOUSEHOLD], &[count]),
                samples: binder.bind(&samples, &[DRAW], &[draws]),
                day,
                stage,
                model,
            },
        );
        Ok(())
    }
    pub fn before(&self, economy: DeviceEconomy<'_>, phase: Phase, day: u64) -> Result<()> {
        match phase {
            Phase::Observation => self.launch(economy, day, Stage::Observation),
            Phase::PhysicalClose => self.launch(economy, day, Stage::Requirements),
            _ => Ok(()),
        }
    }
    pub fn after(&self, economy: DeviceEconomy<'_>, phase: Phase, day: u64) -> Result<()> {
        match phase {
            Phase::WorkPayment if economy.config.food_medium_salary > 0 => {
                self.launch(economy, day, Stage::Diet)
            }
            Phase::PhysicalClose => self.launch(economy, day, Stage::Mortality),
            _ => Ok(()),
        }
    }
    pub fn copy(&self, device: &Device, direction: super::CopyDirection) {
        let mut snapshot = self.snapshot.lock().expect("person snapshot state");
        match (direction, *snapshot) {
            (super::CopyDirection::Save, PersonSnapshot::Dirty) => {
                super::gpu::tensor::copy_contiguous(device, &self.people, &self.audited);
            }
            (super::CopyDirection::Restore, _) => {
                super::gpu::tensor::copy_contiguous(device, &self.audited, &self.people);
            }
            (super::CopyDirection::Save, PersonSnapshot::Current) => (),
        }
        *snapshot = PersonSnapshot::Current;
    }
    pub fn download(
        &self,
        device: &Device,
        state: &State,
        direction: super::CopyDirection,
    ) -> Result<Vec<Person>> {
        let source = match direction {
            super::CopyDirection::Save => &self.people,
            super::CopyDirection::Restore => &self.audited,
        };
        let words = device.read(source)?;
        bytemuck::cast_slice::<u32, PersonLayout>(&words)
            .iter()
            .take(self.count)
            .map(|person| person.person(&state.actors))
            .collect()
    }
    pub fn observation(
        &self,
        device: &Device,
        state: &CubeTensor,
        config: &super::economy::configuration::Configuration,
    ) -> Result<PopulationObservation> {
        let buffer = self.observation_totals(device, state, config)?;
        self.observation_from_words(&device.read(&buffer)?)
    }

    pub(super) fn observation_totals(
        &self,
        device: &Device,
        state: &CubeTensor,
        config: &super::economy::configuration::Configuration,
    ) -> Result<CubeTensor> {
        match self.model() {
            PopulationModel::Cohorts => cohorts::totals(device, state, config),
            PopulationModel::Individuals => self.individual_totals(device, state, config),
        }
    }
    fn individual_totals(
        &self,
        device: &Device,
        state: &CubeTensor,
        config: &super::economy::configuration::Configuration,
    ) -> Result<CubeTensor> {
        let lanes = PartialLanes::new(device);
        let partials = lanes.partials(device, self.count);
        let words = partials * PersonTotals::WORDS;
        let state_words = state.meta.num_elements();
        let buffer = device.empty(words);
        let output = device.empty(PersonTotals::WORDS);
        PopulationCounting::launch_tiled(
            device,
            Tiling::over(
                PERSON,
                self.count
                    .max(1)
                    .next_multiple_of(device.workgroup as usize),
                device.workgroup,
            )
            .axis(PERSON_WORD, PersonLayout::WORDS)
            .axis(WORD, state_words.max(words)),
            |binder| PopulationInputLaunch {
                state: binder.bind(state, &[WORD], &[state_words]),
                people: binder.bind(
                    &self.people,
                    &[PERSON, PERSON_WORD],
                    &[self.count, PersonLayout::WORDS],
                ),
                partials: buffer.buffer_arg(),
                config: config.launch(),
                parameters: self.policy.parameters.launch(),
                count: self.count as u32,
                lanes,
            },
        );
        let input = cubecl::std::tensor::TensorHandle::new_contiguous(
            [partials, PersonTotals::WORDS],
            buffer.handle,
            <u32 as cubecl::prelude::Scalar>::elem_type_native(),
        );
        let sums = super::reduction::reduce(
            device,
            &input,
            0,
            cubek::reduce::ReduceOperation::Sum,
            <u64 as cubecl::prelude::Scalar>::elem_type_native(),
        )?;
        let sums = CubeTensor::new_contiguous(
            device.client.clone(),
            device.cube.clone(),
            burn::tensor::Shape::new([PersonTotals::WORDS * TICK_WORDS]),
            sums.handle,
            burn::tensor::DType::U32,
        );
        PopulationTotals::launch_tiled(
            device,
            Tiling::over(METRIC, PersonTotals::WORDS, device.workgroup),
            |binder| PopulationTotalsInputLaunch {
                sums: sums.buffer_arg(),
                output: binder.bind(&output, &[METRIC], &[PersonTotals::WORDS]),
            },
        );
        Ok(output)
    }

    pub(super) fn observation_from_words(&self, totals: &[u32]) -> Result<PopulationObservation> {
        match self.model() {
            PopulationModel::Cohorts => cohorts::observation(totals, self.initial_population),
            PopulationModel::Individuals => self.individual_observation(totals),
        }
    }

    fn individual_observation(&self, words: &[u32]) -> Result<PopulationObservation> {
        let totals = read_record::<PersonTotals>(words)?;
        let [background, occupational, famine] = totals.deaths.map(u64::from);
        let classified = u64::from(totals.living) + background + occupational + famine;
        let cold_deaths = (self.count as u64)
            .checked_sub(classified)
            .context("classified population exceeds the person registry")?;
        Ok(PopulationObservation {
            occupations: totals.occupations.map(u64::from),
            living: totals.living.into(),
            dependents: totals.dependents.into(),
            births: self.count as u64 - self.initial_population,
            deaths: [background, occupational, famine, cold_deaths],
            work_minutes: totals.work.into(),
            famine_exposure: totals.famine_exposure.into(),
            cold_exposure: totals.cold_exposure.into(),
        })
    }
    pub(super) fn remap_workers_from(
        &self,
        device: &Device,
        state: &CubeTensor,
        stride: u32,
        previous: &Self,
    ) {
        if !super::gpu::tensor::same_buffer(&self.people, &previous.people) {
            let remapping = match self
                .range_counts
                .iter()
                .skip(previous.range_counts.len())
                .any(|&count| count > 0)
            {
                true => WorkerRemapping::Formations,
                false => WorkerRemapping::Births,
            };
            let households = self.range_counts.len();
            let state_words = state.meta.num_elements();
            let people = self.people.meta.num_elements();
            let previous_people = previous.people.meta.num_elements();
            WorkerRemappingSystem::launch_tiled(
                device,
                Tiling::over(HOUSEHOLD, households, device.workgroup)
                    .axis(RANGE_WORD, HouseholdRange::WORDS)
                    .axis(PEOPLE, people.max(previous_people))
                    .axis(WORD, state_words),
                |binder| WorkerRemappingInputLaunch {
                    state: binder.bind(state, &[WORD], &[state_words]),
                    previous_people: binder.bind(&previous.people, &[PEOPLE], &[previous_people]),
                    people: binder.bind(&self.people, &[PEOPLE], &[people]),
                    previous_ranges: previous.bind_ranges(binder),
                    ranges: self.bind_ranges(binder),
                    stride,
                    count: households as u32,
                    minimum_age: self.policy.parameters.minimum_age,
                    retirement_age: self.policy.parameters.retirement_age,
                    remapping,
                },
            );
        }
    }
    pub(super) fn grow_births(
        &self,
        device: &Device,
        births: &[PendingRecord],
        next_identity: u64,
        scratch: &CubeTensor,
    ) -> Result<Self> {
        let newborns = births.iter().filter(|record| record.birth > 0);
        let count = self.count + newborns.clone().count();
        let actors = self.range_counts.len();
        admit_people(device, count, actors)?;
        let range_counts = newborns.fold(self.range_counts.clone(), |mut counts, record| {
            counts[record.actor as usize] += 1;
            counts
        });
        let grown = self.successor(
            device,
            count,
            device.empty(actors * HouseholdRange::WORDS),
            range_counts,
            self.births.clone(),
            PersonSnapshot::Current,
        );
        let groups = actors.div_ceil(device.workgroup as usize);
        let words = self.count * PersonLayout::WORDS;
        let grown_words = grown.people.meta.num_elements();
        BirthCounting::launch_tiled(
            device,
            Tiling::over(
                HOUSEHOLD,
                groups.max(1) * device.workgroup as usize,
                device.workgroup,
            ),
            |binder| BirthCountInputLaunch {
                births: binder.bind(&self.births, &[HOUSEHOLD], &[actors]),
                scratch: scratch.buffer_arg(),
                count: actors as u32,
            },
        );
        super::parallel::scan(device, scratch, actors, groups);
        BirthRanges::launch_tiled(
            device,
            Tiling::over(HOUSEHOLD, actors, device.workgroup)
                .axis(RANGE_WORD, HouseholdRange::WORDS),
            |binder| BirthRangeInputLaunch {
                old: self.bind_ranges(binder),
                births: binder.bind(&self.births, &[HOUSEHOLD], &[actors]),
                scratch: scratch.buffer_arg(),
                ranges: grown.bind_ranges(binder),
                count: actors as u32,
            },
        );
        PopulationGrowth::launch_tiled(
            device,
            Tiling::over(PEOPLE, words, device.workgroup)
                .axis(HOUSEHOLD, actors)
                .axis(RANGE_WORD, HouseholdRange::WORDS),
            |binder| PopulationGrowthInputLaunch {
                source: binder.bind(&self.people, &[PEOPLE], &[words]),
                target: grown.people.buffer_arg(),
                audited: grown.audited.buffer_arg(),
                old_ranges: self.bind_ranges(binder),
                new_ranges: grown.bind_ranges(binder),
                words: words as u32,
            },
        );
        NewbornInitialization::launch_tiled(
            device,
            Tiling::over(HOUSEHOLD, actors, device.workgroup)
                .axis(RANGE_WORD, HouseholdRange::WORDS)
                .axis(PEOPLE, grown_words),
            |binder| NewbornInputLaunch {
                target: binder.bind(&grown.people, &[PEOPLE], &[grown_words]),
                audited: binder.bind(&grown.audited, &[PEOPLE], &[grown_words]),
                old_ranges: self.bind_ranges(binder),
                new_ranges: grown.bind_ranges(binder),
                births: binder.bind(&self.births, &[HOUSEHOLD], &[actors]),
                next_low: next_identity as u32,
                next_high: (next_identity >> 32) as u32,
                count: actors as u32,
            },
        );
        device.admit("person registry allocation", 0)?;
        Ok(grown)
    }
    #[cfg(test)]
    pub fn reference_births(
        &self,
        device: &Device,
        births: &[u32],
        next_identity: u64,
    ) -> Result<Self> {
        let count = self.count + births.iter().filter(|&&birth| birth > 0).count();
        admit_people(device, count, births.len())?;
        let range_counts = self
            .range_counts
            .iter()
            .zip(births)
            .map(|(&count, &birth)| count + u32::from(birth > 0))
            .collect::<Vec<_>>();
        let ranges = HouseholdRange::contiguous(&range_counts);
        let grown = self.successor(
            device,
            count,
            device.tensor(bytemuck::cast_slice(&ranges)),
            range_counts,
            self.births.clone(),
            PersonSnapshot::Dirty,
        );
        let words = self.people.meta.num_elements();
        let grown_words = grown.people.meta.num_elements();
        kernels::OriginalGrowth::launch_tiled(
            device,
            Tiling::over(HOUSEHOLD, births.len(), device.workgroup)
                .axis(RANGE_WORD, HouseholdRange::WORDS)
                .axis(PEOPLE, words.max(grown_words)),
            |binder| kernels::OriginalGrowthInputLaunch {
                source: binder.bind(&self.people, &[PEOPLE], &[words]),
                target: binder.bind(&grown.people, &[PEOPLE], &[grown_words]),
                old_ranges: self.bind_ranges(binder),
                new_ranges: grown.bind_ranges(binder),
                births: binder.bind(&self.births, &[HOUSEHOLD], &[births.len()]),
                next_low: next_identity as u32,
                next_high: (next_identity >> 32) as u32,
                count: births.len() as u32,
            },
        );
        device.admit("person registry allocation", 0)?;
        Ok(grown)
    }
    pub fn extend_firms(&mut self, device: &Device, count: usize) {
        let ranges = device.empty(count * HouseholdRange::WORDS);
        let births = device.empty(count);
        FirmRegistryExtension::launch_tiled(
            device,
            Tiling::over(HOUSEHOLD, count, device.workgroup)
                .axis(RANGE_WORD, HouseholdRange::WORDS),
            |binder| FirmExtensionInputLaunch {
                previous: self.bind_ranges(binder),
                ranges: binder.bind(
                    &ranges,
                    &[HOUSEHOLD, RANGE_WORD],
                    &[count, HouseholdRange::WORDS],
                ),
                births: binder.bind(&births, &[HOUSEHOLD], &[count]),
                people: self.count as u32,
                previous_count: self.range_counts.len() as u32,
                count: count as u32,
            },
        );
        self.range_counts.resize(count, 0);
        self.ranges = ranges;
        self.births = births;
    }
    pub fn birth_buffer(&self) -> &CubeTensor {
        &self.births
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::Experiment;
    use crate::simulation::Simulation;

    #[test]
    fn fused_person_growth_snapshots_preserve_shared_mutations_formations_and_restore_on_gpu()
    -> Result<()> {
        use crate::simulation::{CopyDirection, MemoryBudget, enterprise::HouseholdFormation};

        let scenario = Scenario::baseline(97, 42, Experiment::Baseline)?;
        for workgroup in [32, 256] {
            let simulation = Simulation::new(
                scenario.clone(),
                crate::simulation::tests::device(workgroup)?,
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
                    request: crate::simulation::registry::request::RequestWord::NONE,
                    birth,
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
            let reference = simulation.runtimes.demography.reference_births(
                &simulation.device,
                &births,
                simulation.metadata.next_identity,
            )?;
            reference.copy(&simulation.device, CopyDirection::Save);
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
            assert_eq!(grown, simulation.device.read(&reference.people)?);
            assert_eq!(grown, simulation.device.read(&reference.audited)?);
            let shared = fused.clone();
            assert!(Arc::ptr_eq(&shared.snapshot, &fused.snapshot));
            let reference_state = simulation
                .device
                .tensor(&simulation.device.read(&simulation.economy.state)?);
            fused.before(simulation.gpu(), Phase::Observation, 0)?;
            reference.before(
                DeviceEconomy {
                    state: &reference_state,
                    ..simulation.gpu()
                },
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
            reference.copy(&simulation.device, CopyDirection::Save);
            assert_eq!(
                *fused.snapshot.lock().expect("person snapshot state"),
                PersonSnapshot::Current,
            );
            let observed = simulation.device.read(&fused.people)?;
            assert_eq!(observed, simulation.device.read(&fused.audited)?);
            assert_eq!(observed, simulation.device.read(&reference.audited)?);
            let person = bytemuck::cast_slice::<u32, PersonLayout>(&observed)[0];
            let formations = [HouseholdFormation {
                parent: 0,
                household: actors,
                person: person.identity(),
            }];
            let formed = fused.form_households(&simulation.device, &formations, actors + 1)?;
            let expected =
                reference.form_households(&simulation.device, &formations, actors + 1)?;
            assert!(!Arc::ptr_eq(&formed.snapshot, &fused.snapshot));
            assert_eq!(
                *formed.snapshot.lock().expect("person snapshot state"),
                PersonSnapshot::Dirty,
            );
            formed.copy(&simulation.device, CopyDirection::Save);
            expected.copy(&simulation.device, CopyDirection::Save);
            let households = simulation.device.read(&formed.people)?;
            assert_eq!(households, simulation.device.read(&formed.audited)?);
            assert_eq!(households, simulation.device.read(&expected.audited)?);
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
                        simulation.metadata.next_identity + 3,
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
