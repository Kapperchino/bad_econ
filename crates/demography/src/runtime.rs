use super::households::{FormationInputLaunch, FormationRecord, HouseholdFormationSystem};
use super::*;
use bad_econ_domain::PhaseEvidence;
use bad_econ_economy::recovery::CopyDirection;
use bad_econ_economy::registry::HouseholdFormation;
use bad_econ_economy::subsystem::{Slot, Step, Subsystem};
use bad_econ_economy::world::World;

#[derive(Clone)]
pub struct DemographyRuntime {
    pub people: CubeTensor,
    pub audited: CubeTensor,
    pub snapshot: Arc<Mutex<PersonSnapshot>>,
    pub(super) ranges: CubeTensor,
    pub(super) policy: Policy,
    pub(super) births: CubeTensor,
    pub count: usize,
    pub model: PopulationModel,
    pub(super) range_counts: Vec<u32>,
    pub(super) initial_population: u64,
    pub(super) seed: u64,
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
            model: PopulationModel::of(scenario.config()),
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
            model: self.model,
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
        control: &CubeTensor,
        day: u64,
        stage: Stage,
    ) -> Result<()> {
        let count = self.range_counts.len();
        let model = self.model;
        let samples = match stage {
            Stage::Mortality => bad_econ_compute::gpu::random::samples(
                device,
                self.seed,
                day,
                bad_econ_compute::gpu::random::Stream::Demography,
                model.mortality_draws(self.count, count),
            )?,
            _ => bad_econ_compute::gpu::floats::empty(device, [0]),
        };
        *self.snapshot.lock().expect("person snapshot state") = PersonSnapshot::Dirty;
        let day = u32::try_from(day)?;
        let people = self.people.meta.num_elements();
        let draws = samples.meta.num_elements();
        HouseholdDemography::launch_tiled(
            device,
            Tiling::over(HOUSEHOLD, count, device.workgroup())
                .axis(RANGE_WORD, HouseholdRange::WORDS)
                .axis(PEOPLE, people)
                .axis(DRAW, draws)
                .axis(TABLE, self.policy.table_extent()),
            |binder| DemographyInputLaunch {
                state: state.buffer_arg(),
                actors: actors.buffer_arg(),
                config: config.launch(),
                people: binder.bind(&self.people, &[PEOPLE], &[people]),
                ranges: self.bind_ranges(binder),
                policy: self.policy.launch(binder),
                births: binder.bind(&self.births, &[HOUSEHOLD], &[count]),
                samples: binder.bind(&samples, &[DRAW], &[draws]),
                control: control.buffer_arg(),
                day,
                stage,
                model,
            },
        );
        Ok(())
    }
    pub fn before(
        &self,
        economy: DeviceEconomy<'_>,
        control: &CubeTensor,
        phase: Phase,
        day: u64,
    ) -> Result<()> {
        match phase {
            Phase::Observation => self.launch(economy, control, day, Stage::Observation),
            Phase::PhysicalClose => self.launch(economy, control, day, Stage::Requirements),
            _ => Ok(()),
        }
    }
    pub fn after(
        &self,
        economy: DeviceEconomy<'_>,
        control: &CubeTensor,
        phase: Phase,
        day: u64,
    ) -> Result<()> {
        match (phase, economy.config.food.rationing) {
            (Phase::WorkPayment, FoodRationing::Tiered) => {
                self.launch(economy, control, day, Stage::Diet)
            }
            (Phase::PhysicalClose, _) => self.launch(economy, control, day, Stage::Mortality),
            _ => Ok(()),
        }
    }
    pub fn copy(&self, device: &Device, direction: CopyDirection) {
        let mut snapshot = self.snapshot.lock().expect("person snapshot state");
        match (direction, *snapshot) {
            (CopyDirection::Save, PersonSnapshot::Dirty) => {
                bad_econ_compute::gpu::tensor::copy_contiguous(device, &self.people, &self.audited);
            }
            (CopyDirection::Restore, _) => {
                bad_econ_compute::gpu::tensor::copy_contiguous(device, &self.audited, &self.people);
            }
            (CopyDirection::Save, PersonSnapshot::Current) => (),
        }
        *snapshot = PersonSnapshot::Current;
    }
    pub fn download(
        &self,
        device: &Device,
        state: &State,
        direction: CopyDirection,
    ) -> Result<Vec<Person>> {
        let source = match direction {
            CopyDirection::Save => &self.people,
            CopyDirection::Restore => &self.audited,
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
        config: &bad_econ_economy::configuration::Configuration,
    ) -> Result<PopulationObservation> {
        let buffer = self.observation_totals(device, state, config)?;
        self.observation_from_words(&device.read(&buffer)?)
    }

    pub fn observation_totals(
        &self,
        device: &Device,
        state: &CubeTensor,
        config: &bad_econ_economy::configuration::Configuration,
    ) -> Result<CubeTensor> {
        match self.model {
            PopulationModel::Cohorts => cohorts::totals(device, state, config),
            PopulationModel::Individuals => self.individual_totals(device, state, config),
        }
    }
    fn individual_totals(
        &self,
        device: &Device,
        state: &CubeTensor,
        config: &bad_econ_economy::configuration::Configuration,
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
                    .next_multiple_of(device.workgroup() as usize),
                device.workgroup(),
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
        let sums = bad_econ_compute::parallel::reduction::reduce(
            device,
            &input,
            0,
            cubek::reduce::ReduceOperation::Sum,
            bad_econ_compute::parallel::reduction::Reduced::U64,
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
            Tiling::over(METRIC, PersonTotals::WORDS, device.workgroup()),
            |binder| PopulationTotalsInputLaunch {
                sums: sums.buffer_arg(),
                output: binder.bind(&output, &[METRIC], &[PersonTotals::WORDS]),
            },
        );
        Ok(output)
    }

    pub fn observation_from_words(&self, totals: &[u32]) -> Result<PopulationObservation> {
        match self.model {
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
            occupations: totals.occupations.map(u64::from).into(),
            living: totals.living.into(),
            dependents: totals.dependents.into(),
            births: self.count as u64 - self.initial_population,
            deaths: [background, occupational, famine, cold_deaths].into(),
            work_minutes: totals.work.into(),
            famine_exposure: totals.famine_exposure.into(),
            cold_exposure: totals.cold_exposure.into(),
        })
    }
    pub fn remap_workers_from(
        &self,
        device: &Device,
        state: &CubeTensor,
        stride: u32,
        previous: &Self,
    ) {
        if !bad_econ_compute::gpu::tensor::same_buffer(&self.people, &previous.people) {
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
                Tiling::over(HOUSEHOLD, households, device.workgroup())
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
                    parameters: self.policy.parameters.launch(),
                    remapping,
                },
            );
        }
    }
    pub fn grow_births(
        &self,
        device: &Device,
        births: &[PendingRecord],
        next_identity: NextIdentity,
        scratch: &CubeTensor,
    ) -> Result<Self> {
        let newborns = births.iter().filter(|record| record.birth.sex().is_some());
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
        let groups = actors.div_ceil(device.workgroup() as usize);
        let words = self.count * PersonLayout::WORDS;
        let grown_words = grown.people.meta.num_elements();
        BirthCounting::launch_tiled(
            device,
            Tiling::over(
                HOUSEHOLD,
                groups.max(1) * device.workgroup() as usize,
                device.workgroup(),
            ),
            |binder| BirthCountInputLaunch {
                births: binder.bind(&self.births, &[HOUSEHOLD], &[actors]),
                scratch: scratch.buffer_arg(),
                count: actors as u32,
            },
        );
        bad_econ_compute::parallel::scan(device, scratch, actors, groups);
        BirthRanges::launch_tiled(
            device,
            Tiling::over(HOUSEHOLD, actors, device.workgroup())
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
            Tiling::over(PEOPLE, words, device.workgroup())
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
            Tiling::over(HOUSEHOLD, actors, device.workgroup())
                .axis(RANGE_WORD, HouseholdRange::WORDS)
                .axis(PEOPLE, grown_words),
            |binder| NewbornInputLaunch {
                target: binder.bind(&grown.people, &[PEOPLE], &[grown_words]),
                audited: binder.bind(&grown.audited, &[PEOPLE], &[grown_words]),
                old_ranges: self.bind_ranges(binder),
                new_ranges: grown.bind_ranges(binder),
                births: binder.bind(&self.births, &[HOUSEHOLD], &[actors]),
                next_low: next_identity.word() as u32,
                next_high: (next_identity.word() >> 32) as u32,
                count: actors as u32,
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
            Tiling::over(HOUSEHOLD, count, device.workgroup())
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

impl DemographyRuntime {
    pub fn form_households(
        &self,
        device: &Device,
        formations: &[HouseholdFormation],
        actors: usize,
    ) -> Result<Self> {
        match self.model {
            PopulationModel::Cohorts => {
                let mut grown = self.clone();
                grown.extend_firms(device, actors);
                Ok(grown)
            }
            PopulationModel::Individuals => {
                self.form_individual_households(device, formations, actors)
            }
        }
    }

    fn form_individual_households(
        &self,
        device: &Device,
        formations: &[HouseholdFormation],
        actors: usize,
    ) -> Result<Self> {
        let required =
            (self.count.max(1) * PersonLayout::WORDS * 2 + actors * 3) as u64 * WORD_BYTES as u64;
        device.admit("household formation", required)?;
        let mut resized = self.range_counts.clone();
        resized.resize(actors, 0);
        let range_counts = formations
            .iter()
            .try_fold(resized, |mut counts, formation| {
                counts[formation.parent] = counts[formation.parent]
                    .checked_sub(1)
                    .context("household formation requires a person")?;
                counts[formation.household] = 1;
                anyhow::Ok(counts)
            })?;
        let ranges = HouseholdRange::contiguous(&range_counts);
        let mut records = formations
            .iter()
            .map(FormationRecord::from)
            .collect::<Vec<_>>();
        records.sort_by_key(|record| record.parent);
        let records = device.tensor(bytemuck::cast_slice(&records));
        let households = self.range_counts.len();
        let faults = device.tensor(&vec![0; households.max(1)]);
        let next = self.successor(
            device,
            self.count,
            device.tensor(bytemuck::cast_slice(&ranges)),
            range_counts,
            device.tensor(&vec![0; actors]),
            PersonSnapshot::Dirty,
        );
        let people = self.people.meta.num_elements();
        HouseholdFormationSystem::launch_tiled(
            device,
            Tiling::over(HOUSEHOLD, actors.max(households), device.workgroup())
                .axis(RANGE_WORD, HouseholdRange::WORDS)
                .axis(PEOPLE, people),
            |binder| FormationInputLaunch {
                source: binder.bind(&self.people, &[PEOPLE], &[people]),
                target: binder.bind(&next.people, &[PEOPLE], &[people]),
                previous: self.bind_ranges(binder),
                ranges: next.bind_ranges(binder),
                formations: records.buffer_arg(),
                faults: binder.bind(&faults, &[HOUSEHOLD], &[households]),
                count: households as u32,
                formations_count: formations.len() as u32,
            },
        );
        match device
            .read_range(&faults, 0, households)?
            .into_iter()
            .fold(0, |bits, word| bits | word)
        {
            0 => Ok(next),
            _ => Err(anyhow::anyhow!(
                "household formation requires a living household member"
            )),
        }
    }
}

impl Subsystem for DemographyRuntime {
    fn step(&mut self, world: &mut World, step: Step, _evidence: &mut PhaseEvidence) -> Result<()> {
        match step.slot {
            Slot::Prepare => self.before(
                world.gpu(),
                &world.economy.control,
                step.phase,
                world.clock.day,
            ),
            Slot::Close => self.after(
                world.gpu(),
                &world.economy.control,
                step.phase,
                world.clock.day,
            ),
            Slot::Open | Slot::Main => Ok(()),
        }
    }

    fn preserve(&self, world: &World, direction: CopyDirection) -> Result<()> {
        self.copy(&world.device, direction);
        Ok(())
    }

    fn record(&self, world: &World, direction: CopyDirection, state: &mut State) -> Result<()> {
        state.people = self.download(&world.device, &world.metadata, direction)?;
        Ok(())
    }
}
