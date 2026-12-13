use super::households::{FormationInput, FormationInputLaunch, FormationRecord, split_households};
use super::kernels::{HouseholdRegistry, HouseholdRegistryLaunch};
use super::*;
use bad_econ_core::schedule::{HostStage, Schedule};
use bad_econ_world::recovery::CopyDirection;
use bad_econ_world::registry::HouseholdFormation;
use bad_econ_world::subsystem::{Hosts, Placed, Slot, Subsystem, Turn, hosted_stage};
use bad_econ_world::world::World;

fn household_stage<C: Hosts<DemographyRuntime>>(
    run: fn(&DemographyRuntime, &EconomyHost<'_>) -> Result<()>,
) -> HostStage<C> {
    hosted_stage(move |turn: Turn<'_, DemographyRuntime>| run(turn.runtime, &turn.world.hosted()?))
}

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

    fn registry(&self) -> HouseholdRegistryLaunch {
        HouseholdRegistryLaunch {
            people: People::launch(&self.people),
            ranges: RangeTable::launch(&self.ranges),
            policy: PolicyTables::launch(&self.policy),
            births: self.births.buffer_arg(),
            model: self.model,
        }
    }

    fn households(&self, device: &Device) -> Tiling {
        Tiling::over(HOUSEHOLD, self.range_counts.len(), device.workgroup())
    }

    fn mark_dirty(&self) {
        *self.snapshot.lock().expect("person snapshot state") = PersonSnapshot::Dirty;
    }

    fn visit_households<S: System>(&self, host: &EconomyHost<'_>, system: S) {
        self.mark_dirty();
        host.dispatch::<_, HouseholdRegistry>(system, self.households(host.device()), |_| {
            self.registry()
        });
    }

    fn age_households<S: System>(&self, host: &EconomyHost<'_>, system: S) -> Result<()> {
        let samples = bad_econ_compute::gpu::random::samples(
            host.device(),
            self.seed,
            u64::from(host.core().moment.day),
            bad_econ_compute::gpu::random::Stream::Demography,
            self.model
                .mortality_draws(self.count, self.range_counts.len()),
        )?;
        self.mark_dirty();
        host.dispatch::<_, MortalityInput>(system, self.households(host.device()), |_| {
            MortalityInputLaunch {
                registry: self.registry(),
                samples: Samples::launch(&samples),
            }
        });
        Ok(())
    }

    pub fn schedule<C: Hosts<Self>>(schedule: &mut Schedule<C>, scenario: &Scenario) {
        schedule
            .stage("observe_households", household_stage(Self::observe))
            .within(Phase::Observation, Slot::Prepare);
        schedule
            .stage("assess_food", household_stage(Self::assess_food))
            .within(Phase::PhysicalClose, Slot::Prepare);
        scenario.config().food.iter().for_each(|_| {
            schedule
                .stage("plan_diets", household_stage(Self::plan_diets))
                .within(Phase::WorkPayment, Slot::Close);
        });
        schedule
            .stage("age_population", household_stage(Self::age))
            .within(Phase::PhysicalClose, Slot::Close);
    }

    pub fn observe(&self, host: &EconomyHost<'_>) -> Result<()> {
        self.visit_households(host, observe_households);
        Ok(())
    }

    fn assess_food(&self, host: &EconomyHost<'_>) -> Result<()> {
        self.visit_households(host, assess_food_requirements);
        Ok(())
    }

    fn plan_diets(&self, host: &EconomyHost<'_>) -> Result<()> {
        self.visit_households(host, plan_household_diets);
        Ok(())
    }

    pub fn age(&self, host: &EconomyHost<'_>) -> Result<()> {
        match self.model {
            PopulationModel::Cohorts => self.age_households(host, age_cohorts),
            PopulationModel::Individuals => self.age_households(host, age_people),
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
    pub fn observation(&self, host: &EconomyHost<'_>) -> Result<PopulationObservation> {
        let buffer = self.observation_totals(host)?;
        self.observation_from_words(&host.device().read(&buffer)?)
    }

    pub fn observation_totals(&self, host: &EconomyHost<'_>) -> Result<CubeTensor> {
        match self.model {
            PopulationModel::Cohorts => cohorts::totals(host),
            PopulationModel::Individuals => self.individual_totals(host),
        }
    }

    fn individual_totals(&self, host: &EconomyHost<'_>) -> Result<CubeTensor> {
        let device = host.device();
        let lanes = PartialLanes::new(device);
        let partials = lanes.partials(device, self.count);
        let buffer = device.empty(partials * PersonTotals::WORDS);
        let output = device.empty(PersonTotals::WORDS);
        host.dispatch::<_, PopulationInput>(
            count_people,
            Tiling::whole(PERSON, self.count, device.workgroup()),
            |_| PopulationInputLaunch {
                people: People::launch(&self.people),
                partials: buffer.buffer_arg(),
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
        host.dispatch::<_, PopulationTotalsInput>(
            fold_population_totals,
            Tiling::over(METRIC, PersonTotals::WORDS, device.workgroup()),
            |_| PopulationTotalsInputLaunch {
                sums: sums.buffer_arg(),
                output: output.buffer_arg(),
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
    pub fn remap_workers_from(&self, host: &EconomyHost<'_>, previous: &Self) {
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
            host.dispatch::<_, WorkerRegistry>(
                remap_workers,
                self.households(host.device()),
                |_| WorkerRegistryLaunch {
                    people: People::launch(&self.people),
                    ranges: RangeTable::launch(&self.ranges),
                    previous_people: People::launch(&previous.people),
                    previous_ranges: RangeTable::launch(&previous.ranges),
                    parameters: self.policy.parameters.launch(),
                    remapping,
                },
            );
        }
    }
    pub fn grow_births(
        &self,
        host: &EconomyHost<'_>,
        births: &[PendingRecord],
        next_identity: NextIdentity,
        scratch: &CubeTensor,
    ) -> Result<Self> {
        let device = host.device();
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
        host.dispatch::<_, BirthCountInput>(
            count_births,
            Tiling::whole(HOUSEHOLD, actors, device.workgroup()),
            |_| BirthCountInputLaunch {
                births: self.births.buffer_arg(),
                scratch: scratch.buffer_arg(),
                count: actors as u32,
            },
        );
        bad_econ_compute::parallel::scan(device, scratch, actors, groups);
        host.dispatch::<_, BirthRangeInput>(extend_member_ranges, self.households(device), |_| {
            BirthRangeInputLaunch {
                old: RangeTable::launch(&self.ranges),
                births: self.births.buffer_arg(),
                scratch: scratch.buffer_arg(),
                ranges: RangeTable::launch(&grown.ranges),
                count: actors as u32,
            }
        });
        host.dispatch::<_, PopulationGrowthInput>(
            shift_people,
            Tiling::over(PEOPLE, words, device.workgroup()),
            |_| PopulationGrowthInputLaunch {
                source: self.people.buffer_arg(),
                target: grown.people.buffer_arg(),
                audited: grown.audited.buffer_arg(),
                old_ranges: RangeTable::launch(&self.ranges),
                new_ranges: RangeTable::launch(&grown.ranges),
                words: words as u32,
            },
        );
        host.dispatch::<_, NewbornInput>(register_newborns, self.households(device), |_| {
            NewbornInputLaunch {
                target: People::launch(&grown.people),
                audited: People::launch(&grown.audited),
                old_ranges: RangeTable::launch(&self.ranges),
                new_ranges: RangeTable::launch(&grown.ranges),
                births: self.births.buffer_arg(),
                next_low: next_identity.word() as u32,
                next_high: (next_identity.word() >> 32) as u32,
                count: actors as u32,
            }
        });
        device.admit("person registry allocation", 0)?;
        Ok(grown)
    }
    pub fn extend_firms(&mut self, host: &EconomyHost<'_>, count: usize) {
        let device = host.device();
        let ranges = device.empty(count * HouseholdRange::WORDS);
        let births = device.empty(count);
        host.dispatch::<_, FirmExtensionInput>(
            extend_firm_registry,
            Tiling::over(HOUSEHOLD, count, device.workgroup()),
            |_| FirmExtensionInputLaunch {
                previous: RangeTable::launch(&self.ranges),
                ranges: RangeTable::launch(&ranges),
                births: births.buffer_arg(),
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
        host: &EconomyHost<'_>,
        formations: &[HouseholdFormation],
        actors: usize,
    ) -> Result<Self> {
        match self.model {
            PopulationModel::Cohorts => {
                let mut grown = self.clone();
                grown.extend_firms(host, actors);
                Ok(grown)
            }
            PopulationModel::Individuals => {
                self.form_individual_households(host, formations, actors)
            }
        }
    }

    fn form_individual_households(
        &self,
        host: &EconomyHost<'_>,
        formations: &[HouseholdFormation],
        actors: usize,
    ) -> Result<Self> {
        let device = host.device();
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
        host.dispatch::<_, FormationInput>(
            split_households,
            Tiling::over(HOUSEHOLD, actors.max(households), device.workgroup()),
            |_| FormationInputLaunch {
                source: People::launch(&self.people),
                target: People::launch(&next.people),
                previous: RangeTable::launch(&self.ranges),
                ranges: RangeTable::launch(&next.ranges),
                formations: records.buffer_arg(),
                faults: faults.buffer_arg(),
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
    fn preserve(&self, world: &World, direction: CopyDirection) -> Result<()> {
        self.copy(&world.device, direction);
        Ok(())
    }

    fn record(&self, world: &World, direction: CopyDirection, state: &mut State) -> Result<()> {
        state.people = self.download(&world.device, &world.metadata, direction)?;
        Ok(())
    }
}
