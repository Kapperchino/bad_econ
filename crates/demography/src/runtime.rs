use super::census::{self, Births, Census, count_cohorts, count_residents};
use super::*;
use bad_econ_compute::{
    gpu::tensor::{copy_contiguous, same_buffer},
    storage::layout::decode,
};
use bad_econ_core::schedule::Schedule;
use bad_econ_world::recovery::CopyDirection;
use bad_econ_world::registry::HouseholdFormation;
use bad_econ_world::subsystem::{Hosts, Placed, Slot, Subsystem};
use bad_econ_world::world::World;

struct Newborn {
    household: u32,
    sex: Sex,
}

#[derive(Clone)]
pub struct DemographyRuntime {
    pub residents: TableStore,
    pub audited: TableStore,
    pub snapshot: Arc<Mutex<PersonSnapshot>>,
    pub residences: TableStore,
    pub(super) policy: Policy,
    pub model: PopulationModel,
    pub(super) members: Vec<u32>,
    pub(super) initial_population: u64,
    pub(super) seed: u64,
}

fn settled(device: &Device, members: &[u32]) -> TableStore {
    TableStore::filled::<Residence, ResidenceMirror, _>(
        device,
        Segment::consecutive(members.iter().copied()).collect::<Vec<_>>(),
        |residences, row, home| {
            residences.set_first(row, home.first);
            residences.set_members(row, home.count);
        },
    )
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
        WorkerSelection::assign(
            state,
            &rows,
            &people,
            &policy.parameters.enacting(&state.legislation),
        );
        people.restore_order(state, &rows);
        let members =
            people
                .records
                .iter()
                .fold(vec![0; state.actors.len()], |mut members, person| {
                    members[person.household as usize] += 1;
                    members
                });
        let residents = RegisteredPerson::table(device, &people.records);
        Ok(Self {
            audited: residents.duplicate(device),
            residents,
            snapshot: Arc::new(Mutex::new(PersonSnapshot::Current)),
            residences: settled(device, &members),
            policy,
            model: PopulationModel::of(scenario.config()),
            members,
            initial_population: state.initial_population,
            seed: scenario.config().seed,
        })
    }

    fn rehoused(
        &self,
        device: &Device,
        residents: &TableStore,
        members: Vec<u32>,
        snapshot: PersonSnapshot,
    ) -> Self {
        let residents = sort_rows(device, residents, resident::household::ID, members.len());
        Self {
            audited: residents.duplicate(device),
            residents,
            snapshot: Arc::new(Mutex::new(snapshot)),
            residences: settled(device, &members),
            policy: self.policy.clone(),
            model: self.model,
            members,
            initial_population: self.initial_population,
            seed: self.seed,
        }
    }

    pub fn tables(&self) -> [TableStore; 2] {
        [self.residents.clone(), self.residences.clone()]
    }

    fn admit(&self, device: &Device, people: usize, households: usize) -> Result<()> {
        let words = people * (2 * self.residents.layout.row_words() + PERSON_DRAWS)
            + households * self.residences.layout.row_words();
        device.admit(
            "person registry capacity exhausted",
            (words * WORD_BYTES) as u64,
        )?;
        u32::try_from(people)
            .map(drop)
            .context("person registry capacity exhausted: too many people")
    }

    fn parameters(&self, legislation: &Legislation) -> DemographyParameters {
        self.policy.parameters.enacting(legislation)
    }

    fn practice(&self, legislation: &Legislation) -> PolicyTablesLaunch {
        *self.snapshot.lock().expect("person snapshot state") = PersonSnapshot::Dirty;
        PolicyTables::launch(&self.policy, legislation, self.model)
    }

    fn mortality(&self, device: &Device, day: u32) -> Result<SamplesLaunch> {
        let samples = bad_econ_compute::gpu::random::samples(
            device,
            self.seed,
            u64::from(day),
            bad_econ_compute::gpu::random::Stream::Demography,
            self.model
                .mortality_draws(self.residents.rows, self.members.len()),
        )?;
        Ok(Samples::launch(&samples))
    }

    pub fn schedule<C: Hosts<Self>>(schedule: &mut Schedule<C>, scenario: &Scenario) {
        schedule
            .resource::<PolicyTables>(|context: &mut C| {
                let turn = context.turn();
                Ok(turn
                    .runtime
                    .practice(&turn.world.economy.config.legislation))
            })
            .resource::<Samples>(|context: &mut C| {
                let turn = context.turn();
                let day = turn.world.clock.kernel_day()?;
                turn.runtime.mortality(&turn.world.device, day)
            })
            .stage("observe_households", observe_households)
            .within(Phase::Observation, Slot::Prepare)
            .stage("assess_food", assess_food_requirements)
            .within(Phase::PhysicalClose, Slot::Prepare);
        scenario.config().food.iter().for_each(|_| {
            schedule
                .stage("plan_diets", plan_household_diets)
                .within(Phase::WorkPayment, Slot::Close);
        });
        match PopulationModel::of(scenario.config()) {
            PopulationModel::Cohorts => schedule.stage("age_population", age_cohorts),
            PopulationModel::Individuals => schedule.stage("age_population", age_residents),
        }
        .within(Phase::PhysicalClose, Slot::Close);
    }

    pub fn copy(&self, device: &Device, direction: CopyDirection) {
        let mut snapshot = self.snapshot.lock().expect("person snapshot state");
        let copied = |source: &TableStore, target: &TableStore| {
            copy_contiguous(device, &source.buffer, &target.buffer);
        };
        match (direction, *snapshot) {
            (CopyDirection::Save, PersonSnapshot::Dirty) => copied(&self.residents, &self.audited),
            (CopyDirection::Restore, _) => copied(&self.audited, &self.residents),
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
            CopyDirection::Save => &self.residents,
            CopyDirection::Restore => &self.audited,
        };
        RegisteredPerson::download(device, source)?
            .iter()
            .map(|person| person.person(&state.actors))
            .collect()
    }

    pub fn observation(&self, host: EconomyHost<'_>) -> Result<PopulationObservation> {
        let device = host.device().clone();
        self.observation_from_words(&device.read(&self.observation_totals(host))?)
    }

    pub fn observation_totals(&self, host: EconomyHost<'_>) -> CubeTensor {
        let parameters = self.parameters(&host.config().legislation);
        let host = host.adopting(self.tables());
        let count = host.play().tune(parameters);
        match self.model {
            PopulationModel::Cohorts => count.run(count_cohorts),
            PopulationModel::Individuals => count.run(count_residents),
        }
        .sheet::<Census>()
    }

    pub fn observation_from_words(&self, totals: &[u32]) -> Result<PopulationObservation> {
        let births = match self.model {
            PopulationModel::Cohorts => Births::Recorded,
            PopulationModel::Individuals => {
                Births::Registered(self.residents.rows as u64 - self.initial_population)
            }
        };
        census::observation(totals, self.initial_population, births)
    }

    pub fn remap_workers_from(&self, host: EconomyHost<'_>, previous: &Self) {
        if !same_buffer(&self.residents.buffer, &previous.residents.buffer) {
            let parameters = self.parameters(&host.config().legislation);
            let host = host.adopting(previous.tables());
            let workers = host.play().run(name_workers).list::<Employees>();
            let host = host.adopting(self.tables());
            host.play()
                .tune(parameters)
                .hand_over::<Employees>(workers)
                .run(reseat_workers);
        }
    }

    pub fn grow_births(
        &self,
        device: &Device,
        births: &[PendingRecord],
        next_identity: NextIdentity,
    ) -> Result<Self> {
        let newborns = births
            .iter()
            .filter_map(|record| {
                Some(Newborn {
                    household: record.actor,
                    sex: record.birth.sex()?,
                })
            })
            .collect::<Vec<_>>();
        self.admit(
            device,
            self.residents.rows + newborns.len(),
            self.members.len(),
        )?;
        let members = newborns
            .iter()
            .fold(self.members.clone(), |mut members, newborn| {
                members[newborn.household as usize] += 1;
                members
            });
        let people = newborns
            .iter()
            .zip(next_identity.word()..)
            .map(|(newborn, identity)| {
                RegisteredPerson::newborn(PersonIdentity(identity), newborn.household, newborn.sex)
            })
            .collect::<Vec<_>>();
        let joined = append_rows(
            device,
            &self.residents,
            &RegisteredPerson::table(device, &people),
        );
        let grown = self.rehoused(device, &joined, members, PersonSnapshot::Current);
        device.admit("person registry allocation", 0)?;
        Ok(grown)
    }

    pub fn extend_firms(&mut self, device: &Device, count: usize) {
        self.members.resize(count, 0);
        self.residences = resize_rows(device, &self.residences, count);
    }

    #[cfg(any(test, feature = "testing"))]
    pub fn birth_buffer(&self) -> CubeTensor {
        let births = self
            .residences
            .layout
            .span(bad_econ_world::tables::residence::birth::ID);
        bad_econ_compute::gpu::tensor::word_slice(
            &self.residences.buffer,
            births.start as usize * self.residences.stride,
            self.residences.rows,
        )
    }

    pub fn form_households(
        &self,
        host: EconomyHost<'_>,
        formations: &[HouseholdFormation],
        actors: usize,
    ) -> Result<Self> {
        match self.model {
            PopulationModel::Cohorts => {
                let mut grown = self.clone();
                grown.extend_firms(host.device(), actors);
                Ok(grown)
            }
            PopulationModel::Individuals => {
                self.form_individual_households(host, formations, actors)
            }
        }
    }

    fn form_individual_households(
        &self,
        host: EconomyHost<'_>,
        formations: &[HouseholdFormation],
        actors: usize,
    ) -> Result<Self> {
        let device = host.device().clone();
        self.admit(&device, self.residents.rows, actors)?;
        let mut resized = self.members.clone();
        resized.resize(actors, 0);
        let members = formations
            .iter()
            .try_fold(resized, |mut members, formation| {
                members[formation.parent] = members[formation.parent]
                    .checked_sub(1)
                    .context("household formation requires a person")?;
                members[formation.household] = 1;
                anyhow::Ok(members)
            })?;
        let departures = TableStore::filled::<Departure, DepartureMirror, _>(
            &device,
            formations,
            |departures, row, formation| {
                departures.set_parent(row, formation.parent as u32);
                departures.set_household(row, formation.household as u32);
                departures.set_person(row, formation.person.0);
            },
        );
        let moved = self.residents.duplicate(&device);
        let host = host.adopting([moved.clone(), self.residences.clone(), departures]);
        let departed = host.play().run(leave_home).sheet::<Departed>();
        match decode(&device.read(&departed)?) == [formations.len() as u64] {
            true => Ok(self.rehoused(&device, &moved, members, PersonSnapshot::Dirty)),
            false => Err(anyhow::anyhow!(
                "household formation requires a living household member"
            )),
        }
    }
}

impl Subsystem for DemographyRuntime {
    fn tables(&self, _world: &World) -> Vec<TableStore> {
        self.tables().into()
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
