use super::census::{self, Births, Census, count_cohorts, count_residents};
use super::*;
use bad_econ_compute::{gpu::tensor::same_buffer, storage::layout::decode};
use bad_econ_core::{
    lookup::{Lookup, LookupLaunch},
    schedule::Schedule,
    table::TableName,
    world::{Version, World as CoreWorld},
};
use bad_econ_world::registry::HouseholdFormation;
use bad_econ_world::subsystem::{Hosts, Placed, Slot};
use bad_econ_world::world::World;
use burn_wgpu::CubeTensor;

struct Newborn {
    household: u32,
    sex: Sex,
}

#[derive(Clone)]
pub struct DemographyRuntime {
    pub(super) policy: Policy,
    pub model: PopulationModel,
    pub(super) members: Vec<u32>,
    pub(super) initial_population: u64,
    pub(super) seed: u64,
}

#[derive(Clone)]
pub struct Populace {
    pub runtime: DemographyRuntime,
    pub residents: TableStore,
    pub residences: TableStore,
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
    pub fn enrolled(device: &Device, scenario: &Scenario, state: &mut State) -> Result<Populace> {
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
        Ok(Populace {
            residents: RegisteredPerson::table(device, &people.records),
            residences: settled(device, &members),
            runtime: Self {
                policy,
                model: PopulationModel::of(scenario.config()),
                members,
                initial_population: state.initial_population,
                seed: scenario.config().seed,
            },
        })
    }

    pub fn populace(&self, world: &CoreWorld) -> Populace {
        Populace {
            runtime: self.clone(),
            residents: world.table(Resident::NAME).clone(),
            residences: world.table(Residence::NAME).clone(),
        }
    }

    fn parameters(&self, legislation: &Legislation) -> DemographyParameters {
        self.policy.parameters.enacting(legislation)
    }

    fn mortality(&self, world: &World) -> Result<LookupLaunch<Fates>> {
        let samples = bad_econ_compute::gpu::random::samples(
            &world.device,
            self.seed,
            u64::from(world.moment.day),
            bad_econ_compute::gpu::random::Stream::Demography,
            self.model
                .mortality_draws(world.rows::<Resident>(), self.members.len()),
        )?;
        Ok(Lookup::over(&samples))
    }

    pub fn schedule<C: Hosts<Self>>(schedule: &mut Schedule<C>, scenario: &Scenario) {
        schedule
            .tune(|context: &mut C| {
                let turn = context.turn();
                Ok(turn.runtime.parameters(&turn.world.config().legislation))
            })
            .tune(|context: &mut C| {
                Ok(Population {
                    model: context.turn().runtime.model,
                })
            })
            .resource::<Lookup<Fates>>(|context: &mut C| {
                let turn = context.turn();
                turn.runtime.mortality(turn.world)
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

    pub fn people(&self, world: &World, version: Version) -> Result<Vec<Person>> {
        let residents = match version {
            Version::Live => world.read::<Resident>(),
            Version::Audited => world.read_audited::<Resident>(),
        }?;
        RegisteredPerson::read(&residents)
            .iter()
            .map(|person| person.person(&world.metadata.actors))
            .collect()
    }

    pub fn observation_totals(&self, world: &World) -> CubeTensor {
        self.count(world, world)
    }

    fn count(&self, world: &World, stage: &CoreWorld) -> CubeTensor {
        let count = stage
            .play()
            .tune(self.parameters(&world.config().legislation));
        match self.model {
            PopulationModel::Cohorts => count.run(count_cohorts),
            PopulationModel::Individuals => count.run(count_residents),
        }
        .sheet::<Census>()
    }

    pub fn observation(&self, residents: usize, totals: &[u32]) -> Result<PopulationObservation> {
        let births = match self.model {
            PopulationModel::Cohorts => Births::Recorded,
            PopulationModel::Individuals => {
                Births::Registered(residents as u64 - self.initial_population)
            }
        };
        census::observation(totals, self.initial_population, births)
    }
}

impl Populace {
    pub fn settle(self, world: &mut CoreWorld) -> DemographyRuntime {
        world.keep(self.residents);
        let Policy { ages, trades, .. } = self.runtime.policy.clone();
        world.adopt([self.residences, ages, trades]);
        self.runtime
    }

    fn tables(&self) -> [TableStore; 2] {
        [self.residents.clone(), self.residences.clone()]
    }

    #[cfg(any(test, feature = "testing"))]
    pub fn people(&self, device: &Device, actors: &ActorRows) -> Result<Vec<Person>> {
        let residents = ResidentMirror::from(self.residents.download(device)?);
        RegisteredPerson::read(&residents)
            .iter()
            .map(|person| person.person(actors))
            .collect()
    }

    fn rehoused(&self, device: &Device, residents: &TableStore, members: Vec<u32>) -> Self {
        Self {
            residents: sort_rows(device, residents, resident::household::ID, members.len()),
            residences: settled(device, &members),
            runtime: DemographyRuntime {
                members,
                ..self.runtime.clone()
            },
        }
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

    pub fn observe(&self, world: &World) -> Result<PopulationObservation> {
        let totals = self.runtime.count(world, &world.beside(self.tables()));
        self.runtime
            .observation(self.residents.rows, &world.device.read(&totals)?)
    }

    pub fn remap_workers_from(&self, world: &World, previous: &Self) {
        if !same_buffer(&self.residents.buffer, &previous.residents.buffer) {
            let parameters = self.runtime.parameters(&world.config().legislation);
            let workers = world
                .beside(previous.tables())
                .play()
                .run(name_workers)
                .list::<Employees>();
            world
                .beside(self.tables())
                .play()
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
        let held = &self.runtime.members;
        self.admit(device, self.residents.rows + newborns.len(), held.len())?;
        let members = newborns.iter().fold(held.clone(), |mut members, newborn| {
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
        let grown = self.rehoused(device, &joined, members);
        device.admit("person registry allocation", 0)?;
        Ok(grown)
    }

    pub fn with_firms(mut self, device: &Device, count: usize) -> Self {
        self.runtime.members.resize(count, 0);
        self.residences = resize_rows(device, &self.residences, count);
        self
    }

    pub fn form_households(
        self,
        world: &CoreWorld,
        formations: &[HouseholdFormation],
        actors: usize,
    ) -> Result<Self> {
        match (formations, self.runtime.model) {
            ([], _) | (_, PopulationModel::Cohorts) => Ok(self.with_firms(&world.device, actors)),
            (_, PopulationModel::Individuals) => {
                self.form_individual_households(world, formations, actors)
            }
        }
    }

    fn form_individual_households(
        &self,
        world: &CoreWorld,
        formations: &[HouseholdFormation],
        actors: usize,
    ) -> Result<Self> {
        let device = &world.device;
        self.admit(device, self.residents.rows, actors)?;
        let mut resized = self.runtime.members.clone();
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
            device,
            formations,
            |departures, row, formation| {
                departures.set_parent(row, formation.parent as u32);
                departures.set_household(row, formation.household as u32);
                departures.set_person(row, formation.person.0);
            },
        );
        let moved = self.residents.duplicate(device);
        let departed = world
            .beside([moved.clone(), self.residences.clone(), departures])
            .play()
            .run(leave_home)
            .sheet::<Departed>();
        match decode(&device.read(&departed)?) == [formations.len() as u64] {
            true => Ok(self.rehoused(device, &moved, members)),
            false => Err(anyhow::anyhow!(
                "household formation requires a living household member"
            )),
        }
    }
}
