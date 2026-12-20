pub(super) mod commit;
pub(super) mod entries;
pub(super) mod growth;
pub(super) mod metadata;
pub(super) mod settlement;
pub(super) mod spatial;
mod staging;
mod systems;
#[cfg(test)]
mod tests;
pub(super) mod transitions;
use anyhow::{Context, Result};
use bad_econ_compute::{Device, parallel::columns::WordPatch};
use bad_econ_core::stream::StreamStore;
use bad_econ_domain::{ActorRows, Field, Identity, Position, Scenario, State};
pub(crate) use bad_econ_economy::registry::{records, request};
use bad_econ_economy::{shape::LedgerShape, world::World};
use bad_econ_enterprise::HouseholdIndex;
use bad_econ_world::host::{EconomyHost, LedgerTables};
use burn_wgpu::CubeTensor;
use metadata::ActorProfiles;
use records::{PendingRecord, Petitions};
use request::{Request, RequestKind};
use settlement::SettlementBatch;
use spatial::{SpatialChange, SpatialMigration};
use std::collections::BTreeMap;
use systems::{apply_petitions, count_arrivals};

#[derive(Clone, Copy)]
pub(crate) struct RegistrySource<'a> {
    pub device: &'a Device,
    pub scenario: &'a Scenario,
    pub metadata: &'a State,
    pub state: &'a CubeTensor,
    pub shape: LedgerShape,
}

impl<'a> RegistrySource<'a> {
    pub fn of(world: &'a World) -> Self {
        Self {
            device: &world.device,
            scenario: &world.scenario,
            metadata: &world.metadata,
            state: &world.economy.state,
            shape: world.economy.config.shape(),
        }
    }

    fn ledger(&self) -> LedgerTables {
        LedgerTables::of(self.state, self.shape, self.metadata.actors.len())
    }

    fn profiles(&self, words: &'a CubeTensor) -> ActorProfiles<'a> {
        ActorProfiles {
            device: self.device,
            scenario: self.scenario,
            words,
        }
    }
}

struct Departure {
    actor: usize,
    destination: Position,
}

struct ChildHousehold {
    parent: Identity,
    household: usize,
}

#[derive(Default)]
pub(crate) struct MigrationChanges {
    departures: Vec<Departure>,
    arrivals: Vec<usize>,
    households: Vec<ChildHousehold>,
}

impl MigrationChanges {
    pub fn extend_households(
        &mut self,
        actors: &ActorRows,
        formations: &[bad_econ_economy::registry::HouseholdFormation],
    ) {
        self.households
            .extend(formations.iter().map(|formation| ChildHousehold {
                parent: actors.at(formation.parent).identity,
                household: formation.household,
            }));
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct MigrationRegistry {
    destinations: Vec<Option<Position>>,
    children: BTreeMap<Identity, Vec<usize>>,
}
impl MigrationRegistry {
    pub fn new(state: &State) -> Self {
        Self {
            destinations: (0..state.actors.len())
                .map(|actor| {
                    (state.get(Field::MoveDue, actor) > 0).then(|| Position {
                        x: state.get(Field::MoveX, actor) as u32,
                        y: state.get(Field::MoveY, actor) as u32,
                    })
                })
                .collect(),
            children: (0..state.actors.len())
                .filter(|&actor| state.get(Field::ParentHousehold, actor) > 0)
                .fold(BTreeMap::new(), |mut children, actor| {
                    children
                        .entry(Identity(state.get(Field::ParentHousehold, actor)))
                        .or_default()
                        .push(actor);
                    children
                }),
        }
    }

    fn destination(&self, actor: usize) -> Option<Position> {
        self.destinations.get(actor).copied().flatten()
    }

    pub fn update(&mut self, actors: usize, changes: MigrationChanges) {
        self.destinations.resize(actors, None);
        for actor in changes.arrivals {
            self.destinations[actor] = None;
        }
        for Departure { actor, destination } in changes.departures {
            self.destinations[actor] = Some(destination);
        }
        for ChildHousehold { parent, household } in changes.households {
            self.children.entry(parent).or_default().push(household);
        }
    }

    pub fn children(&self, household: Identity) -> impl Iterator<Item = usize> + '_ {
        self.children.get(&household).into_iter().flatten().copied()
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Lineage<'a> {
    pub registry: &'a MigrationRegistry,
    pub changes: &'a MigrationChanges,
    pub neighbors: Option<&'a HouseholdIndex>,
}

impl<'a> Lineage<'a> {
    fn children(self, parent: Identity) -> impl Iterator<Item = usize> + 'a {
        self.registry.children(parent).chain(
            self.changes
                .households
                .iter()
                .filter(move |child| child.parent == parent)
                .map(|child| child.household),
        )
    }
}

#[derive(Clone, Copy)]
pub(crate) enum RegistryTransition {
    Unchanged,
    Capacity,
    Migration,
}

pub(super) struct RegistryBuffers {
    pub actors: CubeTensor,
    pub spatial: CubeTensor,
}

pub(super) struct PlannedBuffers {
    profiles: Option<Vec<WordPatch>>,
    spatial: Option<SpatialChange>,
}

impl PlannedBuffers {
    pub fn apply(self, world: &World) -> RegistryBuffers {
        RegistryBuffers {
            spatial: match self.spatial {
                Some(change) => change.apply(&world.device, &world.economy.spatial),
                None => world.economy.spatial.clone(),
            },
            actors: match self.profiles {
                Some(patches) => RegistrySource::of(world)
                    .profiles(&world.economy.actors)
                    .patched(&patches),
                None => world.economy.actors.clone(),
            },
        }
    }
}

pub(crate) struct RegistryPlan {
    pub transition: RegistryTransition,
    pub actors: Option<ActorRows>,
    pub changes: Vec<PendingRecord>,
    pub migrations: MigrationChanges,
    pub neighbors: Option<HouseholdIndex>,
}
impl RegistryPlan {
    pub fn knowing(self, neighbors: HouseholdIndex) -> Self {
        Self {
            neighbors: Some(neighbors),
            ..self
        }
    }

    #[cfg(test)]
    pub fn new(
        scenario: &Scenario,
        metadata: &State,
        migrations: &MigrationRegistry,
        requests: &[PendingRecord],
        additions: usize,
    ) -> Result<Option<Self>> {
        Self::over(scenario, metadata, migrations, requests, || {
            metadata.actors.clone_for_growth(additions)
        })
    }

    pub fn over(
        scenario: &Scenario,
        metadata: &State,
        migrations: &MigrationRegistry,
        requests: &[PendingRecord],
        rows: impl FnOnce() -> ActorRows,
    ) -> Result<Option<Self>> {
        let requested = |kind: RequestKind| requests.iter().any(|record| record.request.is(kind));
        let arriving = requested(RequestKind::Arrive);
        let expanding = requested(RequestKind::Expand);
        let supported = requests.iter().all(|record| match record.request.decode() {
            Request::None | Request::Move(_) | Request::Arrive | Request::WageDependency => true,
            Request::Close | Request::Estate | Request::Invest(_) | Request::Purchase(_) => {
                scenario.config().finance.is_none()
            }
            Request::Expand(capacity) => capacity > 0,
            Request::Produce(_)
            | Request::Household
            | Request::SourcedEntry(_)
            | Request::Malformed => false,
        });
        supported
            .then(|| -> Result<Self> {
                let initial = PlannedRegistry {
                    migrations: MigrationChanges::default(),
                    actors: (arriving || expanding).then(rows),
                };
                let planned = requests.iter().try_fold(initial, |planned, record| {
                    planned.apply(record, metadata, migrations)
                })?;
                Ok(Self {
                    transition: match (arriving, expanding) {
                        (true, _) => RegistryTransition::Migration,
                        (_, true) => RegistryTransition::Capacity,
                        _ => RegistryTransition::Unchanged,
                    },
                    actors: planned.actors,
                    changes: requests
                        .iter()
                        .copied()
                        .filter(|record| {
                            record.request.is(RequestKind::Arrive)
                                || record.request.is(RequestKind::Expand)
                        })
                        .collect(),
                    migrations: planned.migrations,
                    neighbors: None,
                })
            })
            .transpose()
    }

    fn arrivals(&self) -> impl Iterator<Item = usize> + '_ {
        self.changes
            .iter()
            .filter(|record| record.request.is(RequestKind::Arrive))
            .map(|record| record.actor as usize)
    }

    fn changed_rentals<'a>(
        &'a self,
        settlement: Option<&'a SettlementBatch>,
    ) -> impl Iterator<Item = usize> + 'a {
        self.arrivals().chain(
            settlement
                .into_iter()
                .flat_map(|batch| batch.owners.iter().map(|change| change.firm)),
        )
    }

    fn buffers(&self, source: RegistrySource<'_>, profiles: &CubeTensor) -> PlannedBuffers {
        let rows = self.actors.as_ref().unwrap_or(&source.metadata.actors);
        PlannedBuffers {
            spatial: match self.transition {
                RegistryTransition::Migration => Some(self.spatial_change(source, rows)),
                RegistryTransition::Unchanged | RegistryTransition::Capacity => None,
            },
            profiles: self.profile_patches(source, profiles, rows),
        }
    }

    fn profile_patches(
        &self,
        source: RegistrySource<'_>,
        profiles: &CubeTensor,
        rows: &ActorRows,
    ) -> Option<Vec<WordPatch>> {
        match self.transition {
            RegistryTransition::Unchanged => None,
            RegistryTransition::Capacity | RegistryTransition::Migration => {
                let changed = self.changes.iter().map(|record| record.actor as usize);
                Some(source.profiles(profiles).patches(rows, changed))
            }
        }
    }

    fn patch_actors(&self, world: &World, buffer: &CubeTensor, rows: &ActorRows) -> CubeTensor {
        let source = RegistrySource::of(world);
        match self.profile_patches(source, buffer, rows) {
            Some(patches) => source.profiles(buffer).patched(&patches),
            None => buffer.clone(),
        }
    }

    fn spatial_change(&self, source: RegistrySource<'_>, current: &ActorRows) -> SpatialChange {
        SpatialChange::of(
            source.scenario,
            SpatialMigration {
                previous: &source.metadata.actors,
                current,
                arrivals: &self.arrivals().collect::<Vec<_>>(),
            },
        )
    }

    fn migrate_spatial(&self, world: &World, current: &ActorRows) -> CubeTensor {
        self.spatial_change(RegistrySource::of(world), current)
            .apply(&world.device, &world.economy.spatial)
    }
}

fn staged_state(metadata: &State, actors: ActorRows, values: Vec<u64>) -> State {
    State {
        day: metadata.day,
        actors,
        values,
        ownership: Vec::new(),
        companies: Vec::new(),
        commercial_history: Vec::new(),
        next_identity: metadata.next_identity,
        initial_cash: metadata.initial_cash,
        initial_goods: metadata.initial_goods,
        initial_population: metadata.initial_population,
        people: Vec::new(),
        research: None,
        shop_discovery: metadata.shop_discovery,
        ground: Vec::new(),
        legislation: metadata.legislation,
        bill: metadata.bill,
    }
}

struct PlannedRegistry {
    migrations: MigrationChanges,
    actors: Option<ActorRows>,
}

impl PlannedRegistry {
    fn apply(
        mut self,
        record: &PendingRecord,
        metadata: &State,
        registry: &MigrationRegistry,
    ) -> Result<Self> {
        let index = record.actor as usize;
        match record.request.decode() {
            Request::Move(destination) => {
                let destination = self
                    .actors
                    .as_ref()
                    .unwrap_or(&metadata.actors)
                    .get(destination)
                    .context("unknown moving destination")?
                    .position;
                self.migrations.departures.push(Departure {
                    actor: index,
                    destination,
                });
            }
            Request::Arrive => {
                let position = registry
                    .destination(index)
                    .context("missing migration in progress")?;
                self.migrations.arrivals.push(index);
                let rows = self.actors.as_mut().context("missing arrival registry")?;
                let mut actor = rows.at(index);
                actor.position = position;
                rows.set(index, actor);
            }
            Request::Expand(capacity) => {
                let rows = self.actors.as_mut().context("missing capacity registry")?;
                let mut actor = rows.at(index);
                actor.capacity = actor
                    .capacity
                    .checked_add(capacity)
                    .context("firm capacity exhausted")?;
                rows.set(index, actor);
            }
            _ => (),
        }
        Ok(self)
    }
}

pub(super) fn apply(host: &EconomyHost<'_>, petitions: StreamStore) {
    host.play()
        .hand_over::<Petitions>(petitions)
        .run(count_arrivals)
        .run(apply_petitions);
}
