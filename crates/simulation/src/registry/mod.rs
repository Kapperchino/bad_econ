pub(super) mod commit;
pub(super) mod entries;
pub(super) mod growth;
mod review;
mod rows;
pub(super) mod settlement;
mod staging;
pub(crate) use staging::accounts;
mod systems;
#[cfg(test)]
pub(crate) mod tests;
pub(super) mod transitions;
use anyhow::{Context, Result};
use bad_econ_compute::{Device, threads::hurried};
use bad_econ_core::{
    operator::{RowChanges, RowRevision},
    stream::StreamStore,
    table::ColumnMarker,
    world::TableStore,
};
use bad_econ_domain::{
    ActorRows, ColumnIndex, Field, Identity, Position, Scenario, State, StateValues,
    company::Company, enterprise::Ownership,
};
pub(crate) use bad_econ_economy::registry::{records, request};
use bad_econ_economy::world::World;
use bad_econ_enterprise::{companies, management, ownership};
use bad_econ_world::{
    profiles::ProfileSource,
    tables::{ProfileMirror, profile},
};
use growth::joined;
use records::{PendingRecord, Petitions};
use request::{Request, RequestKind};
use settlement::SettlementBatch;
use std::collections::BTreeMap;
use systems::{apply_petitions, count_arrivals};

#[derive(Clone, Copy)]
pub(crate) struct RegistrySource<'a> {
    pub world: &'a World,
    pub metadata: &'a State,
}

impl<'a> RegistrySource<'a> {
    pub fn of(world: &'a World) -> Self {
        Self {
            world,
            metadata: &world.metadata,
        }
    }

    fn profiles<'b>(&self, actors: &'b ActorRows) -> ProfileSource<'b>
    where
        'a: 'b,
    {
        ProfileSource {
            scenario: &self.world.scenario,
            actors,
        }
    }

    fn revision<'b>(
        &self,
        profiles: &'b TableStore,
        changes: ProfileChanges<'_>,
    ) -> RowRevision<'b> {
        let ProfileChanges {
            previous,
            current,
            rows,
        } = changes;
        let (firms, households) = rows.into_iter().partition(|&row| current.is_firm(row));
        RowChanges {
            table: profiles,
            rows: current.len(),
            changed: firms,
        }
        .revision::<ProfileMirror>(
            |profiles, rows| self.profiles(previous).place(profiles, rows),
            |profiles, rows| self.profiles(current).describe(profiles, rows),
        )
        .adjusting::<ProfileMirror>(
            &[profile::x::ID, profile::y::ID],
            households,
            |profiles, rows| self.profiles(current).relocate(profiles, rows),
        )
    }
}

pub(crate) fn holdings(
    device: &Device,
    actors: &ActorRows,
    sites: &[Company],
    issued: &[Ownership],
) -> Result<Vec<TableStore>> {
    std::thread::scope(|scope| {
        let shares = scope.spawn(hurried(|| {
            ownership::shares(device, actors.identities(), issued)
        }));
        let roster = companies::roster(device, actors, sites);
        let holdings = management::holdings(device, actors);
        let shares = joined(shares)?;
        Ok(roster.into_iter().chain(holdings).chain([shares]).collect())
    })
}

struct ProfileChanges<'a> {
    previous: &'a ActorRows,
    current: &'a ActorRows,
    rows: Vec<usize>,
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
    reused: Vec<usize>,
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
        Self::of(state.actors.len(), |field, actor| state.get(field, actor))
    }

    pub fn read(world: &World) -> Result<Self> {
        let rows = 0..world.metadata.actors.len();
        let fields = [
            Field::MoveDue,
            Field::MoveX,
            Field::MoveY,
            Field::ParentHousehold,
        ];
        let columns = world.read_columns(&fields.map(ColumnIndex::from), rows.clone())?;
        let value = |field, actor: usize| {
            let mut read = fields.iter().zip(&columns);
            let column = read.find(|(read, _)| **read == field);
            column.map_or(0, |(_, values)| values[actor])
        };
        Ok(Self::of(rows.len(), value))
    }

    fn of(actors: usize, value: impl Fn(Field, usize) -> u64) -> Self {
        Self {
            destinations: (0..actors)
                .map(|actor| {
                    (value(Field::MoveDue, actor) > 0).then(|| Position {
                        x: value(Field::MoveX, actor) as u32,
                        y: value(Field::MoveY, actor) as u32,
                    })
                })
                .collect(),
            children: (0..actors)
                .filter(|&actor| value(Field::ParentHousehold, actor) > 0)
                .fold(BTreeMap::new(), |mut children, actor| {
                    children
                        .entry(Identity(value(Field::ParentHousehold, actor)))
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
        if !changes.reused.is_empty() {
            let reused = changes
                .reused
                .into_iter()
                .collect::<std::collections::BTreeSet<_>>();
            self.children.retain(|_, rows| {
                rows.retain(|row| !reused.contains(row));
                !rows.is_empty()
            });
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

pub(crate) struct RegistryPlan {
    pub transition: RegistryTransition,
    pub actors: Option<ActorRows>,
    pub changes: Vec<PendingRecord>,
    pub migrations: MigrationChanges,
}
impl RegistryPlan {
    pub fn new(
        scenario: &Scenario,
        metadata: &State,
        migrations: &MigrationRegistry,
        requests: &[PendingRecord],
        rows: impl FnOnce() -> ActorRows,
    ) -> Result<Option<Self>> {
        let requested = |kind: RequestKind| requests.iter().any(|record| record.request.is(kind));
        let arriving = requested(RequestKind::Arrive)
            || requested(RequestKind::Part)
            || requested(RequestKind::Rehouse);
        let resizing = [RequestKind::Expand, RequestKind::Shrink, RequestKind::Join]
            .into_iter()
            .any(requested);
        let supported = requests.iter().all(|record| match record.request.decode() {
            Request::None
            | Request::Move(_)
            | Request::Arrive
            | Request::WageDependency
            | Request::Part(_) => true,
            Request::Close
            | Request::Estate
            | Request::Invest(_)
            | Request::Purchase(_)
            | Request::Shrink(_)
            | Request::Join(_) => scenario.config().finance.is_none(),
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
                    actors: (arriving || resizing).then(rows),
                };
                let planned = requests.iter().try_fold(initial, |planned, record| {
                    planned.apply(record, metadata, migrations)
                })?;
                Ok(Self {
                    transition: match (arriving, resizing) {
                        (true, _) => RegistryTransition::Migration,
                        (_, true) => RegistryTransition::Capacity,
                        _ => RegistryTransition::Unchanged,
                    },
                    actors: planned.actors,
                    changes: requests
                        .iter()
                        .copied()
                        .filter(|record| {
                            matches!(
                                record.request.decode(),
                                Request::Arrive
                                    | Request::Part(_)
                                    | Request::Expand(_)
                                    | Request::Shrink(_)
                                    | Request::Join(_)
                            )
                        })
                        .collect(),
                    migrations: planned.migrations,
                })
            })
            .transpose()
    }

    fn arrivals(&self) -> impl Iterator<Item = usize> + '_ {
        self.changes
            .iter()
            .filter(|record| matches!(record.request.decode(), Request::Arrive | Request::Part(_)))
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

    fn changed_rows(&self) -> impl Iterator<Item = usize> + '_ {
        self.changes
            .iter()
            .map(|record| match record.request.decode() {
                Request::Join(firm) => firm,
                _ => record.actor as usize,
            })
    }

    fn revision<'a>(
        &self,
        source: RegistrySource<'a>,
        profiles: &'a TableStore,
    ) -> Option<RowRevision<'a>> {
        self.actors.as_ref().map(|current| {
            source.revision(
                profiles,
                ProfileChanges {
                    previous: &source.metadata.actors,
                    current,
                    rows: self.changed_rows().collect(),
                },
            )
        })
    }
}

pub(super) fn with_actors(metadata: &State, actors: ActorRows) -> State {
    State {
        ownership: metadata.ownership.clone(),
        companies: metadata.companies.clone(),
        commercial_history: metadata.commercial_history.clone(),
        chapters: metadata.chapters.clone(),
        purses: metadata.purses.clone(),
        crews: metadata.crews.clone(),
        people: metadata.people.clone(),
        research: metadata.research.clone(),
        ground: metadata.ground.clone(),
        news: metadata.news.clone(),
        ..staged_state(metadata, actors, metadata.values.clone())
    }
}

fn staged_state(metadata: &State, actors: ActorRows, values: StateValues) -> State {
    State {
        day: metadata.day,
        actors,
        values,
        ownership: Vec::new(),
        companies: Vec::new(),
        commercial_history: Vec::new(),
        chapters: Vec::new(),
        purses: Vec::new(),
        crews: Vec::new(),
        next_identity: metadata.next_identity,
        initial_cash: metadata.initial_cash,
        initial_goods: metadata.initial_goods,
        initial_population: metadata.initial_population,
        people: Vec::new(),
        research: None,
        shop_discovery: metadata.shop_discovery,
        ground: Vec::new(),
        news: Vec::new(),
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
            Request::Part(group) => {
                let rows = self.actors.as_mut().context("missing group registry")?;
                let mut actor = rows.at(index);
                self.migrations.reused.push(index);
                if record.request.is(RequestKind::Rehouse) {
                    self.migrations.households.push(ChildHousehold {
                        parent: rows.at(group).identity,
                        household: index,
                    });
                }
                actor.position = rows.position(group);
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
            Request::Shrink(lost) => {
                let rows = self.actors.as_mut().context("missing capacity registry")?;
                let mut actor = rows.at(index);
                actor.capacity = actor
                    .capacity
                    .checked_sub(lost)
                    .context("closing firms employ more workers than their group")?;
                actor.establishments = actor.establishments.halved();
                rows.set(index, actor);
            }
            Request::Join(firm) => {
                let rows = self.actors.as_mut().context("missing capacity registry")?;
                let mut actor = rows.at(firm);
                actor.establishments = actor.establishments.joined();
                rows.set(firm, actor);
            }
            _ => (),
        }
        Ok(self)
    }
}

pub(super) fn apply(world: &World, petitions: StreamStore) {
    world
        .play()
        .hand_over::<Petitions>(petitions)
        .run(count_arrivals)
        .run(apply_petitions);
}
