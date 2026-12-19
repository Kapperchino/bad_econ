use bad_econ_core::system::dispatch;
use bad_econ_economy::buffers::DeviceEconomy;
use bad_econ_economy::configuration::{Configuration, PropertyModel};
use bad_econ_economy::shape::{LedgerShape, StoredShape};
use bad_econ_economy::world::World;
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
mod views;
use anyhow::{Context, Result};
use bad_econ_compute::{
    Device,
    storage::{layout::NO_ACTOR, tiles::Words, words::*},
    system::{AsBufferArg, Tiling},
};
use bad_econ_domain::{ActorRows, Economy, Field, Identity, Position, Scenario, State};
use bad_econ_economy::layout::{ActorLayout as A, ActorMetadataRows};
pub(crate) use bad_econ_economy::registry::{records, request};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use records::PendingRecord;
use request::{KernelRequest, Request, RequestKind};
use settlement::SettlementBatch;
use std::collections::BTreeMap;
use systems::*;
use views::{ActorColumns, StateWords};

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
pub(crate) enum CapacityUpdate {
    Patch,
    Rebuild,
}

#[derive(Clone, Copy)]
pub(crate) enum RegistryTransition {
    Unchanged,
    Capacity(CapacityUpdate),
    Migration,
}

pub(super) struct RegistryBuffers {
    pub actors: CubeTensor,
    pub spatial: CubeTensor,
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
        additions: usize,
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
                    actors: (arriving || expanding)
                        .then(|| metadata.actors.clone_for_growth(additions)),
                    capacity: CapacityUpdate::Patch,
                };
                let planned = requests.iter().try_fold(initial, |planned, record| {
                    planned.apply(record, metadata, migrations)
                })?;
                Ok(Self {
                    transition: match (arriving, expanding) {
                        (true, _) => RegistryTransition::Migration,
                        (_, true) => RegistryTransition::Capacity(planned.capacity),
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

    fn buffers(&self, world: &World, requests: &CubeTensor) -> Result<RegistryBuffers> {
        let rows = match self.transition {
            RegistryTransition::Capacity(CapacityUpdate::Rebuild)
            | RegistryTransition::Migration => {
                self.actors.as_ref().context("missing changed actor rows")?
            }
            _ => self.actors.as_ref().unwrap_or(&world.metadata.actors),
        };
        Ok(RegistryBuffers {
            spatial: match self.transition {
                RegistryTransition::Migration => self.migrate_spatial(world, rows),
                _ => world.economy.spatial.clone(),
            },
            actors: self.patch_actors(world, &world.economy.actors, rows, requests),
        })
    }

    fn patch_actors(
        &self,
        world: &World,
        buffer: &CubeTensor,
        rows: &ActorRows,
        requests: &CubeTensor,
    ) -> CubeTensor {
        let World {
            device, scenario, ..
        } = world;
        match self.transition {
            RegistryTransition::Unchanged => buffer.clone(),
            RegistryTransition::Capacity(CapacityUpdate::Patch) => {
                patch_capacity(device, buffer, requests)
            }
            RegistryTransition::Capacity(CapacityUpdate::Rebuild)
            | RegistryTransition::Migration => metadata::patch_actors(
                device,
                scenario,
                buffer,
                rows,
                self.changes.iter().map(|record| record.actor as usize),
            ),
        }
    }

    fn migrate_spatial(&self, world: &World, current: &ActorRows) -> CubeTensor {
        spatial::migrate(
            &world.device,
            &world.scenario,
            spatial::SpatialMigration {
                spatial: &world.economy.spatial,
                actors: &world.economy.actors,
                previous: &world.metadata.actors,
                current,
                arrivals: &self.arrivals().collect::<Vec<_>>(),
            },
        )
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
    capacity: CapacityUpdate,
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
                self.capacity = match actor.capacity {
                    0 => CapacityUpdate::Rebuild,
                    _ => self.capacity,
                };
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum LandReset {
    Cleared,
    Kept,
}

impl LandReset {
    fn new(config: &Configuration) -> Self {
        match (config.property, config.economy) {
            (PropertyModel::Regional, _) | (_, Economy::Industrial) => Self::Cleared,
            _ => Self::Kept,
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct Relocation {
    actors: u32,
    state_stride: u32,
    actor_stride: u32,
    shipment_speed: u32,
    day: u32,
    #[cube(comptime)]
    land: LandReset,
}

impl Relocation {
    fn of(gpu: &DeviceEconomy<'_>, day: u32) -> RelocationLaunch {
        RelocationLaunch {
            actors: gpu.config.actors,
            state_stride: gpu.config.state_stride,
            actor_stride: (gpu.actors.meta.num_elements() / A::WORDS) as u32,
            shipment_speed: gpu.config.shipment_speed,
            day,
            land: LandReset::new(gpu.config),
        }
    }
}

#[cube]
fn move_actor(
    state: &mut StateWords,
    actors: &ActorColumns,
    requests: &Words,
    actor: u32,
    relocation: &Relocation,
) {
    let request = KernelRequest::load(requests.get(actor));
    let destination = request.destination(relocation.actors);
    if destination != NO_ACTOR {
        let x = actors.x(actor);
        let y = actors.y(actor);
        let arrived = KernelRequest::load(requests.get(destination)).is(RequestKind::Arrive)
            && destination < actor;
        let dx = select(
            arrived,
            state.number(Field::MoveX, destination),
            actors.x(destination),
        );
        let dy = select(
            arrived,
            state.number(Field::MoveY, destination),
            actors.y(destination),
        );
        let distance = max(x, dx) - min(x, dx) + max(y, dy) - min(y, dy);
        let speed = relocation.shipment_speed;
        let duration = max(distance.div_ceil(speed), 1);
        state.set_number(Field::PreviousX, actor, x);
        state.set_number(Field::PreviousY, actor, y);
        state.set_number(Field::MoveX, actor, dx);
        state.set_number(Field::MoveY, actor, dy);
        state.set(
            Field::MoveDue,
            actor,
            plus(ticks(relocation.day, 0), ticks(duration, 0)).value,
        );
    }
    let settled = request.is(RequestKind::Arrive) || request.is(RequestKind::WageDependency);
    if settled {
        state.set(Field::MoveDue, actor, zero());
        state.set(Field::MoveTarget, actor, zero());
        match comptime!(relocation.land) {
            LandReset::Cleared => {
                state.set(Field::LandPlots, actor, zero());
                state.set(Field::CropWork, actor, zero());
            }
            LandReset::Kept => {}
        }
    }
}

pub(super) fn apply(
    gpu: DeviceEconomy<'_>,
    requests: &CubeTensor,
    scratch: &CubeTensor,
    control: &CubeTensor,
    day: u32,
) {
    let DeviceEconomy {
        device,
        state,
        actors,
        config,
    } = gpu;
    let tiling = || Tiling::over(requests.meta.num_elements(), device.workgroup());
    dispatch::<_, IncomingClearInput>(device, clear_incoming, tiling(), || {
        IncomingClearInputLaunch {
            incoming: scratch.buffer_arg(),
            actors: config.actors,
        }
    });
    dispatch::<_, IncomingCountInput>(device, count_incoming, tiling(), || {
        IncomingCountInputLaunch {
            requests: requests.buffer_arg(),
            incoming: scratch.buffer_arg(),
            actors: config.actors,
        }
    });
    dispatch::<_, TransitionInput>(device, apply_transitions, tiling(), || {
        TransitionInputLaunch {
            state: state.buffer_arg(),
            actors: actors.buffer_arg(),
            requests: requests.buffer_arg(),
            incoming: scratch.buffer_arg(),
            control: control.buffer_arg(),
            relocation: Relocation::of(&gpu, day),
        }
    });
}

fn patch_capacity(device: &Device, actors: &CubeTensor, requests: &CubeTensor) -> CubeTensor {
    let words = actors.meta.num_elements();
    let count = requests.meta.num_elements();
    let output = device.empty(words);
    dispatch::<_, CapacityInput>(
        device,
        patch_capacities,
        Tiling::over(words, device.workgroup()),
        || CapacityInputLaunch {
            actors: actors.buffer_arg(),
            requests: requests.buffer_arg(),
            output: output.buffer_arg(),
            words: words as u32,
            count: count as u32,
        },
    );
    output
}

pub(super) fn extend_actors(
    device: &Device,
    actors: &CubeTensor,
    additions: &ActorMetadataRows,
) -> CubeTensor {
    let additions = device.tensor(&additions.words());
    let before = actors.meta.num_elements();
    let added = additions.meta.num_elements();
    let words = before + added;
    let output = device.empty(words);
    dispatch::<_, ActorGrowthInput>(
        device,
        append_actors,
        Tiling::over(words, device.workgroup()),
        || ActorGrowthInputLaunch {
            actors: actors.buffer_arg(),
            additions: additions.buffer_arg(),
            output: output.buffer_arg(),
            words: words as u32,
            before: (before / A::WORDS) as u32,
            added: (added / A::WORDS) as u32,
        },
    );
    output
}
