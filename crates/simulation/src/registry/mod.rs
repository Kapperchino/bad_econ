use bad_econ_compute::system::{ITEM, WORD};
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
    system::{AsBufferArg, Binder, Tiling},
};
use bad_econ_domain::{ActorRows, Economy, Field, Identity, Position, Scenario, State};
use bad_econ_economy::layout::{ActorLayout as A, ActorMetadataRows};
pub(crate) use bad_econ_economy::registry::{records, request};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use cubecl::tile::TileTensorLaunch;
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

#[derive(Clone, Default)]
pub(crate) struct MigrationRegistry {
    destinations: BTreeMap<usize, Position>,
    children: BTreeMap<Identity, Vec<usize>>,
}
impl MigrationRegistry {
    pub fn new(state: &State) -> Self {
        Self {
            destinations: (0..state.actors.len())
                .filter(|&actor| state.get(Field::MoveDue, actor) > 0)
                .map(|actor| {
                    (
                        actor,
                        Position {
                            x: state.get(Field::MoveX, actor) as u32,
                            y: state.get(Field::MoveY, actor) as u32,
                        },
                    )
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

    pub fn extend_households(
        &mut self,
        actors: &ActorRows,
        formations: &[bad_econ_economy::registry::HouseholdFormation],
    ) {
        for formation in formations {
            self.children
                .entry(actors.at(formation.parent).identity)
                .or_default()
                .push(formation.household);
        }
    }

    pub fn children(&self, household: Identity) -> impl Iterator<Item = usize> + '_ {
        self.children.get(&household).into_iter().flatten().copied()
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
    pub migrations: MigrationRegistry,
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
                    migrations: migrations.clone(),
                    actors: (arriving || expanding)
                        .then(|| metadata.actors.clone_for_growth(additions)),
                    capacity: CapacityUpdate::Patch,
                };
                let planned = requests
                    .iter()
                    .try_fold(initial, |planned, record| planned.apply(record, metadata))?;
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

    fn patch_actors(
        &self,
        world: &World,
        buffer: &CubeTensor,
        rows: &ActorRows,
        requests: &CubeTensor,
        settlement: Option<&SettlementBatch>,
    ) -> CubeTensor {
        let World {
            device, scenario, ..
        } = world;
        let patched = match self.transition {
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
        };
        match settlement.filter(|batch| !batch.owners.is_empty()) {
            Some(batch) => metadata::patch_actors(
                device,
                scenario,
                &patched,
                rows,
                batch.owners.iter().map(|change| change.firm),
            ),
            None => patched,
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
    migrations: MigrationRegistry,
    actors: Option<ActorRows>,
    capacity: CapacityUpdate,
}

impl PlannedRegistry {
    fn apply(mut self, record: &PendingRecord, metadata: &State) -> Result<Self> {
        let index = record.actor as usize;
        match record.request.decode() {
            Request::Move(destination) => {
                let position = self
                    .actors
                    .as_ref()
                    .unwrap_or(&metadata.actors)
                    .get(destination)
                    .context("unknown moving destination")?
                    .position;
                self.migrations.destinations.insert(index, position);
            }
            Request::Arrive => {
                let position = self
                    .migrations
                    .destinations
                    .remove(&index)
                    .context("missing migration in progress")?;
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

fn bind_words(binder: &Binder<'_>, tensor: &CubeTensor) -> TileTensorLaunch {
    binder.bind(tensor, &[WORD], &[tensor.meta.num_elements()])
}

fn over_words<const N: usize>(tiling: Tiling, tensors: [&CubeTensor; N]) -> Tiling {
    tiling.axis(
        WORD,
        tensors
            .into_iter()
            .map(|tensor| tensor.meta.num_elements())
            .fold(0, usize::max),
    )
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
    let tiling = || Tiling::over(ITEM, requests.meta.num_elements(), device.workgroup());
    dispatch::<_, IncomingClearInput>(
        device,
        clear_incoming,
        over_words(tiling(), [scratch]),
        |binder| IncomingClearInputLaunch {
            incoming: bind_words(binder, scratch),
            actors: config.actors,
        },
    );
    dispatch::<_, IncomingCountInput>(
        device,
        count_incoming,
        over_words(tiling(), [scratch, requests]),
        |binder| IncomingCountInputLaunch {
            requests: bind_words(binder, requests),
            incoming: binder.accumulate(scratch, &[WORD], &[scratch.meta.num_elements()]),
            actors: config.actors,
        },
    );
    dispatch::<_, TransitionInput>(
        device,
        apply_transitions,
        over_words(tiling(), [state, actors, requests, scratch]),
        |binder| TransitionInputLaunch {
            state: bind_words(binder, state),
            actors: bind_words(binder, actors),
            requests: bind_words(binder, requests),
            incoming: bind_words(binder, scratch),
            control: control.buffer_arg(),
            relocation: Relocation::of(&gpu, day),
        },
    );
}

fn patch_capacity(device: &Device, actors: &CubeTensor, requests: &CubeTensor) -> CubeTensor {
    let words = actors.meta.num_elements();
    let count = requests.meta.num_elements();
    let output = device.empty(words);
    dispatch::<_, CapacityInput>(
        device,
        patch_capacities,
        over_words(Tiling::over(ITEM, words, device.workgroup()), [requests]),
        |binder| CapacityInputLaunch {
            actors: binder.bind(actors, &[ITEM], &[words]),
            requests: bind_words(binder, requests),
            output: binder.bind(&output, &[ITEM], &[words]),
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
        over_words(
            Tiling::over(ITEM, words, device.workgroup()),
            [actors, &additions],
        ),
        |binder| ActorGrowthInputLaunch {
            actors: bind_words(binder, actors),
            additions: bind_words(binder, &additions),
            output: binder.bind(&output, &[ITEM], &[words]),
            words: words as u32,
            before: (before / A::WORDS) as u32,
            added: (added / A::WORDS) as u32,
        },
    );
    output
}
