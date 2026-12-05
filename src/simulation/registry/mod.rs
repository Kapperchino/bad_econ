use crate::simulation::DeviceEconomy;
use crate::simulation::economy::configuration::{Configuration, Feature};
mod commit;
pub(super) mod entries;
mod growth;
pub(super) mod metadata;
pub(super) mod records;
pub(super) mod request;
pub(super) mod settlement;
pub(super) mod spatial;
mod staging;
mod systems;
mod transitions;
mod views;
use super::{
    Device,
    pass::GpuPass,
    storage::{layout::ActorLayout as A, tiles::Words, words::*},
    system::{System, Tiling},
};
use crate::domain::{ActorRows, Economy, Field, Position, Scenario, State};
use anyhow::{Context, Result};
use burn_wgpu::CubeTensor;
pub(super) use commit::RegistryAudit;
#[cfg(test)]
pub(super) use commit::RegistryExecution;
use cubecl::prelude::*;
use records::PendingRecord;
use request::{KernelRequest, RequestKind};
use std::collections::BTreeMap;
use systems::*;
use views::{ActorColumns, ITEM, StateWords, WORD};

pub(super) const MOVING_COST: u32 = 100;

#[derive(Clone, Default)]
pub(super) struct MigrationRegistry {
    destinations: BTreeMap<usize, Position>,
    children: BTreeMap<u64, Vec<usize>>,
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
                        .entry(state.get(Field::ParentHousehold, actor))
                        .or_default()
                        .push(actor);
                    children
                }),
        }
    }

    pub fn extend_households(
        &mut self,
        actors: &ActorRows,
        formations: &[super::enterprise::HouseholdFormation],
    ) {
        for formation in formations {
            self.children
                .entry(actors.at(formation.parent).identity)
                .or_default()
                .push(formation.household);
        }
    }

    pub fn children(&self, household: u64) -> impl Iterator<Item = usize> + '_ {
        self.children.get(&household).into_iter().flatten().copied()
    }
}

#[derive(Clone, Copy)]
pub(super) enum CapacityUpdate {
    Patch,
    Rebuild,
}

#[derive(Clone, Copy)]
pub(super) enum RegistryTransition {
    Unchanged,
    Capacity(CapacityUpdate),
    Migration,
}

pub(super) struct RegistryBuffers {
    pub actors: CubeTensor,
    pub spatial: CubeTensor,
}

pub(super) struct RegistryPlan {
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
    ) -> Result<Option<Self>> {
        Self::with_growth(scenario, metadata, migrations, requests, 0)
    }

    fn with_growth(
        scenario: &Scenario,
        metadata: &State,
        migrations: &MigrationRegistry,
        requests: &[PendingRecord],
        additions: usize,
    ) -> Result<Option<Self>> {
        let supported = requests.iter().all(|record| match record.request.kind() {
            Some(RequestKind::Produce) => record.request.is_none(),
            Some(RequestKind::Move | RequestKind::Arrive | RequestKind::WageDependency) => true,
            Some(
                RequestKind::Close
                | RequestKind::Estate
                | RequestKind::Invest
                | RequestKind::Purchase,
            ) => scenario.config().finance.is_none(),
            Some(RequestKind::Expand) => record.request.payload() > 0,
            _ => false,
        });
        supported
            .then(|| -> Result<Self> {
                let initial = PlannedRegistry {
                    migrations: migrations.clone(),
                    actors: requests
                        .iter()
                        .any(|record| {
                            matches!(
                                record.request.kind(),
                                Some(RequestKind::Arrive | RequestKind::Expand)
                            )
                        })
                        .then(|| metadata.actors.clone_for_growth(additions)),
                    capacity: CapacityUpdate::Patch,
                };
                let planned = requests.iter().try_fold(initial, |planned, record| {
                    planned.apply(record, metadata, migrations)
                })?;
                let transition = match (
                    requests
                        .iter()
                        .any(|record| record.request.is(RequestKind::Arrive)),
                    requests
                        .iter()
                        .any(|record| record.request.is(RequestKind::Expand)),
                ) {
                    (true, _) => RegistryTransition::Migration,
                    (_, true) => RegistryTransition::Capacity(planned.capacity),
                    _ => RegistryTransition::Unchanged,
                };
                Ok(Self {
                    transition,
                    actors: planned.actors,
                    changes: requests
                        .iter()
                        .copied()
                        .filter(|record| {
                            matches!(
                                record.request.kind(),
                                Some(
                                    RequestKind::Arrive
                                        | RequestKind::Expand
                                        | RequestKind::WageDependency
                                )
                            )
                        })
                        .collect(),
                    migrations: planned.migrations,
                })
            })
            .transpose()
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
    }
}

struct PlannedRegistry {
    migrations: MigrationRegistry,
    actors: Option<ActorRows>,
    capacity: CapacityUpdate,
}

impl PlannedRegistry {
    fn apply(
        mut self,
        record: &PendingRecord,
        metadata: &State,
        migrations: &MigrationRegistry,
    ) -> Result<Self> {
        let index = record.actor as usize;
        match record.request.kind() {
            Some(RequestKind::Move) => {
                let position = self
                    .actors
                    .as_ref()
                    .unwrap_or(&metadata.actors)
                    .get(record.request.target())
                    .context("unknown moving destination")?
                    .position;
                self.migrations.destinations.insert(index, position);
            }
            Some(RequestKind::Arrive) => {
                let position = *migrations
                    .destinations
                    .get(&index)
                    .context("missing migration in progress")?;
                let rows = self.actors.as_mut().context("missing arrival registry")?;
                let mut actor = rows.at(index);
                actor.position = position;
                rows.set(index, actor);
                self.migrations.destinations.remove(&index);
            }
            Some(RequestKind::Expand) => {
                let rows = self.actors.as_mut().context("missing capacity registry")?;
                let mut actor = rows.at(index);
                self.capacity = match actor.capacity {
                    0 => CapacityUpdate::Rebuild,
                    _ => self.capacity,
                };
                actor.capacity = actor
                    .capacity
                    .checked_add(record.request.payload())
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
        match (config.property_mode, config.economy) {
            (Feature::Enabled, _) | (_, Economy::Industrial) => Self::Cleared,
            _ => Self::Kept,
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct Relocation {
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
            state_stride: gpu.config.state_stride,
            actor_stride: (gpu.actors.meta.num_elements() / A::WORDS) as u32,
            shipment_speed: gpu.config.shipment_speed,
            day,
            land: LandReset::new(gpu.config),
        }
    }
}

#[allow(
    clippy::manual_div_ceil,
    reason = "CubeCL lowers explicit integer division"
)]
#[cube]
fn move_actor(
    state: &mut StateWords,
    actors: &ActorColumns,
    requests: &Words,
    actor: u32,
    relocation: &Relocation,
) {
    let request = KernelRequest::load(requests.get(actor));
    if request.is(RequestKind::Move) {
        let destination = request.target();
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
        let duration = max((distance + speed - 1) / speed, 1);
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

pub(super) fn apply(gpu: DeviceEconomy<'_>, requests: &CubeTensor, scratch: &CubeTensor, day: u32) {
    let DeviceEconomy {
        device,
        state,
        actors,
        config,
    } = gpu;
    let elements = requests.meta.num_elements();
    let scratch_words = scratch.meta.num_elements();
    let tiling = || Tiling::over(ITEM, elements, device.workgroup);
    IncomingClearing::launch_tiled(device, tiling().axis(WORD, scratch_words), |binder| {
        IncomingClearInputLaunch {
            incoming: binder.bind(scratch, &[WORD], &[scratch_words]),
            actors: config.actors,
        }
    });
    IncomingCounting::launch_tiled(
        device,
        tiling().axis(WORD, scratch_words.max(elements)),
        |binder| IncomingCountInputLaunch {
            requests: binder.bind(requests, &[WORD], &[elements]),
            incoming: binder.accumulate(scratch, &[WORD], &[scratch_words]),
            actors: config.actors,
        },
    );
    let state_words = state.meta.num_elements();
    let actor_words = actors.meta.num_elements();
    RegistryTransitions::launch_tiled(
        device,
        tiling().axis(
            WORD,
            state_words
                .max(actor_words)
                .max(elements)
                .max(scratch_words),
        ),
        |binder| TransitionInputLaunch {
            state: binder.bind(state, &[WORD], &[state_words]),
            actors: binder.bind(actors, &[WORD], &[actor_words]),
            requests: binder.bind(requests, &[WORD], &[elements]),
            incoming: binder.bind(scratch, &[WORD], &[scratch_words]),
            relocation: Relocation::of(&gpu, day),
            count: config.actors,
        },
    );
}

pub(super) fn patch_capacity(
    device: &Device,
    actors: &CubeTensor,
    requests: &CubeTensor,
) -> CubeTensor {
    let words = actors.meta.num_elements();
    let count = requests.meta.num_elements();
    let output = device.empty(words);
    CapacityPatching::launch_tiled(
        device,
        Tiling::over(ITEM, words, device.workgroup).axis(WORD, count),
        |binder| CapacityInputLaunch {
            actors: binder.bind(actors, &[ITEM], &[words]),
            requests: binder.bind(requests, &[WORD], &[count]),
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
    additions: &super::storage::layout::ActorMetadataRows,
) -> CubeTensor {
    let additions = device.tensor(&additions.words());
    let before = actors.meta.num_elements();
    let added = additions.meta.num_elements();
    let words = before + added;
    let output = device.empty(words);
    ActorGrowth::launch_tiled(
        device,
        Tiling::over(ITEM, words, device.workgroup).axis(WORD, before.max(added)),
        |binder| ActorGrowthInputLaunch {
            actors: binder.bind(actors, &[WORD], &[before]),
            additions: binder.bind(&additions, &[WORD], &[added]),
            output: binder.bind(&output, &[ITEM], &[words]),
            words: words as u32,
            before: (before / A::WORDS) as u32,
            added: (added / A::WORDS) as u32,
        },
    );
    output
}
