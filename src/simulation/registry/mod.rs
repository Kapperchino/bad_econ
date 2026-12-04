use crate::simulation::DeviceEconomy;
use crate::simulation::economy::configuration::EconomyConfig;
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
use super::{
    Device,
    pass::GpuPass,
    storage::{
        layout::ActorLayout as A,
        state::{EconomyView, ReadLedger, ReadLedgerExpand},
        words::*,
    },
    system::{AsBufferArg, LaunchShape, System},
};
use crate::domain::{ActorRows, Field, Position, Scenario, State};
use anyhow::{Context, Result};
use burn_wgpu::CubeTensor;
pub(super) use commit::RegistryAudit;
#[cfg(test)]
pub(super) use commit::RegistryExecution;
use cubecl::{CubeDim, prelude::*};
use records::PendingRecord;
use request::{KernelRequest, RequestKind};
use std::collections::BTreeMap;
use systems::*;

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
        match supported {
            false => Ok(None),
            true => {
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
                Ok(Some(Self {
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
                }))
            }
        }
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
enum Stage {
    Clear,
    Count,
    Apply,
}

#[allow(
    clippy::manual_div_ceil,
    reason = "CubeCL lowers explicit integer division"
)]
#[cube]
fn transition(
    economy: &mut EconomyView<'_>,
    requests: &[u32],
    incoming: &[Atomic<u32>],
    day: u32,
    #[comptime] stage: Stage,
) {
    let config = economy.ledger.config;
    let actor = ABSOLUTE_POS as u32;
    let count = config.actors;
    if actor < count {
        let request = KernelRequest::load(requests[actor as usize]);
        let moving = request.is(RequestKind::Move);
        if comptime!(stage == Stage::Clear) {
            incoming[actor as usize].store(0);
        }
        if comptime!(stage == Stage::Count) && moving {
            incoming[request.target() as usize].fetch_add(1);
        }
        if comptime!(stage == Stage::Apply) {
            let received = times32(incoming[actor as usize].load(), MOVING_COST);
            let cash = economy.ledger.value(Field::Cash, actor);
            let available = plus(cash, received).value;
            let moving_cost = select(moving, ticks(MOVING_COST, 0), zero());
            economy
                .ledger
                .set(Field::Cash, actor, minus(available, moving_cost));
            move_actor(economy, requests, actor, day);
            if request.is(RequestKind::Expand) {
                economy.ledger.set(Field::PendingCapacity, actor, zero());
            }
        }
    }
}

#[cube]
fn move_actor(economy: &mut EconomyView<'_>, requests: &[u32], actor: u32, day: u32) {
    let request = KernelRequest::load(requests[actor as usize]);
    let config = economy.ledger.config;
    if request.is(RequestKind::Move) {
        let destination = request.target();
        let x = economy.actors.x(actor);
        let y = economy.actors.y(actor);
        let arrived = KernelRequest::load(requests[destination as usize]).is(RequestKind::Arrive)
            && destination < actor;
        let dx = select(
            arrived,
            economy.ledger.number(Field::MoveX, destination),
            economy.actors.x(destination),
        );
        let dy = select(
            arrived,
            economy.ledger.number(Field::MoveY, destination),
            economy.actors.y(destination),
        );
        let distance = max(x, dx) - min(x, dx) + max(y, dy) - min(y, dy);
        let speed = config.shipment_speed;
        let duration = max((distance + speed - 1) / speed, 1);
        economy.ledger.set_number(Field::PreviousX, actor, x);
        economy.ledger.set_number(Field::PreviousY, actor, y);
        economy.ledger.set_number(Field::MoveX, actor, dx);
        economy.ledger.set_number(Field::MoveY, actor, dy);
        economy.ledger.set(
            Field::MoveDue,
            actor,
            plus(ticks(day, 0), ticks(duration, 0)).value,
        );
    }
    let arriving = request.is(RequestKind::Arrive);
    let dependent = request.is(RequestKind::WageDependency);
    let settled = arriving || dependent;
    if settled {
        economy.ledger.set(Field::MoveDue, actor, zero());
        economy.ledger.set(Field::MoveTarget, actor, zero());
    }
    if settled
        && comptime!(
            config.property_mode == crate::simulation::economy::configuration::Feature::Enabled
                || config.economy == crate::domain::Economy::Industrial
        )
    {
        economy.ledger.set(Field::LandPlots, actor, zero());
        economy.ledger.set(Field::CropWork, actor, zero());
    }
}

pub(super) fn apply(
    DeviceEconomy {
        device,
        state,
        actors,
        config,
    }: DeviceEconomy<'_>,
    requests: &CubeTensor,
    scratch: &CubeTensor,
    day: u32,
) {
    let cube_count = device.count(requests.meta.num_elements());
    for stage in [Stage::Clear, Stage::Count, Stage::Apply] {
        RegistryTransitions::launch(
            device,
            LaunchShape::dispatched(device, cube_count.clone()),
            TransitionInputLaunch {
                state: state.buffer_arg(),
                actors: actors.buffer_arg(),
                config: config.launch(),
                requests: requests.buffer_arg(),
                incoming: scratch.buffer_arg(),
                day,
                stage,
            },
        );
    }
}

pub(super) fn patch_capacity(
    device: &Device,
    actors: &CubeTensor,
    requests: &CubeTensor,
) -> CubeTensor {
    let output = device.empty(actors.meta.num_elements());
    CapacityPatching::launch_elements(
        device,
        actors.meta.num_elements(),
        CapacityInputLaunch {
            actors: actors.buffer_arg(),
            requests: requests.buffer_arg(),
            output: output.buffer_arg(),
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
    let output = device.empty(actors.meta.num_elements() + additions.meta.num_elements());
    ActorGrowth::launch_elements(
        device,
        output.meta.num_elements(),
        ActorGrowthInputLaunch {
            actors: actors.buffer_arg(),
            additions: additions.into_buffer_arg(),
            output: output.buffer_arg(),
        },
    );
    output
}
