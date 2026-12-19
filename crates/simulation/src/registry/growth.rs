use super::commit::{
    apply_records, grow_births, identity_after_births, newborn_count, ring_validation,
};
use super::entries::{EntryBatch, EntryGrowth, registry_stride};
use super::{
    Lineage, MigrationRegistry, RegistrySource, RegistryTransition, extend_actors,
    records::{PendingRecord, upload_requests},
    settlement::SettlementBatch,
    spatial,
    staging::LivingRows,
};
use crate::{Simulation, Subsystems, World};
use anyhow::Result;
use bad_econ_compute::{Device, gpu::snapshot::SnapshotCopy, storage::layout::WORD_BYTES};
use bad_econ_domain::{ActorRows, Scenario, State};
use bad_econ_economy::{
    accounting::audit::{AuditBuffers, ObservationBuffers},
    buffers::{DeviceEconomy, EconomyTensors},
    layout::ActorMetadataRows,
    recovery::Recovery,
    registry::records::RecordBuffers,
    runtime::EconomyRuntime,
};
use bad_econ_enterprise::{
    companies::CompanyRoster, management::EnterpriseManagement, ownership::OwnershipRuntime,
    runtime::EnterpriseRuntime,
};
use std::cmp::Ordering;

const ACTOR_GROWTH_BYTES: u64 = 192;

#[derive(Clone, Copy)]
pub(super) enum StateStride {
    Retained(usize),
    Grown(usize),
}

impl StateStride {
    pub(super) fn rows(self) -> usize {
        match self {
            Self::Retained(rows) | Self::Grown(rows) => rows,
        }
    }

    fn recovery(self, recovery: &Recovery, device: &Device, words: usize) -> Recovery {
        Recovery {
            audited: recovery.audited.extended(device, words),
            snapshot_copy: match self {
                Self::Retained(_) => recovery.snapshot_copy.clone(),
                Self::Grown(_) => SnapshotCopy::new(device, words),
            },
        }
    }

    fn allocate(world: &World, actors: &ActorRows) -> Result<Self> {
        let device = &world.device;
        let count = actors.len();
        let shape = world.economy.config.shape();
        let actor_bytes = count as u64 * ACTOR_GROWTH_BYTES;
        let state_bytes = |stride| {
            let words = shape.with_stride(stride).words();
            ((words + world.recovery.audited.additional_words(words)) * WORD_BYTES) as u64
        };
        let stride = match count.cmp(&shape.stride) {
            Ordering::Greater => Self::Grown(registry_stride(
                &world.scenario,
                actors,
                device.headroom(state_bytes(count) + actor_bytes)?,
            )),
            Ordering::Less | Ordering::Equal => Self::Retained(shape.stride),
        };
        let additional = actor_bytes
            + match stride {
                Self::Retained(_) => 0,
                Self::Grown(rows) => state_bytes(rows),
            };
        device.admit("registry growth", additional)?;
        Ok(stride)
    }
}

pub(crate) struct EntryCommit<'a> {
    simulation: &'a mut Simulation,
}

impl<'a> EntryCommit<'a> {
    pub(crate) fn new(simulation: &'a mut Simulation) -> Self {
        Self { simulation }
    }

    pub(crate) fn commit_entries(
        &mut self,
        growth: EntryGrowth,
        births: &[PendingRecord],
    ) -> Result<()> {
        let EntryGrowth {
            requests: entries,
            mut plan,
        } = growth;
        let current = &*self.simulation;
        let world = &current.world;
        let device = &world.device;
        let previous_rows = &world.metadata.actors;
        let newborns = newborn_count(births);
        let source = RegistrySource::of(world);
        let batch = EntryBatch::new(
            source,
            &entries,
            &mut plan,
            identity_after_births(current, newborns)?,
        )?;
        let count = batch.metadata.actors.len();
        let allocation = StateStride::allocate(world, &batch.metadata.actors)?;
        let shape = source.shape.with_stride(allocation.rows());
        let state = batch.grow(device, source.state, source.shape, allocation);
        let grown = RegistrySource {
            metadata: &batch.metadata,
            state: &state,
            shape,
            ..source
        };
        let mut settlement = SettlementBatch::new(
            grown,
            &entries.transitions,
            world.clock.day,
            Lineage {
                registry: &current.migrations,
                changes: &plan.migrations,
            },
            &LivingRows::requested(grown, &entries.transitions)?,
        )?;
        let mut metadata = batch.metadata;
        if let Some(mut actors) = plan.actors.take() {
            actors.extend(metadata.actors.iter_from(actors.len()));
            metadata.actors = actors;
        }
        if let Some(batch) = &mut settlement {
            batch.update_owners(&mut metadata.actors);
            batch.update_shares(&mut metadata);
        }
        let rental_changes = plan
            .changed_rentals(settlement.as_ref())
            .collect::<Vec<_>>();
        let (mut config, runtimes) = std::thread::scope(|scope| {
            let runtimes =
                scope.spawn(|| RegistryRuntimes::new(device, &world.scenario, &metadata));
            let config = world.economy.config.updated_for_registry(
                device,
                &world.scenario,
                previous_rows,
                &metadata,
                &rental_changes,
                &batch.brokers,
            );
            (config, joined(runtimes))
        });
        let RegistryRuntimes {
            ownership,
            management,
            audit,
            scenario,
        } = runtimes?;
        config.set_state_stride(device, allocation.rows() as u32);
        let previous_actors = extend_actors(
            device,
            &world.economy.actors,
            &ActorMetadataRows::appended(&world.scenario, &metadata.actors, previous_rows.len()),
        );
        let enterprise_requests = upload_requests(device, &entries.transitions, count);
        let actors = plan.patch_actors(
            world,
            &previous_actors,
            &metadata.actors,
            &enterprise_requests,
        );
        let actors = match &settlement {
            Some(batch) => batch.patch_owners(world, actors, &metadata.actors),
            None => actors,
        };
        config.towns = config
            .towns
            .after_moves(device, world.clock.day, &metadata.actors);
        metadata.ground.clone_from(&config.towns.map.occupied);
        let spatial = match plan.transition {
            RegistryTransition::Migration => plan.migrate_spatial(world, &metadata.actors),
            _ => spatial::extend(
                device,
                &world.scenario,
                &world.economy.spatial,
                &actors,
                &metadata.actors.iter_from(previous_rows.len()).collect(),
            ),
        };
        let mut demography = match newborns {
            0 => current.subsystems.demography.clone(),
            _ => grow_births(current, births)?,
        };
        match batch.formations.as_slice() {
            [] => demography.extend_firms(&world.hosted()?, count),
            formations => {
                demography = demography.form_households(&world.hosted()?, formations, count)?;
            }
        }
        let research = current
            .subsystems
            .research
            .as_ref()
            .map(|research| research.with_actors(&metadata.actors))
            .transpose()?;

        let market = self.simulation.subsystems.economy.market.resized(
            &self.simulation.world.device,
            &metadata.actors,
            count,
        );
        let current = &*self.simulation;
        let world = &current.world;
        let economy = &current.subsystems.economy;
        let mut next = Simulation {
            status: current.status.clone(),
            snapshot: current.snapshot.clone(),
            timings: current.timings.clone(),
            world: World {
                scenario,
                device: world.device.clone(),
                metadata,
                clock: world.clock,
                economy: EconomyTensors {
                    state,
                    actors,
                    config,
                    spatial,
                    control: world.economy.control.clone(),
                },
                recovery: allocation.recovery(&world.recovery, &world.device, shape.words()),
            },
            subsystems: Subsystems {
                economy: EconomyRuntime {
                    market,
                    modes: economy
                        .modes
                        .after_registry_growth(world.device.capabilities.backend),
                    observation: ObservationBuffers {
                        summary: economy.observation.summary.clone(),
                        audit,
                    },
                },
                demography,
                enterprise: EnterpriseRuntime {
                    ownership,
                    management,
                },
                research,
                finance: None,
            },
            migrations: MigrationRegistry::default(),
            enterprise_requests,
            enterprise_records: world.device.resize_scratch(
                &current.enterprise_records,
                RecordBuffers::record_words(count),
            ),
            turn: current.turn.clone(),
            schedule: current.schedule.clone(),
        };
        next.world
            .device
            .clear_except_fault(&next.world.economy.control);
        apply_records(
            DeviceEconomy {
                actors: &previous_actors,
                ..next.world.gpu()
            },
            settlement.as_ref(),
            &next.enterprise_requests,
            &next.subsystems.economy.market.work.scratch,
            &next.world.economy.control,
            next.world.clock.kernel_day()?,
        );
        next.subsystems
            .demography
            .remap_workers_from(&next.world.hosted()?, &current.subsystems.demography);
        next.snapshot = next.observer().observe_with_control(ring_validation(
            Some(&batch.selection.rows),
            settlement.as_ref(),
        ))?;
        next.world.device.admit("registry allocation", 0)?;
        next.migrations = std::mem::take(&mut self.simulation.migrations);
        next.migrations.update(count, plan.migrations);
        *self.simulation = next;
        Ok(())
    }
}

struct RegistryRuntimes {
    ownership: OwnershipRuntime,
    management: EnterpriseManagement,
    audit: AuditBuffers,
    scenario: Scenario,
}

impl RegistryRuntimes {
    fn new(device: &Device, scenario: &Scenario, metadata: &State) -> Result<Self> {
        std::thread::scope(|scope| {
            let ownership = scope.spawn(|| {
                OwnershipRuntime::new(device, metadata.actors.identities(), &metadata.ownership)
            });
            let management = scope.spawn(|| {
                EnterpriseManagement::new(
                    device,
                    &metadata.actors,
                    CompanyRoster::new(device, &metadata.actors, &metadata.companies),
                )
            });
            let cloned = scope.spawn(|| scenario.clone());
            let audit = AuditBuffers::new(device, &metadata.actors);
            Ok(Self {
                ownership: joined(ownership)?,
                management: joined(management),
                audit,
                scenario: joined(cloned),
            })
        })
    }
}

pub(super) fn joined<T>(handle: std::thread::ScopedJoinHandle<'_, T>) -> T {
    handle
        .join()
        .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
}
