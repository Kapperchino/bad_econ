use super::commit::{apply_records, newborn_count, ring_validation};
use super::{self as registry, records::PendingRecord};
use crate::{Simulation, Subsystems, World};
use anyhow::Result;
use bad_econ_compute::{Device, gpu::snapshot::SnapshotCopy, storage::layout::WORD_BYTES};
use bad_econ_domain::ActorRows;
use bad_econ_economy::{
    accounting::audit::ObservationBuffers,
    buffers::{DeviceEconomy, EconomyTensors},
    layout::ActorMetadataRows,
    recovery::Recovery,
    runtime::EconomyRuntime,
};
use bad_econ_enterprise::{management, ownership, runtime::EnterpriseRuntime};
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
}

impl StateStride {
    fn allocate(simulation: &Simulation, actors: &ActorRows) -> Result<Self> {
        let device = &simulation.world.device;
        let scenario = &simulation.world.scenario;
        let count = actors.len();
        let shape = simulation.world.economy.config.shape();
        let previous_stride = shape.stride;
        let actor_bytes = count as u64 * ACTOR_GROWTH_BYTES;
        let state_bytes = |stride| {
            let words = shape.with_stride(stride).words();
            ((words + simulation.world.recovery.audited.additional_words(words)) * WORD_BYTES)
                as u64
        };
        let stride = match count.cmp(&previous_stride) {
            Ordering::Greater => Self::Grown(registry::entries::registry_stride(
                scenario,
                actors,
                device.headroom(state_bytes(count) + actor_bytes)?,
            )),
            Ordering::Less | Ordering::Equal => Self::Retained(previous_stride),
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
        growth: registry::entries::EntryGrowth,
        births: &[PendingRecord],
    ) -> Result<()> {
        let registry::entries::EntryGrowth {
            requests: entries,
            mut plan,
        } = growth;
        let newborns = newborn_count(births);
        let next_identity = self
            .simulation
            .enterprises()
            .identity_after_births(newborns)?;
        let batch = registry::entries::EntryBatch::new(
            &self.simulation.world.device,
            &self.simulation.world.scenario,
            &self.simulation.world.metadata,
            &self.simulation.world.economy.state,
            self.simulation.world.economy.config.shape(),
            &entries,
            &mut plan,
            next_identity,
        )?;
        let ring_indices = batch.indices().clone();
        let count = batch.metadata.actors.len();
        let allocation = StateStride::allocate(self.simulation, &batch.metadata.actors)?;
        let stride = allocation.rows();
        let shape = self
            .simulation
            .world
            .economy
            .config
            .shape()
            .with_stride(stride);
        let state = batch.grow(
            &self.simulation.world.device,
            &self.simulation.world.economy.state,
            self.simulation.world.economy.config.shape(),
            allocation,
        );
        let mut settlement = registry::settlement::SettlementBatch::new(
            &self.simulation.world.device,
            &self.simulation.world.scenario,
            &batch.metadata,
            &state,
            shape,
            &entries.transitions,
            self.simulation.world.clock.day,
            &plan.migrations,
        )?;
        let mut metadata = batch.metadata;
        if let Some(mut actors) = plan.actors.take() {
            actors.extend(metadata.actors.iter_from(actors.len()));
            metadata.actors = actors;
        }
        if let Some(batch) = &mut settlement {
            batch.update_owners(&mut metadata.actors);
            if let Some(companies) = batch.companies.take() {
                metadata.companies = companies;
            }
            if let Some(ownership) = batch.ownership.take() {
                metadata.ownership = ownership;
            }
        }
        let rental_changes = plan
            .changed_rentals(settlement.as_ref())
            .collect::<Vec<_>>();
        let (mut config, runtimes) = std::thread::scope(|scope| {
            let runtimes = scope.spawn(|| {
                RegistryRuntimes::new(
                    &self.simulation.world.device,
                    &self.simulation.world.scenario,
                    &metadata,
                )
            });
            let config = self.simulation.world.economy.config.updated_for_registry(
                &self.simulation.world.device,
                &self.simulation.world.scenario,
                &self.simulation.world.metadata.actors,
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
        config.set_state_stride(&self.simulation.world.device, stride as u32);
        let additions = metadata
            .actors
            .iter_from(self.simulation.world.metadata.actors.len())
            .collect::<ActorRows>();
        let rows = ActorMetadataRows::appended(
            &self.simulation.world.scenario,
            &metadata.actors,
            self.simulation.world.metadata.actors.len(),
        );
        let previous_actors = registry::extend_actors(
            &self.simulation.world.device,
            &self.simulation.world.economy.actors,
            &rows,
        );
        let enterprise_requests = registry::records::upload_requests(
            &self.simulation.world.device,
            &entries.transitions,
            count,
        );
        let actors = plan.patch_actors(
            self.simulation,
            &previous_actors,
            &metadata.actors,
            &enterprise_requests,
            settlement.as_ref(),
        );
        config.towns = config.towns.after_moves(
            &self.simulation.world.device,
            self.simulation.world.clock.day,
            &metadata.actors,
        );
        metadata.ground.clone_from(&config.towns.map.occupied);
        let spatial = match plan.transition {
            registry::RegistryTransition::Migration => {
                plan.migrate_spatial(self.simulation, &metadata.actors)
            }
            _ => registry::spatial::extend(
                &self.simulation.world.device,
                &self.simulation.world.scenario,
                &self.simulation.world.economy.spatial,
                &actors,
                &additions,
            ),
        };
        let mut demography = match newborns {
            0 => self.simulation.subsystems.demography.clone(),
            _ => self.simulation.enterprises().grow_births(births)?,
        };
        match batch.formations.as_slice() {
            [] => demography.extend_firms(&self.simulation.world.hosted()?, count),
            formations => {
                demography = demography.form_households(
                    &self.simulation.world.hosted()?,
                    formations,
                    count,
                )?;
            }
        }
        let research = self
            .simulation
            .subsystems
            .research
            .as_ref()
            .map(|research| research.with_actors(&metadata.actors))
            .transpose()?;

        let market = self.simulation.subsystems.economy.market.resized(
            &self.simulation.world.device,
            &metadata.actors,
            count,
            config.store_network,
        );
        let world = &self.simulation.world;
        let economy = &self.simulation.subsystems.economy;
        let mut next = Simulation {
            status: self.simulation.status.clone(),
            snapshot: self.simulation.snapshot.clone(),
            timings: self.simulation.timings.clone(),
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
            migrations: plan.migrations,
            enterprise_requests,
            turn: self.simulation.turn.clone(),
            schedule: self.simulation.schedule.clone(),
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
        let rings = ring_validation(Some(&ring_indices), settlement.as_ref());
        next.subsystems.demography.remap_workers_from(
            &next.world.hosted()?,
            &self.simulation.subsystems.demography,
        );
        next.snapshot = next.observer().observe_with_control(rings)?;
        next.world.device.admit("registry allocation", 0)?;
        *self.simulation = next;
        Ok(())
    }
}
struct RegistryRuntimes {
    ownership: ownership::OwnershipRuntime,
    management: management::EnterpriseManagement,
    audit: bad_econ_economy::accounting::audit::AuditBuffers,
    scenario: bad_econ_domain::Scenario,
}

impl RegistryRuntimes {
    fn new(
        device: &bad_econ_compute::Device,
        scenario: &bad_econ_domain::Scenario,
        metadata: &bad_econ_domain::State,
    ) -> Result<Self> {
        std::thread::scope(|scope| {
            let ownership = scope.spawn(|| ownership::OwnershipRuntime::new(device, metadata));
            let management =
                scope.spawn(|| management::EnterpriseManagement::new(device, metadata));
            let cloned = scope.spawn(|| scenario.clone());
            let audit =
                bad_econ_economy::accounting::audit::AuditBuffers::new(device, &metadata.actors);
            Ok(Self {
                ownership: joined(ownership)?,
                management: joined(management),
                audit,
                scenario: joined(cloned),
            })
        })
    }
}

fn joined<T>(handle: std::thread::ScopedJoinHandle<'_, T>) -> T {
    handle
        .join()
        .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
}
