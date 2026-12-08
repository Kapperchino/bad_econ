use super::commit::{apply_records, newborn_count, ring_validation};
use super::{self as registry, records::PendingRecord};
use crate::{
    domain::ActorRows,
    simulation::{
        Device, Runtimes, Simulation, economy,
        economy::{
            buffers::{DeviceEconomy, EconomyTensors},
            layout::ActorMetadataRows,
        },
        enterprise::{management, ownership},
        reporting::observation::ObservationBuffers,
        runtime::{checkpoint::Recovery, snapshot::SnapshotCopy},
        storage::layout::{TICK_WORDS, WORD_BYTES},
    },
};
use anyhow::Result;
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

    fn recovery(self, recovery: &Recovery, device: &Device, fields: usize) -> Recovery {
        let words = self.rows() * fields * TICK_WORDS;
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
        let device = &simulation.device;
        let scenario = &simulation.scenario;
        let count = actors.len();
        let previous_stride = simulation.economy.config.state_stride as usize;
        let actor_bytes = count as u64 * ACTOR_GROWTH_BYTES;
        let state_bytes = |stride| {
            let words = stride * scenario.fields() * TICK_WORDS;
            ((words + simulation.recovery.audited.additional_words(words)) * WORD_BYTES) as u64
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
            &self.simulation.device,
            &self.simulation.scenario,
            &self.simulation.metadata,
            &self.simulation.economy.state,
            &entries,
            &mut plan,
            next_identity,
        )?;
        let ring_indices = batch.indices().clone();
        let count = batch.metadata.actors.len();
        let allocation = StateStride::allocate(self.simulation, &batch.metadata.actors)?;
        let stride = allocation.rows();
        let state = batch.grow(
            &self.simulation.device,
            &self.simulation.economy.state,
            self.simulation.scenario.fields(),
            allocation,
        );
        let mut settlement = registry::settlement::SettlementBatch::new(
            &self.simulation.device,
            &self.simulation.scenario,
            &batch.metadata,
            &state,
            &entries.transitions,
            self.simulation.clock.day,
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
                    &self.simulation.device,
                    &self.simulation.scenario,
                    &metadata,
                )
            });
            let config = self.simulation.economy.config.updated_for_registry(
                &self.simulation.device,
                &self.simulation.scenario,
                &self.simulation.metadata.actors,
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
        config.set_state_stride(&self.simulation.device, stride as u32);
        let additions = metadata
            .actors
            .iter_from(self.simulation.metadata.actors.len())
            .collect::<ActorRows>();
        let rows = ActorMetadataRows::appended(
            &self.simulation.scenario,
            &metadata.actors,
            self.simulation.metadata.actors.len(),
        );
        let previous_actors = registry::extend_actors(
            &self.simulation.device,
            &self.simulation.economy.actors,
            &rows,
        );
        let enterprise_requests = registry::records::upload_requests(
            &self.simulation.device,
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
        let spatial = match plan.transition {
            registry::RegistryTransition::Migration => {
                plan.migrate_spatial(self.simulation, &metadata.actors)
            }
            _ => registry::spatial::extend(
                &self.simulation.device,
                &self.simulation.scenario,
                &self.simulation.economy.spatial,
                &actors,
                &additions,
            ),
        };
        let mut demography = match newborns {
            0 => self.simulation.runtimes.demography.clone(),
            _ => self.simulation.enterprises().grow_births(births)?,
        };
        match batch.formations.as_slice() {
            [] => demography.extend_firms(&self.simulation.device, count),
            formations => {
                demography =
                    demography.form_households(&self.simulation.device, formations, count)?;
            }
        }
        let research = self
            .simulation
            .runtimes
            .research
            .as_ref()
            .map(|research| research.with_actors(&metadata.actors, stride as u32))
            .transpose()?;

        let market = self.simulation.market.resized(
            &self.simulation.device,
            &metadata.actors,
            count,
            config.store_network,
        );
        let mut next = Simulation {
            scenario,
            device: self.simulation.device.clone(),
            status: self.simulation.status.clone(),
            snapshot: self.simulation.snapshot.clone(),
            timings: self.simulation.timings.clone(),
            metadata,
            clock: self.simulation.clock,
            modes: self
                .simulation
                .modes
                .after_registry_growth(self.simulation.device.capabilities.backend),
            economy: EconomyTensors {
                state,
                actors,
                config,
                spatial,
                control: self.simulation.economy.control.clone(),
            },
            market,
            observation: ObservationBuffers {
                summary: self.simulation.observation.summary.clone(),
                audit,
            },
            recovery: allocation.recovery(
                &self.simulation.recovery,
                &self.simulation.device,
                self.simulation.scenario.fields(),
            ),
            runtimes: Runtimes {
                demography,
                research,
                finance: None,
                ownership,
                management,
                migrations: plan.migrations,
                enterprise_requests,
            },
        };
        next.device.clear_except_fault(&next.economy.control);
        apply_records(
            DeviceEconomy {
                actors: &previous_actors,
                ..next.gpu()
            },
            settlement.as_ref(),
            &next.runtimes.enterprise_requests,
            &next.market.work.scratch,
            &next.economy.control,
            next.clock.kernel_day()?,
        );
        let rings = ring_validation(Some(&ring_indices), settlement.as_ref());
        next.runtimes.demography.remap_workers_from(
            &next.device,
            &next.economy.state,
            next.economy.config.state_stride,
            &self.simulation.runtimes.demography,
        );
        next.snapshot = next.observer().observe_with_control(rings)?;
        next.device.admit("registry allocation", 0)?;
        *self.simulation = next;
        Ok(())
    }
}
struct RegistryRuntimes {
    ownership: ownership::OwnershipRuntime,
    management: management::EnterpriseManagement,
    audit: economy::accounting::audit::AuditBuffers,
    scenario: crate::domain::Scenario,
}

impl RegistryRuntimes {
    fn new(
        device: &crate::simulation::Device,
        scenario: &crate::domain::Scenario,
        metadata: &crate::domain::State,
    ) -> Result<Self> {
        std::thread::scope(|scope| {
            let ownership = scope.spawn(|| ownership::OwnershipRuntime::new(device, metadata));
            let management =
                scope.spawn(|| management::EnterpriseManagement::new(device, metadata));
            let cloned = scope.spawn(|| scenario.clone());
            let audit = economy::accounting::audit::AuditBuffers::new(device, &metadata.actors);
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
