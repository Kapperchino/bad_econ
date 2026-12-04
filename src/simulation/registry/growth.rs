use super::commit::{RegistryAudit, apply_records, newborn_count};
use super::{self as registry, records::PendingRecord};
use crate::runtime::{ProfileChannel, StageTimer};
use crate::{
    domain::ActorRows,
    simulation::{
        Device, DeviceEconomy, EconomyTensors, Runtimes, Simulation, economy,
        enterprise::{management, ownership},
        gpu::tensor,
        reporting::observation::ObservationBuffers,
        runtime::{checkpoint::Recovery, profiling},
        storage::layout::{ActorLayout, ActorMetadataRows, TICK_WORDS, WORD_BYTES},
    },
};
use anyhow::Result;

#[derive(Clone, Copy)]
enum StateStride {
    Retained(usize),
    Grown(usize),
}

impl StateStride {
    fn rows(self) -> usize {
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
                Self::Grown(_) => tensor::SnapshotCopy::new(device, words),
            },
        }
    }
}

struct EntryAllocation {
    stride: StateStride,
}

impl EntryAllocation {
    fn new(simulation: &Simulation, actors: &ActorRows) -> Result<Self> {
        let device = &simulation.device;
        let scenario = &simulation.scenario;
        let count = actors.len();
        let previous_stride = simulation.economy.config.state_stride as usize;
        let actor_bytes = count as u64 * 192;
        let state_bytes = |stride| {
            let words = stride * scenario.fields() * TICK_WORDS;
            ((words + simulation.recovery.audited.additional_words(words)) * WORD_BYTES) as u64
        };
        let stride = match count > previous_stride {
            true => StateStride::Grown(registry::entries::registry_stride(
                scenario,
                actors,
                device.headroom(state_bytes(count) + actor_bytes)?,
            )),
            false => StateStride::Retained(previous_stride),
        };
        let additional = actor_bytes
            + match stride {
                StateStride::Retained(_) => 0,
                StateStride::Grown(rows) => state_bytes(rows),
            };
        device.admit("registry growth", additional)?;
        Ok(Self { stride })
    }

    fn check_reserved(&self, simulation: &Simulation) -> Result<()> {
        simulation
            .device
            .admit("registry allocation", 0)
            .map(|_| ())
    }
}

impl Simulation {
    pub(in crate::simulation) fn commit_entries(
        &mut self,
        entries: &registry::entries::EntryRequests,
        mut plan: registry::RegistryPlan,
        births: &[PendingRecord],
        registry_audit: RegistryAudit,
    ) -> Result<()> {
        let mut checkpoint = profiling::audit_checkpoints(&self.device, self.clock.day);
        let newborns = newborn_count(births);
        let next_identity = self.identity_after_births(newborns)?;
        let batch = registry::entries::EntryBatch::new(
            &self.device,
            &self.scenario,
            &self.metadata,
            &self.economy.state,
            entries,
            &mut plan,
            next_identity,
        )?;
        checkpoint("EntryBatch");
        let ring_indices = batch.indices().clone();
        let count = batch.metadata.actors.len();
        let allocation = EntryAllocation::new(self, &batch.metadata.actors)?;
        let stride = allocation.stride.rows();
        let state = batch.grow(
            &self.device,
            &self.economy.state,
            self.scenario.fields(),
            stride,
        );
        checkpoint("GrowState");
        let mut settlement = registry::settlement::SettlementBatch::new(
            &self.device,
            &self.scenario,
            &batch.metadata,
            &state,
            &entries.transitions,
            self.clock.day,
            &plan.migrations,
        )?;
        checkpoint("SettlementBatch");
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
        let timer = StageTimer::start(ProfileChannel::Stages);
        let (mut config, runtimes) = std::thread::scope(|scope| {
            let runtimes =
                scope.spawn(|| RegistryRuntimes::new(&self.device, &self.scenario, &metadata));
            let config = self.economy.config.updated_for_registry(
                &self.device,
                &self.scenario,
                &self.metadata.actors,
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
        config.set_state_stride(&self.device, stride as u32);
        timer.report(format_args!("CONFIG {}", self.clock.day));
        checkpoint("Configuration");
        let additions = metadata
            .actors
            .iter_from(self.metadata.actors.len())
            .collect::<ActorRows>();
        let rows = additions
            .iter()
            .map(|actor| ActorLayout::new(&actor, &self.scenario))
            .collect::<ActorMetadataRows>();
        let previous_actors = registry::extend_actors(&self.device, &self.economy.actors, &rows);
        let enterprise_requests =
            registry::records::upload_requests(&self.device, &entries.transitions, count);
        let actors = plan.patch_actors(
            self,
            &previous_actors,
            &metadata.actors,
            &enterprise_requests,
            settlement.as_ref(),
        );
        checkpoint("ActorMetadata");
        let spatial = match plan.transition {
            registry::RegistryTransition::Migration => plan.migrate_spatial(self, &metadata.actors),
            _ => registry::spatial::extend(
                &self.device,
                &self.scenario,
                &self.economy.spatial,
                &actors,
                &additions,
            ),
        };
        checkpoint("Spatial");
        let mut demography = match newborns {
            0 => self.runtimes.demography.clone(),
            _ => self.grow_births(births)?,
        };
        match batch.formations.as_slice() {
            [] => demography.extend_firms(&self.device, count),
            formations => {
                demography = demography.form_households(&self.device, formations, count)?;
            }
        }
        checkpoint("Demography");
        let research = self
            .runtimes
            .research
            .as_ref()
            .map(|research| research.with_actors(&metadata.actors, stride as u32))
            .transpose()?;

        checkpoint("Miscellaneous");
        let market = self.market.resized(
            &self.device,
            &metadata.actors,
            count,
            self.scenario.config().batch_size,
            config.separate_stores,
        );
        let mut next = Self {
            scenario,
            device: self.device.clone(),
            status: self.status.clone(),
            snapshot: self.snapshot.clone(),
            timings: self.timings.clone(),
            metadata,
            clock: self.clock,
            modes: self
                .modes
                .after_registry_growth(self.device.capabilities.backend),
            economy: EconomyTensors {
                state,
                actors,
                config,
                spatial,
                control: self.economy.control.clone(),
            },
            market,
            observation: ObservationBuffers {
                summary: self.observation.summary.clone(),
                audit,
            },
            recovery: allocation.stride.recovery(
                &self.recovery,
                &self.device,
                self.scenario.fields(),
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
        checkpoint("Buffers");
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
            next.clock.day as u32,
        );
        checkpoint("Apply");
        let rings = registry_audit.rings(Some(&ring_indices), settlement.as_ref());
        next.runtimes.demography.remap_workers_from(
            &next.device,
            &next.economy.state,
            next.economy.config.state_stride,
            &self.runtimes.demography,
        );
        next.snapshot = next.observe_with_control(rings)?;
        checkpoint("Observe");
        allocation.check_reserved(&next)?;
        *self = next;
        checkpoint("RegistryCommit");
        Ok(())
    }
}

struct RegistryRuntimes {
    ownership: Option<ownership::OwnershipRuntime>,
    management: management::EnterpriseManagement,
    audit: economy::accounting::audit::AuditBuffers,
    scenario: crate::simulation::Scenario,
}

impl RegistryRuntimes {
    fn new(
        device: &crate::simulation::Device,
        scenario: &crate::simulation::Scenario,
        metadata: &crate::domain::State,
    ) -> Result<Self> {
        std::thread::scope(|scope| {
            let ownership = scope.spawn(|| ownership::OwnershipRuntime::new(device, metadata));
            let management =
                scope.spawn(|| management::EnterpriseManagement::new(device, metadata));
            let cloned = scope.spawn(|| scenario.clone());
            let audit = economy::accounting::audit::AuditBuffers::new(device, &metadata.actors);
            Ok(Self {
                ownership: Some(joined(ownership)?),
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
