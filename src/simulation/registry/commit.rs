use super::{
    self as registry, RegistryPlan, RegistryTransition,
    records::PendingRecord,
    request::{RequestKind, RequestWord},
    settlement::SettlementBatch,
};
use crate::runtime::ProfileChannel;
use crate::{
    domain::{ActorRows, demography::PopulationObservation},
    simulation::{
        DeviceEconomy, Simulation, demography, economy::accounting::audit::RingValidation,
        enterprise, runtime::profiling,
    },
};
use anyhow::{Context, Result};
use burn_wgpu::CubeTensor;

enum RegistryChange {
    Unchanged,
    Births,
    Transitions(registry::RegistryPlan),
    Entries(registry::entries::EntryGrowth),
    Rebuild,
}

#[derive(Clone, Copy)]
pub(in crate::simulation) enum RegistryAudit {
    #[cfg(test)]
    Full,
    Validated,
}

impl RegistryAudit {
    pub(super) fn rings<'a>(
        self,
        entries: Option<&'a CubeTensor>,
        settlement: Option<&'a SettlementBatch>,
    ) -> RingValidation<'a> {
        match (self, entries, settlement) {
            #[cfg(test)]
            (Self::Full, _, _) => RingValidation::All,
            (Self::Validated, None, None) => RingValidation::Unchanged,
            (Self::Validated, None, Some(batch)) => RingValidation::Selected(batch.indices()),
            (Self::Validated, Some(entries), None) => RingValidation::Selected(entries),
            (Self::Validated, Some(entries), Some(batch)) => RingValidation::Changed {
                entries,
                settlements: batch.indices(),
            },
        }
    }
}

#[cfg(test)]
#[derive(Clone, Copy)]
pub(in crate::simulation) enum RegistryExecution {
    Gpu,
    Reference,
}

pub(super) fn newborn_count(records: &[PendingRecord]) -> usize {
    records.iter().filter(|record| record.birth > 0).count()
}

pub(super) fn apply_records(
    gpu: DeviceEconomy<'_>,
    settlement: Option<&SettlementBatch>,
    requests: &CubeTensor,
    scratch: &CubeTensor,
    control: &CubeTensor,
    day: u32,
) {
    match settlement {
        Some(batch) => batch.apply(gpu, requests, control, day),
        None => registry::apply(gpu, requests, scratch, day),
    }
}

impl RegistryPlan {
    pub(super) fn changed_rentals<'a>(
        &'a self,
        settlement: Option<&'a SettlementBatch>,
    ) -> impl Iterator<Item = usize> + 'a {
        self.changes
            .iter()
            .filter(|record| record.request.is(RequestKind::Arrive))
            .map(|record| record.actor as usize)
            .chain(
                settlement
                    .into_iter()
                    .flat_map(|batch| batch.owners.iter().map(|change| change.firm)),
            )
    }

    pub(super) fn patch_actors(
        &self,
        simulation: &Simulation,
        buffer: &CubeTensor,
        rows: &ActorRows,
        requests: &CubeTensor,
        settlement: Option<&SettlementBatch>,
    ) -> CubeTensor {
        let device = &simulation.device;
        let scenario = &simulation.scenario;
        let patched = match self.transition {
            RegistryTransition::Unchanged => buffer.clone(),
            RegistryTransition::Capacity(registry::CapacityUpdate::Patch) => {
                registry::patch_capacity(device, buffer, requests)
            }
            RegistryTransition::Capacity(registry::CapacityUpdate::Rebuild)
            | RegistryTransition::Migration => {
                registry::metadata::patch(device, scenario, buffer, rows, &self.changes)
            }
        };
        match settlement.filter(|batch| !batch.owners.is_empty()) {
            Some(batch) => registry::metadata::patch_actors(
                device,
                scenario,
                &patched,
                rows,
                batch.owners.iter().map(|change| change.firm),
            ),
            None => patched,
        }
    }

    pub(super) fn migrate_spatial(
        &self,
        simulation: &Simulation,
        current: &ActorRows,
    ) -> CubeTensor {
        registry::spatial::migrate(
            &simulation.device,
            &simulation.scenario,
            registry::spatial::SpatialMigration {
                spatial: &simulation.economy.spatial,
                actors: &simulation.economy.actors,
                previous: &simulation.metadata.actors,
                current,
                requests: &self.changes,
            },
        )
    }
}

impl Simulation {
    pub(in crate::simulation::registry) fn identity_after_births(
        &self,
        newborns: usize,
    ) -> Result<u64> {
        self.metadata
            .next_identity
            .checked_add(newborns as u64)
            .context("identity capacity exhausted")
    }

    pub(in crate::simulation::registry) fn observe_grown_population(
        &self,
        grown: &demography::DemographyRuntime,
    ) -> Result<PopulationObservation> {
        grown.remap_workers_from(
            &self.device,
            &self.economy.state,
            self.economy.config.state_stride,
            &self.runtimes.demography,
        );
        grown.observation(&self.device, &self.economy.state, &self.economy.config)
    }

    pub(in crate::simulation::registry) fn grow_births(
        &self,
        births: &[PendingRecord],
    ) -> Result<demography::DemographyRuntime> {
        #[cfg(test)]
        let grown = match self.modes.registry_execution {
            RegistryExecution::Reference => {
                let mut dense = vec![0; self.metadata.actors.len()];
                for record in births {
                    dense[record.actor as usize] = record.birth;
                }
                self.runtimes.demography.reference_births(
                    &self.device,
                    &dense,
                    self.metadata.next_identity,
                )
            }
            RegistryExecution::Gpu => self.runtimes.demography.grow_births(
                &self.device,
                births,
                self.metadata.next_identity,
                &self.market.work.scratch,
            ),
        };
        #[cfg(not(test))]
        let grown = self.runtimes.demography.grow_births(
            &self.device,
            births,
            self.metadata.next_identity,
            &self.market.work.scratch,
        );
        grown
    }
    pub(in crate::simulation) fn commit_enterprises(&mut self, audit: RegistryAudit) -> Result<()> {
        let mut checkpoint = profiling::audit_checkpoints(&self.device, self.clock.day);
        let records = registry::records::RecordBuffers {
            requests: &self.runtimes.enterprise_requests,
            births: self.runtimes.demography.birth_buffer(),
            scratch: &self.market.work.scratch,
        };
        enterprise::propose(
            self.gpu(),
            &self.economy.spatial,
            records,
            self.clock.day as u32,
        );
        let pending = registry::records::PendingRecords::read(
            &self.device,
            records,
            &self.market.searches.requests,
        )?;
        #[cfg(test)]
        let pending = match self.modes.registry_execution {
            RegistryExecution::Gpu => pending,
            RegistryExecution::Reference => registry::records::PendingRecords::from_dense(
                bytemuck::cast_slice(&self.device.read(&self.runtimes.enterprise_requests)?),
                &self.device.read(self.runtimes.demography.birth_buffer())?,
            )?,
        };
        checkpoint("PendingRecords");
        let records = &pending.records;
        if ProfileChannel::Registry.enabled() {
            let requests = records
                .iter()
                .filter(|record| record.request.is_some())
                .fold(
                    std::collections::BTreeMap::<u32, usize>::new(),
                    |mut counts, record| {
                        *counts.entry(record.request.code()).or_default() += 1;
                        counts
                    },
                );
            eprintln!("REGISTRY {} Requests {requests:?}", self.clock.day);
        }
        let count = records
            .iter()
            .filter(|record| record.request.is_some())
            .count();
        let newborns = newborn_count(records);
        let change = match (count, newborns) {
            (0, 0) => RegistryChange::Unchanged,
            (0, _) => RegistryChange::Births,
            _ => {
                let plan = registry::RegistryPlan::new(
                    &self.scenario,
                    &self.metadata,
                    &self.runtimes.migrations,
                    records,
                )?;
                checkpoint("RegistryPlan");
                match plan {
                    Some(plan) => RegistryChange::Transitions(plan),
                    None => {
                        let growth = registry::entries::EntryGrowth::new(
                            &self.scenario,
                            &self.metadata,
                            &self.runtimes.migrations,
                            records,
                        )?;
                        checkpoint("EntryGrowth");
                        growth.map_or(RegistryChange::Rebuild, RegistryChange::Entries)
                    }
                }
            }
        };
        #[cfg(test)]
        let change = match (self.modes.registry_execution, change) {
            (
                RegistryExecution::Reference,
                RegistryChange::Transitions(_) | RegistryChange::Entries(_),
            ) => RegistryChange::Rebuild,
            (_, change) => change,
        };
        match change {
            RegistryChange::Unchanged => Ok(()),
            RegistryChange::Births => self.commit_births(records, newborns),
            RegistryChange::Transitions(plan) => self.commit_registry_audited(plan, records, audit),
            RegistryChange::Entries(growth) => {
                self.commit_entries(&growth.requests, growth.plan, records, audit)
            }
            RegistryChange::Rebuild => self.rebuild_enterprises(records, count, newborns),
        }
    }

    fn commit_births(&mut self, records: &[PendingRecord], newborns: usize) -> Result<()> {
        let next_identity = self.identity_after_births(newborns)?;
        let grown = self.grow_births(records)?;
        let population = self.observe_grown_population(&grown)?;
        self.device
            .admit("person registry capacity while observing growth", 0)?;
        self.runtimes.demography = grown;
        self.metadata.next_identity = next_identity;
        self.snapshot.population = population;
        Ok(())
    }

    fn rebuild_enterprises(
        &mut self,
        records: &[PendingRecord],
        count: usize,
        newborns: usize,
    ) -> Result<()> {
        let mut state = self.download()?;
        let estimated = (state.actors.len() + count) as u64 * self.scenario.fields() as u64 * 24
            + (state.people.len() + newborns) as u64 * 144;
        self.device
            .memory_budget
            .admit_estimate("registry rebuild", estimated)?;
        for record in records.iter().filter(|record| record.birth > 0) {
            let identity = state.next_identity;
            state.next_identity = identity
                .checked_add(1)
                .context("identity capacity exhausted")?;
            state.people.push(crate::domain::demography::Person {
                identity,
                household: state.actors.at(record.actor as usize).identity,
                age_days: 0,
                sex: match record.birth {
                    1 => crate::domain::demography::Sex::Female,
                    _ => crate::domain::demography::Sex::Male,
                },
                state: crate::domain::demography::LivingState::Living,
                employer: None,
                work_minutes: 0,
                fatigue: 0,
                famine_exposure: 0,
                cold_exposure: 0,
                birth_cooldown: 0,
            });
        }
        let mut requests = vec![RequestWord::NONE; state.actors.len()];
        for record in records {
            requests[record.actor as usize] = record.request;
        }
        enterprise::enter(&mut state, &self.scenario, &requests)?;
        enterprise::transitions(&mut state, &self.scenario, &requests)?;
        let timings = self.timings.clone();
        let readback = self.readback_bytes();
        self.replace(self.scenario.clone(), state)?;
        self.timings = timings;
        self.device.readbacks.carry(readback);
        Ok(())
    }
}
