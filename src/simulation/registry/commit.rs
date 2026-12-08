use super::{
    self as registry, records::PendingRecord, request::RequestWord, settlement::SettlementBatch,
};
use crate::{
    domain::{NextIdentity, demography::PopulationObservation},
    simulation::{
        Simulation, demography,
        economy::{accounting::audit::RingValidation, buffers::DeviceEconomy},
        enterprise,
    },
};
use anyhow::{Context, Result};
use burn_wgpu::CubeTensor;

const REBUILD_VALUE_BYTES: u64 = 24;
const REBUILD_PERSON_BYTES: u64 = 144;

enum RegistryChange {
    Unchanged,
    Births,
    Transitions(registry::RegistryPlan),
    Entries(registry::entries::EntryGrowth),
    Rebuild,
}

pub(super) fn ring_validation<'a>(
    entries: Option<&'a CubeTensor>,
    settlement: Option<&'a SettlementBatch>,
) -> RingValidation<'a> {
    match (entries, settlement) {
        (None, None) => RingValidation::Unchanged,
        (None, Some(batch)) => RingValidation::Selected(batch.indices()),
        (Some(entries), None) => RingValidation::Selected(entries),
        (Some(entries), Some(batch)) => RingValidation::Changed {
            entries,
            settlements: batch.indices(),
        },
    }
}

pub(super) fn newborn_count(records: &[PendingRecord]) -> usize {
    records
        .iter()
        .filter(|record| record.birth.sex().is_some())
        .count()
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
        None => registry::apply(gpu, requests, scratch, control, day),
    }
}

pub(crate) struct EnterpriseCommit<'a> {
    simulation: &'a mut Simulation,
}

impl<'a> EnterpriseCommit<'a> {
    pub(crate) fn new(simulation: &'a mut Simulation) -> Self {
        Self { simulation }
    }

    pub(crate) fn identity_after_births(&self, newborns: usize) -> Result<NextIdentity> {
        self.simulation
            .metadata
            .next_identity
            .advanced(newborns)
            .context("identity capacity exhausted")
    }

    pub(crate) fn observe_grown_population(
        &self,
        grown: &demography::DemographyRuntime,
    ) -> Result<PopulationObservation> {
        grown.remap_workers_from(
            &self.simulation.device,
            &self.simulation.economy.state,
            self.simulation.economy.config.state_stride,
            &self.simulation.runtimes.demography,
        );
        grown.observation(
            &self.simulation.device,
            &self.simulation.economy.state,
            &self.simulation.economy.config,
        )
    }

    pub(crate) fn grow_births(
        &self,
        births: &[PendingRecord],
    ) -> Result<demography::DemographyRuntime> {
        self.simulation.runtimes.demography.grow_births(
            &self.simulation.device,
            births,
            self.simulation.metadata.next_identity,
            &self.simulation.market.work.scratch,
        )
    }

    pub(crate) fn commit_enterprises(&mut self) -> Result<()> {
        let records = registry::records::RecordBuffers {
            requests: &self.simulation.runtimes.enterprise_requests,
            births: self.simulation.runtimes.demography.birth_buffer(),
            scratch: &self.simulation.market.work.scratch,
        };
        enterprise::propose(
            self.simulation.gpu(),
            &self.simulation.economy.spatial,
            records,
            self.simulation.clock.kernel_day()?,
        );
        let pending = records.read(
            &self.simulation.device,
            &self.simulation.market.searches.requests,
        )?;
        let records = pending.as_slice();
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
                    &self.simulation.scenario,
                    &self.simulation.metadata,
                    &self.simulation.runtimes.migrations,
                    records,
                    0,
                )?;
                match plan {
                    Some(plan) => RegistryChange::Transitions(plan),
                    None => {
                        let growth = registry::entries::EntryGrowth::new(
                            &self.simulation.scenario,
                            &self.simulation.metadata,
                            &self.simulation.runtimes.migrations,
                            records,
                        )?;
                        growth.map_or(RegistryChange::Rebuild, RegistryChange::Entries)
                    }
                }
            }
        };
        match change {
            RegistryChange::Unchanged => Ok(()),
            RegistryChange::Births => self.commit_births(records, newborns),
            RegistryChange::Transitions(plan) => {
                self.simulation.transitions().commit_registry(plan, records)
            }
            RegistryChange::Entries(growth) => {
                self.simulation.entries().commit_entries(growth, records)
            }
            RegistryChange::Rebuild => self.rebuild_enterprises(records, count, newborns),
        }
    }

    fn commit_births(&mut self, records: &[PendingRecord], newborns: usize) -> Result<()> {
        let next_identity = self.identity_after_births(newborns)?;
        let grown = self.grow_births(records)?;
        let population = self.observe_grown_population(&grown)?;
        self.simulation
            .device
            .admit("person registry capacity while observing growth", 0)?;
        self.simulation.runtimes.demography = grown;
        self.simulation.metadata.next_identity = next_identity;
        self.simulation.snapshot.population = population;
        Ok(())
    }

    fn rebuild_enterprises(
        &mut self,
        records: &[PendingRecord],
        count: usize,
        newborns: usize,
    ) -> Result<()> {
        let mut state = self.simulation.download()?;
        let estimated = (state.actors.len() + count) as u64
            * self.simulation.scenario.fields() as u64
            * REBUILD_VALUE_BYTES
            + (state.people.len() + newborns) as u64 * REBUILD_PERSON_BYTES;
        self.simulation
            .device
            .memory_budget
            .admit_estimate("registry rebuild", estimated)?;
        for (record, sex) in records
            .iter()
            .filter_map(|record| Some((record, record.birth.sex()?)))
        {
            let identity = state.next_identity.person();
            state.next_identity = state
                .next_identity
                .advanced(1)
                .context("identity capacity exhausted")?;
            state.people.push(crate::domain::demography::Person {
                identity,
                household: state.actors.at(record.actor as usize).identity,
                age_days: 0,
                sex,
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
        enterprise::enter(&mut state, &self.simulation.scenario, &requests)?;
        enterprise::transitions(&mut state, &self.simulation.scenario, &requests)?;
        let timings = self.simulation.timings.clone();
        let readback = self.simulation.readback_bytes();
        self.simulation
            .replace(self.simulation.scenario.clone(), state)?;
        self.simulation.timings = timings;
        self.simulation.device.readbacks.carry(readback);
        Ok(())
    }
}
