use super::{
    self as registry, RegistryPlan,
    entries::EntryGrowth,
    records::{PendingRecord, RecordBuffers},
    request::RequestWord,
    settlement::SettlementBatch,
};
use crate::Simulation;
use anyhow::{Context, Result};
use bad_econ_demography::DemographyRuntime;
use bad_econ_domain::{
    NextIdentity,
    demography::{LivingState, Person, PopulationObservation},
};
use bad_econ_economy::{accounting::audit::RingValidation, buffers::DeviceEconomy};
use burn_wgpu::CubeTensor;

const REBUILD_VALUE_BYTES: u64 = 24;
const REBUILD_PERSON_BYTES: u64 = 144;

pub(super) fn ring_validation<'a>(
    entries: Option<&'a CubeTensor>,
    settlement: Option<&'a SettlementBatch>,
) -> RingValidation<'a> {
    match (entries, settlement) {
        (None, None) => RingValidation::Unchanged,
        (None, Some(batch)) => RingValidation::Selected(&batch.selection.rows),
        (Some(entries), None) => RingValidation::Selected(entries),
        (Some(entries), Some(batch)) => RingValidation::Changed {
            entries,
            settlements: &batch.selection.rows,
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

pub(super) fn identity_after_births(
    simulation: &Simulation,
    newborns: usize,
) -> Result<NextIdentity> {
    simulation
        .world
        .metadata
        .next_identity
        .advanced(newborns)
        .context("identity capacity exhausted")
}

pub(super) fn observe_grown_population(
    simulation: &Simulation,
    grown: &DemographyRuntime,
) -> Result<PopulationObservation> {
    let host = simulation.world.hosted()?;
    grown.remap_workers_from(&host, &simulation.subsystems.demography);
    grown.observation(&host)
}

pub(super) fn grow_births(
    simulation: &Simulation,
    births: &[PendingRecord],
) -> Result<DemographyRuntime> {
    simulation.subsystems.demography.grow_births(
        &simulation.world.hosted()?,
        births,
        simulation.world.metadata.next_identity,
        &simulation.subsystems.economy.market.work.scratch,
    )
}

pub(crate) struct EnterpriseCommit<'a> {
    simulation: &'a mut Simulation,
}

impl<'a> EnterpriseCommit<'a> {
    pub(crate) fn new(simulation: &'a mut Simulation) -> Self {
        Self { simulation }
    }

    pub(crate) fn commit_enterprises(&mut self) -> Result<()> {
        let world = &self.simulation.world;
        let market = &self.simulation.subsystems.economy.market;
        let buffers = RecordBuffers {
            requests: &self.simulation.enterprise_requests,
            births: self.simulation.subsystems.demography.birth_buffer(),
            scratch: &market.work.scratch,
            records: &self.simulation.enterprise_records,
        };
        bad_econ_enterprise::propose(
            &world.hosted()?,
            &world.economy.spatial,
            self.simulation.subsystems.enterprise.management.companies(),
            buffers,
        );
        let records = buffers.read(&world.device)?;
        let requests = records
            .iter()
            .filter(|record| record.request.is_some())
            .count();
        let newborns = newborn_count(&records);
        match (requests, newborns) {
            (0, 0) => Ok(()),
            (0, _) => self.commit_births(&records, newborns),
            _ => self.commit_requests(&records, requests, newborns),
        }
    }

    fn commit_requests(
        &mut self,
        records: &[PendingRecord],
        requests: usize,
        newborns: usize,
    ) -> Result<()> {
        let scenario = &self.simulation.world.scenario;
        let metadata = &self.simulation.world.metadata;
        let migrations = &self.simulation.migrations;
        match RegistryPlan::new(scenario, metadata, migrations, records, 0)? {
            Some(plan) => self.simulation.transitions().commit_registry(plan, records),
            None => match EntryGrowth::new(scenario, metadata, migrations, records)? {
                Some(growth) => self.simulation.entries().commit_entries(growth, records),
                None => self.rebuild_enterprises(records, requests, newborns),
            },
        }
    }

    fn commit_births(&mut self, records: &[PendingRecord], newborns: usize) -> Result<()> {
        let next_identity = identity_after_births(self.simulation, newborns)?;
        let grown = grow_births(self.simulation, records)?;
        let population = observe_grown_population(self.simulation, &grown)?;
        self.simulation
            .world
            .device
            .admit("person registry capacity while observing growth", 0)?;
        self.simulation.subsystems.demography = grown;
        self.simulation.world.metadata.next_identity = next_identity;
        self.simulation.snapshot.population = population;
        Ok(())
    }

    fn rebuild_enterprises(
        &mut self,
        records: &[PendingRecord],
        requests: usize,
        newborns: usize,
    ) -> Result<()> {
        let mut state = self.simulation.download()?;
        let estimated = (state.actors.len() + requests) as u64
            * self.simulation.world.scenario.fields() as u64
            * REBUILD_VALUE_BYTES
            + (state.people.len() + newborns) as u64 * REBUILD_PERSON_BYTES;
        self.simulation
            .world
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
            state.people.push(Person {
                identity,
                household: state.actors.at(record.actor as usize).identity,
                age_days: 0,
                sex,
                state: LivingState::Living,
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
        bad_econ_enterprise::enter(&mut state, &self.simulation.world.scenario, &requests)?;
        bad_econ_enterprise::transitions(&mut state, &self.simulation.world.scenario, &requests)?;
        state.ground = self
            .simulation
            .world
            .economy
            .config
            .towns
            .ground_after_moves(self.simulation.world.clock.day, &state.actors);
        let timings = self.simulation.timings.clone();
        let readback = self.simulation.readback_bytes();
        self.simulation
            .replace(self.simulation.world.scenario.clone(), state)?;
        self.simulation.timings = timings;
        self.simulation.world.device.readbacks.carry(readback);
        Ok(())
    }
}
