use super::{
    self as registry, RegistryPlan, entries::EntryGrowth, records::PendingRecord,
    request::RequestWord, settlement::SettlementBatch,
};
use crate::{
    Simulation,
    runtime::{day::admit_memory, undo::Undo},
};
use anyhow::{Context, Result};
use bad_econ_core::{stream::StreamStore, world::TableStore};
use bad_econ_demography::Populace;
use bad_econ_domain::{
    ActorRows, NextIdentity, Phase,
    demography::{LivingState, Person, PopulationObservation},
};
use bad_econ_economy::accounting::audit::RingValidation;
use bad_econ_enterprise::HouseholdIndex;
use bad_econ_world::world::World;
use std::cell::Cell;

const REBUILD_VALUE_BYTES: u64 = 24;
const REBUILD_PERSON_BYTES: u64 = 144;

pub(super) fn ring_validation<'a>(
    entries: Option<&'a TableStore>,
    settlement: Option<&'a SettlementBatch>,
) -> RingValidation<'a> {
    match (entries, settlement) {
        (None, None) => RingValidation::Unchanged,
        (None, Some(batch)) => RingValidation::Selected(&batch.settled),
        (Some(entries), None) => RingValidation::Selected(entries),
        (Some(entries), Some(batch)) => RingValidation::Changed {
            entries,
            settlements: &batch.settled,
        },
    }
}

pub(super) fn newborn_count(records: &[PendingRecord]) -> usize {
    records
        .iter()
        .filter(|record| record.birth.sex().is_some())
        .count()
}

pub(super) fn apply_requests(
    world: &World,
    settlement: Option<&SettlementBatch>,
    petitions: StreamStore,
) {
    match settlement {
        Some(batch) => batch.apply(world, petitions),
        None => registry::apply(world, petitions),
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
    grown: &Populace,
) -> Result<PopulationObservation> {
    grown.remap_workers_from(&simulation.world, &simulation.populace());
    grown.observe(&simulation.world)
}

pub(super) fn grow_births(simulation: &Simulation, births: &[PendingRecord]) -> Result<Populace> {
    simulation.populace().grow_births(
        &simulation.world.device,
        births,
        simulation.world.metadata.next_identity,
    )
}

struct Foresight {
    rows: ActorRows,
    neighbors: HouseholdIndex,
}

impl Foresight {
    const ENTRIES: usize = 4_096;

    fn of(actors: &ActorRows) -> Self {
        Self {
            rows: actors.clone_for_growth(Self::ENTRIES),
            neighbors: HouseholdIndex::new(actors, 0..actors.len()),
        }
    }
}

pub(crate) struct EnterpriseCommit<'a> {
    simulation: &'a mut Simulation,
}

impl<'a> EnterpriseCommit<'a> {
    pub(crate) fn new(simulation: &'a mut Simulation) -> Self {
        Self { simulation }
    }

    pub(crate) fn commit_enterprises(&mut self) -> Result<()> {
        let petitions = bad_econ_enterprise::propose(&self.simulation.world);
        self.simulation.world.device.flush()?;
        let foresight = Foresight::of(&self.simulation.world.metadata.actors);
        let records = PendingRecord::read(&self.simulation.world.device, &petitions)?;
        let requests = records
            .iter()
            .filter(|record| record.request.is_some())
            .count();
        let newborns = newborn_count(&records);
        match (requests, newborns) {
            (0, 0) => admit_memory(&self.simulation.world, Phase::Audit),
            (0, _) => self.commit_births(&records, newborns),
            _ => self.commit_requests(&records, petitions, newborns, foresight),
        }
    }

    fn commit_requests(
        &mut self,
        records: &[PendingRecord],
        petitions: StreamStore,
        newborns: usize,
        foresight: Foresight,
    ) -> Result<()> {
        let scenario = &self.simulation.world.scenario;
        let metadata = &self.simulation.world.metadata;
        let migrations = &self.simulation.migrations;
        let Foresight { rows, neighbors } = foresight;
        let copied = Cell::new(Some(rows));
        let rows = |additions| {
            copied
                .take()
                .unwrap_or_else(|| metadata.actors.clone_for_growth(additions))
        };
        match RegistryPlan::over(scenario, metadata, migrations, records, || rows(0))? {
            Some(plan) => self.simulation.transitions().commit_registry(
                plan.knowing(neighbors),
                records,
                petitions,
            ),
            None => match EntryGrowth::over(scenario, metadata, migrations, records, rows)? {
                Some(growth) => self.simulation.entries().commit_entries(growth, records),
                None => self.rebuild_enterprises(records, newborns),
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
        let simulation = &mut *self.simulation;
        let grown = grown.settle(&mut simulation.world);
        let demography = std::mem::replace(&mut simulation.demography, grown);
        let metadata = &mut simulation.world.metadata;
        let next_identity = std::mem::replace(&mut metadata.next_identity, next_identity);
        simulation.snapshot.population = population;
        simulation.revise(|revision| {
            revision.demography = Some(demography);
            revision.next_identity = Some(next_identity);
        });
        Ok(())
    }

    fn rebuild_enterprises(&mut self, records: &[PendingRecord], newborns: usize) -> Result<()> {
        let mut state = self.simulation.download()?;
        let requests = records
            .iter()
            .filter(|record| record.request.is_some())
            .count();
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
            .config()
            .towns
            .ground_after_moves(self.simulation.world.clock.day, &state.actors);
        let held = &*self.simulation;
        let device = held.world.device.clone();
        let mut rebuilt = Simulation::from_state(held.world.scenario.clone(), state, device)?;
        rebuilt.timings.clone_from(&held.timings);
        rebuilt.world.device.readbacks.carry(held.readback_bytes());
        let before = std::mem::replace(self.simulation, rebuilt);
        self.simulation.undo = Some(Undo::Rebuilt(Box::new(before)));
        Ok(())
    }
}
