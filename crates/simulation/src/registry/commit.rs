use super::{
    self as registry, RegistryPlan, entries::EntryGrowth, growth::commit_entries,
    records::PendingRecord, request::RequestWord, settlement::SettlementBatch,
    transitions::commit_registry,
};
use crate::reporting::observation::{DayAudit, observe_with_control};
use crate::{Simulation, runtime::day::admit_memory};
use anyhow::{Context, Result};
use bad_econ_core::gpu::ledger::Scope;
use bad_econ_core::{stream::StreamStore, world::TableStore};
use bad_econ_demography::Populace;
use bad_econ_domain::{
    ActorRows, Mergers, NextIdentity, ObservationSnapshot, Phase, Review, State,
    demography::{LivingState, Person, PopulationObservation},
};
use bad_econ_economy::accounting::audit::RingValidation;
use bad_econ_world::world::World;
use std::{cell::Cell, sync::Arc};

const REBUILD_VALUE_BYTES: u64 = 24;
const REBUILD_PERSON_BYTES: u64 = 144;

pub(super) fn ring_validation<'a>(
    entries: Option<&'a TableStore>,
    settlement: Option<&'a SettlementBatch>,
) -> RingValidation<'a> {
    RingValidation::Occupied {
        changed: entries
            .into_iter()
            .chain(settlement.map(|batch| &batch.settled))
            .collect(),
    }
}

fn request_count(records: &[PendingRecord]) -> usize {
    records
        .iter()
        .filter(|record| record.request.is_some())
        .count()
}

pub(super) fn newborn_count(records: &[PendingRecord]) -> usize {
    records
        .iter()
        .filter(|record| record.birth.sex().is_some())
        .count()
}

pub(super) fn apply_requests(
    world: &mut World,
    settlement: Option<&SettlementBatch>,
    petitions: StreamStore,
) -> Result<()> {
    match settlement {
        Some(batch) => batch.apply(world, petitions),
        None => {
            registry::apply(world, petitions);
            Ok(())
        }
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

const FORESEEN_ENTRIES: usize = 4_096;

pub(crate) fn commit_enterprises(simulation: &mut Simulation) -> Result<()> {
    let petitions = bad_econ_enterprise::propose(&simulation.world);
    let petitions = simulation.world.steps().run("allocate_households", || {
        bad_econ_enterprise::allocate_households(&simulation.world, petitions)
    });
    simulation.world.device.flush()?;
    let rows = simulation
        .world
        .metadata
        .actors
        .clone_for_growth(FORESEEN_ENTRIES);
    let records = simulation.world.steps().run("read_registry_changes", || {
        PendingRecord::read(&simulation.world.device, &petitions)
    })?;
    simulation.world.check()?;
    match (request_count(&records), newborn_count(&records)) {
        (0, 0) => {
            let audit = DayAudit::start(simulation, ring_validation(None, None));
            if let Some(snapshot) = audit.finish(simulation)? {
                simulation.snapshot = snapshot;
            }
            admit_memory(&simulation.world, Phase::Audit)
        }
        (0, _) => commit_births(simulation, &records, rows),
        _ => commit_requests(simulation, &records, petitions, rows),
    }
}

fn commit_requests(
    simulation: &mut Simulation,
    records: &[PendingRecord],
    petitions: StreamStore,
    rows: ActorRows,
) -> Result<()> {
    let scenario = &simulation.world.scenario;
    let metadata = &simulation.world.metadata;
    let migrations = &simulation.migrations;
    let copied = Cell::new(Some(rows));
    let rows = |additions| {
        copied
            .take()
            .unwrap_or_else(|| metadata.actors.clone_for_growth(additions))
    };
    match RegistryPlan::new(scenario, metadata, migrations, records, || rows(0))? {
        Some(plan) => commit_registry(simulation, plan, records, petitions),
        None => match EntryGrowth::new(scenario, metadata, migrations, records, rows)? {
            Some(growth) => commit_entries(simulation, growth, records),
            None => rebuild_enterprises(simulation, records),
        },
    }
}

fn commit_births(
    simulation: &mut Simulation,
    records: &[PendingRecord],
    rows: ActorRows,
) -> Result<()> {
    let audit = DayAudit::start(simulation, ring_validation(None, None));
    let snapshot = audit.finish(simulation)?;
    let next_identity = identity_after_births(simulation, newborn_count(records))?;
    let grown = grow_births(simulation, records)?;
    let population = observe_grown_population(simulation, &grown)?;
    simulation
        .world
        .device
        .admit("person registry capacity while observing growth", 0)?;
    simulation.demography = grown.settle(&mut simulation.world);
    let world = &mut simulation.world;
    world.metadata = Arc::new(State {
        next_identity,
        ..registry::with_actors(&world.metadata, rows)
    });
    if let Some(snapshot) = snapshot {
        simulation.snapshot = ObservationSnapshot {
            population,
            ..snapshot
        };
    }
    Ok(())
}

fn rebuild_enterprises(simulation: &mut Simulation, records: &[PendingRecord]) -> Result<()> {
    let mut state = simulation.download()?;
    let estimated = (state.actors.len() + request_count(records)) as u64
        * simulation.world.scenario.fields() as u64
        * REBUILD_VALUE_BYTES
        + (state.people.len() + newborn_count(records)) as u64 * REBUILD_PERSON_BYTES;
    simulation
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
    bad_econ_enterprise::enter(&mut state, &simulation.world.scenario, &requests)?;
    let formations = bad_econ_enterprise::transitions::settle_households(
        &mut state,
        &simulation.world.scenario,
        &requests,
        |row| row,
    )?;
    simulation
        .world
        .config()
        .towns
        .after_moves(simulation.world.clock.day, &mut state);
    let mut rebuilt = rebuilt(simulation, state)?;
    if !formations.is_empty() {
        bad_econ_enterprise::regrouping::form_wallets(&rebuilt.world, &formations);
        rebuilt.snapshot = observe_with_control(&rebuilt, RingValidation::All)?;
    }
    let before = std::mem::replace(simulation, rebuilt);
    simulation.previous = Some(Box::new(before));
    Ok(())
}

fn rebuilt(held: &Simulation, state: State) -> Result<Simulation> {
    let device = held.world.device.clone();
    let mut rebuilt = Simulation::from_state(held.world.scenario.clone(), state, device)?;
    rebuilt.timings.clone_from(&held.timings);
    rebuilt.world.device.readbacks.carry(held.readback_bytes());
    Ok(rebuilt)
}

pub(crate) fn review_firms(simulation: &mut Simulation) -> Result<()> {
    let world = &simulation.world;
    let actors = &world.metadata.actors;
    let grouped = actors.first_firm() == world.scenario.population_rows()
        && actors.len() == actors.first_firm() + actors.firms();
    match Review::on(&world.scenario, actors.len(), world.clock.day) {
        Review::Resting => Ok(()),
        Review::Due => world.device.meter.clone().within(
            Scope::Stage,
            || "firm_review".into(),
            || match grouped {
                true => registry::review::apply(simulation),
                false => regroup_firms(simulation),
            },
        ),
    }
}

fn regroup_firms(simulation: &mut Simulation) -> Result<()> {
    let state = simulation.download()?;
    let mergers = Mergers::of(&simulation.world.scenario, &state);
    match mergers.is_empty() {
        true => Ok(()),
        false => {
            let mut regrouped = rebuilt(simulation, mergers.settled())?;
            regrouped.status = simulation.status.clone();
            *simulation = regrouped;
            Ok(())
        }
    }
}
