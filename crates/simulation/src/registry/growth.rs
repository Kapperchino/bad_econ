use super::commit::{
    apply_requests, grow_births, identity_after_births, newborn_count, ring_validation,
};
use super::entries::{EntryBatch, EntryGrowth, registry_stride};
use super::{
    Lineage, ProfileChanges, RegistrySource, records::PendingRecord, settlement::SettlementBatch,
    staging::living_rows,
};
use crate::{Simulation, World};
use anyhow::Result;
use bad_econ_core::{operator::append_rows, table::TableName};
use bad_econ_domain::ActorRows;
use bad_econ_economy::market::feedback;
use bad_econ_world::{
    commerce::portfolios,
    tables::{Actor, Profile},
};

const ACTOR_GROWTH_BYTES: u64 = 192;

fn make_room(world: &mut World, actors: &ActorRows) -> Result<usize> {
    let count = actors.len();
    let held = world.config().state_stride as usize;
    let actor_bytes = count as u64 * ACTOR_GROWTH_BYTES;
    let bytes = |stride| world.growth_bytes(&world.ledger_growth(count, stride)) + actor_bytes;
    let stride = match count > held {
        true => registry_stride(
            &world.scenario,
            actors,
            world.device.headroom(bytes(count))?,
        ),
        false => held,
    };
    world.device.admit("registry growth", bytes(stride))?;
    let growth = world.ledger_growth(count, stride);
    world.grow(growth);
    Ok(stride)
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
        let simulation = &mut *self.simulation;
        let newborns = newborn_count(births);
        let next_identity = identity_after_births(simulation, newborns)?;
        let source = RegistrySource::of(&simulation.world);
        let batch = EntryBatch::new(source, &entries, &mut plan, next_identity)?;
        let count = batch.metadata.actors.len();
        let stride = make_room(&mut simulation.world, &batch.metadata.actors)?;
        let world = &simulation.world;
        let device = &world.device;
        world.amend::<Actor>(&batch.patches(world.table(Actor::NAME)));
        let grown = RegistrySource {
            metadata: &batch.metadata,
            world,
        };
        let mut settlement = SettlementBatch::new(
            grown,
            &entries.transitions,
            Lineage {
                registry: &simulation.migrations,
                changes: &plan.migrations,
                neighbors: None,
            },
            &living_rows(grown, &entries.transitions)?,
        )?;
        let mut metadata = batch.metadata;
        if let Some(mut actors) = plan.actors.take() {
            actors.extend(metadata.actors.iter_from(actors.len()));
            metadata.actors = actors;
        }
        if let Some(batch) = &mut settlement {
            batch.update_owners(&mut metadata.actors);
            batch.exchange_shares(&mut metadata);
        }
        let rental_changes = plan
            .changed_rentals(settlement.as_ref())
            .collect::<Vec<_>>();
        let source = RegistrySource::of(world);
        let previous = &world.metadata.actors;
        let (mut config, holdings) = std::thread::scope(|scope| {
            let holdings = scope.spawn(|| {
                super::holdings(
                    device,
                    &metadata.actors,
                    &metadata.companies,
                    &metadata.ownership,
                )
            });
            let config = world.config().updated_for_registry(
                device,
                &world.scenario,
                previous,
                &metadata,
                &rental_changes,
                &batch.brokers,
            );
            (config, joined(holdings))
        });
        let holdings = holdings?;
        config.set_state_stride(device, stride as u32);
        let profiles = world.table(Profile::NAME);
        let extended = append_rows(
            device,
            profiles,
            &source
                .profiles(&metadata.actors)
                .rows(device, previous.len()..count),
        );
        let petitions = PendingRecord::listed(device, &entries.transitions, count);
        let reowned = settlement
            .iter()
            .flat_map(|batch| batch.owners.iter().map(|change| change.firm));
        let described = source
            .revision(
                profiles,
                ProfileChanges {
                    previous,
                    current: &metadata.actors,
                    rows: plan
                        .changed_rows()
                        .chain(reowned)
                        .filter(|&row| row < previous.len())
                        .collect(),
                },
            )
            .run(device);
        config.towns = config
            .towns
            .after_moves(device, world.clock.day, &metadata.actors);
        metadata.ground.clone_from(&config.towns.map.occupied);
        let held = simulation.populace();
        let populace = match newborns {
            0 => held.clone(),
            _ => grow_births(simulation, births)?,
        }
        .form_households(world, &batch.formations, count)?;
        let research = simulation
            .research
            .as_ref()
            .map(|research| research.with_actors(&metadata.actors))
            .transpose()?;

        let world = &mut simulation.world;
        let returns = feedback::table(&world.device, count);
        world.grow(portfolios::growth(config.trading_firms()));
        world.reconfigure(config);
        world.adopt(holdings.into_iter().chain([extended, returns]));
        world.clear_progress();
        apply_requests(world, settlement.as_ref(), petitions);
        world.adopt([described]);
        let demography = populace.clone().settle(world);
        populace.remap_workers_from(world, &held);
        let metadata = std::mem::replace(&mut world.metadata, metadata);
        let demography = std::mem::replace(&mut simulation.demography, demography);
        simulation.revise(|revision| {
            revision.metadata = Some(metadata);
            revision.demography = Some(demography);
        });
        let rings = ring_validation(Some(&batch.changed), settlement.as_ref());
        simulation.snapshot = simulation.observer().observe_with_control(rings)?;
        simulation.world.device.admit("registry allocation", 0)?;
        simulation.research = research;
        simulation.migrations.update(count, plan.migrations);
        Ok(())
    }
}

pub(super) fn joined<T>(handle: std::thread::ScopedJoinHandle<'_, T>) -> T {
    handle
        .join()
        .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
}
