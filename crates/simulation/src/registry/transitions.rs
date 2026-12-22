use super::commit::{
    apply_requests, grow_births, identity_after_births, newborn_count, observe_grown_population,
    ring_validation,
};
use super::{
    Lineage, RegistryPlan, RegistrySource, RegistryTransition, growth::joined,
    records::PendingRecord, request::Request, settlement::SettlementBatch, staging::living_rows,
    with_actors,
};
use crate::{Simulation, World};
use anyhow::Result;
use bad_econ_core::{stream::StreamStore, table::TableName, world::TableStore};
use bad_econ_domain::{ObservationSnapshot, State, landlords::RentalRegistry};
use bad_econ_economy::{
    configuration::{Configuration, Configured, PropertyModel},
    towns::Resurvey,
    transport::TransportNetworks,
};
use bad_econ_enterprise::{companies, management, ownership};
use bad_econ_world::tables::Profile;
use std::sync::Arc;

enum RegistryObservation {
    Existing,
    Updated,
}

impl RegistryObservation {
    fn new(records: &[PendingRecord], settlement: Option<&SettlementBatch>) -> Self {
        match (
            settlement,
            records.iter().all(|record| {
                matches!(
                    record.request.decode(),
                    Request::None | Request::Produce(_) | Request::Estate | Request::Expand(_)
                )
            }),
        ) {
            (None, true) => Self::Existing,
            _ => Self::Updated,
        }
    }
}

#[derive(Default)]
struct Reorganization {
    holdings: Vec<TableStore>,
    transport: Option<TransportNetworks>,
}

impl Reorganization {
    fn prepare(world: &World, batch: &SettlementBatch) -> Result<Self> {
        let World {
            scenario, metadata, ..
        } = world;
        let device = &world.device;
        let actors = &metadata.actors;
        let config = world.config();
        let sites = batch.companies.as_deref();
        let roster = sites.map(|sites| companies::roster(device, actors, sites));
        let owned = batch
            .reorganizes()
            .then(|| management::holdings(device, actors));
        let shares = (!batch.issues.is_empty())
            .then(|| ownership::shares(device, actors.identities(), batch.issued(metadata)))
            .transpose()?;
        let transport = sites.map(|sites| {
            let state = State {
                companies: sites.to_vec(),
                ownership: batch.issued(metadata).into_iter().cloned().collect(),
                ..State::clone(metadata)
            };
            config
                .modes()
                .updated(&config.transport, device, scenario, &state)
        });
        Ok(Self {
            holdings: roster
                .into_iter()
                .chain(owned)
                .flatten()
                .chain(shares)
                .collect(),
            transport,
        })
    }
}

enum RentalSites {
    Unaffected,
    Reassigned,
}

impl RentalSites {
    fn new(
        config: &Configuration,
        plan: &RegistryPlan,
        settlement: Option<&SettlementBatch>,
    ) -> Self {
        match (
            settlement.filter(|batch| batch.reorganizes()),
            plan.transition,
            config.property,
            config.rental_businesses,
        ) {
            (Some(_), _, _, _)
            | (_, RegistryTransition::Migration, PropertyModel::Regional, _)
            | (_, RegistryTransition::Migration, _, 1..) => Self::Reassigned,
            _ => Self::Unaffected,
        }
    }
}

struct RegistryIndexes {
    reorganization: Reorganization,
    rentals: Option<RentalRegistry>,
    towns: Option<Resurvey>,
}

impl RegistryIndexes {
    fn prepare(
        world: &World,
        plan: &RegistryPlan,
        settlement: Option<&SettlementBatch>,
    ) -> Result<Self> {
        let actors = &world.metadata.actors;
        let config = world.config();
        let changed = match RentalSites::new(config, plan, settlement) {
            RentalSites::Unaffected => Vec::new(),
            RentalSites::Reassigned => plan.changed_rentals(settlement).collect(),
        };
        std::thread::scope(|scope| {
            let rentals = scope.spawn(|| config.plan_rentals(&world.scenario, actors, changed));
            let reorganization = settlement
                .map(|batch| Reorganization::prepare(world, batch))
                .transpose()?
                .unwrap_or_default();
            Ok(Self {
                towns: match plan.transition {
                    RegistryTransition::Migration => {
                        config.towns.resurveyed(world, world.clock.day, actors)?
                    }
                    _ => None,
                },
                rentals: joined(rentals),
                reorganization,
            })
        })
    }

    fn commit(self, world: &mut World, trade: TradeSites) {
        let device = world.device.clone();
        let mut config = world.config().clone();
        self.towns.iter().for_each(|survey| {
            let occupied = survey.towns.map.occupied.clone();
            world.revise(|metadata| metadata.ground = occupied);
            world.keep(survey.bulletins.clone());
        });
        let rentals = self.rentals.map(|rentals| {
            config.let_by(rentals);
            config.rental_tables(&device)
        });
        let surveyed = self.towns.map(|survey| {
            let tables = survey.towns.tables();
            config.towns = survey.towns;
            tables
        });
        let transport = self.reorganization.transport;
        let rerouted = transport.is_some();
        config.transport = transport.unwrap_or(config.transport);
        let brokers = match trade {
            TradeSites::Moved => config.relocate_brokers(&device, &world.metadata),
            TradeSites::Settled => None,
        };
        let rolls = rentals
            .into_iter()
            .flatten()
            .chain(surveyed.into_iter().flatten())
            .chain(brokers)
            .collect::<Vec<_>>();
        match (rerouted, rolls.is_empty()) {
            (false, true) => (),
            _ => world.reconfigure(Configured { config, rolls }),
        }
        world.adopt(self.reorganization.holdings);
    }
}

enum TradeSites {
    Settled,
    Moved,
}

impl TradeSites {
    fn of(world: &World, plan: &RegistryPlan) -> Self {
        let firms = &world.metadata.actors;
        match plan.arrivals().any(|row| firms.is_firm(row)) {
            true => Self::Moved,
            false => Self::Settled,
        }
    }
}

struct AuditedRegistry {
    snapshot: ObservationSnapshot,
    indexes: RegistryIndexes,
}

impl AuditedRegistry {
    fn observe(
        simulation: &Simulation,
        plan: &RegistryPlan,
        records: &[PendingRecord],
        settlement: Option<&SettlementBatch>,
    ) -> Result<Self> {
        let world = &simulation.world;
        let indexes = || RegistryIndexes::prepare(world, plan, settlement);
        let audited = match RegistryObservation::new(records, settlement) {
            RegistryObservation::Existing => {
                world.check()?;
                Self {
                    snapshot: simulation.snapshot.clone(),
                    indexes: indexes()?,
                }
            }
            RegistryObservation::Updated => {
                let observer = simulation.observer();
                let launched = observer.launch(ring_validation(None, settlement));
                world.device.flush()?;
                let indexes = indexes()?;
                Self {
                    snapshot: observer.collect(launched)?,
                    indexes,
                }
            }
        };
        world
            .device
            .admit("registry capacity while auditing GPU transitions", 0)?;
        Ok(audited)
    }
}

pub(crate) struct TransitionCommit<'a> {
    simulation: &'a mut Simulation,
}

impl<'a> TransitionCommit<'a> {
    pub(crate) fn new(simulation: &'a mut Simulation) -> Self {
        Self { simulation }
    }

    pub(crate) fn commit_registry(
        &mut self,
        mut plan: RegistryPlan,
        births: &[PendingRecord],
        petitions: StreamStore,
    ) -> Result<()> {
        let simulation = &mut *self.simulation;
        let world = &simulation.world;
        let source = RegistrySource::of(world);
        let held = world.table(Profile::NAME);
        let living = living_rows(source, births)?;
        let (revision, settlement) = std::thread::scope(|scope| {
            let revision = scope.spawn(|| plan.revision(source, held));
            let settlement = SettlementBatch::new(
                source,
                births,
                Lineage {
                    registry: &simulation.migrations,
                    changes: &plan.migrations,
                    neighbors: plan.neighbors.as_ref(),
                },
                &living,
            );
            (joined(revision), settlement)
        });
        let mut settlement = settlement?;
        let mut profiles = revision.map(|revision| revision.run(&world.device));
        if let Some(batch) = settlement.as_ref().filter(|batch| !batch.owners.is_empty()) {
            let rows = plan
                .actors
                .get_or_insert_with(|| world.metadata.actors.clone());
            batch.update_owners(rows);
            let held = profiles.as_ref().unwrap_or(held);
            profiles = Some(batch.reowned(source, held, rows));
        }
        let newborns = newborn_count(births);
        let next_identity = identity_after_births(simulation, newborns)?;
        let grown = match newborns {
            0 => None,
            _ => Some(grow_births(simulation, births)?),
        };
        let trade = TradeSites::of(world, &plan);
        world
            .device
            .admit("registry capacity while preparing GPU transitions", 0)?;
        world.clear_progress();
        apply_requests(&mut simulation.world, settlement.as_ref(), petitions)?;
        let population = grown
            .as_ref()
            .map(|grown| observe_grown_population(simulation, grown))
            .transpose()?;
        let world = &mut simulation.world;
        world.adopt(profiles);
        plan.actors.take().into_iter().for_each(|rows| {
            world.metadata = Arc::new(with_actors(&world.metadata, rows));
        });
        let AuditedRegistry { snapshot, indexes } =
            AuditedRegistry::observe(simulation, &plan, births, settlement.as_ref())?;
        let world = &mut simulation.world;
        indexes.commit(world, trade);
        settlement
            .iter_mut()
            .for_each(|batch| world.revise(|metadata| batch.exchange_shares(metadata)));
        grown.into_iter().for_each(|grown| {
            world.revise(|metadata| metadata.next_identity = next_identity);
            simulation.demography = grown.settle(world);
        });
        let actors = world.metadata.actors.len();
        simulation.migrations.update(actors, plan.migrations);
        simulation.snapshot = snapshot;
        if let Some(population) = population {
            simulation.snapshot.population = population;
        }
        Ok(())
    }
}
