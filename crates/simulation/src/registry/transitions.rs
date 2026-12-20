use super::commit::{
    apply_requests, grow_births, identity_after_births, newborn_count, observe_grown_population,
    ring_validation,
};
use super::{
    Lineage, RegistryBuffers, RegistryPlan, RegistrySource, RegistryTransition, growth::joined,
    records::PendingRecord, request::Request, settlement::SettlementBatch, staging::living_rows,
};
use crate::{Simulation, World};
use anyhow::Result;
use bad_econ_compute::gpu::tensor;
use bad_econ_domain::{ActorRows, ObservationSnapshot, State, landlords::RentalPlan};
use bad_econ_economy::{
    configuration::{Configuration, PropertyModel},
    towns::TownIndex,
    transport::TransportNetworks,
};
use bad_econ_enterprise::{
    companies::CompanyRoster, management::EnterpriseManagement, ownership::OwnershipRuntime,
};
use burn_wgpu::CubeTensor;

struct RegistryBindings {
    rows: Option<ActorRows>,
    buffers: RegistryBuffers,
}

impl RegistryBindings {
    fn install(world: &mut World, rows: Option<ActorRows>, buffers: RegistryBuffers) -> Self {
        Self {
            rows: rows.map(|rows| std::mem::replace(&mut world.metadata.actors, rows)),
            buffers: RegistryBuffers {
                actors: std::mem::replace(&mut world.economy.actors, buffers.actors),
                spatial: std::mem::replace(&mut world.economy.spatial, buffers.spatial),
            },
        }
    }

    fn commit(self, world: &mut World) {
        let reused = |current: &mut CubeTensor, previous| {
            if !tensor::same_buffer(current, &previous) {
                tensor::copy_contiguous(&world.device, current, &previous);
                *current = previous;
            }
        };
        reused(&mut world.economy.actors, self.buffers.actors);
        reused(&mut world.economy.spatial, self.buffers.spatial);
    }

    fn restore(self, world: &mut World) {
        if let Some(rows) = self.rows {
            world.metadata.actors = rows;
        }
        world.economy.actors = self.buffers.actors;
        world.economy.spatial = self.buffers.spatial;
    }
}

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
struct SettlementRuntimes {
    management: Option<EnterpriseManagement>,
    ownership: Option<OwnershipRuntime>,
    transport: Option<TransportNetworks>,
}

impl SettlementRuntimes {
    fn prepare(simulation: &Simulation, batch: &SettlementBatch) -> Result<Self> {
        let World {
            scenario,
            device,
            metadata,
            economy,
            ..
        } = &simulation.world;
        let actors = &metadata.actors;
        let companies = batch
            .companies
            .as_deref()
            .map(|companies| CompanyRoster::new(device, actors, companies));
        let management = batch.reorganizes().then(|| {
            let companies = companies.unwrap_or_else(|| {
                simulation
                    .subsystems
                    .enterprise
                    .management
                    .companies()
                    .clone()
            });
            EnterpriseManagement::new(device, actors, companies)
        });
        let ownership = (!batch.issues.is_empty())
            .then(|| OwnershipRuntime::new(device, actors.identities(), batch.issued(metadata)))
            .transpose()?;
        let config = &economy.config;
        let transport = batch.companies.as_ref().map(|companies| {
            let state = State {
                companies: companies.clone(),
                ownership: batch.issued(metadata).into_iter().cloned().collect(),
                ..metadata.clone()
            };
            config
                .modes()
                .updated(&config.transport, device, scenario, &state)
        });
        Ok(Self {
            management,
            ownership,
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
    runtimes: SettlementRuntimes,
    rentals: RentalPlan,
    towns: Option<TownIndex>,
}

impl RegistryIndexes {
    fn prepare(
        simulation: &Simulation,
        plan: &RegistryPlan,
        settlement: Option<&SettlementBatch>,
    ) -> Result<Self> {
        let World {
            scenario,
            device,
            clock,
            metadata,
            economy,
            ..
        } = &simulation.world;
        let actors = &metadata.actors;
        let config = &economy.config;
        let changed = match RentalSites::new(config, plan, settlement) {
            RentalSites::Unaffected => Vec::new(),
            RentalSites::Reassigned => plan.changed_rentals(settlement).collect(),
        };
        std::thread::scope(|scope| {
            let rentals = scope.spawn(|| config.plan_rentals(scenario, actors, changed));
            let runtimes = settlement
                .map(|batch| SettlementRuntimes::prepare(simulation, batch))
                .transpose()?
                .unwrap_or_default();
            Ok(Self {
                towns: match plan.transition {
                    RegistryTransition::Migration => {
                        config.towns.resurveyed(device, clock.day, actors)
                    }
                    _ => None,
                },
                rentals: joined(rentals),
                runtimes,
            })
        })
    }

    fn commit(self, simulation: &mut Simulation) {
        let World {
            device,
            metadata,
            economy,
            ..
        } = &mut simulation.world;
        let config = &mut economy.config;
        config.update_rentals(device, self.rentals);
        if let Some(towns) = self.towns {
            metadata.ground.clone_from(&towns.map.occupied);
            config.towns = towns;
        }
        if let Some(transport) = self.runtimes.transport {
            config.transport = transport;
        }
        if let Some(ownership) = self.runtimes.ownership {
            simulation.subsystems.enterprise.ownership = ownership;
        }
        if let Some(management) = self.runtimes.management {
            simulation.subsystems.enterprise.management = management;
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
        let indexes = || RegistryIndexes::prepare(simulation, plan, settlement);
        let audited = match RegistryObservation::new(records, settlement) {
            RegistryObservation::Existing => {
                simulation.world.faults().check()?;
                Self {
                    snapshot: simulation.snapshot.clone(),
                    indexes: indexes()?,
                }
            }
            RegistryObservation::Updated => {
                let observer = simulation.observer();
                let launched = observer.launch(ring_validation(None, settlement))?;
                simulation.world.device.flush()?;
                let indexes = indexes()?;
                Self {
                    snapshot: observer.collect(launched)?,
                    indexes,
                }
            }
        };
        simulation
            .world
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
    ) -> Result<()> {
        let current = &*self.simulation;
        let world = &current.world;
        let source = RegistrySource::of(world);
        let living = living_rows(source, births)?;
        let (planned, settlement) = std::thread::scope(|scope| {
            let planned = scope.spawn(|| plan.buffers(source, &world.economy.actors));
            let settlement = SettlementBatch::new(
                source,
                births,
                world.clock.day,
                Lineage {
                    registry: &current.migrations,
                    changes: &plan.migrations,
                    neighbors: plan.neighbors.as_ref(),
                },
                &living,
            );
            (joined(planned), settlement)
        });
        let mut settlement = settlement?;
        let mut buffers = planned.apply(world);
        if let Some(batch) = settlement.as_ref().filter(|batch| !batch.owners.is_empty()) {
            let rows = plan
                .actors
                .get_or_insert_with(|| world.metadata.actors.clone());
            batch.update_owners(rows);
            buffers.actors = batch.patch_owners(world, buffers.actors, rows);
        }
        let newborns = newborn_count(births);
        let next_identity = identity_after_births(current, newborns)?;
        let grown = match newborns {
            0 => None,
            _ => Some(grow_births(current, births)?),
        };
        let firms_moved = plan
            .arrivals()
            .any(|row| world.metadata.actors.is_firm(row));
        world
            .device
            .admit("registry capacity while preparing GPU transitions", 0)?;
        world.device.clear_except_fault(&world.economy.control);
        apply_requests(world.hosted()?, settlement.as_ref(), &current.petitions);
        let population = grown
            .as_ref()
            .map(|grown| observe_grown_population(current, grown))
            .transpose()?;
        let bindings =
            RegistryBindings::install(&mut self.simulation.world, plan.actors.take(), buffers);
        match AuditedRegistry::observe(self.simulation, &plan, births, settlement.as_ref()) {
            Ok(AuditedRegistry { snapshot, indexes }) => {
                indexes.commit(self.simulation);
                let World {
                    device,
                    metadata,
                    economy,
                    ..
                } = &mut self.simulation.world;
                if firms_moved {
                    economy.config.relocate_brokers(device, metadata);
                }
                if let Some(batch) = &mut settlement {
                    batch.update_shares(metadata);
                }
                metadata.next_identity = next_identity;
                if let Some(grown) = grown {
                    self.simulation.subsystems.demography = grown;
                }
                let actors = self.simulation.world.metadata.actors.len();
                self.simulation.migrations.update(actors, plan.migrations);
                self.simulation.snapshot = snapshot;
                if let Some(population) = population {
                    self.simulation.snapshot.population = population;
                }
                bindings.commit(&mut self.simulation.world);
                Ok(())
            }
            Err(error) => {
                bindings.restore(&mut self.simulation.world);
                Err(error)
            }
        }
    }
}
