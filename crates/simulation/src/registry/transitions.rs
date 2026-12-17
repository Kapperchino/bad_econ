use super::commit::{
    apply_records, grow_births, identity_after_births, newborn_count, observe_grown_population,
    ring_validation,
};
use super::{
    CapacityUpdate, RegistryBuffers, RegistryPlan, RegistrySource, RegistryTransition,
    records::PendingRecord, request::Request, settlement::SettlementBatch,
};
use crate::{Simulation, World};
use anyhow::{Context, Result};
use bad_econ_compute::gpu::tensor;
use bad_econ_domain::ActorRows;
use bad_econ_economy::{configuration::PropertyModel, transport::TransportNetworks};
use bad_econ_enterprise::{management::EnterpriseManagement, ownership::OwnershipRuntime};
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
    fn prepare(world: &World, plan: &mut RegistryPlan, batch: &SettlementBatch) -> Result<Self> {
        let device = &world.device;
        let mut staged = None;
        let mut metadata = || world.metadata.clone();
        if let Some(companies) = &batch.companies {
            staged
                .get_or_insert_with(&mut metadata)
                .companies
                .clone_from(companies);
        }
        let management = (!batch.owners.is_empty() || batch.companies.is_some()).then(|| {
            let actors = plan
                .actors
                .get_or_insert_with(|| world.metadata.actors.clone());
            batch.update_owners(actors);
            let state = staged.get_or_insert_with(&mut metadata);
            state.actors.clone_from(actors);
            EnterpriseManagement::new(device, state)
        });
        let ownership = batch
            .ownership
            .as_ref()
            .map(|ownership| {
                let state = staged.get_or_insert_with(&mut metadata);
                state.ownership.clone_from(ownership);
                OwnershipRuntime::new(device, state)
            })
            .transpose()?;
        let config = &world.economy.config;
        let transport = batch.companies.as_ref().map(|_| {
            let state = staged.get_or_insert_with(&mut metadata);
            config
                .modes()
                .updated(&config.transport, device, &world.scenario, state)
        });
        Ok(Self {
            management,
            ownership,
            transport,
        })
    }

    fn commit(self, simulation: &mut Simulation) {
        if let Some(ownership) = self.ownership {
            simulation.subsystems.enterprise.ownership = ownership;
        }
        if let Some(management) = self.management {
            simulation.subsystems.enterprise.management = management;
        }
        if let Some(transport) = self.transport {
            simulation.world.economy.config.transport = transport;
        }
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
        let mut settlement = SettlementBatch::new(
            RegistrySource::of(world),
            births,
            world.clock.day,
            &plan.migrations,
        )?;
        let runtimes = settlement
            .as_ref()
            .map(|batch| SettlementRuntimes::prepare(world, &mut plan, batch))
            .transpose()?
            .unwrap_or_default();
        let newborns = newborn_count(births);
        let next_identity = identity_after_births(current, newborns)?;
        let grown = match newborns {
            0 => None,
            _ => Some(grow_births(current, births)?),
        };
        let rows = match plan.transition {
            RegistryTransition::Capacity(CapacityUpdate::Rebuild)
            | RegistryTransition::Migration => {
                plan.actors.as_ref().context("missing changed actor rows")?
            }
            _ => plan.actors.as_ref().unwrap_or(&world.metadata.actors),
        };
        let firms_moved = plan.arrivals().any(|row| rows.is_firm(row));
        let buffers = RegistryBuffers {
            spatial: match plan.transition {
                RegistryTransition::Migration => plan.migrate_spatial(world, rows),
                _ => world.economy.spatial.clone(),
            },
            actors: plan.patch_actors(
                world,
                &world.economy.actors,
                rows,
                &current.enterprise_requests,
                settlement.as_ref(),
            ),
        };
        world
            .device
            .admit("registry capacity while preparing GPU transitions", 0)?;
        world.device.clear_except_fault(&world.economy.control);
        apply_records(
            world.gpu(),
            settlement.as_ref(),
            &current.enterprise_requests,
            &current.subsystems.economy.market.work.scratch,
            &world.economy.control,
            world.clock.kernel_day()?,
        );
        let population = grown
            .as_ref()
            .map(|grown| observe_grown_population(current, grown))
            .transpose()?;
        let bindings =
            RegistryBindings::install(&mut self.simulation.world, plan.actors.take(), buffers);
        let rings = ring_validation(None, settlement.as_ref());
        let observation = match RegistryObservation::new(births, settlement.as_ref()) {
            RegistryObservation::Existing => self
                .simulation
                .world
                .faults()
                .check()
                .map(|_| self.simulation.snapshot.clone()),
            RegistryObservation::Updated => self.simulation.observer().observe_with_control(rings),
        }
        .and_then(|observation| {
            self.simulation
                .world
                .device
                .admit("registry capacity while auditing GPU transitions", 0)?;
            Ok(observation)
        });
        match observation {
            Ok(snapshot) => {
                let World {
                    scenario,
                    device,
                    clock,
                    metadata,
                    economy,
                    ..
                } = &mut self.simulation.world;
                let config = &mut economy.config;
                match (
                    &runtimes.management,
                    plan.transition,
                    config.property,
                    config.rental_businesses,
                ) {
                    (Some(_), _, _, _)
                    | (_, RegistryTransition::Migration, PropertyModel::Regional, _)
                    | (_, RegistryTransition::Migration, _, 1..) => {
                        config.update_rentals(
                            device,
                            scenario,
                            metadata,
                            plan.changed_rentals(settlement.as_ref()),
                        );
                    }
                    _ => (),
                }
                if let RegistryTransition::Migration = plan.transition {
                    config.towns = config
                        .towns
                        .after_moves(device, clock.day, &metadata.actors);
                    metadata.ground.clone_from(&config.towns.map.occupied);
                }
                if firms_moved {
                    config.relocate_brokers(device, metadata);
                }
                if let Some(batch) = &mut settlement {
                    batch.update_shares(metadata);
                }
                metadata.next_identity = next_identity;
                runtimes.commit(self.simulation);
                if let Some(grown) = grown {
                    self.simulation.subsystems.demography = grown;
                }
                self.simulation.migrations = plan.migrations;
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
