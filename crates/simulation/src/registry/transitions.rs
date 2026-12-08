use super::commit::{apply_records, newborn_count, ring_validation};
use super::{
    self as registry, records::PendingRecord, request::Request, settlement::SettlementBatch,
};
use crate::Simulation;
use anyhow::{Context, Result};
use bad_econ_compute::gpu::tensor;
use bad_econ_economy::{configuration, transport::railway};
use bad_econ_enterprise::{management, ownership};

struct RegistryBindings {
    rows: Option<bad_econ_domain::ActorRows>,
    buffers: registry::RegistryBuffers,
}

impl RegistryBindings {
    fn install(
        simulation: &mut Simulation,
        rows: Option<bad_econ_domain::ActorRows>,
        buffers: registry::RegistryBuffers,
    ) -> Self {
        Self {
            rows: rows.map(|rows| std::mem::replace(&mut simulation.world.metadata.actors, rows)),
            buffers: registry::RegistryBuffers {
                actors: std::mem::replace(&mut simulation.world.economy.actors, buffers.actors),
                spatial: std::mem::replace(&mut simulation.world.economy.spatial, buffers.spatial),
            },
        }
    }

    fn commit(self, simulation: &mut Simulation) {
        let reused = |current: &mut burn_wgpu::CubeTensor, previous| {
            if !tensor::same_buffer(current, &previous) {
                tensor::copy_contiguous(&simulation.world.device, current, &previous);
                *current = previous;
            }
        };
        reused(&mut simulation.world.economy.actors, self.buffers.actors);
        reused(&mut simulation.world.economy.spatial, self.buffers.spatial);
    }

    fn restore(self, simulation: &mut Simulation) {
        if let Some(rows) = self.rows {
            simulation.world.metadata.actors = rows;
        }
        simulation.world.economy.actors = self.buffers.actors;
        simulation.world.economy.spatial = self.buffers.spatial;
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
    management: Option<management::EnterpriseManagement>,
    ownership: Option<ownership::OwnershipRuntime>,
    railway: Option<railway::Network>,
}

impl SettlementRuntimes {
    fn prepare(
        simulation: &Simulation,
        plan: &mut registry::RegistryPlan,
        batch: &SettlementBatch,
    ) -> Result<Self> {
        let mut staged = None;
        let mut metadata = || simulation.world.metadata.clone();
        let management = (!batch.owners.is_empty()).then(|| {
            let actors = plan
                .actors
                .get_or_insert_with(|| simulation.world.metadata.actors.clone());
            batch.update_owners(actors);
            let state = staged.get_or_insert_with(&mut metadata);
            state.actors.clone_from(actors);
            management::EnterpriseManagement::new(&simulation.world.device, state)
        });
        let ownership = batch
            .ownership
            .as_ref()
            .map(|ownership| {
                let state = staged.get_or_insert_with(&mut metadata);
                state.ownership.clone_from(ownership);
                ownership::OwnershipRuntime::new(&simulation.world.device, state)
            })
            .transpose()?;
        let railway = batch
            .companies
            .as_ref()
            .filter(|_| {
                !simulation
                    .world
                    .scenario
                    .config()
                    .railway
                    .companies
                    .is_empty()
            })
            .map(|companies| {
                let state = staged.get_or_insert_with(&mut metadata);
                state.companies.clone_from(companies);
                railway::updated(
                    &simulation.world.economy.config.transport.rail,
                    &simulation.world.device,
                    &simulation.world.scenario,
                    state,
                )
            });
        Ok(Self {
            management,
            ownership,
            railway,
        })
    }

    fn commit(self, simulation: &mut Simulation) {
        if let Some(ownership) = self.ownership {
            simulation.subsystems.enterprise.ownership = ownership;
        }
        if let Some(management) = self.management {
            simulation.subsystems.enterprise.management = management;
        }
        if let Some(railway) = self.railway {
            simulation.world.economy.config.transport.rail = railway;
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
        mut plan: registry::RegistryPlan,
        births: &[PendingRecord],
    ) -> Result<()> {
        let mut settlement = registry::settlement::SettlementBatch::new(
            &self.simulation.world.device,
            &self.simulation.world.scenario,
            &self.simulation.world.metadata,
            &self.simulation.world.economy.state,
            births,
            self.simulation.world.clock.day,
            &plan.migrations,
        )?;
        let runtimes = settlement
            .as_ref()
            .map(|batch| SettlementRuntimes::prepare(self.simulation, &mut plan, batch))
            .transpose()?
            .unwrap_or_default();
        let newborns = newborn_count(births);
        let next_identity = self
            .simulation
            .enterprises()
            .identity_after_births(newborns)?;
        let grown = match newborns {
            0 => None,
            _ => Some(self.simulation.enterprises().grow_births(births)?),
        };
        let rows = match plan.transition {
            registry::RegistryTransition::Capacity(registry::CapacityUpdate::Rebuild)
            | registry::RegistryTransition::Migration => {
                plan.actors.as_ref().context("missing changed actor rows")?
            }
            _ => plan
                .actors
                .as_ref()
                .unwrap_or(&self.simulation.world.metadata.actors),
        };
        let producer_bids = plan
            .changes
            .iter()
            .any(|record| {
                matches!(record.request.decode(), Request::Arrive)
                    && rows.is_firm(record.actor as usize)
            })
            .then(|| {
                bad_econ_economy::market::producer_bids::ProducerBids::new(
                    &self.simulation.world.device,
                    rows,
                    self.simulation.world.economy.config.map_size,
                    self.simulation.world.economy.config.commercial_networks,
                    &self.simulation.world.economy.config.broker_directory,
                )
            });
        let spatial = match plan.transition {
            registry::RegistryTransition::Migration => plan.migrate_spatial(self.simulation, rows),
            _ => self.simulation.world.economy.spatial.clone(),
        };
        let buffers = registry::RegistryBuffers {
            actors: plan.patch_actors(
                self.simulation,
                &self.simulation.world.economy.actors,
                rows,
                &self.simulation.enterprise_requests,
                settlement.as_ref(),
            ),
            spatial,
        };
        self.simulation
            .world
            .device
            .admit("registry capacity while preparing GPU transitions", 0)?;
        self.simulation
            .world
            .device
            .clear_except_fault(&self.simulation.world.economy.control);
        apply_records(
            self.simulation.world.gpu(),
            settlement.as_ref(),
            &self.simulation.enterprise_requests,
            &self.simulation.subsystems.economy.market.work.scratch,
            &self.simulation.world.economy.control,
            self.simulation.world.clock.kernel_day()?,
        );
        let population = grown
            .as_ref()
            .map(|grown| {
                self.simulation
                    .enterprises()
                    .observe_grown_population(grown)
            })
            .transpose();
        let bindings = RegistryBindings::install(self.simulation, plan.actors.take(), buffers);
        let rings = ring_validation(None, settlement.as_ref());
        let registry_observation = RegistryObservation::new(births, settlement.as_ref());
        let observation = population
            .and_then(|population| {
                match registry_observation {
                    RegistryObservation::Existing => self
                        .simulation
                        .world
                        .faults()
                        .check()
                        .map(|_| self.simulation.snapshot.clone()),
                    RegistryObservation::Updated => {
                        self.simulation.observer().observe_with_control(rings)
                    }
                }
                .map(|mut snapshot| {
                    if let Some(population) = population {
                        snapshot.population = population;
                    }
                    snapshot
                })
            })
            .and_then(|observation| {
                self.simulation
                    .world
                    .device
                    .admit("registry capacity while auditing GPU transitions", 0)?;
                Ok(observation)
            });
        match observation {
            Ok(snapshot) => {
                match (
                    &runtimes.management,
                    plan.transition,
                    self.simulation.world.economy.config.property,
                    self.simulation.world.economy.config.rental_businesses,
                ) {
                    (Some(_), _, _, _)
                    | (
                        _,
                        registry::RegistryTransition::Migration,
                        configuration::PropertyModel::Regional,
                        _,
                    )
                    | (_, registry::RegistryTransition::Migration, _, 1..) => {
                        self.simulation.world.economy.config.update_rentals(
                            &self.simulation.world.device,
                            &self.simulation.world.scenario,
                            &self.simulation.world.metadata,
                            plan.changed_rentals(settlement.as_ref()),
                        );
                    }
                    _ => (),
                }
                if let Some(market) = producer_bids {
                    self.simulation.world.economy.config.producer_bids = market;
                    self.simulation.world.economy.config.relocate_brokers(
                        &self.simulation.world.device,
                        &self.simulation.world.scenario,
                        &self.simulation.world.metadata,
                    );
                }
                runtimes.commit(self.simulation);
                if let Some(companies) =
                    settlement.as_mut().and_then(|batch| batch.companies.take())
                {
                    self.simulation.world.metadata.companies = companies;
                }
                if let Some(ownership) = settlement.and_then(|batch| batch.ownership) {
                    self.simulation.world.metadata.ownership = ownership;
                }
                if let Some(grown) = grown {
                    self.simulation.subsystems.demography = grown;
                }
                self.simulation.world.metadata.next_identity = next_identity;
                self.simulation.migrations = plan.migrations;
                self.simulation.snapshot = snapshot;
                bindings.commit(self.simulation);
                Ok(())
            }
            Err(error) => {
                bindings.restore(self.simulation);
                Err(error)
            }
        }
    }
}
