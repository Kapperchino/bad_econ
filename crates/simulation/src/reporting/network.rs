use crate::Simulation;
use anyhow::Result;
use bad_econ_domain::ColumnIndex;
use bad_econ_domain::network::{ColumnReader, Geometry, NetworkProbe, NetworkSample, Observation};
use bad_econ_economy::recovery::CopyDirection;
use std::ops::Range;

struct DeviceColumns<'a> {
    simulation: &'a Simulation,
}

impl ColumnReader for DeviceColumns<'_> {
    fn column(&mut self, column: ColumnIndex, rows: Range<usize>) -> Result<Vec<u64>> {
        let world = &self.simulation.world;
        world.read_column(column, rows)
    }

    fn portfolios(&mut self) -> Result<Vec<u32>> {
        let world = &self.simulation.world;
        world
            .economy
            .config
            .commercial_history(&world.device, CopyDirection::Save)
    }
}

pub struct NetworkReport {
    probe: NetworkProbe,
}

impl NetworkReport {
    pub fn new(simulation: &Simulation, every: u32) -> Self {
        Self {
            probe: NetworkProbe::new(every, geometry(simulation)),
        }
    }

    pub fn sample(&mut self, simulation: &Simulation) -> Result<NetworkSample> {
        let observation = self.observation(simulation)?;
        Ok(self.probe.observe(&observation))
    }

    pub fn observation(&self, simulation: &Simulation) -> Result<Observation> {
        let day = u32::try_from(simulation.snapshot.day)?;
        Observation::read(
            &mut DeviceColumns { simulation },
            &simulation.world.metadata.actors,
            simulation.scenario().layout(),
            geometry(simulation),
            day,
            self.probe.depth(day),
        )
    }
}

pub fn geometry(simulation: &Simulation) -> Geometry {
    let config = &simulation.world.economy.config;
    Geometry {
        map_size: config.map_size,
        search_radius: config.search_radius,
        shipment_speed: config.shipment_speed,
        wage: config.starting_wage,
        first_firm: config.first_firm as usize,
    }
}
