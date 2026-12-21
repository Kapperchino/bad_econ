use crate::Simulation;
use anyhow::Result;
use bad_econ_compute::gpu::device::WordRange;
use bad_econ_core::table::TableName;
use bad_econ_domain::network::{Geometry, NetworkProbe, NetworkSample, Observation};
use bad_econ_domain::railway::Carting;
use bad_econ_world::{
    service::{Service, quote_word},
    tables::MarketTerm,
};

pub struct NetworkReport {
    probe: NetworkProbe,
}

impl NetworkReport {
    pub fn new(simulation: &Simulation, every: u32) -> Result<Self> {
        Ok(Self {
            probe: NetworkProbe::new(every, geometry(simulation)?),
        })
    }

    pub fn sample(&mut self, simulation: &Simulation) -> Result<NetworkSample> {
        let observation = self.observation(simulation)?;
        Ok(self.probe.observe(&observation))
    }

    pub fn observation(&self, simulation: &Simulation) -> Result<Observation> {
        let day = u32::try_from(simulation.snapshot.day)?;
        Observation::read(
            &mut &simulation.world,
            &simulation.world.metadata.actors,
            simulation.scenario().layout(),
            geometry(simulation)?,
            day,
            self.probe.depth(day),
        )
    }
}

pub fn geometry(simulation: &Simulation) -> Result<Geometry> {
    let config = simulation.world.config();
    let nominal =
        Carting::of(simulation.world.scenario.config().shifts).nominal_fare(config.starting_wage);
    let [going] = simulation.world.device.read_ranges([WordRange {
        tensor: &simulation.world.table(MarketTerm::NAME).buffer,
        start: quote_word(Service::Haulage),
        words: 1,
    }])?;
    Ok(Geometry {
        map_size: config.map_size,
        search_radius: config.search_radius,
        shipment_speed: config.shipment_speed,
        fare: going.first().copied().unwrap_or(nominal).max(nominal),
        first_firm: config.first_firm as usize,
    })
}
