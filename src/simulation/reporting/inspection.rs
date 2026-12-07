use crate::domain::*;
use crate::simulation::{
    Simulation,
    economy::{EconomyStage, parameters::EconomyParameters},
    storage::layout::{TICK_WORDS, decode},
};
use anyhow::Result;

impl Simulation {
    pub fn property_snapshot(
        &mut self,
    ) -> Result<Option<crate::domain::property::PropertySnapshot>> {
        match self.scenario.config().property {
            None => Ok(None),
            Some(_) => {
                let state = self.download()?;
                crate::domain::property::PropertySnapshot::from_state(&self.scenario, &state)
            }
        }
    }

    pub fn inspect(&mut self, request: InspectionRequest) -> Result<Inspection> {
        let row = request.row(&self.metadata.actors)?;
        let index = row.0;
        let parameters = EconomyParameters {
            offset: row.word(),
            ..self.phase_parameters(Phase::Audit, Market::Labor, 1)?
        };
        self.run_stage(
            EconomyStage::Inspect,
            self.scenario.fields(),
            &parameters,
            &self.observation.summary,
        );
        let values = decode(&self.device.read_range(
            &self.observation.summary,
            0,
            self.scenario.fields() * TICK_WORDS,
        )?);
        Inspection::from_fields(
            &self.scenario,
            &self.metadata,
            self.clock.day,
            self.metadata.actors.at(index),
            |field| values[field as usize],
        )
    }
}
