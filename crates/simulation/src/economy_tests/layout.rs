use anyhow::Context;
use anyhow::Result;
use bad_econ_domain::Good;
use bad_econ_domain::Scenario;
use bad_econ_economy::layout::*;
use bad_econ_economy::prelude::*;

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::Simulation;
    use bad_econ_domain::{
        Experiment, FirmSeed, HouseholdSeed, Identity, PerGood, Population, Position, Row,
        Technique,
    };

    const OWNERS: [u64; 3] = [10, 20, 30];

    fn owned_firms(households: &[u64]) -> Result<Scenario> {
        let mut config = Scenario::baseline(households.len() as u32, 42, Experiment::Concentrated)?
            .config()
            .clone();
        config.firms = OWNERS.len() as u32;
        config.population = Some(Population {
            households: households
                .iter()
                .map(|&identity| HouseholdSeed {
                    identity: Identity(identity),
                    position: Position { x: 0, y: 0 },
                    cash: 1_000,
                    inventories: PerGood::default(),
                    fatigue: 0,
                })
                .collect(),
            firms: OWNERS
                .into_iter()
                .zip([Good::Grain, Good::Flour, Good::Bread])
                .map(|(owner, good)| {
                    Ok(FirmSeed {
                        identity: Identity(100 + owner),
                        position: Position { x: 0, y: 0 },
                        owner: Identity(owner),
                        good,
                        cash: 1_000,
                        inventories: PerGood::default(),
                        capacity: 1,
                        technique: Technique::new(60, u32::from(good != Good::Grain), 3)?,
                        wage: 1,
                        price: 10,
                    })
                })
                .collect::<Result<_>>()?,
        });
        Scenario::new(config)
    }

    fn expansion_draws(scenario: Scenario) -> Result<Vec<u32>> {
        let simulation = Simulation::new(scenario.clone(), bad_econ_compute::testing::device(64)?)?;
        let words = simulation
            .world
            .device
            .read(&simulation.world.economy.actors)?;
        let stride = words.len() / ActorLayout::WORDS;
        OWNERS
            .into_iter()
            .map(|owner| {
                let Row(firm) = scenario
                    .row_of(Identity(100 + owner))
                    .context("seeded firm")?;
                Ok(words[ActorLayout::EXPANSION_DRAW * stride + firm])
            })
            .collect()
    }

    #[test]
    fn gpu_expansion_disposition_follows_the_owner_when_household_rows_shift() -> Result<()> {
        let draws = expansion_draws(owned_firms(&OWNERS)?)?;
        let shifted = expansion_draws(owned_firms(&[5, 10, 20, 30])?)?;
        assert_eq!(shifted, draws);
        Ok(())
    }
}
