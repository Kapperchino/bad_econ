use bad_econ_domain::{DemographicRecords, Scenario, commerce, enterprise, finance, research};
use bad_econ_economy::configuration::Configuration;
use bad_econ_economy::market::search::{empty::SupplierCacheLayout, exchange};
use bad_econ_economy::shape::LedgerShape;
use bad_econ_economy::towns::TownIndex;
use bad_econ_economy::transport::TransportRuntime;
use bad_econ_routing::Modes;

pub(crate) const STATE_COPIES: u64 = 2;
pub(crate) const TICK_BYTES: u64 = 8;
const WORD_BYTES: u64 = 4;
const ACTOR_TABLE_BYTES: u64 = 128;
const ACTOR_SCRATCH_BYTES: u64 = 80;
const ACTOR_BLOCK: u64 = 128;
const COHORT_BYTES: u64 = 16 * 8 + 4;
const PERSON_BYTES: u64 = 164;
const CONTROL_BYTES: u64 = 12;
const RUNTIME_RESERVE_BYTES: u64 = 128 * 1024 * 1024;

pub struct MemoryEstimate<'a> {
    scenario: &'a Scenario,
}

impl<'a> MemoryEstimate<'a> {
    pub fn of(scenario: &'a Scenario) -> Self {
        Self { scenario }
    }

    pub fn bytes(&self) -> u64 {
        let config = self.scenario.config();
        let actors = self.scenario.actors() as u64;
        let state_len = self.state_cells() as u64;
        let state = state_len * TICK_BYTES * STATE_COPIES;
        let state_flags = (state_len * 2).div_ceil(512) * TICK_BYTES;
        let actor_buffers = actors * (ACTOR_TABLE_BYTES + ACTOR_SCRATCH_BYTES + WORD_BYTES)
            + (actors.div_ceil(ACTOR_BLOCK) + 1) * WORD_BYTES;
        let demography = match self.scenario.demographic_records() {
            DemographicRecords::Cohorts => actors * COHORT_BYTES,
            DemographicRecords::Registry => {
                let people = config.demography.people.len().max(
                    config.population_size() as usize
                        * config.demography.initial_household_members as usize,
                );
                people as u64 * PERSON_BYTES
            }
        };
        let finance = config
            .finance
            .as_ref()
            .map_or(0, finance::FinanceConfig::memory_estimate);
        let research = config
            .research
            .as_ref()
            .map_or(0, research::ResearchConfig::memory_estimate);
        state
            + state_flags
            + actor_buffers
            + demography
            + finance
            + research
            + self.market_bytes()
            + Modes::memory_words(self.scenario, actors) * WORD_BYTES
            + CONTROL_BYTES
            + RUNTIME_RESERVE_BYTES
    }

    fn state_cells(&self) -> usize {
        LedgerShape::of(self.scenario, self.scenario.actors()).cells()
            + self
                .scenario
                .config()
                .finance
                .as_ref()
                .map_or(0, finance::FinanceConfig::state_len)
    }

    fn market_words(&self) -> usize {
        let config = self.scenario.config();
        let firms = self.scenario.actors() - self.scenario.population_rows();
        let brokers = match config.commercial_networks {
            enterprise::CommercialNetworks::Enabled
            | enterprise::CommercialNetworks::Information => config.distributors.len(),
            enterprise::CommercialNetworks::Relationships
            | enterprise::CommercialNetworks::Disabled => 0,
        };
        Configuration::market_table_words(self.scenario.actors(), firms)
            + Configuration::price_table_words(self.scenario, firms)
            + exchange::broker_words(firms, brokers)
    }

    fn market_bytes(&self) -> u64 {
        let config = self.scenario.config();
        let firms = self.scenario.actors() - self.scenario.population_rows();
        let portfolio_ticks = match config.commercial_networks {
            enterprise::CommercialNetworks::Disabled => 0,
            _ => {
                firms.next_multiple_of(256) as u64 * commerce::PORTFOLIO_WORDS as u64
                    + self.scenario.population_rows() as u64 * commerce::HOUSEHOLD_FLOW_WORDS as u64
            }
        };
        let cache_words = SupplierCacheLayout::new(self.scenario.initial_actors()).extra_words
            as u64
            * self.scenario.actors() as u64;
        let shard_words = TownIndex::words(config.map_size);
        (self.market_words() as u64 + cache_words + shard_words as u64) * WORD_BYTES
            + portfolio_ticks * TICK_BYTES
    }
}

#[cfg(test)]
mod tests {
    use crate::Simulation;
    use anyhow::Result;
    use bad_econ_compute::testing::device;
    use bad_econ_domain::{CohortSizes, Economy, Experiment, Scenario};

    #[test]
    fn memory_estimate_counts_the_stored_state_on_gpu() -> Result<()> {
        let scenario = Scenario::for_people(
            2_000,
            CohortSizes::default(),
            Economy::Industrial,
            11,
            Experiment::Baseline,
        )?;
        let simulation = Simulation::new(scenario.clone(), device(64)?)?;
        assert_eq!(
            super::MemoryEstimate::of(&scenario).state_cells(),
            simulation.world.economy.config.shape().cells()
        );
        Ok(())
    }

    #[test]
    fn memory_estimate_counts_the_allocated_market_tables_on_gpu() -> Result<()> {
        let scenario = Scenario::for_people(
            2_000,
            CohortSizes::default(),
            Economy::Industrial,
            11,
            Experiment::Baseline,
        )?;
        let simulation = Simulation::new(scenario.clone(), device(64)?)?;
        let config = &simulation.world.economy.config;
        assert!(config.broker_directory.len() > 0);
        assert_eq!(
            super::MemoryEstimate::of(&scenario).market_words(),
            [
                &config.market_table,
                &config.price_table,
                &config.broker_table
            ]
            .map(|table| table.meta.num_elements())
            .into_iter()
            .sum::<usize>()
        );
        Ok(())
    }
}
