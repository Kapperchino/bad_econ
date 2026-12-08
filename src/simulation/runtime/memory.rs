use crate::domain::{
    DemographicRecords, Scenario, commerce, enterprise, finance, railway, research,
};
use crate::simulation::economy::configuration::Configuration;
use crate::simulation::economy::market::search::{empty::SupplierCacheLayout, exchange};
use crate::simulation::economy::transport::railway::{freight, layout::RAIL_ROUTE_WORDS};

const STATE_COPIES: u64 = 2;
const TICK_BYTES: u64 = 8;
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
        let state_len = self.scenario.state_len() as u64;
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
            + railway_words(self.scenario, actors) * WORD_BYTES
            + CONTROL_BYTES
            + RUNTIME_RESERVE_BYTES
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
        (self.market_words() as u64 + cache_words) * WORD_BYTES + portfolio_ticks * TICK_BYTES
    }
}

fn railway_words(scenario: &Scenario, actors: u64) -> u64 {
    let config = scenario.config();
    match config.railway.companies.as_slice() {
        [] => 0,
        companies => {
            let companies = companies.len() as u64;
            let stations = config.railway.stations().len() as u64;
            let growth = (actors / 64).next_power_of_two().clamp(64, 16_384);
            let freight_actors = (actors + growth).next_multiple_of(growth);
            (freight_actors + scenario.rail_geography().regions.len() as u64)
                * (freight::FREIGHT_RESOURCE_WORDS + 2) as u64
                + freight_actors
                    * (freight::FREIGHT_ACCOUNT_WORDS
                        + freight::FREIGHT_BOOKING_WORDS
                        + freight::FREIGHT_QUEUE_WORDS
                        + 4
                        + 2 * (freight::FREIGHT_CLAIM_WORDS + freight::FREIGHT_CLAIM_SORT_WORDS))
                        as u64
                + match config.railway.route_storage(stations as usize) {
                    railway::RouteStorage::Indexed => {
                        let rows = config.railway.route_origins();
                        (rows as u64 + 1) * stations * RAIL_ROUTE_WORDS as u64
                            + companies * stations
                            + rows as u64
                            + stations
                    }
                    railway::RouteStorage::Dense => {
                        companies * stations.pow(2) * RAIL_ROUTE_WORDS as u64
                    }
                }
                + freight::freight_share_words(
                    scenario.rail_geography().regions.len() + companies as usize,
                ) as u64
                + 4 * stations.pow(2) * scenario.ring() as u64
                + companies.pow(2)
                + 2 * companies
                + 2
                + stations
                + 1
                + 2 * config.railway.segments.len() as u64
                + freight::FREIGHT_DISPATCH_WORDS as u64
                + freight::FREIGHT_PROGRESS_WORDS as u64
                + freight::FREIGHT_FUSED_WORDS as u64
                + freight::FREIGHT_TALLY_WORDS as u64
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::domain::{CohortSizes, Economy, Experiment, Scenario};
    use crate::simulation::Simulation;
    use crate::tests::support::device;
    use anyhow::Result;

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
        let config = &simulation.economy.config;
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
