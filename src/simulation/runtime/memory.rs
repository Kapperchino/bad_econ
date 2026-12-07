use crate::domain::{
    DemographicRecords, Good, Scenario, calendar, commerce, enterprise, finance, railway, research,
};
use crate::simulation::economy::market::search::{
    empty::SupplierCacheLayout, exchange::listings, regions,
};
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
const BATCH_BYTES: u64 = 16 * 8 * 4 + 16 * 4 * 3 + 28;
const RUNTIME_RESERVE_BYTES: u64 = 128 * 1024 * 1024;

impl Scenario {
    pub fn memory_estimate(&self) -> u64 {
        let config = self.config();
        let actors = self.actors() as u64;
        let state_len = self.state_len() as u64;
        let state = state_len * TICK_BYTES * STATE_COPIES;
        let state_flags = (state_len * 2).div_ceil(512) * TICK_BYTES;
        let actor_buffers = actors * (ACTOR_TABLE_BYTES + ACTOR_SCRATCH_BYTES + WORD_BYTES)
            + (actors.div_ceil(ACTOR_BLOCK) + 1) * WORD_BYTES;
        let demography = match self.demographic_records() {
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
        let calendar = u64::from(calendar::DAYS_PER_YEAR) * WORD_BYTES;
        let batch = u64::from(config.batch_size).min(actors) * BATCH_BYTES;
        state
            + state_flags
            + actor_buffers
            + demography
            + finance
            + research
            + calendar
            + batch
            + self.market_bytes()
            + railway_words(self, actors) * WORD_BYTES
            + CONTROL_BYTES
            + RUNTIME_RESERVE_BYTES
    }

    fn market_bytes(&self) -> u64 {
        let config = self.config();
        let firms = self.actors() - self.population_rows();
        let wholesale_words = regions::words(firms)
            + regions::quote_words(firms)
            + regions::fare_words(config.search_radius);
        let portfolio_ticks = match config.commercial_networks {
            enterprise::CommercialNetworks::Disabled => 0,
            _ => {
                firms.next_multiple_of(256) as u64 * commerce::PORTFOLIO_WORDS as u64
                    + self.population_rows() as u64 * commerce::HOUSEHOLD_FLOW_WORDS as u64
            }
        };
        let route_words = match config.commercial_networks {
            enterprise::CommercialNetworks::Enabled
            | enterprise::CommercialNetworks::Information => {
                config.distributors.len() * Good::COUNT * listings::CACHE_WORDS
            }
            _ => 0,
        };
        let cache_words = SupplierCacheLayout::new(self.initial_actors()).extra_words as u64
            * self.actors() as u64;
        (wholesale_words as u64 + route_words as u64 + cache_words) * WORD_BYTES
            + portfolio_ticks * TICK_BYTES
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
