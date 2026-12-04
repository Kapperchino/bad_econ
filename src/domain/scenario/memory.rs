use super::{DemographicRecords, Scenario};
use crate::domain::{
    Good, SupplierCacheLayout, calendar, commerce, enterprise, finance, railway, research,
    wholesale,
};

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

struct MemoryEstimate {
    state: u64,
    state_flags: u64,
    finance: u64,
    research: u64,
    actor_table: u64,
    actor_blocks: u64,
    demography: u64,
    actor_scratch: u64,
    wholesale: u64,
    commerce: u64,
    route_books: u64,
    supplier_cache: u64,
    actor_words: u64,
    calendar: u64,
    control: u64,
    railway: u64,
    batch: u64,
    reserve: u64,
}

impl MemoryEstimate {
    fn of(scenario: &Scenario) -> Self {
        let config = scenario.config();
        let actors = scenario.actors() as u64;
        let firms = scenario.actors() - scenario.population_rows();
        let state_len = scenario.state_len() as u64;
        Self {
            state: state_len * TICK_BYTES * STATE_COPIES,
            state_flags: (state_len * 2).div_ceil(512) * TICK_BYTES,
            finance: config
                .finance
                .as_ref()
                .map_or(0, finance::FinanceConfig::memory_estimate),
            research: config
                .research
                .as_ref()
                .map_or(0, research::ResearchConfig::memory_estimate),
            actor_table: actors * ACTOR_TABLE_BYTES,
            actor_blocks: (actors.div_ceil(ACTOR_BLOCK) + 1) * WORD_BYTES,
            demography: match scenario.demographic_records() {
                DemographicRecords::Cohorts => actors * COHORT_BYTES,
                DemographicRecords::Registry => {
                    config.demography.people.len().max(
                        config.population_size() as usize
                            * config.demography.initial_household_members as usize,
                    ) as u64
                        * PERSON_BYTES
                }
            },
            actor_scratch: actors * ACTOR_SCRATCH_BYTES,
            wholesale: (wholesale::words(firms)
                + wholesale::quote_words(firms)
                + wholesale::fare_words(config.search_radius)) as u64
                * WORD_BYTES,
            commerce: match config.commercial_networks {
                enterprise::CommercialNetworks::Disabled => 0,
                _ => {
                    firms.next_multiple_of(256) as u64
                        * commerce::PORTFOLIO_WORDS as u64
                        * TICK_BYTES
                        + scenario.population_rows() as u64
                            * commerce::HOUSEHOLD_FLOW_WORDS as u64
                            * TICK_BYTES
                }
            },
            route_books: match config.commercial_networks {
                enterprise::CommercialNetworks::Enabled
                | enterprise::CommercialNetworks::Information => {
                    config.distributors.len() * Good::COUNT * commerce::listings::CACHE_WORDS
                }
                _ => 0,
            } as u64
                * WORD_BYTES,
            supplier_cache: actors
                * SupplierCacheLayout::new(&scenario.initial_actors).extra_words as u64
                * WORD_BYTES,
            actor_words: actors * WORD_BYTES,
            calendar: u64::from(calendar::DAYS_PER_YEAR) * WORD_BYTES,
            control: CONTROL_BYTES,
            railway: railway_words(scenario, actors) * WORD_BYTES,
            batch: u64::from(config.batch_size).min(actors) * BATCH_BYTES,
            reserve: RUNTIME_RESERVE_BYTES,
        }
    }

    fn total(&self) -> u64 {
        [
            self.state,
            self.state_flags,
            self.finance,
            self.research,
            self.actor_table,
            self.actor_blocks,
            self.demography,
            self.actor_scratch,
            self.wholesale,
            self.commerce,
            self.route_books,
            self.supplier_cache,
            self.actor_words,
            self.calendar,
            self.control,
            self.railway,
            self.batch,
            self.reserve,
        ]
        .into_iter()
        .sum()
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
            (freight_actors + scenario.rail_geography.regions.len() as u64)
                * (railway::FREIGHT_RESOURCE_WORDS + 1) as u64
                + freight_actors
                    * (railway::FREIGHT_ACCOUNT_WORDS
                        + railway::FREIGHT_BOOKING_WORDS
                        + railway::FREIGHT_QUEUE_WORDS
                        + 4
                        + 2 * (railway::FREIGHT_CLAIM_WORDS + railway::FREIGHT_CLAIM_SORT_WORDS))
                        as u64
                + match config.railway.route_storage(stations as usize) {
                    railway::RouteStorage::Indexed => {
                        let rows = config.railway.route_origins();
                        (rows as u64 + 1) * stations * railway::RAIL_ROUTE_WORDS as u64
                            + companies * stations
                            + rows as u64
                            + stations
                    }
                    railway::RouteStorage::Dense => {
                        companies * stations.pow(2) * railway::RAIL_ROUTE_WORDS as u64
                    }
                }
                + 4 * stations.pow(2) * scenario.ring() as u64
                + companies.pow(2)
                + 2 * companies
                + 2
                + stations
                + 1
                + 2 * config.railway.segments.len() as u64
                + railway::FREIGHT_DISPATCH_WORDS as u64
                + railway::FREIGHT_PROGRESS_WORDS as u64
        }
    }
}

impl Scenario {
    pub fn memory_estimate(&self) -> u64 {
        MemoryEstimate::of(self).total()
    }
}
