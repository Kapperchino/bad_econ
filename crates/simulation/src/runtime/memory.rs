use bad_econ_core::MemoryBudget;
use bad_econ_core::{
    table::{Extents, Table},
    world::Plot,
};
use bad_econ_domain::{
    DemographicRecords, GroupTarget, PURSE_WORDS, Scenario, commerce, enterprise, finance, research,
};
use bad_econ_economy::configuration::Configuration;
use bad_econ_economy::ledger::ledger_ticks;
use bad_econ_economy::towns::TownIndex;
use bad_econ_routing::railway;
use bad_econ_world::{
    purses::purse_plot,
    tables::{Broker, Chapter, Crew, INLINE_BANDS},
    world::household_growth_words,
};

pub(crate) const STATE_COPIES: u64 = 2;
pub(crate) const TICK_BYTES: u64 = 8;
const WORD_BYTES: u64 = 4;
const ACTOR_TABLE_BYTES: u64 = 128;
const ACTOR_SCRATCH_BYTES: u64 = 80;
const ACTOR_BLOCK: u64 = 128;
const COHORT_BYTES: u64 = 16 * TICK_BYTES;
pub(crate) const PERSON_BYTES: u64 = 144;
const CONTROL_BYTES: u64 = 12;
const RUNTIME_RESERVE_BYTES: u64 = 128 * 1024 * 1024;

const WORLD_BYTES: u64 = 850_000_000;
const PURSE_BYTES: u64 = PURSE_WORDS as u64 * WORD_BYTES;
const GROUP_BYTES: u64 = 4_000 + STATE_COPIES * PURSE_BYTES;
const HOST_GROUP_BYTES: u64 = 700 + PURSE_BYTES;
const TIMELY_GROUPS: u64 = 250_000;

pub fn affordable_groups(budget: MemoryBudget) -> GroupTarget {
    let group_bytes = match budget {
        MemoryBudget::Shared { .. } => GROUP_BYTES + HOST_GROUP_BYTES,
        MemoryBudget::Dedicated { .. } | MemoryBudget::Fixed { .. } => GROUP_BYTES,
    };
    let held = budget.bytes().saturating_sub(WORLD_BYTES) / group_bytes;
    GroupTarget::at_least_one(held.min(TIMELY_GROUPS) as u32)
}

fn group_words<T: Table>(rows: usize, occupied: usize) -> usize {
    let extents = Extents::default();
    let plot = Plot::of::<T>(&extents, rows);
    match rows {
        0 => 0,
        _ => plot.words() + plot.occupied_part_words(&extents, rows, occupied),
    }
}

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
            + railway::memory_words(self.scenario, actors) * WORD_BYTES
            + CONTROL_BYTES
            + RUNTIME_RESERVE_BYTES
    }

    fn state_cells(&self) -> usize {
        ledger_ticks(self.scenario, self.scenario.actors())
            + self
                .scenario
                .config()
                .finance
                .as_ref()
                .map_or(0, finance::FinanceConfig::state_len)
    }

    fn market_words(&self) -> usize {
        let config = self.scenario.config();
        let brokers = match config.commercial_networks {
            enterprise::CommercialNetworks::Enabled
            | enterprise::CommercialNetworks::Information => config.distributors.len(),
            enterprise::CommercialNetworks::Relationships
            | enterprise::CommercialNetworks::Disabled => 0,
        };
        Configuration::market_table_words()
            + Configuration::price_table_words()
            + Broker::schema().capacity(brokers)
    }

    fn market_bytes(&self) -> u64 {
        let config = self.scenario.config();
        let firms = self.scenario.actors() - self.scenario.population_rows();
        let portfolio_ticks = match config.commercial_networks {
            enterprise::CommercialNetworks::Disabled => 0,
            _ => firms.next_multiple_of(256) as u64 * commerce::PORTFOLIO_WORDS as u64,
        };
        let shard_words = TownIndex::words(config.map_size);
        let chapters = match config.labor {
            None => 0,
            Some(_) => group_words::<Chapter>(firms * config.chapters() as usize, 0),
        };
        let rows = self.scenario.purses(self.scenario.population_rows());
        let purses = match rows {
            0 => 0,
            _ => {
                let plot = purse_plot(self.scenario, rows);
                plot.words()
                    + plot.occupied_part_words(
                        &Extents::default(),
                        rows,
                        self.scenario.overflow_purses(INLINE_BANDS),
                    )
            }
        };
        let crews = group_words::<Crew>(self.scenario.crews(self.scenario.population_rows()), 0);
        let growth = household_growth_words(self.scenario);
        (self.market_words() as u64 + shard_words as u64) * WORD_BYTES
            + portfolio_ticks * TICK_BYTES
            + (chapters + purses + crews + growth) as u64 * WORD_BYTES * STATE_COPIES
    }
}

#[cfg(test)]
mod tests {
    use crate::Simulation;
    use anyhow::Result;
    use bad_econ_core::table::TableName;
    use bad_econ_core::testing::device;
    use bad_econ_domain::{Economy, Experiment, GroupTarget, Scenario};
    use bad_econ_world::tables::{Actor, Broker, Crew, Firm, MarketTerm, PricePoint, Purse};

    fn industrial_simulation() -> Result<Simulation> {
        let scenario = Scenario::for_people(
            2_000,
            GroupTarget::usual(2_000),
            Economy::Industrial,
            11,
            Experiment::Baseline,
        )?;
        Simulation::new(scenario, device(64)?)
    }

    #[test]
    fn large_households_keep_every_wealth_band_inline_on_gpu() -> Result<()> {
        let scenario = Scenario::for_people(
            128_000,
            GroupTarget::at_least_one(1_000),
            Economy::Industrial,
            42,
            Experiment::Baseline,
        )?;
        let groups = scenario.population_rows();
        let expected = super::purse_plot(&scenario, groups);
        assert!(expected.shape.schema.parts.is_empty());
        let simulation = Simulation::new(scenario, device(64)?)?;
        let world = &simulation.world;
        assert_eq!(world.rows::<Purse>(), groups);
        assert_eq!(expected.words(), world.table_words(Purse::NAME));
        let purses = world.read::<Purse>()?;
        let members = (0..groups)
            .flat_map(|row| (0..bad_econ_domain::HOUSEHOLD_BANDS).map(move |band| (row, band)))
            .map(|(row, band)| u64::from(purses.people(row, band)))
            .sum::<u64>();
        assert_eq!(members, 128_000);
        Ok(())
    }

    #[test]
    fn large_groups_reserve_contracts_and_wide_savings_before_the_first_day_on_gpu() -> Result<()> {
        use bad_econ_core::table::ColumnMarker;
        use bad_econ_world::tables::purse;
        let scenario = Scenario::for_people(
            1_000_000,
            GroupTarget::at_least_one(1_000),
            Economy::Industrial,
            42,
            Experiment::Baseline,
        )?;
        let groups = scenario.population_rows();
        let plotted = super::purse_plot(&scenario, groups);
        assert!(
            plotted
                .shape
                .layout
                .narrow()
                .all(|span| span.column != purse::amount::ID)
        );
        let simulation = Simulation::new(scenario, device(64)?)?;
        let world = &simulation.world;
        assert_eq!(plotted.words(), world.table_words(Purse::NAME));
        assert!(world.table_words(Crew::NAME) > super::group_words::<Crew>(groups, 0));
        let growth = super::household_growth_words(simulation.scenario());
        let initial = super::group_words::<Crew>(groups, 0)
            + 2 * super::ledger_ticks(simulation.scenario(), simulation.scenario().actors());
        let allocated = [Actor::NAME, Firm::NAME, Crew::NAME]
            .map(|name| world.table_words(name))
            .iter()
            .sum::<usize>();
        assert!(allocated > initial);
        assert!(allocated <= initial + growth);
        Ok(())
    }

    #[test]
    fn allocation_includes_every_crew_and_purse_column_on_gpu() -> Result<()> {
        let scenario = Scenario::for_people(
            20_000,
            GroupTarget::at_least_one(1_000),
            Economy::Industrial,
            42,
            Experiment::Baseline,
        )?;
        let groups = scenario.population_rows();
        let actors = scenario.actors();
        let simulation = Simulation::new(scenario, device(64)?)?;
        let world = &simulation.world;
        assert!(groups < actors);
        assert_eq!(world.rows::<Crew>(), groups);
        assert_eq!(world.rows::<Purse>(), groups);
        assert_eq!(
            super::group_words::<Crew>(groups, 0),
            world.table_words(Crew::NAME)
        );
        assert_eq!(
            super::group_words::<Purse>(
                groups,
                simulation.scenario().overflow_purses(super::INLINE_BANDS)
            ),
            world.table_words(Purse::NAME)
        );
        Ok(())
    }

    #[test]
    fn memory_estimate_counts_the_stored_state_on_gpu() -> Result<()> {
        let simulation = industrial_simulation()?;
        let estimated = super::MemoryEstimate::of(simulation.scenario()).state_cells();
        let stored = [Actor::NAME, Firm::NAME]
            .map(|name| simulation.world.table_words(name))
            .iter()
            .sum::<usize>()
            .div_ceil(2);
        assert!((estimated..=estimated + estimated / 64).contains(&stored));
        Ok(())
    }

    #[test]
    fn memory_estimate_counts_the_allocated_market_tables_on_gpu() -> Result<()> {
        let simulation = industrial_simulation()?;
        let world = &simulation.world;
        assert!(world.rows::<Broker>() > 0);
        assert_eq!(
            super::MemoryEstimate::of(simulation.scenario()).market_words(),
            [MarketTerm::NAME, PricePoint::NAME, Broker::NAME]
                .into_iter()
                .map(|name| world.table(name).words())
                .sum::<usize>()
        );
        Ok(())
    }
}
