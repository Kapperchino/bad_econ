use bad_econ_compute::storage::flags::LATCH_WORD;
use bad_econ_compute::system::{Config, dispatch};
use bad_econ_economy::flags::SEARCHES_WORD;
use bad_econ_economy::market::demand::ConsumerReserves;
use bad_econ_economy::market::search::quotes::QuoteSource;
use bad_econ_economy::market::search::*;
use bad_econ_economy::prelude::*;
use bad_econ_economy::*;

pub(crate) mod tests {
    use super::*;
    use crate::Simulation;
    use anyhow::Result;
    use bad_econ_compute::testing::device;
    use bad_econ_domain::{
        Experiment, FirmSeed, HouseholdSeed, Market, PerGood, Phase, Population, Position,
        Scenario, State, Technique, enterprise::HouseholdProduction,
    };

    mod consumers;
    pub(crate) mod fixture;
    mod preparation;

    use fixture::*;
}
