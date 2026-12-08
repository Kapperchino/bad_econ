use bad_econ_compute::storage::flags::LATCH_WORD;
use bad_econ_compute::system::Kernel;
use bad_econ_economy::flags::InputMarket;
use bad_econ_economy::flags::MINIMUM_QUOTE_WORD;
use bad_econ_economy::flags::SEARCHES_WORD;
use bad_econ_economy::market::demand::ConsumerReserves;
use bad_econ_economy::market::search::candidates::*;
use bad_econ_economy::market::search::index::SupplySource;
use bad_econ_economy::market::search::layout::BreadColumn;
use bad_econ_economy::market::search::quotes::QuoteSource;
use bad_econ_economy::market::search::stage::BrokerLanes;
use bad_econ_economy::market::search::stage::JobQueue;
use bad_econ_economy::market::search::stage::MatchPlan;
use bad_econ_economy::market::search::stage::PreparationRound;
use bad_econ_economy::market::search::stage::ProgramOptions;
use bad_econ_economy::market::search::stage::SearchStage;
use bad_econ_economy::market::search::stage::ShopDirectory;
use bad_econ_economy::market::search::stage::StapleShops;
use bad_econ_economy::market::search::stage::StatusReset;
use bad_econ_economy::market::search::stage::SupplyStep;
use bad_econ_economy::market::search::stage::*;
use bad_econ_economy::market::search::*;
use bad_econ_economy::prelude::*;
use bad_econ_economy::*;

pub(crate) mod tests {
    use super::*;
    use crate::{Simulation, Trace};
    use anyhow::Result;
    use bad_econ_compute::{parallel::ScanMode, storage::layout::encode, testing::device};
    use bad_econ_domain::{
        Experiment, FirmSeed, HouseholdSeed, Market, PerGood, Phase, Population, Position,
        Scenario, State, Technique, enterprise::HouseholdProduction,
    };
    use burn_wgpu::CubeTensor;

    mod consumers;
    mod delivery;
    pub(crate) mod fixture;
    mod matching;
    mod preparation;
    mod suppliers;

    use fixture::*;
}
