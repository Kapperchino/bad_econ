use bad_econ_compute::system::{Config, dispatch};
use bad_econ_economy::market::search::quotes::QuoteSource;
use bad_econ_economy::prelude::*;

pub(crate) mod tests {
    use super::*;
    use crate::Simulation;
    use anyhow::Result;
    use bad_econ_compute::testing::device;
    use bad_econ_domain::{Experiment, Market, Phase, Scenario};

    mod consumers;
}
