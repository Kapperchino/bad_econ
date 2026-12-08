use super::*;
use crate::{Simulation, Trace};
use anyhow::Result;
use bad_econ_compute::{parallel::ScanMode, storage::layout::encode, testing::device};
use bad_econ_domain::{
    Experiment, FirmSeed, HouseholdSeed, Market, PerGood, Phase, Population, Position, Scenario,
    State, Technique, enterprise::HouseholdProduction,
};
use burn_wgpu::CubeTensor;

mod consumers;
mod delivery;
pub(crate) mod fixture;
mod matching;
mod preparation;
mod suppliers;

use fixture::*;
