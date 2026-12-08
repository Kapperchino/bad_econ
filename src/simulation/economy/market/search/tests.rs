use super::*;
use crate::{
    domain::{
        Experiment, FirmSeed, HouseholdSeed, Market, PerGood, Phase, Population, Position,
        Scenario, State, Technique, enterprise::HouseholdProduction,
    },
    simulation::{Simulation, Trace, parallel::ScanMode, storage::layout::encode},
    tests::support::device,
};
use anyhow::Result;
use burn_wgpu::CubeTensor;

mod consumers;
mod delivery;
pub(crate) mod fixture;
mod matching;
mod preparation;
mod suppliers;

use fixture::*;
