pub mod records;
pub mod request;

use bad_econ_domain::demography::PersonIdentity;

pub struct HouseholdFormation {
    pub parent: usize,
    pub household: usize,
    pub person: PersonIdentity,
}

use anyhow::Result;
use bad_econ_compute::{
    Device,
    storage::{tiles::Words, words::*},
    system::{System, Tiling},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
