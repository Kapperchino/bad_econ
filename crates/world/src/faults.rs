use super::flags::CLAIM_CAPACITY_LOW_WORD;
use crate::world::World;
use anyhow::{Context, Result};
use bad_econ_compute::storage::{
    flags::{self, FaultFlags},
    layout::{TICK_WORDS, decode},
};

#[derive(Debug)]
pub struct ClaimCapacityDemand {
    pub records: std::num::NonZeroU64,
}

impl std::fmt::Display for ClaimCapacityDemand {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "freight claim storage requires {} records",
            self.records
        )
    }
}

impl std::error::Error for ClaimCapacityDemand {}

#[derive(Debug)]
pub struct StapleCapacityDemand;

impl std::fmt::Display for StapleCapacityDemand {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("seller demand observation journal needs more records")
    }
}

impl std::error::Error for StapleCapacityDemand {}

pub struct FaultControl<'a> {
    world: &'a World,
}

impl<'a> FaultControl<'a> {
    pub(crate) fn new(world: &'a World) -> Self {
        Self { world }
    }

    pub fn clear(&self) {
        self.world.device.clear(&self.world.economy.control);
    }

    pub fn check(&self) -> Result<()> {
        let faults = self.world.device.read_range(
            &self.world.economy.control,
            flags::FAULT_WORD,
            flags::FAULT_KINDS,
        )?;
        self.result(FaultFlags::gather(&faults)?)
    }

    pub fn result(&self, faults: FaultFlags) -> Result<()> {
        faults
            .difference(FaultFlags::CLAIM_CAPACITY)
            .into_result()?;
        match faults.contains(FaultFlags::CLAIM_CAPACITY) {
            true => {
                let words = self.world.device.read_range(
                    &self.world.economy.control,
                    CLAIM_CAPACITY_LOW_WORD,
                    TICK_WORDS,
                )?;
                let records = std::num::NonZeroU64::new(decode(&words)[0])
                    .context("freight capacity demand is empty")?;
                Err(ClaimCapacityDemand { records }.into())
            }
            false => Ok(()),
        }
    }
}
