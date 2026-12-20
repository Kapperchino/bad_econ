use crate::world::World;
use anyhow::Result;
use bad_econ_compute::storage::flags::{self, FaultFlags};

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
        FaultFlags::gather(&faults)?.into_result()
    }
}
