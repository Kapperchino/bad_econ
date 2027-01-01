use crate::Device;
use anyhow::Result;
use cubecl::prelude::*;

#[cube]
pub fn physical_lane() -> u32 {
    UNIT_POS
}

pub fn device(workgroup: u32) -> Result<Device> {
    let mut device = Device::shared()?;
    device.set_workgroup(workgroup)?;
    Ok(device)
}
