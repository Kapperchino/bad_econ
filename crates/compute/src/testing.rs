use crate::Device;
use anyhow::Result;

pub fn device(workgroup: u32) -> Result<Device> {
    let mut device = Device::shared()?;
    device.set_workgroup(workgroup)?;
    Ok(device)
}
