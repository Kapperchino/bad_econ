use crate::{
    Device,
    capabilities::Backend,
    system::{Compiler, Input, Launched, Tiling, launch},
};
use anyhow::Result;
use bad_econ_compute::kernel::prelude::*;

#[device_fn]
pub fn physical_lane() -> u32 {
    UNIT_POS
}

pub fn device(workgroup: u32) -> Result<Device> {
    let mut device = Device::shared()?;
    device.set_workgroup(workgroup)?;
    Ok(device)
}

pub fn compare_shaders<S: Launched>(
    device: &Device,
    system: S,
    items: usize,
    candidate: Input<S>,
    reference: Input<S>,
) {
    let expected = match device.capabilities.backend {
        Backend::Metal => Compiler::Naga,
        Backend::Wgpu => Compiler::General,
    };
    let grid = Tiling::items(items);
    assert_eq!(launch(device, system.clone(), grid, candidate), expected);
    let partitioned = Tiling::items(items).parts(1);
    assert_eq!(
        launch(device, system, partitioned, reference),
        Compiler::General
    );
}
