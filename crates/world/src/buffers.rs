use crate::configuration::Configuration;
use bad_econ_compute::Device;
use burn_wgpu::CubeTensor;

pub fn state_capacity(count: usize) -> usize {
    let growth = (count / 64).next_power_of_two().clamp(64, 16_384);
    (count + growth).next_multiple_of(growth)
}

#[derive(Clone, Copy)]
pub struct DeviceEconomy<'a> {
    pub device: &'a Device,
    pub state: &'a CubeTensor,
    pub actors: &'a CubeTensor,
    pub config: &'a Configuration,
}

pub struct EconomyTensors {
    pub state: CubeTensor,
    pub actors: CubeTensor,
    pub config: Configuration,
    pub spatial: CubeTensor,
    pub control: CubeTensor,
}

impl EconomyTensors {
    pub(crate) fn view<'a>(&'a self, device: &'a Device) -> DeviceEconomy<'a> {
        DeviceEconomy {
            device,
            state: &self.state,
            actors: &self.actors,
            config: &self.config,
        }
    }
}
