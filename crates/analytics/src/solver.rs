use super::control::{AnalyticControl, items};
use super::device::{DeviceOperator, DeviceVector};
use super::kernels::{BOUNDS, Intervals, IntervalsLaunch, RangeCheck};
use super::model::Scale;
use super::systems::rescale;
use anyhow::Result;
use bad_econ_compute::storage::tiles::Words;
use bad_econ_compute::system::Members;
use bad_econ_compute::{
    Device,
    gpu::{floats, tensor},
};
use bad_econ_core::{
    system,
    system::{Config, dispatch},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

pub(super) struct IterationBuffers {
    pub current: CubeTensor,
    pub next: CubeTensor,
}

impl IterationBuffers {
    pub fn new(device: &Device, initial: &DeviceVector) -> Self {
        let current = floats::empty(device, [2, initial.length, 1]);
        if initial.length > 0 {
            tensor::copy(
                device,
                &floats::reshape(&initial.data, [2, initial.length, 1]),
                &current,
            );
        }
        Self {
            current,
            next: floats::empty(device, [2, initial.length, 1]),
        }
    }

    pub fn step(
        &self,
        device: &Device,
        operator: &DeviceOperator,
        rhs: &DeviceVector,
        control: &AnalyticControl,
    ) -> Result<()> {
        floats::matmul(device, &operator.data, &self.current, &self.next)?;
        let count = self.next.meta.num_elements() / BOUNDS;
        if count > 0 {
            dispatch::<_, IterationInput>(device, update_iteration, items(device, count), || {
                IterationInputLaunch {
                    values: IntervalsLaunch::of(&self.next, count),
                    rhs: IntervalsLaunch::of(&rhs.data, count),
                    overflow: control.overflow(count),
                    scale: Scale::ONE.units(),
                    count: count as u32,
                }
            });
        }
        Ok(())
    }

    pub fn advance(&mut self) {
        std::mem::swap(&mut self.current, &mut self.next);
    }
}

#[derive(CubeType, CubeLaunch)]
struct IterationInput {
    values: Intervals,
    rhs: Intervals,
    overflow: Words,
    scale: f32,
    count: u32,
}

#[system(threads)]
fn update_iteration(input: Config<IterationInput>, members: Members) {
    let mut input = input.value;
    if members.item < input.count {
        let mut values = input.values;
        let overflow = input.overflow;
        let rhs = input.rhs;
        rescale(&mut values, &overflow, input.scale, members.item);
        let range = RangeCheck::of(&overflow, members.item);
        let value = values.read(members.item);
        let forcing = rhs.read(members.item);
        values.store(members.item, value.plus(&forcing, &range));
    }
}
