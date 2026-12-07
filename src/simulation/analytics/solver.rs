use super::control::{AnalyticControl, intervals, items};
use super::device::{DeviceOperator, DeviceVector};
use super::kernels::{BOUNDS, IntervalCell, IntervalCellMut, RangeCheck};
use super::model::Scale;
use crate::simulation::system::ITEM;
use crate::simulation::{
    Device,
    gpu::{floats, tensor},
    system::{Kernel, Partitioning, System},
};
use anyhow::Result;
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use cubecl::tile::TileTensor;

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
            IterationUpdate::launch_tiled(device, items(device, count), |binder| {
                IterationTilesLaunch {
                    values: intervals(binder, &self.next, ITEM, count),
                    rhs: intervals(binder, &rhs.data, ITEM, count),
                    overflow: control.overflow(binder, count),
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
struct IterationTiles {
    values: TileTensor<'static>,
    rhs: TileTensor<'static>,
    overflow: TileTensor<'static>,
    scale: f32,
    count: u32,
}

struct IterationUpdate;

#[cube]
impl Kernel for IterationUpdate {
    type Input = IterationTiles;

    fn execute(input: IterationTiles, space: &Partitioning) {
        add_forcing(rescale_iterate(input, space), space);
    }
}

#[cube]
fn rescale_iterate(mut input: IterationTiles, space: &Partitioning) -> IterationTiles {
    let values = input.values.tile_mut(space);
    let overflow = input.overflow.tile_mut(space);
    for group in space {
        for unit in &group {
            if (unit.origin(ITEM) as u32) < input.count {
                let range = RangeCheck::of(overflow.at(&unit));
                let value = IntervalCell::of(&values.at(&unit)).read();
                IntervalCellMut::of(values.at(&unit)).store(value.divided(input.scale, &range));
            }
        }
    }
    input
}

#[cube]
fn add_forcing(mut input: IterationTiles, space: &Partitioning) {
    let values = input.values.tile_mut(space);
    let rhs = input.rhs.tile(space);
    let overflow = input.overflow.tile_mut(space);
    for group in space {
        for unit in &group {
            if (unit.origin(ITEM) as u32) < input.count {
                let range = RangeCheck::of(overflow.at(&unit));
                let value = IntervalCell::of(&values.at(&unit)).read();
                let forcing = IntervalCell::of(&rhs.at(&unit)).read();
                IntervalCellMut::of(values.at(&unit)).store(value.plus(&forcing, &range));
            }
        }
    }
}
