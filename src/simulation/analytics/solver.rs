use super::control::{AnalyticControl, intervals, items};
use super::kernels::{BOUNDS, Bounds, ITEM, IntervalCell, IntervalCellMut, RangeCheck, sum};
use super::*;
use crate::simulation::{
    pass::GpuPass,
    system::{Partitioning, Pipeline, gpu_passes},
};
use cubecl::prelude::*;
use cubecl::tile::TileTensor;

pub(super) struct IterationBuffers {
    pub current: CubeTensor,
    pub next: CubeTensor,
}

impl IterationBuffers {
    pub fn new(device: &Device, initial: &DeviceVector) -> Self {
        let current = tensor::empty(device, [2, initial.length, 1]);
        if initial.length > 0 {
            tensor::copy(
                device,
                &tensor::reshape(&initial.data, [2, initial.length, 1]),
                &current,
            );
        }
        Self {
            current,
            next: tensor::empty(device, [2, initial.length, 1]),
        }
    }

    pub fn step(
        &self,
        device: &Device,
        operator: &DeviceOperator,
        rhs: &DeviceVector,
        control: &AnalyticControl,
    ) -> Result<()> {
        tensor::matmul(device, &operator.matrix.data, &self.current, &self.next)?;
        let count = self.next.meta.num_elements() / BOUNDS;
        if count > 0 {
            IterationUpdate::launch_tiled(device, items(device, count), |binder| {
                IterationTilesLaunch {
                    values: intervals(binder, &self.next, ITEM, count),
                    rhs: intervals(binder, &rhs.data, ITEM, count),
                    overflow: control.overflow(binder, count),
                    scale: operator.matrix.scale.units(),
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

type IterationUpdate = Pipeline<IterationTiles, gpu_passes![RescaleIterate, AddForcing]>;
struct RescaleIterate;
struct AddForcing;

#[cube]
impl GpuPass<IterationTiles> for RescaleIterate {
    type Output = IterationTiles;

    fn execute(mut input: IterationTiles, space: &Partitioning) -> IterationTiles {
        let values = input.values.tile_mut(space);
        let overflow = input.overflow.tile_mut(space);
        for group in space {
            for unit in &group {
                if (unit.origin(ITEM) as u32) < input.count {
                    let range = RangeCheck::of(overflow.at(&unit));
                    let value = IntervalCell::of(&values.at(&unit)).read();
                    IntervalCellMut::of(values.at(&unit)).store(Bounds {
                        lower: range.checked(value.lower / input.scale),
                        upper: range.checked(value.upper / input.scale),
                    });
                }
            }
        }
        input
    }
}

#[cube]
impl GpuPass<IterationTiles> for AddForcing {
    type Output = ();

    fn execute(mut input: IterationTiles, space: &Partitioning) {
        let values = input.values.tile_mut(space);
        let rhs = input.rhs.tile(space);
        let overflow = input.overflow.tile_mut(space);
        for group in space {
            for unit in &group {
                if (unit.origin(ITEM) as u32) < input.count {
                    let range = RangeCheck::of(overflow.at(&unit));
                    let value = IntervalCell::of(&values.at(&unit)).read();
                    let forcing = IntervalCell::of(&rhs.at(&unit)).read();
                    IntervalCellMut::of(values.at(&unit)).store(Bounds {
                        lower: sum(value.lower, forcing.lower, &range),
                        upper: sum(value.upper, forcing.upper, &range),
                    });
                }
            }
        }
    }
}
