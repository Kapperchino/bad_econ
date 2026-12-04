use crate::simulation::{Device, pass::GpuPass};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use std::marker::PhantomData;

pub(in crate::simulation) const MAX_GRID_GROUPS: usize = 65535;

pub struct PassList<First, Next> {
    first: PhantomData<First>,
    next: PhantomData<Next>,
}

pub struct End;

#[macro_export]
macro_rules! gpu_passes {
    () => {
        $crate::simulation::system::End
    };
    ($first:ty $(, $next:ty)* $(,)?) => {
        $crate::simulation::system::PassList<$first, $crate::gpu_passes![$($next),*]>
    };
}

pub use crate::gpu_passes;

#[cube]
impl<Input: CubeType> GpuPass<Input> for End {
    type Output = Input;

    fn execute(input: Input) -> Input {
        input
    }
}

#[cube]
impl<Input: CubeType, First: GpuPass<Input>, Next: GpuPass<First::Output>> GpuPass<Input>
    for PassList<First, Next>
{
    type Output = Next::Output;

    fn execute(input: Input) -> Self::Output {
        Next::execute(First::execute(input))
    }
}

#[cube]
pub trait Kernel: Send + Sync + 'static {
    type Input: LaunchArg;

    fn execute(input: Self::Input);
}

pub struct Pipeline<Input, Passes> {
    stages: PhantomData<fn() -> (Input, Passes)>,
}

#[cube]
impl<Input: LaunchArg, Passes: GpuPass<Input, Output = ()>> Kernel for Pipeline<Input, Passes> {
    type Input = Input;

    fn execute(input: Input) {
        Passes::execute(input);
    }
}

pub(in crate::simulation) trait AsBufferArg {
    fn buffer_arg(&self) -> BufferArg;
}

impl AsBufferArg for CubeTensor {
    fn buffer_arg(&self) -> BufferArg {
        assert!(
            !self.meta.is_tiled(),
            "kernel buffer arguments require untiled tensors"
        );
        TensorBinding {
            handle: self.handle.clone().binding(),
            shape: self.meta.shape.clone(),
            strides: self.meta.strides.clone(),
            tiling: self.meta.tiling,
        }
        .into_buffer_arg()
    }
}

pub enum Dispatch {
    Grid(CubeCount),
    Bounded {
        counts: BufferArg,
        offset: u32,
        max_groups: u32,
    },
}

impl From<CubeCount> for Dispatch {
    fn from(count: CubeCount) -> Self {
        Self::Grid(count)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::simulation) struct GroupSpan {
    pub columns: usize,
    pub layers: usize,
}

impl GroupSpan {
    pub(in crate::simulation) fn new(groups: usize) -> Self {
        Self {
            columns: groups.min(MAX_GRID_GROUPS),
            layers: groups.div_ceil(MAX_GRID_GROUPS),
        }
    }

    fn bounded(max_groups: u32) -> CubeCount {
        let span = Self::new(max_groups as usize);
        CubeCount::Static(span.columns.max(1) as u32, span.layers.max(1) as u32, 1)
    }
}

pub struct LaunchShape {
    pub dispatch: Dispatch,
    pub dim: CubeDim,
}

impl LaunchShape {
    pub fn new(dispatch: impl Into<Dispatch>, dim: CubeDim) -> Self {
        Self {
            dispatch: dispatch.into(),
            dim,
        }
    }

    pub fn elements(device: &Device, elements: usize) -> Self {
        Self::new(device.count(elements), CubeDim::new_1d(device.workgroup))
    }

    pub fn groups(device: &Device, groups: u32) -> Self {
        Self::new(
            CubeCount::Static(groups, 1, 1),
            CubeDim::new_1d(device.workgroup),
        )
    }

    pub fn dispatched(device: &Device, dispatch: impl Into<Dispatch>) -> Self {
        Self::new(dispatch, CubeDim::new_1d(device.workgroup))
    }

    pub fn single() -> Self {
        Self::new(CubeCount::Static(1, 1, 1), CubeDim::new_1d(1))
    }
}

pub trait System: Kernel + Sized {
    fn launch_elements(
        device: &Device,
        elements: usize,
        input: <Self::Input as LaunchArg>::RuntimeArg,
    ) {
        Self::launch(device, LaunchShape::elements(device, elements), input);
    }

    fn launch_single(device: &Device, input: <Self::Input as LaunchArg>::RuntimeArg) {
        Self::launch(device, LaunchShape::single(), input);
    }

    fn launch(device: &Device, shape: LaunchShape, input: <Self::Input as LaunchArg>::RuntimeArg) {
        match shape.dispatch {
            Dispatch::Grid(count) => {
                launch_system::launch::<Self>(&device.client, count, shape.dim, input)
            }
            Dispatch::Bounded {
                counts,
                offset,
                max_groups,
            } => launch_bounded::launch::<Self>(
                &device.client,
                GroupSpan::bounded(max_groups),
                shape.dim,
                input,
                counts,
                offset,
            ),
        }
    }
}

impl<K: Kernel> System for K {}

#[cfg(test)]
#[derive(CubeType, CubeLaunch)]
pub(in crate::simulation) struct ProbeBuffers {
    pub input: Box<[u32]>,
    pub output: Box<[u32]>,
}

#[cube(launch)]
fn launch_system<K: Kernel>(input: K::Input) {
    K::execute(input);
}

#[cube(launch)]
fn launch_bounded<K: Kernel>(input: K::Input, counts: &[u32], offset: u32) {
    if CUBE_POS_X < counts[offset as usize] && CUBE_POS_Y < counts[offset as usize + 1] {
        K::execute(input);
    }
}
