use crate::storage::{layout::WORD_BYTES, words::ceildiv};
use crate::{Device, capabilities::Backend};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use cubecl::tile::kind::Boundary;
use cubecl::tile::launch::Grid;
use cubecl::tile::launch::{AccumulateArgLaunch, Bound, BoundaryPolicy};
use cubecl::tile::space::{CubeOrder, PlaneOrder};
use cubecl::tile::{Dimension, Launcher, Levels, Region, Space, TileTensorLaunch, Walk};

pub use cubecl::tile::Partitioning;
pub type PartitioningExpand = <Partitioning as CubeType>::ExpandType;

const PERSISTENT_GROUPS_PER_CORE: usize = 32;
pub const DISPATCH_WORDS: usize = 3;

pub const ITEMS: Dimension = Dimension(0);
pub const LANES: Dimension = Dimension(1);
pub const BLOCK: Dimension = Dimension(2);
pub const BOUND: Dimension = Dimension(3);
pub const CASE: Dimension = Dimension(4);
pub const CASE_WORD: Dimension = Dimension(5);
pub const CELL: Dimension = Dimension(6);
pub const COLUMN: Dimension = Dimension(7);
pub const CONTROL: Dimension = Dimension(8);
pub const DRAW: Dimension = Dimension(9);
pub const ELEMENT: Dimension = Dimension(10);
pub const EXPOSURE: Dimension = Dimension(11);
pub const FIELD: Dimension = Dimension(12);
pub const FLAG: Dimension = Dimension(13);
pub const HOUSEHOLD: Dimension = Dimension(14);
pub const INDEX: Dimension = Dimension(15);
pub const ITEM: Dimension = Dimension(16);
pub const ITEM_WORD: Dimension = Dimension(17);
pub const LANE: Dimension = Dimension(18);
pub const LOAN: Dimension = Dimension(19);
pub const LOAN_WORD: Dimension = Dimension(20);
pub const METRIC: Dimension = Dimension(21);
pub const NODE: Dimension = Dimension(22);
pub const OUTCOME_WORD: Dimension = Dimension(23);
pub const OUT_WORD: Dimension = Dimension(24);
pub const PEOPLE: Dimension = Dimension(25);
pub const PERSON: Dimension = Dimension(26);
pub const PERSON_WORD: Dimension = Dimension(27);
pub const PROBE: Dimension = Dimension(28);
pub const RANGE_WORD: Dimension = Dimension(29);
pub const RECORD: Dimension = Dimension(30);
pub const RECORD_WORD: Dimension = Dimension(31);
pub const RESULT_WORD: Dimension = Dimension(32);
pub const ROW: Dimension = Dimension(33);
pub const SLOT: Dimension = Dimension(34);
pub const SUM_WORD: Dimension = Dimension(35);
pub const TABLE: Dimension = Dimension(36);
pub const TARGET: Dimension = Dimension(37);
pub const TARGET_WORD: Dimension = Dimension(38);
pub const TICK_WORD: Dimension = Dimension(39);
pub const VALUE: Dimension = Dimension(40);
pub const VALUE_WORD: Dimension = Dimension(41);
pub const WORD: Dimension = Dimension(42);
pub const WORK: Dimension = Dimension(43);

#[cube]
pub trait Kernel: Send + Sync + 'static {
    type Input: LaunchArg;

    fn execute(input: Self::Input, space: &Partitioning);
}

#[derive(CubeType, Clone)]
pub struct Members {
    pub unit: u32,
    pub width: u32,
    pub item: u32,
    pub group: u32,
}

#[cube]
impl Members {
    pub fn of(space: &Partitioning, unit: &Region) -> Members {
        let work = comptime!(space.levels()[0].dimensions()[0]);
        let width = comptime!(space.levels()[0].tile(work).unwrap_or(1) as u32);
        let item = unit.origin(work) as u32;
        Members {
            unit: unit.coord(work) as u32,
            width,
            item,
            group: item / width,
        }
    }
}

#[cube]
pub fn active_walk(space: &Partitioning, active: u32) -> Walk {
    let work = comptime!(space.levels()[0].dimensions()[0]);
    let width = comptime!(space.levels()[0].tile(work).unwrap_or(1) as u32);
    let walk = space.walk();
    let total = walk.total() as u32;
    let first = walk.region(0usize).origin(work) as u32 / width;
    let next = walk
        .region(select(total > 1u32, 1u32, 0u32) as usize)
        .origin(work) as u32
        / width;
    let stride = max(next - first, 1u32);
    let steps = select(
        active > first,
        min(total, ceildiv(active - first, stride)),
        0u32,
    );
    walk.range(0usize, steps as usize)
}

pub trait AsBufferArg {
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

enum Dispatch {
    Levels,
    Indirect {
        dispatches: Box<CubeTensor>,
        slot: usize,
    },
}

enum Route {
    Levels,
    Counted(CubeCount),
    Bounded { counts: BufferArg, offset: u32 },
}

impl Dispatch {
    fn route(&self, backend: Backend) -> Route {
        match (self, backend) {
            (Self::Levels, _) => Route::Levels,
            (Self::Indirect { dispatches, slot }, Backend::Metal) => Route::Bounded {
                counts: dispatches.buffer_arg(),
                offset: u32::try_from(*slot)
                    .expect("dispatch offset exceeds GPU indexing capacity"),
            },
            (Self::Indirect { dispatches, slot }, Backend::Wgpu) => {
                let handle = dispatches.handle.clone();
                let size = handle.size_in_used();
                Route::Counted(CubeCount::Dynamic(
                    handle
                        .offset_start((slot * WORD_BYTES) as u64)
                        .offset_end(size - ((slot + DISPATCH_WORDS) * WORD_BYTES) as u64)
                        .binding(),
                ))
            }
        }
    }
}

struct Work {
    dimension: Dimension,
    extent: usize,
    axes: Vec<(Dimension, usize)>,
}

#[derive(Clone, Copy)]
enum LaneAxis {
    Absent,
    Launched,
}

#[derive(Clone, Copy)]
enum Launch {
    Full,
    Capped(usize),
}

pub struct Tiling {
    width: u32,
    lanes: u32,
    lane_axis: LaneAxis,
    launch: Launch,
    dispatch: Dispatch,
    work: Work,
}

impl Tiling {
    pub fn over(dimension: Dimension, extent: usize, width: u32) -> Self {
        Self {
            width,
            lanes: 1,
            lane_axis: LaneAxis::Absent,
            launch: Launch::Full,
            dispatch: Dispatch::Levels,
            work: Work {
                dimension,
                extent: extent.max(1),
                axes: Vec::new(),
            },
        }
    }

    pub fn whole(dimension: Dimension, extent: usize, width: u32) -> Self {
        Self::over(
            dimension,
            extent.div_ceil(width as usize).max(1) * width as usize,
            width,
        )
    }

    pub fn persistent(self, device: &Device) -> Self {
        let cores = device
            .client
            .properties()
            .hardware
            .num_streaming_multiprocessors
            .unwrap_or(16) as usize;
        Self {
            launch: Launch::Capped(cores * PERSISTENT_GROUPS_PER_CORE),
            ..self
        }
    }

    pub fn axis(mut self, dimension: Dimension, extent: usize) -> Self {
        self.work.axes.push((dimension, extent.max(1)));
        self
    }

    pub fn lanes(self, lanes: u32) -> Self {
        Self {
            lanes: lanes.max(1),
            lane_axis: LaneAxis::Launched,
            ..self
        }
    }

    pub fn indirect(self, dispatches: &CubeTensor, slot: usize) -> Self {
        Self {
            dispatch: Dispatch::Indirect {
                dispatches: Box::new(dispatches.clone()),
                slot,
            },
            ..self
        }
    }

    fn order(&self) -> PlaneOrder {
        match (self.launch, self.lane_axis) {
            (Launch::Capped(cubes), LaneAxis::Absent) => {
                PlaneOrder::new(&[(self.work.dimension, 1)], CubeOrder::RowMajor).capped(cubes)
            }
            _ => PlaneOrder::new(&[], CubeOrder::RowMajor),
        }
    }

    fn partitioning(&self) -> Partitioning {
        let Work {
            dimension,
            extent,
            axes,
        } = &self.work;
        let launched = match self.lane_axis {
            LaneAxis::Absent => vec![(*dimension, *extent)],
            LaneAxis::Launched => vec![(*dimension, *extent), (LANES, self.lanes as usize)],
        };
        let leaf = launched
            .iter()
            .map(|&(dimension, _)| (dimension, 1))
            .collect::<Vec<_>>();
        let planes = launched
            .iter()
            .map(|&(dimension, _)| dimension)
            .collect::<Vec<_>>();
        Partitioning::new(
            Space::new(
                &launched
                    .iter()
                    .copied()
                    .chain(axes.iter().copied())
                    .collect::<Vec<_>>(),
            ),
            Levels::leaf(&leaf)
                .units(&[(*dimension, self.width as usize)])
                .launch_planes(&planes, self.order())
                .build(),
        )
    }

    fn launcher(&self, device: &Device, route: &Route) -> Launcher {
        let concrete = self.partitioning();
        let cube_count = match route {
            Route::Counted(count) => count.clone(),
            Route::Levels | Route::Bounded { .. } => concrete.cube_count(),
        };
        let space = concrete.space().clone();
        Launcher::new(
            &device.client,
            concrete.all_dynamic(),
            &space,
            Grid::Stated {
                cube_count,
                cube_dim: CubeDim::new_1d(self.width),
            },
        )
        .unwrap_or_else(|decline| panic!("kernel launch declined: {decline}"))
    }
}

pub struct Binder<'a> {
    launcher: &'a Launcher,
}

pub fn word_count(tensor: &CubeTensor) -> usize {
    tensor.meta.num_elements() * tensor.elem_size() / WORD_BYTES
}

impl Binder<'_> {
    pub fn bind(
        &self,
        tensor: &CubeTensor,
        dimensions: &[Dimension],
        shape: &[usize],
    ) -> TileTensorLaunch {
        self.bind_handle(&tensor.handle, dimensions, shape)
    }

    pub fn bind_as<E: Scalar>(
        &self,
        tensor: &CubeTensor,
        dimensions: &[Dimension],
        shape: &[usize],
    ) -> TileTensorLaunch {
        self.bound::<E>(&tensor.handle, dimensions, shape).arg()
    }

    pub fn bind_handle(
        &self,
        handle: &cubecl::server::Handle,
        dimensions: &[Dimension],
        shape: &[usize],
    ) -> TileTensorLaunch {
        self.bound::<u32>(handle, dimensions, shape).arg()
    }

    pub fn accumulate(
        &self,
        tensor: &CubeTensor,
        dimensions: &[Dimension],
        shape: &[usize],
    ) -> AccumulateArgLaunch<'static, u32> {
        let bound = self.bound::<u32>(&tensor.handle, dimensions, shape);
        let (spec, width) = (bound.spec.clone(), bound.vector_size);
        AccumulateArgLaunch::new(bound.tensor(), width, spec)
    }

    fn bound<E: Scalar>(
        &self,
        handle: &cubecl::server::Handle,
        dimensions: &[Dimension],
        shape: &[usize],
    ) -> Bound {
        assert!(
            shape.iter().product::<usize>() * size_of::<E>() <= handle.size_in_used() as usize,
            "kernel operand shape {shape:?} does not fit its {}-byte buffer",
            handle.size_in_used()
        );
        let strides = shape
            .iter()
            .rev()
            .scan(1usize, |stride, &extent| {
                let current = *stride;
                *stride *= extent.max(1);
                Some(current)
            })
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect::<Vec<_>>();
        let binding = TensorBinding {
            handle: handle.clone().binding(),
            shape: shape
                .iter()
                .map(|&extent| extent.max(1))
                .collect::<Vec<_>>()
                .into(),
            strides: strides.into(),
            tiling: Default::default(),
        };
        self.launcher
            .arg(binding, E::elem_type_native())
            .dimensions(dimensions)
            .boundary(BoundaryPolicy::AnyExtent(Boundary::Zero))
            .build()
            .unwrap_or_else(|decline| panic!("kernel operand declined: {decline}"))
    }
}

pub trait System: Kernel + Sized {
    fn launch_tiled(
        device: &Device,
        tiling: Tiling,
        input: impl FnOnce(&Binder<'_>) -> <Self::Input as LaunchArg>::RuntimeArg,
    ) {
        let route = tiling.dispatch.route(device.capabilities.backend);
        let launcher = tiling.launcher(device, &route);
        let input = input(&Binder {
            launcher: &launcher,
        });
        match route {
            Route::Levels | Route::Counted(_) => launch_tiles::launch::<Self>(
                &device.client,
                launcher.cube_count(),
                launcher.cube_dim(),
                input,
                launcher.partitioning_arg(),
            ),
            Route::Bounded { counts, offset } => launch_tiles_bounded::launch::<Self>(
                &device.client,
                launcher.cube_count(),
                launcher.cube_dim(),
                input,
                launcher.partitioning_arg(),
                counts,
                offset,
            ),
        }
    }
}

impl<K: Kernel> System for K {}

#[cube(launch)]
fn launch_tiles<K: Kernel>(input: K::Input, space: Partitioning) {
    K::execute(input, &space);
}

#[cube(launch)]
fn launch_tiles_bounded<K: Kernel>(
    input: K::Input,
    space: Partitioning,
    counts: &[u32],
    offset: u32,
) {
    let work = comptime!(space.levels()[0].dimensions()[0]);
    let group = space.walk().region(0usize).coord(work);
    let active = counts[offset as usize] as usize * counts[offset as usize + 1] as usize;
    if group < active {
        K::execute(input, &space);
    }
}
