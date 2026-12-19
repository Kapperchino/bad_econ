use super::{LaneMode, Lanes, SystemParam, Unit};
use crate::storage::{layout::WORD_BYTES, words::ceildiv};
use crate::{
    Device,
    capabilities::{Backend, SIMDGROUP_WIDTH},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use cubecl::tile::kind::Boundary;
use cubecl::tile::launch::Grid;
use cubecl::tile::launch::{AccumulateArgLaunch, Bound, BoundaryPolicy};
use cubecl::tile::space::{CubeOrder, PlaneOrder};
use cubecl::tile::{Dimension, Launcher, Levels, Region, Space, TileTensorLaunch, Walk};

use std::{
    collections::HashMap,
    sync::{Arc, RwLock},
};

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
pub const ELEMENT: Dimension = Dimension(9);
pub const EXPOSURE: Dimension = Dimension(10);
pub const FIELD: Dimension = Dimension(11);
pub const FLAG: Dimension = Dimension(12);
pub const HOUSEHOLD: Dimension = Dimension(13);
pub const INDEX: Dimension = Dimension(14);
pub const ITEM: Dimension = Dimension(15);
pub const ITEM_WORD: Dimension = Dimension(16);
pub const LANE: Dimension = Dimension(17);
pub const METRIC: Dimension = Dimension(18);
pub const NODE: Dimension = Dimension(19);
pub const OUT_WORD: Dimension = Dimension(20);
pub const PEOPLE: Dimension = Dimension(21);
pub const PERSON: Dimension = Dimension(22);
pub const PROBE: Dimension = Dimension(23);
pub const RECORD: Dimension = Dimension(24);
pub const RECORD_WORD: Dimension = Dimension(25);
pub const RESULT_WORD: Dimension = Dimension(26);
pub const ROW: Dimension = Dimension(27);
pub const SLOT: Dimension = Dimension(28);
pub const SUM_WORD: Dimension = Dimension(29);
pub const TARGET: Dimension = Dimension(30);
pub const TARGET_WORD: Dimension = Dimension(31);
pub const TICK_WORD: Dimension = Dimension(32);
pub const VALUE: Dimension = Dimension(33);

pub const WORD: Dimension = Dimension(35);
pub const WORK: Dimension = Dimension(36);

#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct Members {
    pub unit: u32,
    pub width: u32,
    pub item: u32,
    pub group: u32,
    pub part: u32,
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
            part: 0u32,
        }
    }
}

impl SystemParam for Members {
    fn fetch(unit: &Unit<'_>) -> MembersExpand {
        let place = unit.place();
        MembersExpand {
            unit: place.lane,
            width: place.width,
            item: place.thread,
            group: place.group,
            part: place.part,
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

pub(super) enum Route {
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

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum LaneAxis {
    Absent,
    Launched(u32),
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Launch {
    Full,
    Capped(usize),
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct Shape {
    dimension: Dimension,
    extent: usize,
    axes: Vec<(Dimension, usize)>,
    width: u32,
    lanes: LaneAxis,
    launch: Launch,
}

const KEPT_LAUNCHERS: usize = 4096;

#[derive(Clone, Default)]
pub(crate) struct Launchers {
    kept: Arc<RwLock<HashMap<Shape, Launcher>>>,
}

impl Launchers {
    fn of(&self, shape: &Shape, build: impl FnOnce() -> Launcher) -> Launcher {
        let known = self.kept.read().expect("launchers").get(shape).cloned();
        known.unwrap_or_else(|| {
            let built = build();
            let mut kept = self.kept.write().expect("launchers");
            if kept.len() >= KEPT_LAUNCHERS {
                kept.clear();
            }
            kept.insert(shape.clone(), built.clone());
            built
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Sizing {
    Stated,
    Fitted,
}

pub struct Tiling {
    shape: Shape,
    dispatch: Dispatch,
    sizing: Sizing,
}

impl Tiling {
    pub fn items(count: usize) -> Self {
        Self {
            sizing: Sizing::Fitted,
            ..Self::over(ITEMS, count, 1)
        }
    }

    pub fn fitted(self, device: &Device, lanes: Lanes) -> Self {
        let mode = lanes.mode(device);
        let (extent, width) = match (lanes.under(mode), mode) {
            (Lanes::Plane, LaneMode::Plane) => (
                self.shape.extent * SIMDGROUP_WIDTH as usize,
                device.workgroup(),
            ),
            (Lanes::Plane, _) => (
                self.shape.extent * SIMDGROUP_WIDTH as usize,
                SIMDGROUP_WIDTH,
            ),
            _ => (self.shape.extent, device.workgroup()),
        };
        match self.sizing {
            Sizing::Stated => self,
            Sizing::Fitted => Self {
                shape: Shape {
                    extent: extent.next_multiple_of(width as usize),
                    width,
                    ..self.shape
                },
                sizing: Sizing::Stated,
                ..self
            },
        }
    }

    pub fn over(dimension: Dimension, extent: usize, width: u32) -> Self {
        Self {
            shape: Shape {
                dimension,
                extent: extent.max(1),
                axes: Vec::new(),
                width,
                lanes: LaneAxis::Absent,
                launch: Launch::Full,
            },
            dispatch: Dispatch::Levels,
            sizing: Sizing::Stated,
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
            shape: Shape {
                launch: Launch::Capped(cores * PERSISTENT_GROUPS_PER_CORE),
                ..self.shape
            },
            ..self
        }
    }

    pub fn axis(mut self, dimension: Dimension, extent: usize) -> Self {
        self.shape.axes.push((dimension, extent.max(1)));
        self
    }

    pub fn lanes(self, lanes: u32) -> Self {
        Self {
            shape: Shape {
                lanes: LaneAxis::Launched(lanes.max(1)),
                ..self.shape
            },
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

    pub(super) fn groups(&self) -> usize {
        self.shape.extent.div_ceil(self.shape.width as usize)
    }

    fn order(&self) -> PlaneOrder {
        match (self.shape.launch, self.shape.lanes) {
            (Launch::Capped(cubes), LaneAxis::Absent) => {
                PlaneOrder::new(&[(self.shape.dimension, 1)], CubeOrder::RowMajor).capped(cubes)
            }
            _ => PlaneOrder::new(&[], CubeOrder::RowMajor),
        }
    }

    fn partitioning(&self) -> Partitioning {
        let Shape {
            dimension,
            extent,
            axes,
            width,
            lanes,
            ..
        } = &self.shape;
        let launched = match lanes {
            LaneAxis::Absent => vec![(*dimension, *extent)],
            LaneAxis::Launched(lanes) => {
                vec![(*dimension, *extent), (LANES, *lanes as usize)]
            }
        };
        let extents = launched.iter().chain(axes).copied().collect::<Vec<_>>();
        let leaf = launched
            .iter()
            .map(|&(dimension, _)| (dimension, 1))
            .collect::<Vec<_>>();
        let planes = launched
            .iter()
            .map(|&(dimension, _)| dimension)
            .collect::<Vec<_>>();
        Partitioning::new(
            Space::new(&extents),
            Levels::leaf(&leaf)
                .units(&[(*dimension, *width as usize)])
                .launch_planes(&planes, self.order())
                .build(),
        )
    }

    pub(super) fn route(&self, device: &Device) -> Route {
        self.dispatch.route(device.capabilities.backend)
    }

    pub(super) fn launcher(&self, device: &Device, route: &Route) -> Launcher {
        match route {
            Route::Counted(count) => self.built(device, Some(count.clone())),
            Route::Levels | Route::Bounded { .. } => device
                .launchers
                .of(&self.shape, || self.built(device, None)),
        }
    }

    fn built(&self, device: &Device, counted: Option<CubeCount>) -> Launcher {
        let concrete = self.partitioning();
        let cube_count = counted.unwrap_or_else(|| concrete.cube_count());
        let space = concrete.space().clone();
        Launcher::new(
            &device.client,
            concrete.all_dynamic(),
            &space,
            Grid::Stated {
                cube_count,
                cube_dim: CubeDim::new_1d(self.shape.width),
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

impl<'a> Binder<'a> {
    pub(super) fn over(launcher: &'a Launcher) -> Self {
        Self { launcher }
    }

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
        let extents = shape
            .iter()
            .map(|&extent| extent.max(1))
            .collect::<Vec<_>>();
        let strides = (1..=extents.len())
            .map(|axis| extents[axis..].iter().product())
            .collect::<Vec<usize>>();
        let binding = TensorBinding {
            handle: handle.clone().binding(),
            shape: extents.into(),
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
