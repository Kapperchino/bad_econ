use super::{Group, LaneMode, Lanes, StandIns, SystemParam, Unit};
use crate::parallel::workgroup::{TickTree, WorkgroupTree};
use crate::storage::{
    layout::WORD_BYTES,
    tiles::Words,
    words::{Ticks, zero},
};
use crate::{
    Device,
    capabilities::{Backend, SIMDGROUP_WIDTH},
    gpu::profiling::Workload,
};
use burn_wgpu::CubeTensor;
use cubecl::tile::launch::Grid;
use cubecl::tile::space::{CubeOrder, PlaneOrder};
use cubecl::tile::{Dimension, Launcher, Levels, Region, Space};
use cubecl::{prelude::*, server};

use std::{
    collections::HashMap,
    sync::{Arc, RwLock},
};

pub(super) use cubecl::tile::Partitioning;

const PERSISTENT_GROUPS_PER_CORE: usize = 32;
pub const DISPATCH_WORDS: usize = 3;

const ITEMS: Dimension = Dimension(0);
const PARTS: Dimension = Dimension(1);

#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct Members {
    pub unit: u32,
    pub width: u32,
    pub item: u32,
    pub group: u32,
    pub part: u32,
}

#[derive(CubeType)]
pub struct TickPrefix {
    pub value: Ticks,
    pub total: Ticks,
}

#[cube]
impl Members {
    pub fn tick_prefix(&self, words: &Words, at: u32, count: u32) -> TickPrefix {
        let mut value = zero();
        if self.item < count {
            value = words.amount(at);
        }
        let mut tree = TickTree::new(value, self);
        WorkgroupTree::inclusive_scan::<TickTree>(&mut tree, self);
        TickPrefix {
            value: tree.values[self.unit as usize],
            total: tree.values[(self.width - 1) as usize],
        }
    }

    pub fn workgroup(&self) -> Group {
        Group::over(self.clone(), comptime!(LaneMode::Shared))
    }

    pub fn shared_words(&self, #[comptime] count: usize) -> Shared<[u32]> {
        Shared::<[u32]>::new_slice(count)
    }

    pub fn shared_counters(&self, #[comptime] count: usize) -> Shared<[Atomic<u32>]> {
        Shared::<[Atomic<u32>]>::new_slice(count)
    }

    pub fn barrier(&self) {
        sync_cube();
    }

    pub fn of(space: &Partitioning, unit: &Region) -> Members {
        let launched = comptime!(space.levels()[0].dimensions().collect::<Vec<_>>());
        let work = comptime!(launched[0]);
        let width = comptime!(space.levels()[0].tile(work).unwrap_or(1) as u32);
        let item = unit.origin(work) as u32;
        let mut part = 0u32;
        if comptime!(launched.contains(&PARTS)) {
            part = unit.origin(PARTS) as u32;
        }
        Members {
            unit: unit.coord(work) as u32,
            width,
            item,
            group: item / width,
            part,
        }
    }
}

impl SystemParam for Members {
    fn stand_ins() -> StandIns {
        StandIns::Known(Vec::new())
    }

    fn fetch(unit: &Unit<'_>) -> MembersExpand {
        super::declared::uses_members();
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
}

impl Dispatch {
    fn route(&self) -> Route {
        match self {
            Self::Levels => Route::Levels,
            Self::Indirect { dispatches, slot } => {
                Route::Counted(CubeCount::Dynamic(count_binding(dispatches, *slot)))
            }
        }
    }
}

pub(super) fn count_binding(dispatches: &CubeTensor, slot: usize) -> server::BufferBinding {
    let handle = dispatches.handle.clone();
    let size = handle.size_in_used();
    handle
        .offset_start((slot * WORD_BYTES) as u64)
        .offset_end(size - ((slot + DISPATCH_WORDS) * WORD_BYTES) as u64)
        .binding()
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum PartAxis {
    Absent,
    Launched(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Stay {
    Once,
    Repeating,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Attendance {
    Exact,
    Rounded,
}

impl Attendance {
    fn of(launched: &CubeCount, invited: usize) -> Self {
        let seats = match launched {
            CubeCount::Static(x, y, z) => *x as usize * *y as usize * *z as usize,
            CubeCount::Dynamic(_) => invited,
        };
        match seats > invited {
            true => Self::Rounded,
            false => Self::Exact,
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct Invited {
    groups: u32,
    parts: u32,
}

#[cube]
impl Invited {
    pub(super) fn has(&self, space: &Partitioning, group: &Region) -> bool {
        let launched = comptime!(space.levels()[0].dimensions().collect::<Vec<_>>());
        let width = comptime!(space.levels()[0].tile(ITEMS).unwrap_or(1) as u32);
        let mut part = 0u32;
        if comptime!(launched.contains(&PARTS)) {
            part = group.origin(PARTS) as u32;
        }
        group.origin(ITEMS) as u32 / width < self.groups && part < self.parts
    }
}

pub(super) struct Turnout {
    pub invited: InvitedLaunch,
    pub attendance: Attendance,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Launch {
    Full,
    Capped(usize),
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct Shape {
    extent: usize,
    width: u32,
    parts: PartAxis,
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

#[derive(Clone, Copy)]
pub struct Writers {
    pub threads: usize,
    pub parts: usize,
}

pub struct Tiling {
    shape: Shape,
    dispatch: Dispatch,
    sizing: Sizing,
    rows: Option<usize>,
}

impl Tiling {
    pub fn items(count: usize) -> Self {
        Self {
            sizing: Sizing::Fitted,
            ..Self::over(count, 1).sharing(count)
        }
    }

    pub fn sharing(self, rows: usize) -> Self {
        Self {
            rows: Some(rows),
            ..self
        }
    }

    pub fn fitted(self, device: &Device, lanes: Lanes) -> Self {
        let mode = lanes.mode(device);
        let (extent, width) = match (lanes.under(mode), mode) {
            (Lanes::Tile(tile), _) => (
                self.shape.extent * tile.width() as usize,
                device.workgroup(),
            ),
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

    pub fn over(extent: usize, width: u32) -> Self {
        Self {
            shape: Shape {
                extent: extent.max(1),
                width,
                parts: PartAxis::Absent,
                launch: Launch::Full,
            },
            dispatch: Dispatch::Levels,
            sizing: Sizing::Stated,
            rows: None,
        }
    }

    pub fn whole(extent: usize, width: u32) -> Self {
        Self::over(
            extent.div_ceil(width as usize).max(1) * width as usize,
            width,
        )
    }

    pub fn persistent(self, device: &Device) -> Self {
        match device.capabilities.backend {
            Backend::Metal => self.capped(device),
            Backend::Wgpu => self,
        }
    }

    pub(super) fn shader_target(&self, device: &Device) -> Option<bad_econ_shader::Target> {
        use crate::capabilities::{PlaneOps, PlaneWidth};
        let subgroup = match (
            device.capabilities.plane_ops,
            crate::parallel::scan_planes(device.capabilities.planes),
        ) {
            (PlaneOps::Supported, PlaneWidth::Fixed(width)) => Some(width),
            _ => None,
        };
        match (
            &self.dispatch,
            self.shape.launch,
            self.shape.parts,
            device.capabilities.backend,
        ) {
            (Dispatch::Levels, Launch::Full, PartAxis::Absent, Backend::Metal)
                if self.shape.width.is_power_of_two()
                    && self.shape.width <= crate::gpu::device::MAX_WORKGROUP_SIZE
                    && self.groups() <= u16::MAX as usize =>
            {
                Some(bad_econ_shader::Target {
                    width: self.shape.width,
                    subgroup,
                })
            }
            _ => None,
        }
    }

    pub(super) fn stay(&self) -> Stay {
        match (self.shape.launch, self.shape.parts) {
            (Launch::Capped(_), PartAxis::Absent) => Stay::Repeating,
            _ => Stay::Once,
        }
    }

    fn capped(self, device: &Device) -> Self {
        Self {
            shape: Shape {
                launch: Launch::Capped(device.cores() * PERSISTENT_GROUPS_PER_CORE),
                ..self.shape
            },
            ..self
        }
    }

    pub fn parts(self, parts: u32) -> Self {
        Self {
            shape: Shape {
                parts: PartAxis::Launched(parts.max(1)),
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

    fn groups(&self) -> usize {
        self.shape.extent.div_ceil(self.shape.width as usize)
    }

    pub fn writers(&self) -> Writers {
        Writers {
            threads: self.groups() * self.shape.width as usize,
            parts: match self.shape.parts {
                PartAxis::Absent => 1,
                PartAxis::Launched(parts) => parts as usize,
            },
        }
    }

    pub(super) fn workload(&self) -> Workload {
        Workload {
            groups: self.groups(),
            rows: self.rows,
        }
    }

    pub(super) fn turnout(&self, launched: &CubeCount) -> Turnout {
        let parts = match self.shape.parts {
            PartAxis::Absent => 1,
            PartAxis::Launched(parts) => parts,
        };
        let groups = self.groups();
        Turnout {
            invited: InvitedLaunch {
                groups: groups as u32,
                parts,
            },
            attendance: Attendance::of(launched, groups * parts as usize),
        }
    }

    fn order(&self) -> PlaneOrder {
        match (self.shape.launch, self.shape.parts) {
            (Launch::Capped(cubes), PartAxis::Absent) => {
                PlaneOrder::new(&[(ITEMS, 1)], CubeOrder::RowMajor).capped(cubes)
            }
            _ => PlaneOrder::new(&[], CubeOrder::RowMajor),
        }
    }

    fn partitioning(&self) -> Partitioning {
        let Shape {
            extent,
            width,
            parts,
            ..
        } = &self.shape;
        let launched = match parts {
            PartAxis::Absent => vec![(ITEMS, *extent)],
            PartAxis::Launched(parts) => {
                vec![(ITEMS, *extent), (PARTS, *parts as usize)]
            }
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
            Space::new(&launched),
            Levels::leaf(&leaf)
                .units(&[(ITEMS, *width as usize)])
                .launch_planes(&planes, self.order())
                .build(),
        )
    }

    pub(super) fn route(&self) -> Route {
        self.dispatch.route()
    }

    pub(super) fn launcher(&self, device: &Device, route: &Route) -> Launcher {
        match route {
            Route::Counted(count) => self.built(device, Some(count.clone())),
            Route::Levels => device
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

pub fn word_count(tensor: &CubeTensor) -> usize {
    tensor.meta.num_elements() * tensor.elem_size() / WORD_BYTES
}
