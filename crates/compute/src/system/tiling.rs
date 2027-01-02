use super::{Group, LaneMode, Lanes, StandIns, SystemParam, Unit};
use crate::GpuBuffer;
use crate::kernel::prelude::*;
use crate::parallel::workgroup::{TickTree, WorkgroupTree};
use crate::runtime::Grid;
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
const PERSISTENT_GROUPS_PER_CORE: usize = 32;
pub const DISPATCH_WORDS: usize = 3;

#[derive(KernelType, Clone)]
#[expand(derive(Clone))]
pub struct Members {
    pub unit: u32,
    pub width: u32,
    pub item: u32,
    pub group: u32,
    pub part: u32,
}

#[derive(KernelType)]
pub struct TickPrefix {
    pub value: Ticks,
    pub total: Ticks,
}

#[device_fn]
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
        sync_group();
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

impl AsBufferArg for GpuBuffer {
    fn buffer_arg(&self) -> BufferArg {
        BufferArg::new(self.handle.clone(), self.meta.num_elements())
    }
}

enum Dispatch {
    Levels,
    Indirect {
        dispatches: Box<GpuBuffer>,
        slot: usize,
    },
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

#[derive(KernelType, KernelArgs)]
pub(super) struct Invited {
    pub groups: u32,
    pub parts: u32,
}

pub(super) fn count_binding(dispatches: &GpuBuffer, slot: usize) -> BufferBinding {
    let handle = dispatches.handle.clone();
    let size = handle.size_in_used();
    handle
        .offset_start((slot * WORD_BYTES) as u64)
        .offset_end(size - ((slot + DISPATCH_WORDS) * WORD_BYTES) as u64)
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

    pub fn indirect(self, dispatches: &GpuBuffer, slot: usize) -> Self {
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

    pub(super) fn width(&self) -> u32 {
        self.shape.width
    }
    pub(super) fn invited(&self) -> InvitedLaunch {
        InvitedLaunch {
            groups: self.groups() as u32,
            parts: self.writers().parts as u32,
        }
    }
    pub(super) fn grid(&self) -> Grid {
        let count = match (self.shape.launch, self.shape.parts) {
            (Launch::Capped(limit), PartAxis::Absent) => self.groups().min(limit),
            _ => self.groups() * self.writers().parts,
        };
        match &self.dispatch {
            Dispatch::Levels => Grid::over(count),
            Dispatch::Indirect { dispatches, slot } => {
                Grid::Dynamic(count_binding(dispatches, *slot))
            }
        }
    }
}

pub fn word_count(tensor: &GpuBuffer) -> usize {
    tensor.meta.num_elements() * tensor.elem_size() / WORD_BYTES
}
