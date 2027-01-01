use super::{Extent, Form, LaneMode, Lanes, SystemSpec, Tile, Walk};
use crate::{
    Device,
    capabilities::{Platform, SIMDGROUP_WIDTH},
};

#[derive(Clone, Copy, Debug)]
pub enum QuerySource {
    Rows(&'static str),
    Related {
        table: &'static str,
        owner: &'static str,
    },
    Range(u32),
}

impl QuerySource {
    pub fn name(self) -> &'static str {
        match self {
            Self::Rows(table) | Self::Related { table, .. } => table,
            Self::Range(_) => "range",
        }
    }

    pub fn count(self, rows: impl Fn(&str) -> usize) -> usize {
        match self {
            Self::Range(count) => count as usize,
            table => rows(table.name()),
        }
    }

    pub fn per_owner(self, rows: impl Fn(&str) -> usize) -> usize {
        match self {
            Self::Related { table, owner } => rows(table).div_ceil(rows(owner).max(1)),
            source => source.count(rows),
        }
    }
}

#[derive(Debug)]
pub struct QueryWork {
    pub source: QuerySource,
    pub serial_through: u32,
    pub workgroup_from: Option<u32>,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum QuerySize {
    Serial,
    Tile(Tile),
    Plane,
    Whole,
}

#[derive(Clone, Copy)]
enum Layout {
    General,
    Independent,
    Dense,
}

impl Layout {
    fn of(spec: &SystemSpec, device: &Device, rows: &impl Fn(&str) -> usize) -> Self {
        match (spec.extent, spec.form, &spec.filter) {
            (Extent::Rows { table, .. }, Form::Rows, None)
                if device.capabilities.platform == Platform::MetalSimdgroups
                    && LaneMode::of(device) == LaneMode::Plane
                    && spec.walk() == Walk::InOrder
                    && rows(table) >= (device.workgroup() * SIMDGROUP_WIDTH) as usize =>
            {
                Self::Dense
            }
            (Extent::Rows { .. }, _, None) if device.workgroup().is_power_of_two() => {
                Self::Independent
            }
            _ => Self::General,
        }
    }
}

impl QueryWork {
    fn size(&self, layout: Layout, rows: &impl Fn(&str) -> usize) -> QuerySize {
        let count = self.source.per_owner(rows);
        let serial = self.serial_through as usize;
        match layout {
            _ if count <= serial => QuerySize::Serial,
            _ if self
                .workgroup_from
                .is_some_and(|first| count >= first as usize) =>
            {
                QuerySize::Whole
            }
            Layout::Dense if self.workgroup_from.is_some() => match count.div_ceil(serial.max(1)) {
                0..=1 => QuerySize::Serial,
                2 => QuerySize::Tile(Tile::Pair),
                3..=4 => QuerySize::Tile(Tile::Quad),
                5..=8 => QuerySize::Tile(Tile::Eight),
                9..=16 => QuerySize::Tile(Tile::Sixteen),
                _ => QuerySize::Plane,
            },
            _ => QuerySize::Plane,
        }
    }

    pub fn mode(
        spec: &SystemSpec,
        work: &[Self],
        device: &Device,
        rows: impl Fn(&str) -> usize,
    ) -> LaneMode {
        match spec.lanes {
            Lanes::Search if !work.is_empty() => {
                let layout = Layout::of(spec, device, &rows);
                let size = work.iter().map(|query| query.size(layout, &rows)).max();
                match (size, layout) {
                    (Some(QuerySize::Serial), _) => LaneMode::Single,
                    (Some(QuerySize::Tile(tile)), Layout::Dense) => LaneMode::Tile(tile),
                    (Some(QuerySize::Whole), Layout::Independent | Layout::Dense)
                        if work.iter().all(|query| query.workgroup_from.is_some()) =>
                    {
                        LaneMode::Shared
                    }
                    _ => spec.lanes.mode(device),
                }
            }
            _ => spec.lanes.mode(device),
        }
    }
}
