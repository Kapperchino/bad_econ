use super::*;

#[cube]
pub(super) fn axis_distance(a: u32, b: u32) -> u32 {
    max(a, b) - min(a, b)
}

#[cube]
pub(super) fn nearest(start: u32, end: u32, coordinate: u32) -> u32 {
    max(start, coordinate) - min(end, coordinate)
}

#[cube]
pub(super) fn farthest(start: u32, end: u32, coordinate: u32) -> u32 {
    max(
        axis_distance(start, coordinate),
        axis_distance(end, coordinate),
    )
}

#[derive(CubeType, Clone, Copy)]
pub(super) struct Bounds {
    pub min_x: u32,
    pub max_x: u32,
    pub min_y: u32,
    pub max_y: u32,
}

#[cube]
impl Bounds {
    pub(super) fn starting(lowest: u32) -> Bounds {
        Bounds {
            min_x: lowest,
            max_x: 0u32,
            min_y: lowest,
            max_y: 0u32,
        }
    }

    pub(super) fn include(&mut self, x: u32, y: u32) {
        self.min_x = min(self.min_x, x);
        self.max_x = max(self.max_x, x);
        self.min_y = min(self.min_y, y);
        self.max_y = max(self.max_y, y);
    }

    pub(super) fn distance_from(&self, x: u32, y: u32) -> u32 {
        nearest(self.min_x, self.max_x, x) + nearest(self.min_y, self.max_y, y)
    }
}

#[derive(CubeType)]
pub(super) struct BuyerLocation {
    pub x: u32,
    pub y: u32,
    pub access: u32,
}

#[cube]
impl BuyerLocation {
    pub(super) fn new(actors: &ActorTable, config: &EconomyConfig, buyer: u32) -> Self {
        let mut access = 0u32;
        if config.railway.has_routes() {
            access = rail_access(config, buyer);
        }
        BuyerLocation {
            x: actors.x(buyer),
            y: actors.y(buyer),
            access,
        }
    }

    pub(super) fn distance_to(&self, x: u32, y: u32) -> u32 {
        axis_distance(self.x, x) + axis_distance(self.y, y)
    }

    pub(super) fn distance_to_bounds(&self, bounds: &Bounds) -> u32 {
        bounds.distance_from(self.x, self.y)
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum AxisSpan {
    SingleCell,
    Neighborhood,
}

#[derive(CubeType)]
pub(in crate::simulation::economy::market) struct SearchAxis {
    pub first: u32,
    pub last: u32,
    position: u32,
    radius: u32,
    #[cube(comptime)]
    span: AxisSpan,
}

#[cube]
impl SearchAxis {
    pub(in crate::simulation::economy::market) fn around(
        position: u32,
        config: &EconomyConfig,
    ) -> Self {
        let center = position / config.search_radius;
        SearchAxis {
            first: max(center, 1u32) - 1,
            last: min(center + 1, config.spatial_side - 1),
            position,
            radius: config.search_radius,
            span: AxisSpan::Neighborhood,
        }
    }

    pub(super) fn for_suppliers(
        position: u32,
        config: &EconomyConfig,
        #[comptime] suppliers: SupplierSearch,
    ) -> Self {
        match comptime!(suppliers) {
            SupplierSearch::SingleCell { .. } => SearchAxis {
                first: 0,
                last: 0,
                position,
                radius: config.search_radius,
                span: AxisSpan::SingleCell,
            },
            _ => Self::around(position, config),
        }
    }

    pub(in crate::simulation::economy::market) fn distance_to(&self, cell: u32) -> u32 {
        match comptime!(self.span) {
            AxisSpan::SingleCell => u32::cast_from(0u32),
            AxisSpan::Neighborhood => nearest(
                cell * self.radius,
                (cell + 1) * self.radius - 1,
                self.position,
            ),
        }
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(in crate::simulation::economy) enum SkipBound {
    End,
    Limit,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(in crate::simulation::economy) enum CursorWrap {
    Modulo,
    UnitStrideSubtract,
}

#[derive(CubeType)]
pub(in crate::simulation::economy) struct CellScan {
    pub begin: u32,
    pub end: u32,
    pub limit: u32,
    pub length: u32,
    pub stride: u32,
}

#[cube]
impl CellScan {
    pub(in crate::simulation::economy) fn rotated(&self, cursor: u32) -> u32 {
        self.begin + cursor
    }

    pub(in crate::simulation::economy) fn strided(&self, cursor: u32, offset: u32) -> u32 {
        self.begin + (cursor + offset * self.stride) % max(self.length, 1)
    }

    pub(in crate::simulation::economy) fn block_tail(
        &self,
        rotated: u32,
        block: u32,
        position: u32,
        #[comptime] size: u32,
        #[comptime] bound: SkipBound,
    ) -> u32 {
        let last = match comptime!(bound) {
            SkipBound::End => self.end,
            SkipBound::Limit => self.limit,
        };
        min(min((block + 1) * size, self.end) - rotated, last - position)
    }

    pub(in crate::simulation::economy) fn advance(
        &self,
        cursor: &mut u32,
        moved: u32,
        #[comptime] wrap: CursorWrap,
    ) {
        match comptime!(wrap) {
            CursorWrap::Modulo => {
                *cursor = (*cursor + moved * self.stride) % max(self.length, 1);
            }
            CursorWrap::UnitStrideSubtract => {
                let next = *cursor + moved * self.stride;
                if self.stride == 1 {
                    *cursor = select(next < self.length, next, next - self.length);
                } else {
                    *cursor = next % max(self.length, 1);
                }
            }
        }
    }
}
