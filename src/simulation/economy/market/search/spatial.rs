use super::*;
use crate::simulation::storage::layout::{SpatialSegment, SpatialSegments};

#[derive(CubeType)]
pub(super) struct SpatialView<'a> {
    spatial: &'a [u32],
    segments: SpatialSegments,
}

#[cube]
impl<'a> SpatialView<'a> {
    pub(super) fn new(spatial: &'a [u32], config: &EconomyConfig) -> SpatialView<'a> {
        SpatialView::<'a> {
            spatial,
            segments: SpatialSegments::new(
                config.spatial_side * config.spatial_side,
                config.actors,
            ),
        }
    }

    pub(super) fn single_cell(spatial: &'a [u32], config: &EconomyConfig) -> SpatialView<'a> {
        SpatialView::<'a> {
            spatial,
            segments: SpatialSegments::new(1u32, config.actors),
        }
    }

    pub(super) fn seller_count(&self) -> u32 {
        self.spatial[self.segments.total(SpatialSegment::Sellers) as usize]
    }

    pub(super) fn seller(&self, member: u32) -> u32 {
        self.spatial[(self.segments.members(SpatialSegment::Sellers) + member) as usize]
    }

    pub(super) fn cell_start(&self, cell: u32) -> u32 {
        self.spatial[cell as usize]
    }

    pub(super) fn cell_end(&self, cell: u32) -> u32 {
        self.spatial[(cell + 1) as usize]
    }

    pub(super) fn firm_count(&self) -> u32 {
        self.spatial[self.segments.total(SpatialSegment::Firms) as usize]
    }

    pub(super) fn discovery_quote(&self, block: u32) -> u32 {
        self.spatial[(self.segments.discovery() + block) as usize]
    }
}

#[derive(CubeType)]
pub(super) struct QueryTiles<'a> {
    spatial: &'a [u32],
    members: u32,
    actors: u32,
}

#[cube]
impl<'a> QueryTiles<'a> {
    pub(super) fn new(spatial: &'a [u32], config: &EconomyConfig) -> QueryTiles<'a> {
        QueryTiles::<'a> {
            spatial,
            members: config.query_members(),
            actors: config.actors,
        }
    }

    pub(super) fn start(&self, tile: u32) -> u32 {
        self.spatial[(self.members + self.actors + tile) as usize]
    }

    pub(super) fn end(&self, tile: u32) -> u32 {
        self.spatial[(self.members + self.actors + tile + 1) as usize]
    }

    pub(super) fn member(&self, slot: u32) -> u32 {
        self.spatial[(self.members + slot) as usize]
    }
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
        max(x, self.min_x) - min(x, self.max_x) + max(y, self.min_y) - min(y, self.max_y)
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
            AxisSpan::Neighborhood => {
                max(self.position, cell * self.radius)
                    - min(self.position, (cell + 1) * self.radius - 1)
            }
        }
    }
}
