use super::layout::{SpatialSegment, SpatialSegments};
use super::rows::WordWindow;
use super::tiles::Words;
use crate::simulation::economy::configuration::EconomyConfig;
use cubecl::prelude::*;

#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct SpatialView {
    spatial: Words,
    segments: SpatialSegments,
}

#[cube]
impl SpatialView {
    pub fn new(spatial: &Words, config: &EconomyConfig) -> SpatialView {
        SpatialView {
            spatial: spatial.clone(),
            segments: SpatialSegments::new(
                config.spatial_side * config.spatial_side,
                config.actors,
            ),
        }
    }

    pub fn single_cell(spatial: &Words, config: &EconomyConfig) -> SpatialView {
        SpatialView {
            spatial: spatial.clone(),
            segments: SpatialSegments::new(1u32, config.actors),
        }
    }

    pub fn seller_count(&self) -> u32 {
        self.spatial
            .get(self.segments.total(SpatialSegment::Sellers))
    }

    pub fn seller(&self, member: u32) -> u32 {
        self.spatial
            .get(self.segments.members(SpatialSegment::Sellers) + member)
    }

    pub fn cell_start(&self, cell: u32) -> u32 {
        self.spatial.get(cell)
    }

    pub fn cell_end(&self, cell: u32) -> u32 {
        self.spatial.get(cell + 1)
    }

    pub fn firm_count(&self) -> u32 {
        self.spatial.get(self.segments.total(SpatialSegment::Firms))
    }

    pub fn firm(&self, member: u32) -> u32 {
        self.spatial
            .get(self.segments.members(SpatialSegment::Firms) + member)
    }

    pub fn firms(&self) -> WordWindow {
        WordWindow::at(&self.spatial, self.segments.members(SpatialSegment::Firms))
    }

    pub fn cells(&self) -> u32 {
        self.segments.cells()
    }

    pub fn discovery_quote(&self, block: u32) -> u32 {
        self.spatial.get(self.segments.discovery() + block)
    }
}

#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct QueryTiles {
    spatial: Words,
    members: u32,
    actors: u32,
}

#[cube]
impl QueryTiles {
    pub fn new(spatial: &Words, config: &EconomyConfig) -> QueryTiles {
        QueryTiles {
            spatial: spatial.clone(),
            members: config.query_members(),
            actors: config.actors,
        }
    }

    pub fn start(&self, tile: u32) -> u32 {
        self.spatial.get(self.members + self.actors + tile)
    }

    pub fn end(&self, tile: u32) -> u32 {
        self.spatial.get(self.members + self.actors + tile + 1)
    }

    pub fn member(&self, slot: u32) -> u32 {
        self.spatial.get(self.members + slot)
    }
}

#[derive(CubeType, Clone, Copy)]
pub struct SegmentCells {
    start: u32,
    cells: u32,
}

#[cube]
impl SegmentCells {
    pub fn new(start: u32, cells: u32) -> SegmentCells {
        SegmentCells { start, cells }
    }

    pub fn cell(&self, cell: u32) -> u32 {
        self.start + cell
    }

    pub fn total(&self) -> u32 {
        self.start + self.cells
    }

    pub fn member(&self, member: u32) -> u32 {
        self.start + self.cells + 1 + member
    }
}
