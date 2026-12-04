use super::layout::{SpatialSegment, SpatialSegments};
use super::rows::WordWindow;
use crate::simulation::economy::configuration::EconomyConfig;
use cubecl::prelude::*;

#[derive(CubeType)]
pub struct SpatialView<'a> {
    spatial: &'a [u32],
    segments: SpatialSegments,
}

#[cube]
impl<'a> SpatialView<'a> {
    pub fn new(spatial: &'a [u32], config: &EconomyConfig) -> SpatialView<'a> {
        SpatialView::<'a> {
            spatial,
            segments: SpatialSegments::new(
                config.spatial_side * config.spatial_side,
                config.actors,
            ),
        }
    }

    pub fn single_cell(spatial: &'a [u32], config: &EconomyConfig) -> SpatialView<'a> {
        SpatialView::<'a> {
            spatial,
            segments: SpatialSegments::new(1u32, config.actors),
        }
    }

    pub fn seller_count(&self) -> u32 {
        self.spatial[self.segments.total(SpatialSegment::Sellers) as usize]
    }

    pub fn seller(&self, member: u32) -> u32 {
        self.spatial[(self.segments.members(SpatialSegment::Sellers) + member) as usize]
    }

    pub fn cell_start(&self, cell: u32) -> u32 {
        self.spatial[cell as usize]
    }

    pub fn cell_end(&self, cell: u32) -> u32 {
        self.spatial[(cell + 1) as usize]
    }

    pub fn firm_count(&self) -> u32 {
        self.spatial[self.segments.total(SpatialSegment::Firms) as usize]
    }

    pub fn firm(&self, member: u32) -> u32 {
        self.spatial[(self.segments.members(SpatialSegment::Firms) + member) as usize]
    }

    pub fn firms(&self) -> WordWindow<'a> {
        WordWindow::at(self.spatial, self.segments.members(SpatialSegment::Firms))
    }

    pub fn cells(&self) -> u32 {
        self.segments.cells()
    }

    pub fn discovery_quote(&self, block: u32) -> u32 {
        self.spatial[(self.segments.discovery() + block) as usize]
    }
}

#[derive(CubeType)]
pub struct QueryTiles<'a> {
    spatial: &'a [u32],
    members: u32,
    actors: u32,
}

#[cube]
impl<'a> QueryTiles<'a> {
    pub fn new(spatial: &'a [u32], config: &EconomyConfig) -> QueryTiles<'a> {
        QueryTiles::<'a> {
            spatial,
            members: config.query_members(),
            actors: config.actors,
        }
    }

    pub fn start(&self, tile: u32) -> u32 {
        self.spatial[(self.members + self.actors + tile) as usize]
    }

    pub fn end(&self, tile: u32) -> u32 {
        self.spatial[(self.members + self.actors + tile + 1) as usize]
    }

    pub fn member(&self, slot: u32) -> u32 {
        self.spatial[(self.members + slot) as usize]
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

    pub fn cell(&self, cell: u32) -> usize {
        (self.start + cell) as usize
    }

    pub fn total(&self) -> usize {
        (self.start + self.cells) as usize
    }

    pub fn member(&self, member: u32) -> usize {
        (self.start + self.cells + 1 + member) as usize
    }
}
