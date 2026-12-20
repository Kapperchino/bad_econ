use crate::configuration::EconomyConfig;
use bad_econ_compute::storage::rows::WordWindow;
use bad_econ_compute::storage::segments::{Member, Segmented};
use bad_econ_compute::storage::tiles::Words;
use bad_econ_compute::system::{AsBufferArg, FrameArg, Resource};
use bad_econ_domain::enumerated;
use bad_econ_domain::{Actor, ActorRows, Position, Scenario, ScenarioConfig, State};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

pub const QUERY_GRID: u32 = 128;

#[derive(CubeType, CubeLaunch, FrameArg, Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpatialGrid {
    pub side: u32,
    pub tile: u32,
}

impl SpatialGrid {
    pub fn market(config: &ScenarioConfig) -> Self {
        Self {
            side: config.map_size.div_ceil(config.search_radius),
            tile: config.search_radius,
        }
    }

    pub fn query(config: &ScenarioConfig) -> Self {
        let tile = config.map_size.div_ceil(QUERY_GRID);
        Self {
            side: config.map_size.div_ceil(tile),
            tile,
        }
    }

    pub fn cells(self) -> u32 {
        self.side * self.side
    }

    pub fn cell(self, position: Position) -> u32 {
        position.y / self.tile * self.side + position.x / self.tile
    }

    pub fn launch(self) -> SpatialGridLaunch {
        SpatialGridLaunch {
            side: self.side,
            tile: self.tile,
        }
    }
}

#[cube]
impl SpatialGrid {
    pub fn cell_count(&self) -> u32 {
        self.side * self.side
    }

    pub fn trading(config: &EconomyConfig) -> SpatialGrid {
        SpatialGrid {
            side: config.spatial_side,
            tile: config.search_radius,
        }
    }

    pub fn cell_at(&self, x: u32, y: u32) -> u32 {
        y / self.tile * self.side + x / self.tile
    }
}

enumerated! {
    #[repr(u32)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum SpatialSegment {
        Quotes = 0,
        Actors = 1,
        Firms = 2,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpatialIndexLayout {
    pub market: SpatialGrid,
    pub query: SpatialGrid,
    pub actors: usize,
}

impl SpatialIndexLayout {
    pub fn new(config: &ScenarioConfig, actors: usize) -> Self {
        Self {
            market: SpatialGrid::market(config),
            query: SpatialGrid::query(config),
            actors,
        }
    }

    pub fn cells(self) -> usize {
        self.market.cells() as usize
    }

    pub fn segment_words(self) -> usize {
        self.cells() + 1 + self.actors
    }

    pub fn segment(self, segment: SpatialSegment) -> usize {
        segment as usize * self.segment_words()
    }

    pub fn query_members(self) -> usize {
        SpatialSegment::ALL.len() * self.segment_words()
    }

    pub fn query_offsets(self) -> usize {
        self.query_members() + self.actors
    }

    pub fn words(self) -> usize {
        self.query_offsets() + self.query.cells() as usize + 1
    }
}

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone))]
pub struct SpatialSegments {
    cells: u32,
    actors: u32,
}

#[cube]
impl SpatialSegments {
    pub fn new(cells: u32, actors: u32) -> SpatialSegments {
        SpatialSegments { cells, actors }
    }

    pub fn cells(&self) -> u32 {
        self.cells
    }

    pub fn words(&self) -> u32 {
        self.cells + 1 + self.actors
    }

    pub fn part(&self, part: u32) -> u32 {
        part * self.words()
    }

    pub fn segment(&self, #[comptime] segment: SpatialSegment) -> u32 {
        comptime!(segment as u32) * self.words()
    }

    pub fn total(&self, #[comptime] segment: SpatialSegment) -> u32 {
        self.segment(segment) + self.cells
    }

    pub fn members(&self, #[comptime] segment: SpatialSegment) -> u32 {
        self.total(segment) + 1
    }

    pub fn query_members(&self) -> u32 {
        comptime!(SpatialSegment::ALL.len() as u32) * self.words()
    }

    pub fn query_offsets(&self) -> u32 {
        self.query_members() + self.actors
    }
}

pub struct SpatialIndex {
    pub words: Vec<u32>,
}
impl SpatialIndex {
    pub fn new(scenario: &Scenario, state: &State) -> Self {
        Self::from_actors(scenario, &state.actors)
    }
    pub fn from_actors(scenario: &Scenario, actors: &ActorRows) -> Self {
        let layout = SpatialIndexLayout::new(scenario.config(), actors.len());
        let index = |grid: SpatialGrid, included: fn(&Actor) -> bool| {
            Segmented::grouped(
                grid.cells() as usize,
                actors
                    .iter()
                    .enumerate()
                    .filter(|(_, actor)| included(actor))
                    .map(|(row, actor)| Member {
                        group: grid.cell(actor.position) as usize,
                        entry: row as u32,
                    }),
            )
        };
        let mut words = Vec::with_capacity(layout.words());
        for segment in SpatialSegment::ALL {
            let members = index(
                layout.market,
                match segment {
                    SpatialSegment::Quotes => |_| false,
                    SpatialSegment::Actors => |_| true,
                    SpatialSegment::Firms => |actor| actor.kind.is_firm(),
                },
            );
            words.extend(members.offsets(0));
            words.extend(&members.entries);
            words.resize(layout.segment(segment) + layout.segment_words(), 0);
        }
        let query = index(layout.query, |_| true);
        words.extend(&query.entries);
        words.extend(query.offsets(0));
        Self { words }
    }
}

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
}

#[derive(CubeType, CubeLaunch, FrameArg, Clone)]
#[expand(derive(Clone))]
pub struct SpatialMembers {
    words: Words,
}

impl Resource for SpatialMembers {
    const NAME: &'static str = "spatial_members";
}

impl SpatialMembers {
    pub fn launch(spatial: &CubeTensor) -> SpatialMembersLaunch {
        SpatialMembersLaunch {
            words: spatial.buffer_arg(),
        }
    }
}

#[cube]
impl SpatialMembers {
    pub fn view(&self, config: &EconomyConfig) -> SpatialView {
        SpatialView::new(&self.words, config)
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

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Result;
    use bad_econ_compute::gpu::batch::{self, RecordInput};
    use bad_econ_compute::{
        system,
        system::{Config, Members},
    };

    #[system(threads)]
    fn formula_probe(probe: Config<RecordInput>, members: Members) {
        let mut probe = probe.value;
        if members.item < probe.count {
            let case = probe.record(members.item);
            let grid = SpatialGrid {
                side: case.number(0usize),
                tile: case.number(1usize),
            };
            let actors = case.number(4usize);
            let segments = SpatialSegments::new(grid.cell_count(), actors);
            let mut result = probe.result(members.item);
            result.set_number(0usize, grid.cell_count());
            result.set_number(
                1usize,
                grid.cell_at(case.number(2usize), case.number(3usize)),
            );
            result.set_number(2usize, segments.segment(SpatialSegment::Actors));
            result.set_number(3usize, segments.segment(SpatialSegment::Firms));
            result.set_number(4usize, segments.query_members());
            result.set_number(5usize, segments.query_offsets());
        }
    }

    #[test]
    fn kernel_layout_formulas_match_their_host_twins_on_gpu() -> Result<()> {
        let device = bad_econ_compute::testing::device(64)?;
        let cases = [
            [1, 1, 0, 0, 0],
            [1, 4096, 4095, 17, 1],
            [8, 125, 999, 1, 4097],
            [16, 64, 1023, 1023, 70_000],
            [128, 8, 1023, 512, 1025],
        ];
        let rows = batch::records::<_, [u32; 6], [u32; 5]>(&device, formula_probe, &cases)?;
        let expected = cases.map(|[side, tile, x, y, actors]| {
            let grid = SpatialGrid { side, tile };
            let layout = SpatialIndexLayout {
                market: grid,
                query: grid,
                actors: actors as usize,
            };
            [
                grid.cells(),
                grid.cell(Position { x, y }),
                layout.segment(SpatialSegment::Actors) as u32,
                layout.segment(SpatialSegment::Firms) as u32,
                layout.query_members() as u32,
                layout.query_offsets() as u32,
            ]
        });
        assert_eq!(rows, expected);
        Ok(())
    }
}
