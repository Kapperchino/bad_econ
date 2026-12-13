use crate::configuration::EconomyConfig;
use bad_econ_compute::storage::rows::WordWindow;
use bad_econ_compute::storage::tiles::Words;
use bad_econ_compute::storage::words::ceildiv;
use bad_econ_domain::enumerated;
use bad_econ_domain::{ActorRows, Position, Scenario, ScenarioConfig, State};
use cubecl::prelude::*;

pub const DISCOVERY_BLOCK: u32 = 128;
pub const QUERY_GRID: u32 = 128;

#[derive(CubeType, CubeLaunch, Clone, Copy, Debug, PartialEq, Eq)]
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

    pub fn cell_at(&self, x: u32, y: u32) -> u32 {
        y / self.tile * self.side + x / self.tile
    }
}

enumerated! {
    #[repr(u32)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum SpatialSegment {
        Sellers = 0,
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

    pub fn discovery(self) -> usize {
        3 * self.segment_words()
    }

    pub fn discovery_blocks(self) -> usize {
        self.actors.div_ceil(DISCOVERY_BLOCK as usize)
    }

    pub fn query_members(self) -> usize {
        self.discovery() + self.discovery_blocks() + 1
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
        match segment {
            SpatialSegment::Sellers => 0u32,
            _ => comptime!(segment as u32) * self.words(),
        }
    }

    pub fn total(&self, #[comptime] segment: SpatialSegment) -> u32 {
        match segment {
            SpatialSegment::Sellers => self.cells,
            _ => self.segment(segment) + self.cells,
        }
    }

    pub fn members(&self, #[comptime] segment: SpatialSegment) -> u32 {
        match segment {
            SpatialSegment::Sellers => self.cells + 1,
            _ => self.segment(segment) + self.cells + 1,
        }
    }

    pub fn discovery(&self) -> u32 {
        3 * self.words()
    }

    pub fn query_members(&self) -> u32 {
        self.discovery() + ceildiv(self.actors, DISCOVERY_BLOCK) + 1
    }

    pub fn query_offsets(&self) -> u32 {
        self.query_members() + self.actors
    }
}

pub(crate) struct CellIndex {
    offsets: Vec<u32>,
    members: Vec<u32>,
}

impl CellIndex {
    pub fn cell(&self, cell: u32) -> &[u32] {
        &self.members
            [self.offsets[cell as usize] as usize..self.offsets[cell as usize + 1] as usize]
    }

    pub fn new(cells: u32, entries: &[CellEntry]) -> Self {
        let offsets = entries
            .iter()
            .fold(vec![0u32; cells as usize + 1], |mut counts, entry| {
                counts[entry.cell as usize + 1] += 1;
                counts
            })
            .into_iter()
            .scan(0u32, |total, count| {
                *total += count;
                Some(*total)
            })
            .collect::<Vec<_>>();
        let (_, members) = entries.iter().fold(
            (offsets.clone(), vec![0u32; entries.len()]),
            |(mut cursors, mut members), entry| {
                let cursor = &mut cursors[entry.cell as usize];
                members[*cursor as usize] = entry.actor;
                *cursor += 1;
                (cursors, members)
            },
        );
        Self { offsets, members }
    }

    fn padded(self, capacity: usize) -> impl Iterator<Item = u32> {
        let unused = capacity - self.members.len();
        self.offsets
            .into_iter()
            .chain(self.members)
            .chain(std::iter::repeat_n(0, unused))
    }
}

#[derive(Clone, Copy)]
enum Membership {
    Everyone,
    Firms,
}

#[derive(Clone, Copy)]
pub(crate) struct CellEntry {
    pub cell: u32,
    pub actor: u32,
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
        let entries = |grid: SpatialGrid, membership: Membership| {
            actors
                .iter()
                .enumerate()
                .filter(|(_, actor)| match membership {
                    Membership::Firms => actor.kind.is_firm(),
                    Membership::Everyone => true,
                })
                .map(|(index, actor)| CellEntry {
                    cell: grid.cell(actor.position),
                    actor: index as u32,
                })
                .collect::<Vec<_>>()
        };
        let segment = |segment: SpatialSegment| match segment {
            SpatialSegment::Sellers => CellIndex::new(layout.market.cells(), &[]),
            SpatialSegment::Actors => CellIndex::new(
                layout.market.cells(),
                &entries(layout.market, Membership::Everyone),
            ),
            SpatialSegment::Firms => CellIndex::new(
                layout.market.cells(),
                &entries(layout.market, Membership::Firms),
            ),
        };
        let query = CellIndex::new(
            layout.query.cells(),
            &entries(layout.query, Membership::Everyone),
        );
        Self {
            words: SpatialSegment::ALL
                .into_iter()
                .flat_map(|kind| segment(kind).padded(layout.actors))
                .chain(std::iter::repeat_n(0, layout.discovery_blocks() + 1))
                .chain(query.members)
                .chain(query.offsets)
                .collect(),
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Result;
    use bad_econ_compute::gpu::batch::{self, RecordTiles};
    use bad_econ_compute::parallel::scatter::{ScatterGroups, scatter_words};
    use bad_econ_compute::storage::tiles::{Row, RowMut};
    use bad_econ_compute::system::{Kernel, Partitioning, RECORD, RECORD_WORD};

    struct FormulaProbe;

    #[cube]
    impl Kernel for FormulaProbe {
        type Input = RecordTiles;

        fn execute(mut probe: RecordTiles, space: &Partitioning) {
            let records = probe.records.tile(space);
            let output = probe.output.tile_mut(space);
            for group in space {
                for unit in &group {
                    if (unit.origin(RECORD) as u32) < probe.count {
                        let case = Row::of(&records.at(&unit), RECORD_WORD);
                        let grid = SpatialGrid {
                            side: case.number(0usize),
                            tile: case.number(1usize),
                        };
                        let actors = case.number(4usize);
                        let segments = SpatialSegments::new(grid.cell_count(), actors);
                        let mut result = RowMut::of(output.at(&unit));
                        result.set_number(0usize, grid.cell_count());
                        result.set_number(
                            1usize,
                            grid.cell_at(case.number(2usize), case.number(3usize)),
                        );
                        result.set_number(2usize, segments.segment(SpatialSegment::Actors));
                        result.set_number(3usize, segments.segment(SpatialSegment::Firms));
                        result.set_number(4usize, segments.discovery());
                        result.set_number(5usize, segments.query_members());
                        result.set_number(6usize, segments.query_offsets());
                        result.set_number(7usize, scatter_words(actors, case.number(5usize)));
                    }
                }
            }
        }
    }

    #[test]
    fn kernel_layout_formulas_match_their_host_twins_on_gpu() -> Result<()> {
        let device = bad_econ_compute::testing::device(64)?;
        let cases = [
            [1, 1, 0, 0, 0, 0],
            [1, 4096, 4095, 17, 1, 1],
            [8, 125, 999, 1, 4097, 513],
            [16, 64, 1023, 1023, 70_000, 900],
            [128, 8, 1023, 512, 1025, 5000],
        ];
        let rows = batch::records::<FormulaProbe, [u32; 8], [u32; 6]>(&device, &cases)?;
        let expected = cases.map(|[side, tile, x, y, actors, keys]| {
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
                layout.discovery() as u32,
                layout.query_members() as u32,
                layout.query_offsets() as u32,
                ScatterGroups::words(actors as usize, keys as usize) as u32,
            ]
        });
        assert_eq!(rows, expected);
        Ok(())
    }
}
