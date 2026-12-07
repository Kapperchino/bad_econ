use super::flags::ControlLayout;

use super::rows::{row_layout, tick_layout, word_layout};
use super::tiles::Words;
use super::words::{Ticks, ceildiv, ticks};
use crate::{
    domain::{Actor, ActorRows, Good, Position, Scenario, ScenarioConfig, State},
    ledger::{LEG_WORDS, MAX_LEGS, TickLayout},
};
use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};
use cubecl::prelude::*;
use std::mem::offset_of;

pub const WORD_BYTES: usize = size_of::<u32>();
pub const TICK_BYTES: usize = size_of::<u64>();
pub const TICK_WORDS: usize = TICK_BYTES / WORD_BYTES;
pub const WORD_BITS: u32 = u32::BITS;
pub const TICK_BITS: u32 = u64::BITS;
pub const WORD_TOP_BIT: u32 = WORD_BITS - 1;
pub const LOW_WORD: usize = TickLayout::LOW;
pub const HIGH_WORD: usize = TickLayout::HIGH;
pub const MIN_BUFFER_WORDS: usize = 4;
pub const EVENT_WORDS: usize = MAX_LEGS * LEG_WORDS;
pub const NO_ACTOR: u32 = u32::MAX;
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

struct CellIndex {
    offsets: Vec<u32>,
    members: Vec<u32>,
}

impl CellIndex {
    fn new(cells: u32, entries: &[CellEntry]) -> Self {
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
struct CellEntry {
    cell: u32,
    actor: u32,
}

pub struct SpatialIndex {
    pub words: Vec<u32>,
}
impl SpatialIndex {
    pub fn new(scenario: &Scenario, state: &State) -> Self {
        Self::from_actors(scenario, &state.actors)
    }
    pub(in crate::simulation) fn from_actors(scenario: &Scenario, actors: &ActorRows) -> Self {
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

row_layout!(ActorMetadataRows, ActorLayout {
    x: u32 => X,
    y: u32 => Y,
    kind: u32 => KIND,
    owner: u32 => OWNER,
    capacity: u32 => CAPACITY,
    geographic_capacity: u32 => GEOGRAPHIC_CAPACITY,
    entrepreneurial_interest: u32 => ENTREPRENEURIAL_INTEREST,
    expansion_draw: u32 => EXPANSION_DRAW,
});
impl ActorMetadataRows {
    pub(in crate::simulation) fn from_actors(scenario: &Scenario, actors: &ActorRows) -> Self {
        actors
            .iter()
            .map(|actor| ActorLayout::new(&actor, scenario))
            .collect()
    }
}

impl ActorLayout {
    pub fn new(actor: &Actor, scenario: &Scenario) -> Self {
        Self {
            x: actor.position.x,
            y: actor.position.y,
            kind: actor.kind.into(),
            owner: actor.owner,
            capacity: actor.capacity,
            geographic_capacity: scenario.geographic_capacity(actor),
            expansion_draw: crate::domain::enterprise::ExpansionPolicy::draw(
                scenario.config().seed,
                u64::from(actor.owner),
            ),
            entrepreneurial_interest: scenario
                .config()
                .entrepreneurship
                .interest(scenario.config().seed, actor.identity)
                as u32,
        }
    }
}

word_layout!(
    pub struct ProposalLayout {
        actor: u32 => ACTOR,
        quantity: TickLayout => QUANTITY,
        distance: u32 => DISTANCE,
    }
);
impl ProposalLayout {
    pub const QUANTITY_LOW: usize = Self::QUANTITY + TickLayout::LOW;
    pub const QUANTITY_HIGH: usize = Self::QUANTITY + TickLayout::HIGH;
}

#[cube]
pub fn proposal_word(actor: u32, #[comptime] field: usize) -> u32 {
    actor * comptime!(ProposalLayout::WORDS as u32) + comptime!(field as u32)
}

#[cube]
pub fn proposal_quantity(proposals: &Words, actor: u32) -> Ticks {
    ticks(
        proposals.get(proposal_word(actor, ProposalLayout::QUANTITY_LOW)),
        proposals.get(proposal_word(actor, ProposalLayout::QUANTITY_HIGH)),
    )
}

#[cube]
pub fn set_proposal_quantity(proposals: &mut Words, actor: u32, quantity: Ticks) {
    proposals.set(
        proposal_word(actor, ProposalLayout::QUANTITY_LOW),
        quantity.extract(LOW_WORD),
    );
    proposals.set(
        proposal_word(actor, ProposalLayout::QUANTITY_HIGH),
        quantity.extract(HIGH_WORD),
    );
}

tick_layout!(
    pub struct SummaryLayout {
        cash: TickLayout => CASH,
        payroll_reserves: TickLayout => PAYROLL_RESERVES,
        income_tax: TickLayout => INCOME_TAX,
        employee_charges: TickLayout => EMPLOYEE_CHARGES,
        rent_collected: TickLayout => RENT_COLLECTED,
        rent_arrears: TickLayout => RENT_ARREARS,
        homeless_households: TickLayout => HOMELESS_HOUSEHOLDS,
        employed: TickLayout => EMPLOYED,
        shortages: TickLayout => SHORTAGES,
        inventories: [TickLayout; Good::COUNT] => INVENTORIES,
        transit: [TickLayout; Good::COUNT] => TRANSIT,
        produced: [TickLayout; Good::COUNT] => PRODUCED,
        used: [TickLayout; Good::COUNT] => USED,
        consumed: TickLayout => CONSUMED,
        household_production: [TickLayout; Good::COUNT] => HOUSEHOLD_PRODUCTION,
        distributors: TickLayout => DISTRIBUTORS,
        closures: TickLayout => CLOSURES,
        consumption: [TickLayout; Good::COUNT] => CONSUMPTION,
        minimum_wage: TickLayout => MINIMUM_WAGE,
        maximum_wage: TickLayout => MAXIMUM_WAGE,
        minimum_price: TickLayout => MINIMUM_PRICE,
        maximum_price: TickLayout => MAXIMUM_PRICE,
        firms_by_good: [TickLayout; Good::COUNT] => FIRMS_BY_GOOD,
        wage_minima: [TickLayout; Good::COUNT] => WAGE_MINIMA,
        wage_maxima: [TickLayout; Good::COUNT] => WAGE_MAXIMA,
        wage_totals: [TickLayout; Good::COUNT] => WAGE_TOTALS,
        wage_squares: [TickLayout; Good::COUNT] => WAGE_SQUARES,
        price_minima: [TickLayout; Good::COUNT] => PRICE_MINIMA,
        price_maxima: [TickLayout; Good::COUNT] => PRICE_MAXIMA,
        price_totals: [TickLayout; Good::COUNT] => PRICE_TOTALS,
        price_squares: [TickLayout; Good::COUNT] => PRICE_SQUARES,
        workforce: TickLayout => WORKFORCE,
        subsistence: TickLayout => SUBSISTENCE,
        inactive: TickLayout => INACTIVE,
        rural_employed: TickLayout => RURAL_EMPLOYED,
        transport_workers: TickLayout => TRANSPORT_WORKERS,
        cartage_minutes: TickLayout => CARTAGE_MINUTES,
        cartage_receipts: TickLayout => CARTAGE_RECEIPTS,
        awaiting_pickup: TickLayout => AWAITING_PICKUP,
        household_cash: TickLayout => HOUSEHOLD_CASH,
        active_by_good: [TickLayout; Good::COUNT] => ACTIVE_BY_GOOD,
        business_types: [TickLayout; 4] => BUSINESS_TYPES,
        business_states: [TickLayout; 4] => BUSINESS_STATES,
        firm_cash: [TickLayout; Good::COUNT] => FIRM_CASH,
        business_opening: [TickLayout; Good::COUNT] => BUSINESS_OPENING,
        business_closing: [TickLayout; Good::COUNT] => BUSINESS_CLOSING,
        business_revenue: [TickLayout; Good::COUNT] => BUSINESS_REVENUE,
        price_counts: [TickLayout; Good::COUNT] => PRICE_COUNTS,
    }
);
impl SummaryLayout {
    pub const METRICS: usize = Self::TICKS;
    pub const WEALTH_BINS: usize = u64::BITS as usize;
    pub const REGION_SIDE: usize = crate::domain::wholesale::SIDE;
    pub const REGIONS: usize = Self::REGION_SIDE * Self::REGION_SIDE;
    pub const WEALTH_START: usize = offset_of!(ObservationControlLayout, wealth_bins) / WORD_BYTES;
    pub const REGIONS_START: usize = offset_of!(ObservationControlLayout, regions) / WORD_BYTES;
    pub const CONTROL_WORDS: usize = size_of::<ObservationControlLayout>() / WORD_BYTES;

    pub fn new(words: &[u32]) -> Result<&Self> {
        let record = words
            .get(..Self::WORDS)
            .context("incomplete summary record")?;
        Ok(bytemuck::from_bytes(bytemuck::cast_slice(record)))
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct ObservationControlLayout {
    pub scheduler: ControlLayout,
    pub wealth_bins: [u32; SummaryLayout::WEALTH_BINS],
    pub regions: [u32; SummaryLayout::REGIONS],
}
impl ObservationControlLayout {
    pub fn new(words: &[u32]) -> Result<&Self> {
        let record = words
            .get(..SummaryLayout::CONTROL_WORDS)
            .context("incomplete observation control record")?;
        Ok(bytemuck::from_bytes(bytemuck::cast_slice(record)))
    }
}

pub(in crate::simulation) fn encode(values: &[u64]) -> Vec<TickLayout> {
    values.iter().copied().map(TickLayout::from).collect()
}
pub(in crate::simulation) fn decode(words: &[u32]) -> Vec<u64> {
    bytemuck::cast_slice::<u32, TickLayout>(words)
        .iter()
        .copied()
        .map(u64::from)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulation::gpu::batch::{self, RECORD, RECORD_WORD, RecordTiles};
    use crate::simulation::parallel::scatter::{ScatterGroups, scatter_words};
    use crate::simulation::storage::tiles::{Row, RowMut};
    use crate::simulation::system::{Kernel, Partitioning};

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
        let device = crate::simulation::tests::device(64)?;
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
