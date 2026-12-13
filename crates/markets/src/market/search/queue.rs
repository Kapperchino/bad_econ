use super::*;
use crate::flags;
use crate::scratch::block_slot;
use bad_econ_compute::parallel::bits::{next_power_of_two, pack_pair, pair_high, pair_low};
use bad_econ_compute::parallel::search::{SortedProbe, SortedProbeExpand, partition_point};

#[derive(CubeType)]
struct SortTile {
    orders: u32,
    origin: u32,
    width: u32,
    base: u32,
    items: u32,
    length: u32,
}

#[derive(CubeType)]
pub struct CheckoutTiles<'a> {
    config: &'a EconomyConfig,
    proposals: Words,
    searches: Words,
    scratch: Words,
    control: Box<[u32]>,
    parameters: &'a EconomyParameters,
}

#[cube]
impl<'a> CheckoutTiles<'a> {
    pub(crate) fn new(input: &'a MarketSearch) -> Self {
        CheckoutTiles::<'a> {
            config: &input.config,
            proposals: input.proposals.clone(),
            searches: input.searches.clone(),
            scratch: input.scratch.clone(),
            control: input.control.clone(),
            parameters: &input.parameters,
        }
    }

    fn buyer_at(&self, priority: u32) -> u32 {
        SettlementRotation::new(self.parameters.settlement_rotation, self.config.actors)
            .actor(priority)
    }

    pub(super) fn sort(&mut self, #[comptime] ranges: TileRanges, members: &Members) {
        let tile = self.tile(members.group);
        let mut keys = Shared::<[u64]>::new_slice(sorting::CHECKOUT_TILE);
        self.load_keys(&mut keys, &tile, members);
        sync_cube();
        bad_econ_compute::parallel::sort::sort_pairs(&mut keys, tile.length, members);
        self.scatter_sorted(&keys, &tile, members);
        match comptime!(ranges) {
            TileRanges::InTile => {
                if tile.orders <= tile.width {
                    self.tile_ranges(&keys, tile.items, tile.origin, members);
                }
            }
            TileRanges::Deferred => {}
        }
    }

    fn tile(&self, group: u32) -> SortTile {
        let orders = self.control[CONSTRUCTED_EVENTS_WORD];
        let width = comptime!(sorting::CHECKOUT_TILE as u32);
        let base = group * width;
        let items = min(max(orders, base) - base, width);
        SortTile {
            orders,
            origin: self.control[flags::RANGE_SLOTS_WORD],
            width,
            base,
            items,
            length: next_power_of_two(items),
        }
    }

    fn load_keys(&mut self, keys: &mut Shared<[u64]>, tile: &SortTile, members: &Members) {
        let count = self.config.actors;
        let mut i = members.unit;
        while i < tile.length {
            let mut key = u64::cast_from(-1i64);
            if i < tile.items {
                let buyer = Columns::<InputColumn>::new(&self.searches, count)
                    .get(InputColumn::InputBuyers, tile.base + i);
                let priority = order_position(&self.searches, self.parameters, buyer);
                if comptime!(matches!(self.parameters.market, MarketFlag::Input(_))) {
                    KernelEventStatus::new(comptime!(EventStatus::Inactive)).store(
                        &mut self.scratch,
                        scratch_slot(ScratchRegion::Statuses, count, buyer),
                    );
                }
                let seller = self.proposals.get(
                    buyer * comptime!(ProposalLayout::WORDS as u32)
                        + comptime!(ProposalLayout::ACTOR as u32),
                );
                key = pack_pair(seller, priority);
            }
            keys[i as usize] = key;
            i += members.width;
        }
    }

    fn scatter_sorted(&mut self, keys: &Shared<[u64]>, tile: &SortTile, members: &Members) {
        let count = self.config.actors;
        let mut i = members.unit;
        while i < tile.items {
            let key = keys[i as usize];
            let seller = pair_high(key);
            if tile.orders > tile.width {
                let mut tiles = ColumnsMut::<ScratchRegion>::new(&self.scratch, count);
                tiles.set(ScratchRegion::Peers, tile.base + i, seller);
                tiles.set(ScratchRegion::Buyers, tile.base + i, pair_low(key));
            } else {
                let buyer = self.buyer_at(pair_low(key));
                let mut sorted = ColumnsMut::<ScratchRegion>::new(&self.scratch, count);
                sorted.set(ScratchRegion::AlternatePeers, i, seller);
                sorted.set(ScratchRegion::AlternateBuyers, i, buyer);
            }
            i += members.width;
        }
    }

    fn tile_ranges(&mut self, keys: &Shared<[u64]>, items: u32, origin: u32, members: &Members) {
        let count = self.parameters.count;
        let chunk = ceildiv(items, members.width);
        let first = min(members.unit * chunk, items);
        let last = min(first + chunk, items);
        let mut heads = 0u32;
        for i in first..last {
            heads += u32::cast_from(range_head(keys, i));
        }
        let plane_width = min(PLANE_DIM, members.width);
        let plane = members.unit / plane_width;
        let planes = ceildiv(members.width, plane_width);
        let rank = plane_exclusive_sum(heads);
        let plane_total = plane_sum(heads);
        if members.unit.is_multiple_of(plane_width) {
            self.scratch
                .set(block_slot(0u32, count, plane), plane_total);
        }
        sync_storage();
        sync_cube();
        let mut slot = origin + rank;
        for earlier in 0..plane {
            slot += self.scratch.get(block_slot(0u32, count, earlier));
        }
        let mut total = origin;
        for earlier in 0..planes {
            total += self.scratch.get(block_slot(0u32, count, earlier));
        }
        for i in first..last {
            if range_head(keys, i) {
                self.scratch
                    .set(scratch_slot(ScratchRegion::RangeStarts, count, slot), i);
                self.scratch.set(
                    scratch_slot(ScratchRegion::RangeLengths, count, slot),
                    sorting::seller_range_length(keys, i, items, pair_high(keys[i as usize])),
                );
                slot += 1;
            }
        }
        if members.unit == 0 && members.group == 0 {
            self.control[flags::RANGE_SLOTS_WORD] = total;
        }
    }

    pub(super) fn merge(&mut self, members: &Members) {
        let i = members.item;
        let width = comptime!(sorting::CHECKOUT_TILE as u32);
        let orders = self.control[CONSTRUCTED_EVENTS_WORD];
        if i < orders && orders > width {
            let count = self.config.actors;
            let tiles = Columns::<ScratchRegion>::new(&self.scratch, count);
            let seller = tiles.get(ScratchRegion::Peers, i);
            let priority = tiles.get(ScratchRegion::Buyers, i);
            let key = pack_pair(seller, priority);
            let start = i / width * width;
            let mut rank = i - start;
            let mut base = 0u32;
            while base < orders {
                if base != start {
                    let pos = lower_bound(
                        &self.scratch,
                        self.config.actors,
                        base,
                        min(base + width, orders),
                        key,
                    );
                    rank += pos - base;
                }
                base += width;
            }
            ColumnsMut::<ScratchRegion>::new(&self.scratch, count).set(
                ScratchRegion::AlternatePeers,
                rank,
                seller,
            );
            let buyer = self.buyer_at(priority);
            ColumnsMut::<ScratchRegion>::new(&self.scratch, count).set(
                ScratchRegion::AlternateBuyers,
                rank,
                buyer,
            );
        }
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) enum TileRanges {
    Deferred,
    InTile,
}

#[cube]
fn range_head(keys: &Shared<[u64]>, i: u32) -> bool {
    i == 0 || pair_high(keys[sorting::preceding(i)]) != pair_high(keys[i as usize])
}

#[derive(CubeType)]
struct TileOrder<'a> {
    scratch: &'a Words,
    count: u32,
    key: u64,
}

#[cube]
impl<'a> SortedProbe for TileOrder<'a> {
    fn precedes(&self, index: u32) -> bool {
        let tiles = Columns::<ScratchRegion>::new(self.scratch, self.count);
        let other = pack_pair(
            tiles.get(ScratchRegion::Peers, index),
            tiles.get(ScratchRegion::Buyers, index),
        );
        other < self.key
    }
}

#[cube]
fn lower_bound<'a>(scratch: &'a Words, count: u32, start: u32, end: u32, key: u64) -> u32 {
    let probe = TileOrder::<'a> {
        scratch,
        count,
        key,
    };
    partition_point::<TileOrder<'a>>(&probe, start, end)
}

#[system(threads)]
pub(super) fn sort_checkout_tiles(
    books: Books,
    control: Control,
    input: Config<SearchInput>,
    members: Members,
) {
    let search = MarketSearch::open(books, control, input.value);
    if search.running() {
        CheckoutTiles::new(&search).sort(comptime!(TileRanges::Deferred), &members);
    }
}

#[system(threads)]
pub(super) fn sort_checkout_ranges(
    books: Books,
    control: Control,
    input: Config<SearchInput>,
    members: Members,
) {
    let search = MarketSearch::open(books, control, input.value);
    if search.running() {
        CheckoutTiles::new(&search).sort(comptime!(TileRanges::InTile), &members);
    }
}

#[system(threads)]
pub(super) fn merge_checkout_tiles(
    books: Books,
    control: Control,
    input: Config<SearchInput>,
    members: Members,
) {
    let search = MarketSearch::open(books, control, input.value);
    if search.running() {
        CheckoutTiles::new(&search).merge(&members);
    }
}
