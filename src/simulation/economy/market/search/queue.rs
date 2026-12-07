use super::*;
use crate::simulation::parallel::bits::{next_power_of_two, pack_pair, pair_high, pair_low};
use crate::simulation::parallel::search::{SortedProbe, SortedProbeExpand, partition_point};
use crate::simulation::storage::flags;
use crate::simulation::storage::scratch::block_slot;

#[cube]
fn buyer_at(input: &SearchTiles, priority: u32) -> u32 {
    let count = input.config.actors;
    match comptime!(input.parameters.market) {
        MarketFlag::Household => Columns::<BreadColumn>::new(&input.searches, count)
            .get(BreadColumn::ByPriority, priority),
        _ => SettlementRotation::new(input.parameters.settlement_rotation, count).actor(priority),
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) enum TileRanges {
    Deferred,
    InTile,
}

#[cube]
pub(super) fn sort(input: &mut SearchTiles, #[comptime] ranges: TileRanges, members: &Members) {
    let count = input.config.actors;
    let orders = input.control[CONSTRUCTED_EVENTS_WORD];
    let origin = input.control[flags::RANGE_SLOTS_WORD];
    let width = comptime!(sorting::CHECKOUT_TILE as u32);
    let base = members.group * width;
    let items = min(max(orders, base) - base, width);
    let length = next_power_of_two(items);
    let mut keys = Shared::<[u64]>::new_slice(sorting::CHECKOUT_TILE);
    let mut i = members.unit;
    while i < length {
        let mut key = u64::cast_from(-1i64);
        if i < items {
            let buyer = match comptime!(input.parameters.market) {
                MarketFlag::Household => Columns::<BreadColumn>::new(&input.searches, count)
                    .get(BreadColumn::Placed, base + i),
                _ => Columns::<InputColumn>::new(&input.searches, count)
                    .get(InputColumn::InputBuyers, base + i),
            };
            let priority = order_position(&input.searches, &input.parameters, buyer);
            if comptime!(matches!(input.parameters.market, MarketFlag::Input(_))) {
                KernelEventStatus::new(comptime!(EventStatus::Inactive)).store(
                    &mut input.scratch,
                    scratch_slot(ScratchRegion::Statuses, count, buyer),
                );
            }
            let seller = input.proposals.get(
                buyer * comptime!(ProposalLayout::WORDS as u32)
                    + comptime!(ProposalLayout::ACTOR as u32),
            );
            key = pack_pair(seller, priority);
        }
        keys[i as usize] = key;
        i += members.width;
    }
    sync_cube();
    crate::simulation::parallel::sort::sort_pairs(&mut keys, length, members);
    let mut i = members.unit;
    while i < items {
        let key = keys[i as usize];
        let seller = pair_high(key);
        if orders > width {
            let mut tiles = ColumnsMut::<ScratchRegion>::new(&input.scratch, count);
            tiles.set(ScratchRegion::Peers, base + i, seller);
            tiles.set(ScratchRegion::Buyers, base + i, pair_low(key));
        } else {
            let buyer = buyer_at(&*input, pair_low(key));
            let mut sorted = ColumnsMut::<ScratchRegion>::new(&input.scratch, count);
            sorted.set(ScratchRegion::AlternatePeers, i, seller);
            sorted.set(ScratchRegion::AlternateBuyers, i, buyer);
        }
        i += members.width;
    }
    match comptime!(ranges) {
        TileRanges::InTile => {
            if orders <= width {
                tile_ranges(input, &keys, items, origin, members);
            }
        }
        TileRanges::Deferred => {}
    }
}

#[cube]
fn range_head(keys: &Shared<[u64]>, i: u32) -> bool {
    i == 0 || pair_high(keys[sorting::preceding(i)]) != pair_high(keys[i as usize])
}

#[cube]
#[allow(
    clippy::manual_is_multiple_of,
    reason = "CubeCL lowers explicit integer remainder"
)]
fn tile_ranges(
    input: &mut SearchTiles,
    keys: &Shared<[u64]>,
    items: u32,
    origin: u32,
    members: &Members,
) {
    let count = input.parameters.count;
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
    if members.unit % plane_width == 0 {
        input
            .scratch
            .set(block_slot(0u32, count, plane), plane_total);
    }
    sync_storage();
    sync_cube();
    let mut slot = origin + rank;
    for earlier in 0..plane {
        slot += input.scratch.get(block_slot(0u32, count, earlier));
    }
    let mut total = origin;
    for earlier in 0..planes {
        total += input.scratch.get(block_slot(0u32, count, earlier));
    }
    for i in first..last {
        if range_head(keys, i) {
            input
                .scratch
                .set(scratch_slot(ScratchRegion::RangeStarts, count, slot), i);
            input.scratch.set(
                scratch_slot(ScratchRegion::RangeLengths, count, slot),
                sorting::seller_range_length(keys, i, items, pair_high(keys[i as usize])),
            );
            slot += 1;
        }
    }
    if members.unit == 0 && members.group == 0 {
        input.control[flags::RANGE_SLOTS_WORD] = total;
    }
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

#[cube]
pub(super) fn merge(input: &mut SearchTiles, members: &Members) {
    let i = members.item;
    let width = comptime!(sorting::CHECKOUT_TILE as u32);
    let orders = input.control[CONSTRUCTED_EVENTS_WORD];
    if i < orders && orders > width {
        let count = input.config.actors;
        let tiles = Columns::<ScratchRegion>::new(&input.scratch, count);
        let seller = tiles.get(ScratchRegion::Peers, i);
        let priority = tiles.get(ScratchRegion::Buyers, i);
        let key = pack_pair(seller, priority);
        let start = i / width * width;
        let mut rank = i - start;
        let mut base = 0u32;
        while base < orders {
            if base != start {
                let pos = lower_bound(
                    &input.scratch,
                    input.config.actors,
                    base,
                    min(base + width, orders),
                    key,
                );
                rank += pos - base;
            }
            base += width;
        }
        ColumnsMut::<ScratchRegion>::new(&input.scratch, count).set(
            ScratchRegion::AlternatePeers,
            rank,
            seller,
        );
        let buyer = buyer_at(&*input, priority);
        ColumnsMut::<ScratchRegion>::new(&input.scratch, count).set(
            ScratchRegion::AlternateBuyers,
            rank,
            buyer,
        );
    }
}
