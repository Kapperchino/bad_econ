use super::*;
use crate::simulation::parallel::bits::{next_power_of_two, pack_pair, pair_high, pair_low};
use crate::simulation::parallel::search::{
    Midpoint, SortedProbe, SortedProbeExpand, partition_point,
};

#[cube]
fn buyer_at(input: &SearchTiles, priority: u32) -> u32 {
    let count = input.config.actors;
    match comptime!(input.parameters.market) {
        MarketFlag::Household => Columns::<BreadColumn>::new(&input.searches, count)
            .get(BreadColumn::ByPriority, priority),
        _ => SettlementRotation::new(input.parameters.settlement_rotation, count).actor(priority),
    }
}

#[cube]
pub(super) fn sort(input: &mut SearchTiles, members: &Members) {
    let count = input.config.actors;
    let orders = input.control[CONSTRUCTED_EVENTS_WORD].load();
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
    sorting::sort_pairs(&mut keys, length, members);
    let mut i = members.unit;
    while i < items {
        let key = keys[i as usize];
        let seller = pair_high(key);
        if orders > width {
            let mut tiles = ColumnsMut::<ScratchRegion>::new(&mut input.scratch, count);
            tiles.set(ScratchRegion::Peers, base + i, seller);
            tiles.set(ScratchRegion::Buyers, base + i, pair_low(key));
        } else {
            let buyer = buyer_at(&*input, pair_low(key));
            let mut sorted = ColumnsMut::<ScratchRegion>::new(&mut input.scratch, count);
            sorted.set(ScratchRegion::AlternatePeers, i, seller);
            sorted.set(ScratchRegion::AlternateBuyers, i, buyer);
            let first = i == 0 || pair_high(keys[sorting::preceding(i)]) != seller;
            if first {
                let group = input.control[orders::RANGE_SLOTS_WORD].fetch_add(1);
                let mut groups = ColumnsMut::<ScratchRegion>::new(&mut input.scratch, count);
                groups.set(ScratchRegion::RangeStarts, group, i);
                groups.set(
                    ScratchRegion::RangeLengths,
                    group,
                    sorting::seller_range_length(&keys, i, orders, seller),
                );
            }
        }
        i += members.width;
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
    partition_point::<TileOrder<'a>>(&probe, start, end, comptime!(Midpoint::Offset))
}

#[cube]
pub(super) fn merge(input: &mut SearchTiles, members: &Members) {
    let i = members.item;
    let width = comptime!(sorting::CHECKOUT_TILE as u32);
    let orders = input.control[CONSTRUCTED_EVENTS_WORD].load();
    if i < orders && orders > width {
        let count = input.config.actors;
        let tiles = Columns::<ScratchRegion>::new(&input.scratch, count);
        let seller = tiles.get(ScratchRegion::Peers, i);
        let priority = tiles.get(ScratchRegion::Buyers, i);
        let key = pack_pair(seller, priority);
        let start = i / width * width;
        let mut rank = i - start;
        let mut first = i == start || tiles.get(ScratchRegion::Peers, max(i, 1) - 1) != seller;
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
                first = first
                    && (pos == base
                        || Columns::<ScratchRegion>::new(&input.scratch, count)
                            .get(ScratchRegion::Peers, max(pos, 1) - 1)
                            != seller);
            }
            base += width;
        }
        ColumnsMut::<ScratchRegion>::new(&mut input.scratch, count).set(
            ScratchRegion::AlternatePeers,
            rank,
            seller,
        );
        let buyer = buyer_at(&*input, priority);
        ColumnsMut::<ScratchRegion>::new(&mut input.scratch, count).set(
            ScratchRegion::AlternateBuyers,
            rank,
            buyer,
        );
        if first {
            let mut past = 0u32;
            let mut base = 0u32;
            while base < orders {
                past += lower_bound(
                    &input.scratch,
                    input.config.actors,
                    base,
                    min(base + width, orders),
                    u64::cast_from(seller + 1) << 32,
                ) - base;
                base += width;
            }
            let group = input.control[orders::RANGE_SLOTS_WORD].fetch_add(1);
            let mut groups = ColumnsMut::<ScratchRegion>::new(&mut input.scratch, count);
            groups.set(ScratchRegion::RangeStarts, group, rank);
            groups.set(ScratchRegion::RangeLengths, group, past - rank);
        }
    }
}
