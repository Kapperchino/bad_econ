use super::*;
use crate::simulation::parallel::bits::{next_power_of_two, pack_pair, pair_high, pair_low};

#[cube]
fn buyer_at(input: &SearchInput, priority: u32) -> u32 {
    let count = input.config.actors;
    match comptime!(input.parameters.market) {
        MarketFlag::Household => Columns::<BreadColumn>::new(&input.searches, count)
            .get(BreadColumn::ByPriority, priority),
        _ => SettlementRotation::new(input.parameters.settlement_rotation, count).actor(priority),
    }
}

#[cube]
pub(super) fn sort(input: &mut SearchInput) {
    let count = input.config.actors;
    let orders = input.control[CONSTRUCTED_EVENTS_WORD].load();
    let width = comptime!(sorting::CHECKOUT_TILE as u32);
    let base = grid_cube() as u32 * width;
    let items = min(max(orders, base) - base, width);
    let length = next_power_of_two(items);
    let mut keys = Shared::<[u64]>::new_slice(sorting::CHECKOUT_TILE);
    let mut i = UNIT_POS;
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
                    column_word::<OrderRegion>(OrderRegion::EventStatus, count, buyer),
                );
            }
            let seller =
                input.proposals[buyer as usize * ProposalLayout::WORDS + ProposalLayout::ACTOR];
            key = pack_pair(seller, priority);
        }
        keys[i as usize] = key;
        i += CUBE_DIM;
    }
    sync_cube();
    sorting::sort_pairs(&mut keys, length);
    let mut i = UNIT_POS;
    while i < items {
        let key = keys[i as usize];
        let seller = pair_high(key);
        if orders > width {
            let mut tiles = ColumnsMut::<OrderRegion>::new(&mut input.scratch, count);
            tiles.set(OrderRegion::Peers, base + i, seller);
            tiles.set(OrderRegion::Buyers, base + i, pair_low(key));
        } else {
            let buyer = buyer_at(&*input, pair_low(key));
            let mut sorted = ColumnsMut::<OrderRegion>::new(&mut input.scratch, count);
            sorted.set(OrderRegion::SortedSellers, i, seller);
            sorted.set(OrderRegion::SortedBuyers, i, buyer);
            let first = i == 0 || pair_high(keys[(max(i, 1) - 1) as usize]) != seller;
            if first {
                let group = input.control[orders::RANGE_SLOTS_WORD].fetch_add(1);
                let mut groups = ColumnsMut::<OrderRegion>::new(&mut input.scratch, count);
                groups.set(OrderRegion::GroupStarts, group, i);
                groups.set(
                    OrderRegion::GroupLengths,
                    group,
                    sorting::seller_range_length(&keys, i, orders, seller),
                );
            }
        }
        i += CUBE_DIM;
    }
}

#[cube]
fn lower_bound(input: &SearchInput, start: u32, end: u32, key: u64) -> u32 {
    let mut low = start;
    let mut high = end;
    while low < high {
        let mid = low + (high - low) / 2;
        let tiles = Columns::<OrderRegion>::new(&input.scratch, input.config.actors);
        let other = pack_pair(
            tiles.get(OrderRegion::Peers, mid),
            tiles.get(OrderRegion::Buyers, mid),
        );
        let earlier = other < key;
        low = select(earlier, mid + 1, low);
        high = select(earlier, high, mid);
    }
    low
}

#[cube]
pub(super) fn merge(input: &mut SearchInput) {
    let mut i = grid_position() as u32;
    let width = comptime!(sorting::CHECKOUT_TILE as u32);
    let orders = input.control[CONSTRUCTED_EVENTS_WORD].load();
    while i < orders && orders > width {
        let count = input.config.actors;
        let tiles = Columns::<OrderRegion>::new(&input.scratch, count);
        let seller = tiles.get(OrderRegion::Peers, i);
        let priority = tiles.get(OrderRegion::Buyers, i);
        let key = pack_pair(seller, priority);
        let start = i / width * width;
        let mut rank = i - start;
        let mut first = i == start || tiles.get(OrderRegion::Peers, max(i, 1) - 1) != seller;
        let mut base = 0u32;
        while base < orders {
            if base != start {
                let pos = lower_bound(&*input, base, min(base + width, orders), key);
                rank += pos - base;
                first = first
                    && (pos == base
                        || Columns::<OrderRegion>::new(&input.scratch, count)
                            .get(OrderRegion::Peers, max(pos, 1) - 1)
                            != seller);
            }
            base += width;
        }
        ColumnsMut::<OrderRegion>::new(&mut input.scratch, count).set(
            OrderRegion::SortedSellers,
            rank,
            seller,
        );
        let buyer = buyer_at(&*input, priority);
        ColumnsMut::<OrderRegion>::new(&mut input.scratch, count).set(
            OrderRegion::SortedBuyers,
            rank,
            buyer,
        );
        if first {
            let mut past = 0u32;
            let mut base = 0u32;
            while base < orders {
                past += lower_bound(
                    &*input,
                    base,
                    min(base + width, orders),
                    u64::cast_from(seller + 1) << 32,
                ) - base;
                base += width;
            }
            let group = input.control[orders::RANGE_SLOTS_WORD].fetch_add(1);
            let mut groups = ColumnsMut::<OrderRegion>::new(&mut input.scratch, count);
            groups.set(OrderRegion::GroupStarts, group, rank);
            groups.set(OrderRegion::GroupLengths, group, past - rank);
        }
        i += CUBE_DIM * grid_cubes() as u32;
    }
}
