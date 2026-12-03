use super::*;

#[cube]
fn buyer_at(input: &SearchInput, priority: u32) -> u32 {
    let count = input.config.actors;
    match comptime!(input.parameters.market) {
        MarketFlag::Household => input.searches[(bread::BY_PRIORITY * count + priority) as usize],
        _ => (priority + input.parameters.settlement_rotation) % count,
    }
}

#[cube]
pub(super) fn sort(input: &mut SearchInput) {
    let count = input.config.actors;
    let orders = input.control[CONSTRUCTED_EVENTS_WORD].load();
    let width = comptime!(sorting::CHECKOUT_TILE as u32);
    let base = grid_cube() as u32 * width;
    let items = min(max(orders, base) - base, width);
    let length = 1u32 << (32 - (max(items, 1) - 1).leading_zeros());
    let mut keys = Shared::<[u64]>::new_slice(sorting::CHECKOUT_TILE);
    let mut i = UNIT_POS;
    while i < length {
        let mut key = u64::cast_from(-1i64);
        if i < items {
            let queued = comptime!(match input.parameters.market {
                MarketFlag::Household => bread::PLACED,
                _ => INPUT_BUYERS_FIELD,
            });
            let buyer = input.searches[(queued * count + base + i) as usize];
            let priority = order_position(&input.searches, &input.parameters, buyer);
            if comptime!(matches!(input.parameters.market, MarketFlag::Input(_))) {
                KernelEventStatus::new(comptime!(EventStatus::Inactive))
                    .store(&mut input.scratch, 4 * count + buyer);
            }
            let seller =
                input.proposals[buyer as usize * ProposalLayout::WORDS + ProposalLayout::ACTOR];
            key = (u64::cast_from(seller) << 32) | u64::cast_from(priority);
        }
        keys[i as usize] = key;
        i += CUBE_DIM;
    }
    sync_cube();
    sorting::sort_pairs(&mut keys, length);
    let mut i = UNIT_POS;
    while i < items {
        let key = keys[i as usize];
        let seller = u32::cast_from(key >> 32);
        if orders > width {
            input.scratch[(base + i) as usize] = seller;
            input.scratch[(count + base + i) as usize] = u32::cast_from(key);
        } else {
            let buyer = buyer_at(&*input, u32::cast_from(key));
            input.scratch[(2 * count + i) as usize] = seller;
            input.scratch[(3 * count + i) as usize] = buyer;
            let first = i == 0 || u32::cast_from(keys[(max(i, 1) - 1) as usize] >> 32) != seller;
            if first {
                let group = input.control[orders::RANGE_SLOTS_WORD].fetch_add(1);
                input.scratch[(5 * count + group) as usize] = i;
                input.scratch[(6 * count + group) as usize] =
                    sorting::seller_range_length(&keys, i, orders, seller);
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
        let other = (u64::cast_from(input.scratch[mid as usize]) << 32)
            | u64::cast_from(input.scratch[(input.config.actors + mid) as usize]);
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
        let seller = input.scratch[i as usize];
        let priority = input.scratch[(count + i) as usize];
        let key = (u64::cast_from(seller) << 32) | u64::cast_from(priority);
        let start = i / width * width;
        let mut rank = i - start;
        let mut first = i == start || input.scratch[(max(i, 1) - 1) as usize] != seller;
        let mut base = 0u32;
        while base < orders {
            if base != start {
                let pos = lower_bound(&*input, base, min(base + width, orders), key);
                rank += pos - base;
                first =
                    first && (pos == base || input.scratch[(max(pos, 1) - 1) as usize] != seller);
            }
            base += width;
        }
        input.scratch[(2 * count + rank) as usize] = seller;
        input.scratch[(3 * count + rank) as usize] = buyer_at(&*input, priority);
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
            input.scratch[(5 * count + group) as usize] = rank;
            input.scratch[(6 * count + group) as usize] = past - rank;
        }
        i += CUBE_DIM * grid_cubes() as u32;
    }
}
