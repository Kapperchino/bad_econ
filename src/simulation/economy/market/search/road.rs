use super::*;
use crate::simulation::parallel::bits::pack_pair;

pub(in crate::simulation) const SIDE: u32 = 32;
pub(in crate::simulation) const CANDIDATE_BUYERS: usize = 262_144;
const CAPACITY: u32 = 128;
const RECORD: u32 = CAPACITY + 1;
pub(super) const STOCKED_LIMIT: u32 = 8;

#[cube]
pub(super) fn nearest(start: u32, end: u32, coordinate: u32) -> u32 {
    max(start, coordinate) - min(end, coordinate)
}

#[cube]
pub(super) fn farthest_axis(start: u32, end: u32, coordinate: u32) -> u32 {
    max(
        max(start, coordinate) - min(start, coordinate),
        max(end, coordinate) - min(end, coordinate),
    )
}

#[cube]
fn base(config: &EconomyConfig, tile: u32) -> u32 {
    column_word::<ConsumerColumn>(ConsumerColumn::ROAD_TILES, config.actors, empty::LIMIT)
        + tile * comptime!(RECORD)
}

#[cube]
pub(super) fn prepare(input: &mut SearchTiles, members: &Members) {
    let tile = members.group;
    let radius = input.config.search_radius;
    let map = input.config.map_size;
    let sellers = SpatialView::single_cell(&input.spatial, &input.config);
    let count = sellers.seller_count();
    let start = base(&input.config, tile);
    let active = count > 0
        && count <= empty::LIMIT
        && input.control[SEARCHES_WORD] > input.config.actors / 16
        && empty::EmptySuppliers::new(&input.config, &input.spatial, &input.scratch, count)
            .stocked_count()
            <= STOCKED_LIMIT;
    if members.unit == 0 {
        input.searches.set(start, u32::MAX);
    }
    if active {
        let span = ceildiv(map, comptime!(SIDE));
        let x = (tile % comptime!(SIDE)) * span;
        let y = (tile / comptime!(SIDE)) * span;
        let last_x = min(x + span - 1, map - 1);
        let last_y = min(y + span - 1, map - 1);
        let mut best = max_word();
        let mut member = members.unit;
        while member < count {
            let supply = index::Supply::load(&input.scratch, member);
            if supply.empty_listing() {
                let seller = sellers.seller(member);
                let sx = input.actors.x(seller);
                let sy = input.actors.y(seller);
                let far = farthest_axis(x, last_x, sx) + farthest_axis(y, last_y, sy);
                if far <= radius {
                    best = min(best, supply.quote);
                }
            }
            member += members.width;
        }
        let bound = parallel::reduce::<u32>(best, comptime!(Reduction::Minimum), members);
        let mut stored = 0u32;
        let mut block = 0u32;
        while block < count {
            let member = block + members.unit;
            let mut candidate = false;
            if member < count {
                let supply = index::Supply::load(&input.scratch, member);
                if supply.empty_listing() {
                    let seller = sellers.seller(member);
                    let sx = input.actors.x(seller);
                    let sy = input.actors.y(seller);
                    let near = nearest(x, last_x, sx) + nearest(y, last_y, sy);
                    candidate = near <= radius && supply.quote <= bound;
                }
            }
            let prefix = parallel::scan_prefix(
                u32::cast_from(candidate),
                comptime!(parallel::ScanMode::Plane),
                members,
            );
            let slot = stored + prefix.inclusive;
            if candidate && slot <= comptime!(CAPACITY) {
                input.searches.set(start + slot, member);
            }
            stored += prefix.total;
            block += members.width;
        }
        if members.unit == 0 {
            input.searches.set(start, stored);
        }
    }
}

#[cube]
pub(super) fn candidates(config: &EconomyConfig, x: u32, y: u32) -> u32 {
    let span = ceildiv(config.map_size, comptime!(SIDE));
    base(config, (y / span) * comptime!(SIDE) + x / span)
}

#[cube]
pub(super) fn available(searches: &Words, start: u32) -> bool {
    searches.get(start) <= comptime!(CAPACITY)
}

#[cube]
pub(super) fn query(
    actors: &ActorTable,
    config: &EconomyConfig,
    spatial: &Words,
    scratch: &Words,
    searches: &Words,
    start: u32,
    buyer: u32,
    rotation: u32,
    cash: Ticks,
) -> empty::Offer {
    let sellers = SpatialView::single_cell(spatial, config);
    let count = sellers.seller_count();
    let offset = (rotation + buyer) % max(count, 1);
    let mut best = u64::new(-1);
    let mut chosen = no_actor();
    let mut trip = 0u32;
    for slot in 0..searches.get(start) {
        let member = searches.get(start + 1 + slot);
        let seller = sellers.seller(member);
        let distance = actors.distance(buyer, seller);
        let price = index::Supply::load(scratch, member).quote;
        let rank = select(member >= offset, member - offset, member + count - offset);
        let key = pack_pair(price, rank);
        if distance <= config.search_radius && !lt(cash, ticks(price, 0)) && key < best {
            best = key;
            chosen = seller;
            trip = distance;
        }
    }
    empty::Offer {
        actor: chosen,
        trip,
    }
}
