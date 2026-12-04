use super::*;
use crate::simulation::parallel::bits::pack_pair;
use spatial::SpatialView;

pub(in crate::simulation) const SIDE: u32 = 32;
const CAPACITY: u32 = 128;
const RECORD: u32 = CAPACITY + 1;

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

#[derive(CubeType, Clone, Copy)]
struct RoadTile {
    start: u32,
}

#[cube]
impl RoadTile {
    fn at(start: u32) -> RoadTile {
        RoadTile { start }
    }

    fn count(&self) -> usize {
        self.start as usize
    }

    fn entry(&self, position: u32) -> usize {
        (self.start + position) as usize
    }
}

#[cube]
pub(super) fn prepare(
    actors: &ActorTable<'_>,
    config: &EconomyConfig,
    spatial: &[u32],
    scratch: &[u32],
    searches: &mut [u32],
    control: &[Atomic<u32>],
) {
    let tile = grid_cube() as u32;
    let sellers = SpatialView::single_cell(spatial, config);
    let count = sellers.seller_count();
    let record = RoadTile::at(base(config, tile));
    let active = count > 0
        && count <= empty::LIMIT
        && control[SEARCHES_WORD].load() > config.actors / 16
        && empty::EmptySuppliers::new(config, spatial, scratch, count).stocked_count() <= 8;
    if UNIT_POS == 0 {
        searches[record.count()] = u32::MAX;
    }
    if active {
        let span = ceildiv(config.map_size, comptime!(SIDE));
        let x = (tile % comptime!(SIDE)) * span;
        let y = (tile / comptime!(SIDE)) * span;
        let last_x = min(x + span - 1, config.map_size - 1);
        let last_y = min(y + span - 1, config.map_size - 1);
        let mut best = max_word();
        let mut member = UNIT_POS;
        while member < count {
            let supply = index::Supply::load(scratch, member);
            if supply.empty_listing() {
                let seller = sellers.seller(member);
                let sx = actors.x(seller);
                let sy = actors.y(seller);
                let far = farthest_axis(x, last_x, sx) + farthest_axis(y, last_y, sy);
                if far <= config.search_radius {
                    best = min(best, supply.quote);
                }
            }
            member += CUBE_DIM;
        }
        let bound = parallel::reduce::<u32>(best, comptime!(Reduction::Minimum));
        let mut stored = 0u32;
        let mut block = 0u32;
        while block < count {
            let member = block + UNIT_POS;
            let mut candidate = false;
            if member < count {
                let supply = index::Supply::load(scratch, member);
                if supply.empty_listing() {
                    let seller = sellers.seller(member);
                    let sx = actors.x(seller);
                    let sy = actors.y(seller);
                    let near = nearest(x, last_x, sx) + nearest(y, last_y, sy);
                    candidate = near <= config.search_radius && supply.quote <= bound;
                }
            }
            let prefix = parallel::scan_prefix(
                u32::cast_from(candidate),
                comptime!(parallel::ScanMode::Plane),
            );
            let slot = stored + prefix.inclusive;
            if candidate && slot <= comptime!(CAPACITY) {
                searches[record.entry(slot)] = member;
            }
            stored += prefix.total;
            block += CUBE_DIM;
        }
        if UNIT_POS == 0 {
            searches[record.count()] = stored;
        }
    }
}

#[cube]
pub(super) fn candidates(config: &EconomyConfig, x: u32, y: u32) -> u32 {
    let span = ceildiv(config.map_size, comptime!(SIDE));
    base(config, (y / span) * comptime!(SIDE) + x / span)
}

#[cube]
pub(super) fn available(searches: &[u32], start: u32) -> bool {
    searches[RoadTile::at(start).count()] <= comptime!(CAPACITY)
}

#[cube]
pub(super) fn query(
    actors: &ActorTable<'_>,
    config: &EconomyConfig,
    spatial: &[u32],
    scratch: &[u32],
    searches: &[u32],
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
    let record = RoadTile::at(start);
    for slot in 0..searches[record.count()] {
        let member = searches[record.entry(1 + slot)];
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
