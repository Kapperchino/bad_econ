use super::*;
use bad_econ_compute::parallel::bits::pack_pair;

pub(crate) const SIDE: u32 = 32;
pub const CANDIDATE_BUYERS: usize = 262_144;
const CAPACITY: u32 = 128;
const RECORD: u32 = CAPACITY + 1;
pub(super) const STOCKED_LIMIT: u32 = 8;

#[cube]
fn base(config: &EconomyConfig, tile: u32) -> u32 {
    column_word::<ConsumerColumn>(ConsumerColumn::ROAD_TILES, config.actors, empty::LIMIT)
        + tile * comptime!(RECORD)
}

#[derive(CubeType)]
struct RoadArea {
    x: u32,
    y: u32,
    last_x: u32,
    last_y: u32,
}

#[cube]
impl RoadArea {
    fn of(config: &EconomyConfig, tile: u32) -> RoadArea {
        let map = config.map_size;
        let span = ceildiv(map, comptime!(SIDE));
        let x = (tile % comptime!(SIDE)) * span;
        let y = (tile / comptime!(SIDE)) * span;
        RoadArea {
            x,
            y,
            last_x: min(x + span - 1, map - 1),
            last_y: min(y + span - 1, map - 1),
        }
    }
}

#[derive(CubeType)]
pub struct RoadCandidates<'a> {
    actors: ActorTable,
    config: &'a EconomyConfig,
    spatial: Words,
    searches: Words,
    scratch: Words,
    control: Box<[u32]>,
}

#[cube]
impl<'a> RoadCandidates<'a> {
    pub(crate) fn new(input: &'a MarketSearch) -> Self {
        RoadCandidates::<'a> {
            actors: input.actors.clone(),
            config: &input.config,
            spatial: input.spatial.clone(),
            searches: input.searches.clone(),
            scratch: input.scratch.clone(),
            control: input.control.clone(),
        }
    }

    pub(super) fn prepare(&mut self, members: &Members) {
        let tile = members.group;
        let start = base(self.config, tile);
        let active = self.active();
        if members.unit == 0 {
            self.searches.set(start, u32::MAX);
        }
        if active {
            let area = RoadArea::of(self.config, tile);
            let bound = self.price_bound(&area, members);
            let stored = self.store_candidates(&area, bound, start, members);
            if members.unit == 0 {
                self.searches.set(start, stored);
            }
        }
    }

    fn active(&self) -> bool {
        let count = SpatialView::single_cell(&self.spatial, self.config).seller_count();
        count > 0
            && count <= empty::LIMIT
            && self.control[SEARCHES_WORD] > self.config.actors / 16
            && empty::EmptySuppliers::new(self.config, &self.spatial, &self.scratch, count)
                .stocked_count()
                <= STOCKED_LIMIT
    }

    fn price_bound(&self, area: &RoadArea, members: &Members) -> u32 {
        let sellers = SpatialView::single_cell(&self.spatial, self.config);
        let count = sellers.seller_count();
        let mut best = max_word();
        let mut member = members.unit;
        while member < count {
            let supply = index::Supply::load(&self.scratch, member);
            if supply.empty_listing() {
                let seller = sellers.seller(member);
                let far = geometry::farthest(area.x, area.last_x, self.actors.x(seller))
                    + geometry::farthest(area.y, area.last_y, self.actors.y(seller));
                if far <= self.config.search_radius {
                    best = min(best, supply.quote);
                }
            }
            member += members.width;
        }
        parallel::reduce::<u32>(best, comptime!(Reduction::Minimum), members)
    }

    fn store_candidates(
        &mut self,
        area: &RoadArea,
        bound: u32,
        start: u32,
        members: &Members,
    ) -> u32 {
        let sellers = SpatialView::single_cell(&self.spatial, self.config);
        let count = sellers.seller_count();
        let mut stored = 0u32;
        let mut block = 0u32;
        while block < count {
            let member = block + members.unit;
            let mut candidate = false;
            if member < count {
                let supply = index::Supply::load(&self.scratch, member);
                if supply.empty_listing() {
                    let seller = sellers.seller(member);
                    let near = geometry::nearest(area.x, area.last_x, self.actors.x(seller))
                        + geometry::nearest(area.y, area.last_y, self.actors.y(seller));
                    candidate = near <= self.config.search_radius && supply.quote <= bound;
                }
            }
            let prefix = parallel::scan_prefix(
                u32::cast_from(candidate),
                comptime!(parallel::ScanMode::Plane),
                members,
            );
            let slot = stored + prefix.inclusive;
            if candidate && slot <= comptime!(CAPACITY) {
                self.searches.set(start + slot, member);
            }
            stored += prefix.total;
            block += members.width;
        }
        stored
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
    buyer: &empty::Buyer,
) -> empty::Offer {
    let sellers = SpatialView::single_cell(spatial, config);
    let count = sellers.seller_count();
    let offset = buyer.rotation % max(count, 1);
    let mut best = u64::new(-1);
    let mut chosen = no_actor();
    let mut trip = 0u32;
    for slot in 0..searches.get(start) {
        let member = searches.get(start + 1 + slot);
        let seller = sellers.seller(member);
        let distance = actors.distance(buyer.actor, seller);
        let price = index::Supply::load(scratch, member).quote;
        let rank = select(member >= offset, member - offset, member + count - offset);
        let key = pack_pair(price, rank);
        if distance <= config.search_radius && !lt(buyer.cash, ticks(price, 0)) && key < best {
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

#[system(threads)]
pub(super) fn prepare_road_tiles(
    books: Books,
    control: Control,
    input: Config<SearchInput>,
    members: Members,
) {
    let search = MarketSearch::open(books, control, input.value);
    if search.running() {
        RoadCandidates::new(&search).prepare(&members);
    }
}
