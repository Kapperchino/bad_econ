use super::order::MemberOrder;
use super::ranking::PackedCounts;
use super::*;
use bad_econ_compute::parallel::bits::pair_high;

#[derive(CubeType)]
pub struct PriceLists<'a> {
    state: Words,
    actors: ActorTable,
    config: &'a EconomyConfig,
    spatial: Words,
    proposals: Words,
    searches: Words,
    successes: Box<[u32]>,
    scratch: Words,
    control: Box<[u32]>,
    parameters: &'a EconomyParameters,
}

#[cube]
impl<'a> PriceLists<'a> {
    pub(crate) fn new(input: &'a MarketSearch) -> Self {
        PriceLists::<'a> {
            state: input.state.clone(),
            actors: input.actors.clone(),
            config: &input.config,
            spatial: input.spatial.clone(),
            proposals: input.proposals.clone(),
            searches: input.searches.clone(),
            successes: input.successes.clone(),
            scratch: input.scratch.clone(),
            control: input.control.clone(),
            parameters: &input.parameters,
        }
    }

    pub(super) fn order(&mut self, members: &Members) {
        let count = SpatialView::new(&self.spatial, self.config).seller_count();
        if count <= order::ORDER_LIMIT {
            let actors = self.config.actors;
            let mut keys = Shared::<[u64]>::new_slice(order::ORDER_LIMIT as usize);
            order::order_members(
                &self.scratch,
                actors,
                &mut keys,
                count,
                comptime!(MemberOrder::Price),
                members,
            );
            let mut i = members.unit;
            while i < count {
                ColumnsMut::<BreadColumn>::new(&self.searches, actors).set(
                    BreadColumn::PriceOrder,
                    i,
                    u32::cast_from(keys[i as usize]),
                );
                i += members.width;
            }
            if members.unit == 0 {
                let sentinel = count > 0 && pair_high(keys[sorting::preceding(count)]) == u32::MAX;
                ColumnsMut::<BreadColumn>::new(&self.searches, actors).set(
                    BreadColumn::Counts,
                    comptime!(BreadCount::Unindexed as u32),
                    u32::cast_from(sentinel),
                );
            }
        }
    }

    pub(super) fn indexed(&self) -> bool {
        SpatialView::new(&self.spatial, self.config).seller_count() <= order::ORDER_LIMIT
            && Columns::<BreadColumn>::new(&self.searches, self.config.actors)
                .get(BreadColumn::Counts, comptime!(BreadCount::Unindexed as u32))
                == 0
    }

    pub(super) fn list(&mut self, members: &Members) {
        if self.indexed() {
            let totals = PackedCounts::of(self.rank_offers(members));
            if members.unit == 0 {
                self.publish_counts(totals.low(), totals.high());
            }
        } else {
            let stocked = self.gather_stocked(members);
            if members.unit == 0 {
                self.publish_counts(stocked, 0u32);
            }
        }
    }

    pub(super) fn stocked_count(&self) -> u32 {
        Columns::<BreadColumn>::new(&self.searches, self.config.actors)
            .get(BreadColumn::Counts, comptime!(BreadCount::Stocked as u32))
    }

    pub(super) fn stocked(&self, entry: u32) -> u32 {
        Columns::<BreadColumn>::new(&self.searches, self.config.actors)
            .get(BreadColumn::Stocked, entry)
    }

    fn gather_stocked(&mut self, members: &Members) -> u32 {
        let count = SpatialView::new(&self.spatial, self.config).seller_count();
        let mut stocked = 0u32;
        let mut base = 0u32;
        while base < count {
            let member = base + members.unit;
            let supply = index::Supply::load(&self.scratch, min(member, count - 1));
            let listed = member < count && supply.offered;
            let prefix = parallel::scan_prefix(
                u32::cast_from(listed),
                comptime!(self.parameters.scan),
                members,
            );
            if listed {
                ColumnsMut::<BreadColumn>::new(&self.searches, self.config.actors).set(
                    BreadColumn::Stocked,
                    stocked + prefix.inclusive - 1,
                    member,
                );
            }
            stocked += prefix.total;
            base += members.width;
        }
        stocked
    }

    fn rank_offers(&mut self, members: &Members) -> u32 {
        let shops = SpatialView::new(&self.spatial, self.config);
        let count = shops.seller_count();
        let actors = self.config.actors;
        let mut totals = 0u32;
        let mut tile = 0u32;
        while tile < count {
            let i = tile + members.unit;
            let mut member = 0u32;
            let mut stocked = false;
            let mut empty = false;
            if i < count {
                member = Columns::<BreadColumn>::new(&self.searches, actors)
                    .get(BreadColumn::PriceOrder, i);
                let offer = index::Supply::load(&self.scratch, member);
                stocked = offer.offered;
                empty = offer.empty_listing();
            }
            let prefix = parallel::scan_prefix(
                PackedCounts::pack(u32::cast_from(stocked), u32::cast_from(empty)).bits,
                comptime!(self.parameters.scan),
                members,
            );
            let rank = PackedCounts::of(totals + prefix.inclusive);
            if stocked {
                ColumnsMut::<BreadColumn>::new(&self.searches, actors).set(
                    BreadColumn::Stocked,
                    rank.low() - 1,
                    member,
                );
            }
            if empty {
                ColumnsMut::<BreadColumn>::new(&self.searches, actors).set(
                    BreadColumn::Empty,
                    rank.high() - 1,
                    member,
                );
            }
            totals += prefix.total;
            sync_cube();
            tile += members.width;
        }
        totals
    }

    fn publish_counts(&mut self, stocked: u32, empty: u32) {
        let mut counts = ColumnsMut::<BreadColumn>::new(&self.searches, self.config.actors);
        counts.set(
            BreadColumn::Counts,
            comptime!(BreadCount::Stocked as u32),
            stocked,
        );
        counts.set(
            BreadColumn::Counts,
            comptime!(BreadCount::Empty as u32),
            empty,
        );
    }

    fn cheapest(
        &self,
        location: &BuyerLocation,
        buyer: u32,
        priority: u32,
        budget: Ticks,
        knowledge: &ShopKnowledge,
        #[comptime] list: BreadList,
    ) -> Pickup {
        let actors = self.config.actors;
        let stores_index = SpatialView::new(&self.spatial, self.config);
        let stores = stores_index.seller_count();
        let lists = Columns::<BreadColumn>::new(&self.searches, actors);
        let shops = Columns::<ShopColumn>::new(&self.searches, actors);
        let count = lists.get(BreadColumn::Counts, comptime!(list.count() as u32));
        let cursor = (self.parameters.settlement_rotation + buyer) % max(stores, 1);
        let mut pickup = Pickup {
            known: Choice::new(stores),
            any: Choice::new(stores),
            seen: false,
        };
        let mut i = 0u32;
        while i < count {
            let member = lists.get(comptime!(list.column()), i);
            let seller = stores_index.seller(member);
            let quote = index::Supply::load(&self.scratch, member).quote;
            let x = shops.get(ShopColumn::X, member);
            let y = shops.get(ShopColumn::Y, member);
            let trip = location.distance_to(x, y);
            let open = priority <= lists.get(BreadColumn::Threshold, member);
            let reachable = trip <= self.config.search_radius;
            pickup.seen |= reachable && open;
            let affordable = !lt(budget, ticks(quote, 0));
            let rotated = select(member >= cursor, member - cursor, member + stores - cursor);
            let eligible = open && reachable && affordable && quote > 0 && seller != buyer;
            if eligible {
                pickup.any.consider(member, trip, quote, rotated);
            }
            if eligible && comptime!(list == BreadList::Stocked) && knowledge.knows(seller) {
                pickup.known.consider(member, trip, quote, rotated);
            }
            let settled = match comptime!(list) {
                BreadList::Stocked => pickup.known.settled(cursor, quote),
                BreadList::Empty => pickup.any.settled(cursor, quote),
            };
            let done =
                settled || (!affordable && (pickup.seen || comptime!(list == BreadList::Empty)));
            i = select(done, count, i + 1);
        }
        pickup
    }

    pub(super) fn search(&mut self, members: &Members) {
        let actors = self.config.actors;
        let jobs = self.control[SEARCHES_WORD];
        let job = members.item;
        if job < jobs {
            let buyer =
                Columns::<SearchColumn>::new(&self.searches, actors).get(SearchColumn::Jobs, job);
            let demand = BuyerDemand::load(&self.searches, actors, buyer);
            let proposal = self.pickup(buyer, &demand);
            if proposal.peer != NO_ACTOR {
                record_success(
                    self.config.actors,
                    &self.searches,
                    &mut self.successes,
                    self.parameters,
                    buyer,
                );
            }
            proposal.store(&mut self.proposals, buyer);
        }
    }

    fn pickup(&mut self, buyer: u32, demand: &BuyerDemand) -> MarketProposal {
        let location = BuyerLocation::new(&self.actors, self.config, buyer);
        let regular = Ledger::new(&self.state, self.config).number(Field::BreadShop, buyer);
        let knowledge = ShopKnowledge::new(self.config, self.parameters, regular, buyer);
        let priority = Columns::<BreadColumn>::new(&self.searches, self.config.actors)
            .get(BreadColumn::Priority, buyer);
        let found = self.cheapest(
            &location,
            buyer,
            priority,
            demand.purchasing_power,
            &knowledge,
            comptime!(BreadList::Stocked),
        );
        let seen_supply = found.seen;
        let mut pickup = found.preferred();
        let mut proposal = MarketProposal::none();
        let stocked = pickup.member != NO_ACTOR;
        if !stocked {
            let empty = self.cheapest(
                &location,
                buyer,
                priority,
                demand.purchasing_power,
                &knowledge,
                comptime!(BreadList::Empty),
            );
            pickup.member = empty.any.member;
            pickup.trip = empty.any.trip;
        }
        if pickup.member != NO_ACTOR {
            let supply = index::Supply::load(&self.scratch, pickup.member);
            let affordable = minimum(demand.wanted, divide(demand.purchasing_power, supply.quote));
            proposal.peer = SpatialView::new(&self.spatial, self.config).seller(pickup.member);
            proposal.trip = pickup.trip;
            proposal.quantity = select(stocked, minimum(affordable, supply.available), affordable);
        }
        FoodSearchResult {
            seller: proposal.peer,
            seen_supply,
            used_fallback: !stocked && proposal.peer != NO_ACTOR,
        }
        .record(
            &mut Ledger::new(&self.state, self.config),
            buyer,
            demand.wanted,
            demand.purchasing_power,
        );
        proposal
    }
}

#[derive(CubeType, Clone, Copy)]
struct Choice {
    member: u32,
    trip: u32,
    best: u32,
    rank: u32,
}

#[cube]
impl Choice {
    fn new(stores: u32) -> Self {
        Choice {
            member: NO_ACTOR,
            trip: 0,
            best: max_word(),
            rank: stores,
        }
    }

    fn consider(&mut self, member: u32, trip: u32, quote: u32, rotated: u32) {
        if quote < self.best || (quote == self.best && rotated < self.rank) {
            self.member = member;
            self.trip = trip;
            self.best = quote;
            self.rank = rotated;
        }
    }

    fn settled(&self, cursor: u32, quote: u32) -> bool {
        (self.member != NO_ACTOR && self.member >= cursor) || quote > self.best
    }
}

#[derive(CubeType)]
struct Pickup {
    known: Choice,
    any: Choice,
    seen: bool,
}

#[cube]
impl Pickup {
    fn preferred(&self) -> Choice {
        let known = self.known.member != NO_ACTOR;
        Choice {
            member: select(known, self.known.member, self.any.member),
            trip: select(known, self.known.trip, self.any.trip),
            best: select(known, self.known.best, self.any.best),
            rank: select(known, self.known.rank, self.any.rank),
        }
    }
}

#[system(threads)]
pub(super) fn order_shops_by_price(
    books: Books,
    control: Control,
    input: Config<SearchInput>,
    members: Members,
) {
    let search = MarketSearch::open(books, control, input.value);
    if search.running() {
        PriceLists::new(&search).order(&members);
    }
}

#[system(threads)]
pub(super) fn list_shop_prices(
    books: Books,
    control: Control,
    input: Config<SearchInput>,
    members: Members,
) {
    let search = MarketSearch::open(books, control, input.value);
    if search.running() {
        PriceLists::new(&search).list(&members);
    }
}

#[system(threads)]
#[access(
    reads(
        Actor::cash,
        Actor::grain_quote,
        Actor::grain_sales,
        Actor::inventory,
        Actor::pipeline,
        Actor::price,
        Firm::retail_quote,
        Actor::sales
    ),
    writes(Actor::bread_shop, Actor::food_access)
)]
pub(super) fn match_ranked_shops(
    books: Books,
    control: Control,
    input: Config<SearchInput>,
    members: Members,
) {
    let search = MarketSearch::open(books, control, input.value);
    if search.running() {
        if PriceLists::new(&search).indexed() {
            PriceLists::new(&search).search(&members);
        } else {
            RetailSearch::new(&search).match_offers(&members);
        }
    }
}
