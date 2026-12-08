use super::ranking::PackedCounts;
use super::*;
use crate::simulation::economy::flags;
use crate::simulation::economy::search::index::SupplierListings;
use crate::simulation::parallel::bits::{next_power_of_two, pack_pair, pair_high};

const SHOP_LIMIT: usize = 2048;

#[derive(CubeType)]
pub(crate) struct BreadCheckout<'a> {
    state: Words,
    actors: ActorTable,
    config: &'a EconomyConfig,
    tables: MarketTables,
    spatial: Words,
    proposals: Words,
    searches: Words,
    successes: Box<[u32]>,
    scratch: Words,
    control: Box<[u32]>,
    parameters: &'a EconomyParameters,
    listings: SupplierListings<'a>,
    appender: AppendLists<'a>,
}

#[cube]
impl<'a> BreadCheckout<'a> {
    pub(crate) fn new(input: &'a SearchInput) -> Self {
        BreadCheckout::<'a> {
            state: input.state.clone(),
            actors: input.actors.clone(),
            config: &input.config,
            tables: input.tables.clone(),
            spatial: input.spatial.clone(),
            proposals: input.proposals.clone(),
            searches: input.searches.clone(),
            successes: input.successes.clone(),
            scratch: input.scratch.clone(),
            control: input.control.clone(),
            parameters: &input.parameters,
            listings: SupplierListings::of(input),
            appender: AppendLists::of(input),
        }
    }

    pub(super) fn order_shops(&mut self, members: &Members) {
        let count = SpatialView::single_cell(&self.spatial, self.config).seller_count();
        if members.unit == 0 {
            self.control[BREAD_INDEX_WORD] = 0;
        }
        if count <= comptime!(SHOP_LIMIT as u32) {
            let actors = self.config.actors;
            let length = next_power_of_two(count);
            let mut keys = Shared::<[u64]>::new_slice(SHOP_LIMIT);
            let mut i = members.unit;
            while i < length {
                let mut key = u64::cast_from(-1i64);
                if i < count {
                    let quote = index::Supply::load(&self.scratch, i).quote;
                    key = pack_pair(quote, i);
                }
                keys[i as usize] = key;
                i += members.width;
            }
            sync_cube();
            crate::simulation::parallel::sort::sort_pairs(&mut keys, length, members);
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
                self.control[BREAD_INDEX_WORD] = u32::cast_from(!sentinel);
            }
        }
    }

    pub(super) fn indexed(&self) -> bool {
        SpatialView::single_cell(&self.spatial, self.config).seller_count()
            <= comptime!(SHOP_LIMIT as u32)
            && Columns::<BreadColumn>::new(&self.searches, self.config.actors)
                .get(BreadColumn::Counts, comptime!(BreadCount::Unindexed as u32))
                == 0
    }

    pub(super) fn list_offers(&mut self, #[comptime] listing: OfferListing, members: &Members) {
        if self.indexed() {
            let totals = self.rank_offers(listing, members);
            if members.unit == 0 {
                self.publish_counts(totals);
            }
        }
    }

    fn rank_offers(&mut self, #[comptime] listing: OfferListing, members: &Members) -> u32 {
        let shops = SpatialView::single_cell(&self.spatial, self.config);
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
                let offer = if comptime!(listing == OfferListing::Refresh) {
                    self.listings
                        .refresh_supply(&shops, member, good_word(Good::Bread))
                } else {
                    index::Supply::load(&self.scratch, member)
                };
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

    fn publish_counts(&mut self, totals: u32) {
        let packed = PackedCounts::of(totals);
        let mut counts = ColumnsMut::<BreadColumn>::new(&self.searches, self.config.actors);
        counts.set(
            BreadColumn::Counts,
            comptime!(BreadCount::Stocked as u32),
            packed.low(),
        );
        counts.set(
            BreadColumn::Counts,
            comptime!(BreadCount::Empty as u32),
            packed.high(),
        );
    }

    fn cheapest(
        &self,
        location: &BuyerLocation,
        buyer: u32,
        budget: Ticks,
        knowledge: &ShopKnowledge,
        #[comptime] list: BreadList,
    ) -> Pickup {
        let actors = self.config.actors;
        let stores_index = SpatialView::single_cell(&self.spatial, self.config);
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
            let reachable = trip <= self.config.search_radius;
            pickup.seen |= reachable;
            let affordable = !lt(budget, ticks(quote, 0));
            let rotated = select(member >= cursor, member - cursor, member + stores - cursor);
            let eligible = reachable && affordable && quote > 0 && seller != buyer;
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
        let found = self.cheapest(
            &location,
            buyer,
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
            proposal.peer =
                SpatialView::single_cell(&self.spatial, self.config).seller(pickup.member);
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

    pub(super) fn refresh(&mut self, members: &Members) {
        if self.control[flags::PREPARATION_ACTORS_WORD] > 0 {
            self.list_offers(comptime!(OfferListing::Refresh), members);
        }
    }

    pub(super) fn place(&mut self, members: &Members) {
        let candidates = self.control[flags::PREPARATION_ACTORS_WORD];
        let slot = members.item;
        let mut placed = no_actor();
        if slot < candidates {
            placed = self.place_buyer(slot);
        }
        self.appender.append_item(
            comptime!(AppendList::Placed),
            comptime!(AppendBlock::Plane),
            slot,
            candidates,
            placed,
            members,
        );
    }

    fn place_buyer(&mut self, slot: u32) -> u32 {
        let actors = self.config.actors;
        let buyer =
            Columns::<SearchColumn>::new(&self.searches, actors).get(SearchColumn::Prepared, slot);
        let priority =
            Columns::<BreadColumn>::new(&self.searches, actors).get(BreadColumn::Priority, buyer);
        let order = PurchaseRequest::new(
            &self.tables,
            &mut EconomyView::new(&self.state, &self.actors, self.config),
            &self.spatial,
            &mut self.control,
            self.parameters,
            buyer,
        );
        let mut placed = no_actor();
        if priority != 0 && !equal(order.wanted, zero()) && !equal(order.purchasing_power, zero()) {
            placed = self.reserve_pickup(buyer, priority, order.wanted, order.purchasing_power);
        } else {
            FoodSearchResult {
                seller: NO_ACTOR,
                seen_supply: false,
                used_fallback: false,
            }
            .record(
                &mut Ledger::new(&self.state, self.config),
                buyer,
                order.wanted,
                order.purchasing_power,
            );
        }
        placed
    }

    fn reserve_pickup(
        &mut self,
        buyer: u32,
        priority: u32,
        wanted: Ticks,
        purchasing_power: Ticks,
    ) -> u32 {
        let actors = self.config.actors;
        let demand = BuyerDemand::new(wanted, purchasing_power);
        demand.store(&mut self.searches, actors, buyer);
        let proposal = self.pickup(buyer, &demand);
        proposal.store(&mut self.proposals, buyer);
        let mut placed = no_actor();
        if proposal.peer != NO_ACTOR {
            placed = buyer;
            ColumnsMut::<BreadColumn>::new(&self.searches, actors).set(
                BreadColumn::ByPriority,
                priority - 1,
                buyer,
            );
            let status = clearing::buyer_settlement(
                &mut self.tables,
                &mut EconomyView::new(&self.state, &self.actors, self.config),
                &mut self.proposals,
                &mut self.control,
                self.parameters,
                buyer,
                proposal.peer,
                comptime!(Posting::CheckActor),
            );
            status.store(
                &mut self.scratch,
                scratch_slot(ScratchRegion::Statuses, actors, buyer),
            );
        }
        placed
    }

    pub(super) fn fill(&mut self, members: &Members) {
        let group = members.group;
        let groups = self.control[flags::RANGE_SLOTS_WORD];
        let count = self.config.actors;
        if group < groups {
            let start = Columns::<ScratchRegion>::new(&self.scratch, count)
                .get(ScratchRegion::RangeStarts, group);
            let mut completed = 0u32;
            if start < count {
                completed = self.fill_range(group, start, members);
            }
            if members.unit == 0 {
                settlement::batch::record_evidence(&mut self.scratch, count, group, completed);
            }
        }
    }

    fn fill_range(&mut self, group: u32, start: u32, members: &Members) -> u32 {
        let count = self.config.actors;
        let length = Columns::<ScratchRegion>::new(&self.scratch, count)
            .get(ScratchRegion::RangeLengths, group);
        let seller = self
            .scratch
            .get(SortedOrders::new(self.parameters.sort_source, count).peer(start));
        let mut shop = PeerBalances::new(
            &self.tables,
            &mut EconomyView::new(&self.state, &self.actors, self.config),
            self.parameters,
            seller,
            &self.proposals,
            &mut self.control,
        );
        let mut completed = 0u32;
        if shop.checkout_batch_fits() {
            let opening = shop.available_stock().extract(LOW_WORD);
            let fill = self.dispense(start, start + length, opening, members);
            if members.unit == 0 {
                self.close_fill(&mut shop, seller, opening, &fill);
                completed = length;
            }
        } else if members.unit == 0 {
            completed =
                groups::GroupedOrders::new(&mut self.proposals, &mut self.scratch, self.parameters)
                    .execute_job(
                        &mut self.tables,
                        &mut self.control,
                        &mut EconomyView::new(&self.state, &self.actors, self.config),
                        group,
                    );
        }
        completed
    }

    fn dispense(&mut self, start: u32, end: u32, opening: u32, members: &Members) -> CheckoutFill {
        let count = self.config.actors;
        let source = self.parameters.sort_source;
        let mut fill = CheckoutFill {
            remaining: opening,
            cursor: start,
        };
        while fill.cursor < end && fill.remaining > 0 {
            let slot = fill.cursor + members.unit;
            let mut buyer = 0u32;
            let mut requested = 0u32;
            let mut allowed = 0u32;
            if slot < end {
                buyer = self
                    .scratch
                    .get(SortedOrders::new(source, count).buyer(slot));
                let quantity = proposal_quantity(&self.proposals, buyer);
                requested = min(fill.remaining, quantity.extract(LOW_WORD));
                if quantity.extract(HIGH_WORD) != 0 {
                    requested = fill.remaining;
                }
                let status = KernelEventStatus::load(
                    &self.scratch,
                    scratch_slot(ScratchRegion::Statuses, count, buyer),
                );
                allowed = select(
                    status.contains(comptime!(EventStatus::Accepted)),
                    requested,
                    0,
                );
            }
            let prefix = plane_inclusive_sum(allowed);
            let before = prefix - allowed;
            let visited = before < fill.remaining && slot < end;
            if visited {
                set_proposal_quantity(
                    &mut self.proposals,
                    buyer,
                    ticks(min(requested, fill.remaining - before), 0u32),
                );
            }
            let processed = plane_ballot(visited).extract(0usize).count_ones();
            fill.remaining -= min(fill.remaining, plane_max(prefix));
            fill.cursor += processed;
        }
        fill
    }

    fn close_fill(
        &mut self,
        shop: &mut PeerBalances,
        seller: u32,
        opening: u32,
        fill: &CheckoutFill,
    ) {
        let sold = opening - fill.remaining;
        if sold > 0 {
            shop.sell_bread(sold);
            shop.store(
                &mut EconomyView::new(&self.state, &self.actors, self.config),
                self.parameters,
                seller,
            );
            self.control[flags::BREAD_FILLED_WORD] = 1;
        }
        ColumnsMut::<ScratchRegion>::new(&self.scratch, self.config.actors).set(
            ScratchRegion::FILL_CURSORS,
            seller,
            fill.cursor,
        );
    }

    pub(super) fn post(&mut self, members: &Members) {
        let slot = members.item;
        if slot < self.control[CONSTRUCTED_EVENTS_WORD] {
            let mut economy = EconomyView::new(&self.state, &self.actors, self.config);
            groups::GroupedOrders::new(&mut self.proposals, &mut self.scratch, self.parameters)
                .dispatch(
                    &mut self.control,
                    &mut self.tables,
                    &mut economy,
                    comptime!(EconomyStage::GroupRemainder),
                    slot,
                    members,
                );
            clearing::actor_settlement(
                &mut self.tables,
                &mut economy,
                &mut self.proposals,
                &mut self.scratch,
                &mut self.control,
                self.parameters,
                slot,
                comptime!(Posting::ApplyActor),
            );
        }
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
struct CheckoutFill {
    remaining: u32,
    cursor: u32,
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
