use super::*;
use crate::simulation::economy::settlement::SortedOrders;
use crate::simulation::parallel::bits::{next_power_of_two, pack_pair, pair_high};
use spatial::SpatialView;

const SHOP_LIMIT: usize = 2048;

#[cube]
pub(super) fn order_shops(input: &mut SearchInput) {
    let count = SpatialView::single_cell(&input.spatial, &input.config).seller_count();
    if UNIT_POS == 0 {
        input.control[BREAD_INDEX_WORD].store(0);
    }
    if count <= comptime!(SHOP_LIMIT as u32) {
        let actors = input.config.actors;
        let length = next_power_of_two(count);
        let mut keys = Shared::<[u64]>::new_slice(SHOP_LIMIT);
        let mut i = UNIT_POS;
        while i < length {
            let mut key = u64::cast_from(-1i64);
            if i < count {
                let quote = index::Supply::load(&input.scratch, i).quote;
                key = pack_pair(quote, i);
            }
            keys[i as usize] = key;
            i += CUBE_DIM;
        }
        sync_cube();
        sorting::sort_pairs(&mut keys, length);
        let mut i = UNIT_POS;
        while i < count {
            ColumnsMut::<BreadColumn>::new(&mut input.searches, actors).set(
                BreadColumn::PriceOrder,
                i,
                u32::cast_from(keys[i as usize]),
            );
            i += CUBE_DIM;
        }
        if UNIT_POS == 0 {
            let sentinel = count > 0 && pair_high(keys[(max(count, 1) - 1) as usize]) == u32::MAX;
            ColumnsMut::<BreadColumn>::new(&mut input.searches, actors).set(
                BreadColumn::Counts,
                comptime!(BreadCount::Unindexed.row()),
                u32::cast_from(sentinel),
            );
            input.control[BREAD_INDEX_WORD].store(u32::cast_from(!sentinel));
        }
    }
}

#[cube]
pub(super) fn indexed(input: &SearchInput) -> bool {
    SpatialView::single_cell(&input.spatial, &input.config).seller_count()
        <= comptime!(SHOP_LIMIT as u32)
        && Columns::<BreadColumn>::new(&input.searches, input.config.actors)
            .get(BreadColumn::Counts, comptime!(BreadCount::Unindexed.row()))
            == 0
}

#[cube]
pub(super) fn list_offers(input: &mut SearchInput, #[comptime] listing: OfferListing) {
    if indexed(&*input) {
        let shops = SpatialView::single_cell(&input.spatial, &input.config);
        let count = shops.seller_count();
        let actors = input.config.actors;
        let mut totals = 0u32;
        let mut tile = 0u32;
        while tile < count {
            let i = tile + UNIT_POS;
            let mut member = 0u32;
            let mut flags = 0u32;
            if i < count {
                member = Columns::<BreadColumn>::new(&input.searches, actors)
                    .get(BreadColumn::PriceOrder, i);
                let offer = if comptime!(listing == OfferListing::Refresh) {
                    let seller = shops.seller(member);
                    let economy = EconomyView::new(&mut input.state, &input.actors, &input.config);
                    let supply = index::Supply::new(&economy, seller, good_word(Good::Bread));
                    supply.store(&mut input.scratch, member);
                    supply
                } else {
                    index::Supply::load(&input.scratch, member)
                };
                flags =
                    u32::cast_from(offer.offered) | (u32::cast_from(offer.empty_listing()) << 16);
            }
            let prefix = parallel::scan_prefix(flags, comptime!(input.parameters.scan));
            let rank = totals + prefix.inclusive;
            if flags == 1 {
                ColumnsMut::<BreadColumn>::new(&mut input.searches, actors).set(
                    BreadColumn::Stocked,
                    (rank & 0xffff) - 1,
                    member,
                );
            }
            if flags > 1 {
                ColumnsMut::<BreadColumn>::new(&mut input.searches, actors).set(
                    BreadColumn::Empty,
                    (rank >> 16) - 1,
                    member,
                );
            }
            totals += prefix.total;
            sync_cube();
            tile += CUBE_DIM;
        }
        if UNIT_POS == 0 {
            let mut counts = ColumnsMut::<BreadColumn>::new(&mut input.searches, actors);
            counts.set(
                BreadColumn::Counts,
                comptime!(BreadCount::Stocked.row()),
                totals & 0xffff,
            );
            counts.set(
                BreadColumn::Counts,
                comptime!(BreadCount::Empty.row()),
                totals >> 16,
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

#[cube]
fn cheapest(
    input: &SearchInput,
    location: &BuyerLocation,
    buyer: u32,
    budget: Ticks,
    knowledge: &ShopKnowledge,
    #[comptime] list: BreadList,
) -> Pickup {
    let actors = input.config.actors;
    let stores_index = SpatialView::single_cell(&input.spatial, &input.config);
    let stores = stores_index.seller_count();
    let lists = Columns::<BreadColumn>::new(&input.searches, actors);
    let shops = Columns::<ShopColumn>::new(&input.searches, actors);
    let count = lists.get(BreadColumn::Counts, comptime!(list.count().row()));
    let cursor = (input.parameters.settlement_rotation + buyer) % max(stores, 1);
    let mut pickup = Pickup {
        known: Choice::new(stores),
        any: Choice::new(stores),
        seen: false,
    };
    let mut i = 0u32;
    while i < count {
        let member = lists.get(comptime!(list.column()), i);
        let seller = stores_index.seller(member);
        let quote = index::Supply::load(&input.scratch, member).quote;
        let x = shops.get(ShopColumn::X, member);
        let y = shops.get(ShopColumn::Y, member);
        let trip = location.distance_to(x, y);
        let reachable = trip <= input.config.search_radius;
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
        let done = settled || (!affordable && (pickup.seen || comptime!(list == BreadList::Empty)));
        i = select(done, count, i + 1);
    }
    pickup
}

#[cube]
pub(super) fn search(input: &mut SearchInput) {
    let actors = input.config.actors;
    let jobs = input.control[SEARCHES_WORD].load();
    let mut job = grid_position() as u32;
    while job < jobs {
        let buyer =
            Columns::<SearchColumn>::new(&input.searches, actors).get(SearchColumn::Jobs, job);
        let demand = BuyerDemand::load(&input.searches, actors, buyer);
        let proposal = pickup(input, buyer, &demand);
        if proposal.peer != NO_ACTOR {
            record_success(&input.searches, &input.successes, &input.parameters, buyer);
        }
        proposal.store(&mut input.proposals, buyer);
        job += grid_cubes() as u32 * CUBE_DIM;
    }
}

#[cube]
fn pickup(input: &mut SearchInput, buyer: u32, demand: &BuyerDemand) -> MarketProposal {
    let location = BuyerLocation::new(&ActorTable::new(&input.actors), &input.config, buyer);
    let regular = Ledger::new(&mut input.state, &input.config).number(Field::BreadShop, buyer);
    let knowledge = ShopKnowledge::new(&input.config, &input.parameters, regular, buyer);
    let found = cheapest(
        &*input,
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
        let empty = cheapest(
            &*input,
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
        let supply = index::Supply::load(&input.scratch, pickup.member);
        let affordable = minimum(demand.wanted, divide(demand.purchasing_power, supply.quote));
        proposal.peer =
            SpatialView::single_cell(&input.spatial, &input.config).seller(pickup.member);
        proposal.trip = pickup.trip;
        proposal.quantity = select(stocked, minimum(affordable, supply.available), affordable);
    }
    FoodSearchResult {
        seller: proposal.peer,
        seen_supply,
        used_fallback: !stocked && proposal.peer != NO_ACTOR,
    }
    .record(
        &mut Ledger::new(&mut input.state, &input.config),
        buyer,
        demand.wanted,
        demand.purchasing_power,
    );
    proposal
}

#[cube]
pub(super) fn refresh(input: &mut SearchInput) {
    if input.control[orders::PREPARATION_ACTORS_WORD].load() > 0 {
        list_offers(input, comptime!(OfferListing::Refresh));
    }
}

#[cube]
pub(super) fn place(input: &mut SearchInput) {
    let actors = input.config.actors;
    let candidates = input.control[orders::PREPARATION_ACTORS_WORD].load();
    let mut slot = grid_position() as u32;
    while slot < candidates {
        let buyer =
            Columns::<SearchColumn>::new(&input.searches, actors).get(SearchColumn::Prepared, slot);
        let priority =
            Columns::<BreadColumn>::new(&input.searches, actors).get(BreadColumn::Priority, buyer);
        let order = PurchaseRequest::new(
            &mut EconomyView::new(&mut input.state, &input.actors, &input.config),
            &input.spatial,
            &input.control,
            &input.parameters,
            buyer,
            comptime!(QuoteSource::FromLedger),
        );
        if priority != 0 && !equal(order.wanted, zero()) && !equal(order.purchasing_power, zero()) {
            let demand = BuyerDemand::new(order.wanted, order.purchasing_power);
            demand.store(&mut input.searches, actors, buyer);
            let proposal = pickup(input, buyer, &demand);
            proposal.store(&mut input.proposals, buyer);
            if proposal.peer != NO_ACTOR {
                let position = input.control[CONSTRUCTED_EVENTS_WORD].fetch_add(1);
                let mut placed = ColumnsMut::<BreadColumn>::new(&mut input.searches, actors);
                placed.set(BreadColumn::Placed, position, buyer);
                placed.set(BreadColumn::ByPriority, priority - 1, buyer);
                let status = clearing::buyer_settlement(
                    &mut EconomyView::new(&mut input.state, &input.actors, &input.config),
                    &mut input.proposals,
                    &input.control,
                    &input.parameters,
                    buyer,
                    proposal.peer,
                    comptime!(scheduler::Posting::CheckActor),
                );
                status.store(
                    &mut input.scratch,
                    scratch_slot(ScratchRegion::Statuses, actors, buyer),
                );
            }
        } else {
            FoodSearchResult {
                seller: NO_ACTOR,
                seen_supply: false,
                used_fallback: false,
            }
            .record(
                &mut Ledger::new(&mut input.state, &input.config),
                buyer,
                order.wanted,
                order.purchasing_power,
            );
        }
        slot += CUBE_DIM * grid_cubes() as u32;
    }
}

#[cube]
pub(super) fn fill(input: &mut SearchInput) {
    let mut group = grid_cube() as u32;
    let groups = input.control[orders::RANGE_SLOTS_WORD].load();
    let count = input.config.actors;
    let source = input.parameters.sort_source;
    while group < groups {
        let start = Columns::<ScratchRegion>::new(&input.scratch, count)
            .get(ScratchRegion::RangeStarts, group);
        if start < count {
            let length = Columns::<ScratchRegion>::new(&input.scratch, count)
                .get(ScratchRegion::RangeLengths, group);
            let end = start + length;
            let seller = input.scratch[SortedOrders::new(source, count).peer(start)];
            let mut economy = EconomyView::new(&mut input.state, &input.actors, &input.config);
            let mut shop = PeerBalances::new(
                &mut economy,
                &input.parameters,
                seller,
                &input.proposals,
                &input.control,
            );
            if shop.checkout_batch_fits() {
                let opening = shop.available_stock().extract(LOW_WORD);
                let mut remaining = opening;
                let mut cursor = start;
                while cursor < end && remaining > 0 {
                    let slot = cursor + UNIT_POS;
                    let mut buyer = 0u32;
                    let mut requested = 0u32;
                    let mut allowed = 0u32;
                    if slot < end {
                        buyer = input.scratch[SortedOrders::new(source, count).buyer(slot)];
                        let proposal = buyer as usize * ProposalLayout::WORDS;
                        requested = min(
                            remaining,
                            input.proposals[proposal + ProposalLayout::QUANTITY_LOW],
                        );
                        if input.proposals[proposal + ProposalLayout::QUANTITY_HIGH] != 0 {
                            requested = remaining;
                        }
                        let status = KernelEventStatus::load(
                            &mut input.scratch,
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
                    let visited = before < remaining && slot < end;
                    if visited {
                        let proposal = buyer as usize * ProposalLayout::WORDS;
                        input.proposals[proposal + ProposalLayout::QUANTITY_LOW] =
                            min(requested, remaining - before);
                        input.proposals[proposal + ProposalLayout::QUANTITY_HIGH] = 0;
                    }
                    let processed = plane_ballot(visited).extract(0usize).count_ones();
                    remaining -= min(remaining, plane_max(prefix));
                    cursor += processed;
                }
                if UNIT_POS == 0 {
                    let sold = opening - remaining;
                    if sold > 0 {
                        shop.sell_bread(sold);
                        shop.store(&mut economy, &input.parameters, seller);
                        input.control[orders::BREAD_FILLED_WORD].store(1);
                    }
                    ColumnsMut::<ScratchRegion>::new(&mut input.scratch, count).set(
                        ScratchRegion::FILL_CURSORS,
                        seller,
                        cursor,
                    );
                    input.control[PROGRESS_WORD].fetch_max(length);
                    input.control[COMPLETED_WORD].fetch_add(length);
                }
            } else if UNIT_POS == 0 {
                groups::GroupedOrders::new(
                    &mut input.proposals,
                    &mut input.scratch,
                    &input.control,
                    &input.parameters,
                )
                .dispatch(
                    &mut economy,
                    comptime!(EconomyStage::GroupExecute),
                    group,
                );
            }
        }
        group += grid_cubes() as u32;
    }
}

#[cube]
pub(super) fn post(input: &mut SearchInput) {
    let slot = grid_position() as u32;
    if slot < input.control[CONSTRUCTED_EVENTS_WORD].load() {
        let mut economy = EconomyView::new(&mut input.state, &input.actors, &input.config);
        groups::GroupedOrders::new(
            &mut input.proposals,
            &mut input.scratch,
            &input.control,
            &input.parameters,
        )
        .dispatch(&mut economy, comptime!(EconomyStage::GroupRemainder), slot);
        clearing::actor_settlement(
            &mut economy,
            &mut input.proposals,
            &mut input.scratch,
            &input.control,
            &input.parameters,
            slot,
            comptime!(scheduler::Posting::ApplyActor),
        );
    }
}
