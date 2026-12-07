use super::*;
use crate::simulation::parallel::bits::{next_power_of_two, pack_pair, pair_high};
use crate::simulation::storage::flags;

const SHOP_LIMIT: usize = 2048;

#[cube]
pub(super) fn order_shops(input: &mut SearchTiles, members: &Members) {
    let count = SpatialView::single_cell(&input.spatial, &input.config).seller_count();
    if members.unit == 0 {
        input.control[BREAD_INDEX_WORD] = 0;
    }
    if count <= comptime!(SHOP_LIMIT as u32) {
        let actors = input.config.actors;
        let length = next_power_of_two(count);
        let mut keys = Shared::<[u64]>::new_slice(SHOP_LIMIT);
        let mut i = members.unit;
        while i < length {
            let mut key = u64::cast_from(-1i64);
            if i < count {
                let quote = index::Supply::load(&input.scratch, i).quote;
                key = pack_pair(quote, i);
            }
            keys[i as usize] = key;
            i += members.width;
        }
        sync_cube();
        crate::simulation::parallel::sort::sort_pairs(&mut keys, length, members);
        let mut i = members.unit;
        while i < count {
            ColumnsMut::<BreadColumn>::new(&mut input.searches, actors).set(
                BreadColumn::PriceOrder,
                i,
                u32::cast_from(keys[i as usize]),
            );
            i += members.width;
        }
        if members.unit == 0 {
            let sentinel = count > 0 && pair_high(keys[sorting::preceding(count)]) == u32::MAX;
            ColumnsMut::<BreadColumn>::new(&mut input.searches, actors).set(
                BreadColumn::Counts,
                comptime!(BreadCount::Unindexed as u32),
                u32::cast_from(sentinel),
            );
            input.control[BREAD_INDEX_WORD] = u32::cast_from(!sentinel);
        }
    }
}

#[cube]
pub(super) fn indexed(input: &SearchTiles) -> bool {
    SpatialView::single_cell(&input.spatial, &input.config).seller_count()
        <= comptime!(SHOP_LIMIT as u32)
        && Columns::<BreadColumn>::new(&input.searches, input.config.actors)
            .get(BreadColumn::Counts, comptime!(BreadCount::Unindexed as u32))
            == 0
}

#[cube]
pub(super) fn list_offers(
    input: &mut SearchTiles,
    #[comptime] listing: OfferListing,
    members: &Members,
) {
    if indexed(&*input) {
        let shops = SpatialView::single_cell(&input.spatial, &input.config);
        let count = shops.seller_count();
        let actors = input.config.actors;
        let mut totals = 0u32;
        let mut tile = 0u32;
        while tile < count {
            let i = tile + members.unit;
            let mut member = 0u32;
            let mut flags = 0u32;
            if i < count {
                member = Columns::<BreadColumn>::new(&input.searches, actors)
                    .get(BreadColumn::PriceOrder, i);
                let offer = if comptime!(listing == OfferListing::Refresh) {
                    let seller = shops.seller(member);
                    let economy = EconomyView::new(&input.state, &input.actors, &input.config);
                    let supply =
                        index::Supply::new(&input.tables, &economy, seller, good_word(Good::Bread));
                    supply.store(&mut input.scratch, member);
                    supply
                } else {
                    index::Supply::load(&input.scratch, member)
                };
                flags =
                    u32::cast_from(offer.offered) | (u32::cast_from(offer.empty_listing()) << 16);
            }
            let prefix = parallel::scan_prefix(flags, comptime!(input.parameters.scan), members);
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
            tile += members.width;
        }
        if members.unit == 0 {
            let mut counts = ColumnsMut::<BreadColumn>::new(&mut input.searches, actors);
            counts.set(
                BreadColumn::Counts,
                comptime!(BreadCount::Stocked as u32),
                totals & 0xffff,
            );
            counts.set(
                BreadColumn::Counts,
                comptime!(BreadCount::Empty as u32),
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
    input: &SearchTiles,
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
    let count = lists.get(BreadColumn::Counts, comptime!(list.count() as u32));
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
pub(super) fn search(input: &mut SearchTiles, members: &Members) {
    let actors = input.config.actors;
    let jobs = input.control[SEARCHES_WORD];
    let job = members.item;
    if job < jobs {
        let buyer =
            Columns::<SearchColumn>::new(&input.searches, actors).get(SearchColumn::Jobs, job);
        let demand = BuyerDemand::load(&input.searches, actors, buyer);
        let proposal = pickup(input, buyer, &demand);
        if proposal.peer != NO_ACTOR {
            record_success(
                input.config.actors,
                &input.searches,
                &mut input.successes,
                &input.parameters,
                buyer,
            );
        }
        proposal.store(&mut input.proposals, buyer);
    }
}

#[cube]
fn pickup(input: &mut SearchTiles, buyer: u32, demand: &BuyerDemand) -> MarketProposal {
    let location = BuyerLocation::new(&input.actors, &input.config, buyer);
    let regular = Ledger::new(&input.state, &input.config).number(Field::BreadShop, buyer);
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
        &mut Ledger::new(&input.state, &input.config),
        buyer,
        demand.wanted,
        demand.purchasing_power,
    );
    proposal
}

#[cube]
pub(super) fn refresh(input: &mut SearchTiles, members: &Members) {
    if input.control[flags::PREPARATION_ACTORS_WORD] > 0 {
        list_offers(input, comptime!(OfferListing::Refresh), members);
    }
}

#[cube]
pub(super) fn place(input: &mut SearchTiles, members: &Members) {
    let actors = input.config.actors;
    let candidates = input.control[flags::PREPARATION_ACTORS_WORD];
    let slot = members.item;
    let mut placed = max_word();
    if slot < candidates {
        let buyer =
            Columns::<SearchColumn>::new(&input.searches, actors).get(SearchColumn::Prepared, slot);
        let priority =
            Columns::<BreadColumn>::new(&input.searches, actors).get(BreadColumn::Priority, buyer);
        let order = PurchaseRequest::new(
            &input.tables,
            &mut EconomyView::new(&input.state, &input.actors, &input.config),
            &input.spatial,
            &mut input.control,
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
                placed = buyer;
                ColumnsMut::<BreadColumn>::new(&mut input.searches, actors).set(
                    BreadColumn::ByPriority,
                    priority - 1,
                    buyer,
                );
                let status = clearing::buyer_settlement(
                    &mut input.tables,
                    &mut EconomyView::new(&input.state, &input.actors, &input.config),
                    &mut input.proposals,
                    &mut input.control,
                    &input.parameters,
                    buyer,
                    proposal.peer,
                    comptime!(Posting::CheckActor),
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
                &mut Ledger::new(&input.state, &input.config),
                buyer,
                order.wanted,
                order.purchasing_power,
            );
        }
    }
    input.append_item(
        comptime!(AppendList::Placed),
        comptime!(AppendBlock::Plane),
        slot,
        candidates,
        placed,
        members,
    );
}

#[cube]
pub(super) fn fill(input: &mut SearchTiles, members: &Members) {
    let group = members.group;
    let groups = input.control[flags::RANGE_SLOTS_WORD];
    let count = input.config.actors;
    let source = input.parameters.sort_source;
    if group < groups {
        let start = Columns::<ScratchRegion>::new(&input.scratch, count)
            .get(ScratchRegion::RangeStarts, group);
        let mut completed = 0u32;
        if start < count {
            let length = Columns::<ScratchRegion>::new(&input.scratch, count)
                .get(ScratchRegion::RangeLengths, group);
            let end = start + length;
            let seller = input
                .scratch
                .get(SortedOrders::new(source, count).peer(start) as u32);
            let mut economy = EconomyView::new(&input.state, &input.actors, &input.config);
            let mut shop = PeerBalances::new(
                &input.tables,
                &mut economy,
                &input.parameters,
                seller,
                &input.proposals,
                &mut input.control,
            );
            if shop.checkout_batch_fits() {
                let opening = shop.available_stock().extract(LOW_WORD);
                let mut remaining = opening;
                let mut cursor = start;
                while cursor < end && remaining > 0 {
                    let slot = cursor + members.unit;
                    let mut buyer = 0u32;
                    let mut requested = 0u32;
                    let mut allowed = 0u32;
                    if slot < end {
                        buyer = input
                            .scratch
                            .get(SortedOrders::new(source, count).buyer(slot) as u32);
                        let proposal = buyer * comptime!(ProposalLayout::WORDS as u32);
                        requested = min(
                            remaining,
                            input
                                .proposals
                                .get(proposal + comptime!(ProposalLayout::QUANTITY_LOW as u32)),
                        );
                        if input
                            .proposals
                            .get(proposal + comptime!(ProposalLayout::QUANTITY_HIGH as u32))
                            != 0
                        {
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
                        let proposal = buyer * comptime!(ProposalLayout::WORDS as u32);
                        input.proposals.set(
                            proposal + comptime!(ProposalLayout::QUANTITY_LOW as u32),
                            min(requested, remaining - before),
                        );
                        input.proposals.set(
                            proposal + comptime!(ProposalLayout::QUANTITY_HIGH as u32),
                            0,
                        );
                    }
                    let processed = plane_ballot(visited).extract(0usize).count_ones();
                    remaining -= min(remaining, plane_max(prefix));
                    cursor += processed;
                }
                if members.unit == 0 {
                    let sold = opening - remaining;
                    if sold > 0 {
                        shop.sell_bread(sold);
                        shop.store(&mut economy, &input.parameters, seller);
                        input.control[flags::BREAD_FILLED_WORD] = 1;
                    }
                    ColumnsMut::<ScratchRegion>::new(&mut input.scratch, count).set(
                        ScratchRegion::FILL_CURSORS,
                        seller,
                        cursor,
                    );
                    completed = length;
                }
            } else if members.unit == 0 {
                completed = groups::GroupedOrders::new(
                    &mut input.proposals,
                    &mut input.scratch,
                    &input.parameters,
                )
                .execute_job(
                    &mut input.tables,
                    &mut input.control,
                    &mut economy,
                    group,
                );
            }
        }
        if members.unit == 0 {
            settlement::batch::record_evidence(&mut input.scratch, count, group, completed);
        }
    }
}

#[cube]
pub(super) fn post(input: &mut SearchTiles, members: &Members) {
    let slot = members.item;
    if slot < input.control[CONSTRUCTED_EVENTS_WORD] {
        let mut economy = EconomyView::new(&input.state, &input.actors, &input.config);
        groups::GroupedOrders::new(&mut input.proposals, &mut input.scratch, &input.parameters)
            .dispatch(
                &mut input.control,
                &mut input.tables,
                &mut economy,
                comptime!(EconomyStage::GroupRemainder),
                slot,
                members,
            );
        clearing::actor_settlement(
            &mut input.tables,
            &mut economy,
            &mut input.proposals,
            &mut input.scratch,
            &mut input.control,
            &input.parameters,
            slot,
            comptime!(Posting::ApplyActor),
        );
    }
}
