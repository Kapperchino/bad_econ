use super::*;

#[cube]
fn local_grid(config: &EconomyConfig) -> SpatialGrid {
    let tile = ceildiv(config.map_size, comptime!(QUERY_GRID));
    SpatialGrid {
        side: ceildiv(config.map_size, tile),
        tile,
    }
}

#[cube]
fn tile(config: &EconomyConfig, actors: &ActorTable, buyer: u32) -> u32 {
    local_grid(config).cell_at(actors.x(buyer), actors.y(buyer))
}

#[cube]
pub(super) fn pickup_mask(economy: &EconomyView<'_>, searches: &Words, buyer: u32) -> u32 {
    let config = economy.ledger.config;
    let cell = tile(config, &economy.actors, buyer);
    Columns::<InputColumn>::new(searches, config.actors).get(InputColumn::LocalShops, cell)
}

#[cube]
pub(super) fn index_pickups(input: &mut SearchTiles, members: &Members) {
    let config = &input.config;
    let cell = members.item;
    if cell < local_grid(config).cell_count() {
        let tiles = QueryTiles::new(&input.spatial, config);
        let first = tiles.start(cell);
        let end = tiles.end(cell);
        let ledger = Ledger::new(&input.state, config);
        let mut mask = 0u32;
        for offset in 0..min(end - first, comptime!(GRAIN_MARKET_QUOTES)) {
            let seller = tiles.member(end - 1 - offset);
            mask |= u32::cast_from(pricing::shop(&ledger, seller)) << offset;
        }
        ColumnsMut::<InputColumn>::new(&mut input.searches, config.actors).set(
            InputColumn::LocalShops,
            cell,
            mask,
        );
    }
}

#[cube]
pub(in crate::simulation::economy) fn staple(
    economy: &EconomyView<'_>,
    spatial: &Words,
    control: &[Atomic<u32>],
    parameters: &EconomyParameters,
    buyer: u32,
    wanted: Ticks,
    cash: Ticks,
    candidates: u32,
) -> MarketProposal {
    let config = economy.ledger.config;
    let actors = &economy.actors;
    let good = parameters.traded_good();
    let mut proposal = MarketProposal::none();
    let dealer = pricing::distributor(&economy.ledger, buyer);
    if dealer
        && (good == good_word(Good::Grain)
            || (good == good_word(Good::Bread) && comptime!(config.home_mode == Feature::Enabled))
            || (comptime!(config.commercial_networks == CommercialNetworks::Enabled)
                && good != good_word(Good::Construction)
                && good != good_word(Good::Housing)
                && good != good_word(Good::Railway)))
    {
        let seller = market::farm_offers::sender(config, buyer, parameters.settlement_rotation);
        if seller < config.actors {
            let trip = actors.distance(buyer, seller);
            let offer =
                OfferRequest::located(economy, buyer, seller, trip, BuyerDemand::new(wanted, cash))
                    .evaluate(economy, control, parameters);
            if offer.eligible {
                proposal.peer = seller;
                proposal.quantity = offer.quantity;
                proposal.trip = trip;
            }
        }
    }
    if !dealer
        && comptime!(
            matches!(parameters.market, MarketFlag::Input(_))
                && config.home_mode == Feature::Enabled
                && config.economy == Economy::Industrial
        )
        && (good == good_word(Good::Grain) || good == good_word(Good::Flour))
    {
        let tiles = QueryTiles::new(spatial, config);
        let tile = tile(config, actors, buyer);
        let first = tiles.start(tile);
        let end = tiles.end(tile);
        let count = end - first;
        let mut remaining = candidates;
        while remaining.trailing_zeros() < min(count, GRAIN_MARKET_QUOTES)
            && proposal.peer == NO_ACTOR
        {
            let slot = end - 1 - remaining.trailing_zeros();
            let seller = tiles.member(slot);
            if actors.distance(buyer, seller) == 0
                && indexing::discoverable(economy, parameters, seller)
            {
                let offer = OfferRequest::located(
                    economy,
                    buyer,
                    seller,
                    0u32,
                    BuyerDemand::new(wanted, cash),
                )
                .evaluate(economy, control, parameters);
                if offer.eligible {
                    proposal.peer = seller;
                    proposal.quantity = offer.quantity;
                }
            }
            remaining &= remaining - 1;
        }
    }
    proposal
}

#[cube]
pub(super) fn index_staple_shops(input: &mut SearchTiles, members: &Members) {
    let member = members.item;
    let config = &input.config;
    let sellers = SpatialView::new(&input.spatial, config);
    let count = sellers.seller_count();
    let mut listed = false;
    let mut stocked = false;
    if member < count {
        let seller = sellers.seller(member);
        let economy = EconomyView::new(&input.state, &input.actors, config);
        let supply = index::Supply::new(&economy, seller, input.parameters.traded_good());
        supply.store(&mut input.scratch, member);
        if pricing::shop(&economy.ledger, seller) {
            let mut shops = ColumnsMut::<ShopColumn>::new(&mut input.searches, config.actors);
            shops.set(ShopColumn::X, member, economy.actors.x(seller));
            shops.set(ShopColumn::Y, member, economy.actors.y(seller));
            stocked = supply.quote > 0 && supply.offered;
            listed = stocked || (supply.quote > 0 && supply.producer);
        }
    }
    let listed_mask = plane_ballot(listed).extract(0usize);
    let stocked_mask = plane_ballot(stocked).extract(0usize);
    if UNIT_POS_PLANE == 0 && member < count {
        let slot = column_word::<ShopColumn>(ShopColumn::Masks, config.actors, 2 * (member / 32));
        input.searches.set(slot, listed_mask);
        input.searches.set(slot + 1, stocked_mask);
    }
}

#[cube]
impl SearchTiles {
    fn household_staple(&mut self, buyer: u32) {
        let config = &self.config;
        let economy = EconomyView::new(&self.state, &self.actors, config);
        let demand = BuyerDemand::load(&self.searches, config.actors, buyer);
        let location = BuyerLocation::new(&economy.actors, config, buyer);
        let stores = SpatialView::single_cell(&self.spatial, config);
        let first = supplier_start(&economy, &self.spatial, &self.parameters, 0);
        let end = stores.seller_count();
        let count = end - first;
        let limit = supplier_samples(config, &self.parameters, count);
        let base = buyer * comptime!(ProposalLayout::WORDS as u32);
        let existing = self
            .proposals
            .get(base + comptime!(ProposalLayout::ACTOR as u32));
        let mut best = max_word();
        if existing != NO_ACTOR {
            best = pricing::posted_price(&economy, existing, self.parameters.traded_good());
        }
        let mut member = first + (self.parameters.settlement_rotation + buyer) % max(count, 1);
        let mut quotes = 0u32;
        let mut inspected = 0u32;
        let mut chosen = no_actor();
        let mut empty = no_actor();
        let mut empty_price = max_word();
        while inspected < limit && quotes < self.parameters.supplier_limit() {
            let width = min(min(32 - member % 32, end - member), limit - inspected);
            let mask = column_word::<ShopColumn>(
                ShopColumn::Masks,
                config.actors,
                2 * (member / 32) + u32::cast_from(existing != NO_ACTOR || chosen != NO_ACTOR),
            );
            let mut candidates =
                (self.searches.get(mask) >> (member % 32)) & (u32::MAX >> (32 - width));
            while candidates != 0 && quotes < self.parameters.supplier_limit() {
                let next = member + candidates.trailing_zeros();
                let shops = Columns::<ShopColumn>::new(&self.searches, config.actors);
                let x = shops.get(ShopColumn::X, next);
                let y = shops.get(ShopColumn::Y, next);
                let trip = location.distance_to(x, y);
                let supply = index::Supply::load(&self.scratch, next);
                if trip <= config.search_radius
                    && !lt(demand.purchasing_power, ticks(supply.quote, 0))
                    && stores.seller(next) != buyer
                {
                    if supply.offered {
                        quotes += 1;
                        if supply.quote < best || (existing == NO_ACTOR && chosen == NO_ACTOR) {
                            best = supply.quote;
                            chosen = next;
                        }
                    } else if supply.quote < empty_price || empty == NO_ACTOR {
                        empty_price = supply.quote;
                        empty = next;
                    }
                }
                candidates &= candidates - 1;
            }
            inspected += width;
            member = select(member + width == end, first, member + width);
        }
        let selected = select(chosen == NO_ACTOR && existing == NO_ACTOR, empty, chosen);
        if selected != NO_ACTOR {
            let peer = stores.seller(selected);
            let supply = index::Supply::load(&self.scratch, selected);
            let affordable = minimum(demand.wanted, divide(demand.purchasing_power, supply.quote));
            MarketProposal {
                peer,
                trip: economy.actors.distance(buyer, peer),
                quantity: select(
                    supply.offered,
                    minimum(affordable, supply.available),
                    affordable,
                ),
            }
            .store(&mut self.proposals, buyer);
        }
    }
}

#[cube]
impl SearchTiles {
    pub(super) fn collect_local(
        &mut self,
        #[comptime] collection: LocalCollection,
        members: &Members,
    ) {
        let count = self.control[SEARCHES_WORD].load();
        let group = members.group;
        if group < ceildiv(count, members.width) {
            let job = group * members.width + members.unit;
            let mut buyer = 0u32;
            let mut matched = 0u32;
            let mut unmatched = 0u32;
            if job < count {
                buyer = Columns::<SearchColumn>::new(&self.searches, self.config.actors)
                    .get(SearchColumn::Jobs, job);
                let household = self.actors.clone().kind(buyer).is_household();
                let dealer = pricing::distributor(&Ledger::new(&self.state, &self.config), buyer);
                let pickup =
                    comptime!(collection == LocalCollection::Staple) && household && !dealer;
                if pickup {
                    self.household_staple(buyer);
                }
                let start = buyer * comptime!(ProposalLayout::WORDS as u32);
                let seller = self
                    .proposals
                    .get(start + comptime!(ProposalLayout::ACTOR as u32));
                if seller != NO_ACTOR && (pickup || !household && !dealer) {
                    matched = 1;
                    let trip = self
                        .proposals
                        .get(start + comptime!(ProposalLayout::DISTANCE as u32));
                    if !household
                        && self.config.railway.has_routes()
                        && self.control[INPUT_RAIL_WORD].load() == 0
                    {
                        let delivery = railway::DeliveryRequest {
                            buyer,
                            seller,
                            trip,
                            buyer_access: rail_access(&self.config, buyer),
                        };
                        if delivery.may_book(&self.config) {
                            self.control[INPUT_RAIL_WORD].store(1);
                        }
                    }
                    if comptime!(self.program.collection != OrderCollection::InputQueue) {
                        record_success(&self.searches, &self.successes, &self.parameters, buyer);
                    }
                } else if !pickup {
                    unmatched = 1;
                }
            }
            let prefix = parallel::scan_prefix(
                unmatched | (matched << 16),
                comptime!(self.parameters.scan),
                members,
            );
            let mut missing = Shared::<u32>::new();
            let mut found = Shared::<u32>::new();
            if members.unit == 0 {
                let total = prefix.total & 0xffff;
                if total > 0 {
                    *missing = self.control[UNMATCHED_WORD].fetch_add(total);
                }
                if comptime!(matches!(
                    self.program.collection,
                    OrderCollection::InputTile | OrderCollection::InputQueue
                )) && prefix.total >> 16 > 0
                {
                    *found = self.control[CONSTRUCTED_EVENTS_WORD].fetch_add(prefix.total >> 16);
                }
            }
            sync_cube();
            if unmatched != 0 {
                let slot = *missing + (prefix.inclusive & 0xffff) - 1;
                ColumnsMut::<InputColumn>::new(&mut self.searches, self.config.actors).set(
                    InputColumn::Unmatched,
                    slot,
                    buyer,
                );
            }
            if comptime!(matches!(
                self.program.collection,
                OrderCollection::InputTile | OrderCollection::InputQueue
            )) && matched != 0
            {
                let slot = *found + (prefix.inclusive >> 16) - 1;
                if comptime!(self.program.collection == OrderCollection::InputQueue)
                    || slot < comptime!(sorting::INPUT_TILE as u32)
                {
                    ColumnsMut::<InputColumn>::new(&mut self.searches, self.config.actors).set(
                        InputColumn::InputBuyers,
                        slot,
                        buyer,
                    );
                }
            }
            sync_cube();
        }
    }
}
