use super::*;

pub(in crate::simulation) const LOCAL_SIDE: u32 = 128;

#[cube]
fn tile(config: &EconomyConfig, actors: &ActorTable<'_>, buyer: u32) -> u32 {
    let width = ceildiv(config.map_size, comptime!(LOCAL_SIDE));
    actors.y(buyer) / width * ceildiv(config.map_size, width) + actors.x(buyer) / width
}

#[cube]
pub(super) fn pickup_mask(economy: &EconomyView<'_>, searches: &[u32], buyer: u32) -> u32 {
    let config = economy.ledger.config;
    let cell = tile(config, &economy.actors, buyer);
    Columns::<InputColumn>::new(searches, config.actors).get(InputColumn::LocalShops, cell)
}

#[cube]
pub(super) fn index_pickups(input: &mut SearchInput) {
    let config = &input.config;
    let cell = grid_position() as u32;
    let width = ceildiv(config.map_size, comptime!(LOCAL_SIDE));
    let side = ceildiv(config.map_size, width);
    if cell < side * side {
        let base = config.query_members();
        let first = input.spatial[(base + config.actors + cell) as usize];
        let end = input.spatial[(base + config.actors + cell + 1) as usize];
        let ledger = Ledger::new(&mut input.state, config);
        let mut mask = 0u32;
        for offset in 0..min(end - first, comptime!(GRAIN_MARKET_QUOTES)) {
            let seller = input.spatial[(base + end - 1 - offset) as usize];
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
    spatial: &[u32],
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
    let mut proposal = MarketProposal {
        peer: NO_ACTOR,
        quantity: zero(),
        trip: 0,
    };
    let dealer = pricing::distributor(&economy.ledger, buyer);
    if dealer
        && (good == Good::Grain as u32
            || (good == Good::Bread as u32 && comptime!(config.home_mode == Feature::Enabled))
            || (comptime!(matches!(
                config.commercial_networks,
                crate::domain::enterprise::CommercialNetworks::Enabled
            )) && good != Good::Construction as u32
                && good != Good::Housing as u32
                && good != Good::Railway as u32))
    {
        let seller = market::farm_offers::sender(config, buyer, parameters.settlement_rotation);
        if seller < config.actors {
            let trip = actors.distance(buyer, seller);
            let offer = OfferRequest {
                buyer,
                seller,
                trip,
                buyer_access: BuyerLocation::new(actors, config, buyer).access,
                demand: BuyerDemand {
                    wanted,
                    purchasing_power: cash,
                },
            }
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
                && config.economy == crate::domain::Economy::Industrial
        )
        && (good == Good::Grain as u32 || good == Good::Flour as u32)
    {
        let base = config.query_members();
        let tile = tile(config, actors, buyer);
        let first = spatial[(base + config.actors + tile) as usize];
        let end = spatial[(base + config.actors + tile + 1) as usize];
        let count = end - first;
        let mut remaining = candidates;
        while remaining.trailing_zeros() < min(count, GRAIN_MARKET_QUOTES)
            && proposal.peer == NO_ACTOR
        {
            let slot = end - 1 - remaining.trailing_zeros();
            let seller = spatial[(base + slot) as usize];
            if actors.distance(buyer, seller) == 0
                && super::super::indexing::discoverable(economy, parameters, seller)
            {
                let offer = OfferRequest {
                    buyer,
                    seller,
                    trip: 0,
                    buyer_access: BuyerLocation::new(actors, config, buyer).access,
                    demand: BuyerDemand {
                        wanted,
                        purchasing_power: cash,
                    },
                }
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
pub(super) fn index_staple_shops(input: &mut SearchInput) {
    let member = grid_position() as u32;
    let config = &input.config;
    let cells = config.spatial_side * config.spatial_side;
    let count = input.spatial[cells as usize];
    let mut listed = false;
    let mut stocked = false;
    if member < count {
        let seller = input.spatial[(cells + 1 + member) as usize];
        let economy = EconomyView::new(&mut input.state, &input.actors, config);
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
        let slot =
            column_word::<ShopColumn>(ShopColumn::Masks, config.actors, 2 * (member / 32)) as usize;
        input.searches[slot] = listed_mask;
        input.searches[slot + 1] = stocked_mask;
    }
}

#[cube]
impl SearchInput {
    fn household_staple(&mut self, buyer: u32) {
        let config = &self.config;
        let economy = EconomyView::new(&mut self.state, &self.actors, config);
        let demand = BuyerDemand::load(&self.searches, config.actors, buyer);
        let location = BuyerLocation::new(&economy.actors, config, buyer);
        let first = supplier_start(&economy, &self.spatial, &self.parameters, 0);
        let end = self.spatial[1usize];
        let count = end - first;
        let limit = supplier_samples(config, &self.parameters, count);
        let base = buyer as usize * ProposalLayout::WORDS;
        let existing = self.proposals[base + ProposalLayout::ACTOR];
        let mut best = u32::new(comptime!(i64::from(u32::MAX)));
        if existing != NO_ACTOR {
            let terms = household_production::TradeFields::new(
                &economy.actors,
                config,
                existing,
                self.parameters.traded_good(),
            );
            best = economy.ledger.number_at(terms.price, existing);
        }
        let mut member = first + (self.parameters.settlement_rotation + buyer) % max(count, 1);
        let mut quotes = 0u32;
        let mut inspected = 0u32;
        let mut chosen = no_actor();
        let mut empty = no_actor();
        let mut empty_price = u32::new(comptime!(i64::from(u32::MAX)));
        while inspected < limit && quotes < self.parameters.supplier_limit() {
            let width = min(min(32 - member % 32, end - member), limit - inspected);
            let mask = column_word::<ShopColumn>(
                ShopColumn::Masks,
                config.actors,
                2 * (member / 32) + u32::cast_from(existing != NO_ACTOR || chosen != NO_ACTOR),
            );
            let mut candidates =
                (self.searches[mask as usize] >> (member % 32)) & (u32::MAX >> (32 - width));
            while candidates != 0 && quotes < self.parameters.supplier_limit() {
                let next = member + candidates.trailing_zeros();
                let shops = Columns::<ShopColumn>::new(&self.searches, config.actors);
                let x = shops.get(ShopColumn::X, next);
                let y = shops.get(ShopColumn::Y, next);
                let trip = max(location.x, x) - min(location.x, x) + max(location.y, y)
                    - min(location.y, y);
                let supply = index::Supply::load(&self.scratch, next);
                if trip <= config.search_radius
                    && !lt(demand.purchasing_power, ticks(supply.quote, 0))
                    && self.spatial[(2 + next) as usize] != buyer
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
            let peer = self.spatial[(2 + selected) as usize];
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
impl SearchInput {
    pub(super) fn collect_local(&mut self, #[comptime] collection: LocalCollection) {
        let count = self.control[SEARCHES_WORD].load();
        let mut group = grid_cube() as u32;
        while group < ceildiv(count, CUBE_DIM) {
            let job = group * CUBE_DIM + UNIT_POS;
            let mut buyer = 0u32;
            let mut matched = 0u32;
            let mut unmatched = 0u32;
            if job < count {
                buyer = Columns::<SearchColumn>::new(&self.searches, self.config.actors)
                    .get(SearchColumn::Jobs, job);
                let household = ActorTable::new(&self.actors).kind(buyer).is_household();
                let dealer =
                    pricing::distributor(&Ledger::new(&mut self.state, &self.config), buyer);
                let pickup =
                    comptime!(collection == LocalCollection::Staple) && household && !dealer;
                if pickup {
                    self.household_staple(buyer);
                }
                let start = buyer as usize * ProposalLayout::WORDS;
                let seller = self.proposals[start + ProposalLayout::ACTOR];
                if seller != NO_ACTOR && (pickup || !household && !dealer) {
                    matched = 1;
                    let trip = self.proposals[start + ProposalLayout::DISTANCE];
                    if !household
                        && self.config.railway.has_routes()
                        && self.control[INPUT_RAIL_WORD].load() == 0
                    {
                        let delivery = railway::DeliveryRequest {
                            buyer,
                            seller,
                            trip,
                            buyer_access: self.config.railway.access[buyer as usize * 2 + 1],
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
            let prefix =
                parallel::scan_prefix(unmatched | (matched << 16), comptime!(self.parameters.scan));
            let mut missing = Shared::<u32>::new();
            let mut found = Shared::<u32>::new();
            if UNIT_POS == 0 {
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
            group += grid_cubes() as u32;
        }
    }
}
