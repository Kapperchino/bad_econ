use super::*;
use crate::search::index::SupplierListings;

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

#[derive(CubeType)]
pub struct LocalShops<'a> {
    state: Words,
    actors: ActorTable,
    config: &'a EconomyConfig,
    spatial: Words,
    searches: Words,
    parameters: &'a EconomyParameters,
    listings: SupplierListings<'a>,
}

#[cube]
impl<'a> LocalShops<'a> {
    pub(crate) fn new(input: &'a MarketSearch) -> Self {
        LocalShops::<'a> {
            state: input.state.clone(),
            actors: input.actors.clone(),
            config: &input.config,
            spatial: input.spatial.clone(),
            searches: input.searches.clone(),
            parameters: &input.parameters,
            listings: SupplierListings::of(input),
        }
    }

    pub(super) fn index_pickups(&mut self, members: &Members) {
        let config = self.config;
        let cell = members.item;
        if cell < local_grid(config).cell_count() {
            let tiles = QueryTiles::new(&self.spatial, config);
            let first = tiles.start(cell);
            let end = tiles.end(cell);
            let ledger = Ledger::new(&self.state, config);
            let mut mask = 0u32;
            for offset in 0..min(end - first, comptime!(GRAIN_MARKET_QUOTES)) {
                let seller = tiles.member(end - 1 - offset);
                mask |= u32::cast_from(pricing::shop(&ledger, seller)) << offset;
            }
            ColumnsMut::<InputColumn>::new(&self.searches, config.actors).set(
                InputColumn::LocalShops,
                cell,
                mask,
            );
        }
    }

    pub(super) fn index_staple_shops(&mut self, members: &Members) {
        let member = members.item;
        let actors = self.config.actors;
        let sellers = SpatialView::new(&self.spatial, self.config);
        let count = sellers.seller_count();
        let mut listed = false;
        let mut stocked = false;
        if member < count {
            let good = self.parameters.traded_good();
            let supply = self.listings.refresh_supply(&sellers, member, good);
            let seller = sellers.seller(member);
            if pricing::shop(&Ledger::new(&self.state, self.config), seller) {
                let x = self.actors.x(seller);
                let y = self.actors.y(seller);
                let mut shops = ColumnsMut::<ShopColumn>::new(&self.searches, actors);
                shops.set(ShopColumn::X, member, x);
                shops.set(ShopColumn::Y, member, y);
                stocked = supply.quote > 0 && supply.offered;
                listed = stocked || (supply.quote > 0 && supply.producer);
            }
        }
        let listed_mask = plane_ballot(listed).extract(0usize);
        let stocked_mask = plane_ballot(stocked).extract(0usize);
        if UNIT_POS_PLANE == 0 && member < count {
            let slot = column_word::<ShopColumn>(ShopColumn::Masks, actors, 2 * (member / 32));
            self.searches.set(slot, listed_mask);
            self.searches.set(slot + 1, stocked_mask);
        }
    }
}

#[cube]
pub(crate) fn staple(
    tables: &MarketTables,
    economy: &EconomyView<'_>,
    spatial: &Words,
    control: &mut [u32],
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
            || (good == good_word(Good::Bread)
                && comptime!(config.home_production == HomeProduction::Available))
            || (comptime!(config.commercial_networks == CommercialNetworks::Enabled)
                && good != good_word(Good::Construction)
                && good != good_word(Good::Housing)
                && good != good_word(Good::Railway)))
    {
        let seller = market::producer_bids::sender(config, parameters, buyer);
        if seller < config.actors {
            let trip = actors.distance(buyer, seller);
            let offer = OfferRequest::located(buyer, seller, trip, BuyerDemand::new(wanted, cash))
                .evaluate(tables, economy, control, parameters);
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
                && config.home_production == HomeProduction::Available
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
                && indexing::discoverable(tables, economy, parameters, seller)
            {
                let offer =
                    OfferRequest::located(buyer, seller, 0u32, BuyerDemand::new(wanted, cash))
                        .evaluate(tables, economy, control, parameters);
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

#[derive(CubeType)]
struct StapleShopper {
    demand: BuyerDemand,
    location: BuyerLocation,
    first: u32,
    end: u32,
    limit: u32,
    start: u32,
    existing: u32,
    best: u32,
}

#[derive(CubeType)]
struct StaplePick {
    best: u32,
    quotes: u32,
    chosen: u32,
    empty: u32,
    empty_price: u32,
}

#[derive(CubeType)]
struct LocalOutcome {
    buyer: u32,
    matched: bool,
    unmatched: bool,
}

#[derive(CubeType)]
pub struct LocalSearch<'a> {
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
    #[cube(comptime)]
    program: SearchProgram,
    appender: AppendLists<'a>,
}

#[cube]
impl<'a> LocalSearch<'a> {
    pub(super) fn new(input: &'a MarketSearch) -> Self {
        LocalSearch::<'a> {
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
            program: comptime!(input.program),
            appender: AppendLists::of(input),
        }
    }

    fn household_staple(&mut self, buyer: u32) {
        let shopper = self.staple_shopper(buyer);
        let mut pick = StaplePick {
            best: shopper.best,
            quotes: 0u32,
            chosen: no_actor(),
            empty: no_actor(),
            empty_price: max_word(),
        };
        self.scan_staples(buyer, &shopper, &mut pick);
        self.propose_staple(buyer, &shopper, &pick);
    }

    fn staple_shopper(&self, buyer: u32) -> StapleShopper {
        let config = self.config;
        let economy = EconomyView::new(&self.state, &self.actors, config);
        let stores = SpatialView::single_cell(&self.spatial, config);
        let first = supplier_start(&economy, &self.spatial, self.parameters, 0);
        let end = stores.seller_count();
        let count = end - first;
        let existing = self.proposals.get(
            buyer * comptime!(ProposalLayout::WORDS as u32)
                + comptime!(ProposalLayout::ACTOR as u32),
        );
        let mut best = max_word();
        if existing != NO_ACTOR {
            best = pricing::posted_price(&economy, existing, self.parameters.traded_good());
        }
        StapleShopper {
            demand: BuyerDemand::load(&self.searches, config.actors, buyer),
            location: BuyerLocation::new(&economy.actors, config, buyer),
            first,
            end,
            limit: supplier_samples(config, self.parameters, count),
            start: first + (self.parameters.settlement_rotation + buyer) % max(count, 1),
            existing,
            best,
        }
    }

    fn scan_staples(&self, buyer: u32, shopper: &StapleShopper, pick: &mut StaplePick) {
        let mut member = shopper.start;
        let mut inspected = 0u32;
        while inspected < shopper.limit && pick.quotes < self.parameters.supplier_limit() {
            let width = min(
                min(32 - member % 32, shopper.end - member),
                shopper.limit - inspected,
            );
            let mask = column_word::<ShopColumn>(
                ShopColumn::Masks,
                self.config.actors,
                2 * (member / 32)
                    + u32::cast_from(shopper.existing != NO_ACTOR || pick.chosen != NO_ACTOR),
            );
            let mut candidates =
                (self.searches.get(mask) >> (member % 32)) & (u32::MAX >> (32 - width));
            while candidates != 0 && pick.quotes < self.parameters.supplier_limit() {
                self.inspect_shop(buyer, shopper, pick, member + candidates.trailing_zeros());
                candidates &= candidates - 1;
            }
            inspected += width;
            member = select(member + width == shopper.end, shopper.first, member + width);
        }
    }

    fn inspect_shop(&self, buyer: u32, shopper: &StapleShopper, pick: &mut StaplePick, next: u32) {
        let shops = Columns::<ShopColumn>::new(&self.searches, self.config.actors);
        let x = shops.get(ShopColumn::X, next);
        let y = shops.get(ShopColumn::Y, next);
        let trip = shopper.location.distance_to(x, y);
        let supply = index::Supply::load(&self.scratch, next);
        if trip <= self.config.search_radius
            && !lt(shopper.demand.purchasing_power, ticks(supply.quote, 0))
            && SpatialView::single_cell(&self.spatial, self.config).seller(next) != buyer
        {
            if supply.offered {
                pick.quotes += 1;
                if supply.quote < pick.best
                    || (shopper.existing == NO_ACTOR && pick.chosen == NO_ACTOR)
                {
                    pick.best = supply.quote;
                    pick.chosen = next;
                }
            } else if supply.quote < pick.empty_price || pick.empty == NO_ACTOR {
                pick.empty_price = supply.quote;
                pick.empty = next;
            }
        }
    }

    fn propose_staple(&mut self, buyer: u32, shopper: &StapleShopper, pick: &StaplePick) {
        let selected = select(
            pick.chosen == NO_ACTOR && shopper.existing == NO_ACTOR,
            pick.empty,
            pick.chosen,
        );
        if selected != NO_ACTOR {
            let peer = SpatialView::single_cell(&self.spatial, self.config).seller(selected);
            let supply = index::Supply::load(&self.scratch, selected);
            let affordable = minimum(
                shopper.demand.wanted,
                divide(shopper.demand.purchasing_power, supply.quote),
            );
            MarketProposal {
                peer,
                trip: self.actors.distance(buyer, peer),
                quantity: select(
                    supply.offered,
                    minimum(affordable, supply.available),
                    affordable,
                ),
            }
            .store(&mut self.proposals, buyer);
        }
    }

    pub(super) fn collect_local(
        &mut self,
        #[comptime] collection: LocalCollection,
        members: &Members,
    ) {
        let count = self.control[SEARCHES_WORD];
        let group = members.group;
        if group < ceildiv(count, members.width) {
            let job = group * members.width + members.unit;
            let mut outcome = LocalOutcome {
                buyer: 0u32,
                matched: false,
                unmatched: false,
            };
            if job < count {
                self.collect_buyer(job, &mut outcome, collection);
            }
            self.append_outcome(job, count, &outcome, members);
        }
    }

    fn collect_buyer(
        &mut self,
        job: u32,
        outcome: &mut LocalOutcome,
        #[comptime] collection: LocalCollection,
    ) {
        let buyer = Columns::<SearchColumn>::new(&self.searches, self.config.actors)
            .get(SearchColumn::Jobs, job);
        outcome.buyer = buyer;
        let household = self.actors.clone().kind(buyer).is_household();
        let dealer = pricing::distributor(&Ledger::new(&self.state, self.config), buyer);
        let pickup = comptime!(collection == LocalCollection::Staple) && household && !dealer;
        if pickup {
            self.household_staple(buyer);
        }
        let start = buyer * comptime!(ProposalLayout::WORDS as u32);
        let seller = self
            .proposals
            .get(start + comptime!(ProposalLayout::ACTOR as u32));
        if seller != NO_ACTOR && (pickup || !household && !dealer) {
            outcome.matched = true;
            let trip = self
                .proposals
                .get(start + comptime!(ProposalLayout::DISTANCE as u32));
            self.record_match(buyer, seller, trip, household);
        } else if !pickup {
            outcome.unmatched = true;
        }
    }

    fn record_match(&mut self, buyer: u32, seller: u32, trip: u32, household: bool) {
        if !household && routing::networked(self.config) && self.control[NETWORK_BOOKING_WORD] == 0
        {
            let delivery = routing::Delivery {
                buyer,
                seller,
                trip,
            };
            if routing::may_book(self.config, &delivery) {
                self.control[NETWORK_BOOKING_WORD] = 1;
            }
        }
        if comptime!(self.program.options.collection != OrderCollection::InputQueue) {
            record_success(
                self.config.actors,
                &self.searches,
                &mut self.successes,
                self.parameters,
                buyer,
            );
        }
    }

    fn append_outcome(&mut self, job: u32, count: u32, outcome: &LocalOutcome, members: &Members) {
        self.appender.append_item(
            comptime!(AppendList::Unmatched),
            comptime!(AppendBlock::Plane),
            job,
            count,
            select(outcome.unmatched, outcome.buyer, NO_ACTOR),
            members,
        );
        if comptime!(matches!(
            self.program.options.collection,
            OrderCollection::InputTile | OrderCollection::InputQueue
        )) {
            self.appender.append_item(
                comptime!(AppendList::InputBuyers),
                comptime!(AppendBlock::Plane),
                job,
                count,
                select(outcome.matched, outcome.buyer, NO_ACTOR),
                members,
            );
        }
    }
}

#[system(threads)]
#[access(reads(
    Actor::basic_output_ticks,
    Firm::brokerage,
    Actor::enterprise_model,
    Actor::enterprise_status,
    Actor::food_need,
    Actor::grain_quote,
    Actor::grain_reserve,
    Actor::grain_sales,
    Actor::inventory,
    Actor::labor_minutes,
    Actor::living_members,
    Actor::output_ticks,
    Actor::pipeline,
    Actor::price,
    Actor::replacement_cost,
    Firm::retail_cost,
    Firm::retail_demand,
    Actor::retail_open,
    Firm::retail_quote,
    Actor::sales,
    Actor::stock_coverage,
    Actor::wage
))]
pub(super) fn index_staple_shops(
    books: Books,
    control: Control,
    input: Config<SearchInput>,
    members: Members,
) {
    let search = MarketSearch::open(books, control, input.value);
    if search.running() {
        WholesaleOffers::new(&search).refresh_offers(&members);
        LocalShops::new(&search).index_staple_shops(&members);
    }
}

#[system(threads)]
#[access(reads(Actor::enterprise_model))]
pub(super) fn index_local_shops(
    books: Books,
    control: Control,
    input: Config<SearchInput>,
    members: Members,
) {
    let search = MarketSearch::open(books, control, input.value);
    if search.running() {
        LocalShops::new(&search).index_pickups(&members);
    }
}

#[system(raw)]
#[access(reads(
    Actor::enterprise_model,
    Actor::grain_quote,
    Actor::grain_sales,
    Actor::inventory,
    Actor::pipeline,
    Actor::price,
    Firm::retail_quote,
    Actor::sales
))]
pub(super) fn collect_staple_orders(
    books: Books,
    control: Control,
    input: Config<SearchInput>,
    space: &Partitioning,
) {
    let search = MarketSearch::open(books, control, input.value);
    let active = search.queued_groups(space);
    for group in active_walk(space, active) {
        for unit in &group {
            let members = Members::of(space, &unit);
            if search.running() {
                LocalSearch::new(&search)
                    .collect_local(comptime!(LocalCollection::Staple), &members);
            }
        }
        sync_cube();
    }
}

#[system(raw)]
#[access(reads(Actor::enterprise_model))]
pub(super) fn collect_local_orders(
    books: Books,
    control: Control,
    input: Config<SearchInput>,
    space: &Partitioning,
) {
    let search = MarketSearch::open(books, control, input.value);
    let active = search.queued_groups(space);
    for group in active_walk(space, active) {
        for unit in &group {
            let members = Members::of(space, &unit);
            if search.running() {
                LocalSearch::new(&search)
                    .collect_local(comptime!(LocalCollection::Local), &members);
            }
        }
        sync_cube();
    }
}
