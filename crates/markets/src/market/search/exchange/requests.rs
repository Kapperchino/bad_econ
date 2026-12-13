use super::*;
use crate::search::exchange::directory::DirectoryIndex;

const KNOWN_VENUE_MINUTES: u32 = 15;

const NEW_VENUE_MINUTES: u32 = 60;

const SAVINGS_FLOOR_DIVISOR: u32 = 100;

const SHORTEST_EXPLORATION_DAYS: u32 = 2;

const LONGEST_EXPLORATION_DAYS: u32 = 30;

#[cube]
fn class_listings(eligible: u32, class: u32) -> u32 {
    (eligible >> class) & comptime!((1u32 << LISTINGS) - 1)
}

#[cube]
fn listing_class(economy: &EconomyView<'_>, parameters: &EconomyParameters, buyer: u32) -> u32 {
    let config = economy.ledger.config;
    let mut class = code_word::<ListingClass>(ListingClass::All);
    if comptime!(config.store_network == StoreNetwork::Separate)
        && !economy.actors.kind(buyer).is_household()
    {
        if pricing::shop(&economy.ledger, buyer) {
            let large = economy.actors.capacity(buyer)
                >= comptime!(
                    bad_econ_domain::enterprise::EnterpriseModel::FACTORY_PURCHASE_CAPACITY
                );
            class = select(
                large,
                code_word::<ListingClass>(ListingClass::Factories),
                code_word::<ListingClass>(ListingClass::Distributors),
            );
        } else if !pricing::distributor(&economy.ledger, buyer) {
            let grain = parameters.traded_good() == good_word(Good::Grain);
            let mill = economy.actors.kind(buyer).produces(Good::Flour);
            class = select(
                grain,
                select(
                    mill,
                    code_word::<ListingClass>(ListingClass::Farms),
                    code_word::<ListingClass>(ListingClass::Distributors),
                ),
                code_word::<ListingClass>(ListingClass::Factories),
            );
        } else if comptime!(parameters.market == MarketFlag::Input(InputMarket::Grain)) {
            let sender = market::producer_bids::sender(config, parameters, buyer);
            class = select(
                sender == NO_ACTOR,
                code_word::<ListingClass>(ListingClass::Distributors),
                class,
            );
        }
    }
    class
}

#[derive(CubeType)]
struct BrokerListings {
    broker: u32,
    mask: u32,
}

#[derive(CubeType)]
struct RequestChoice {
    venue: u32,
    seller: u32,
    slot: u32,
    ask: u32,
    amount: Ticks,
    score: Ticks,
}

#[cube]
impl RequestChoice {
    fn empty() -> Self {
        RequestChoice {
            venue: no_actor(),
            seller: NO_ACTOR,
            slot: 0,
            ask: 0,
            amount: zero(),
            score: ticks(u32::MAX, u32::MAX),
        }
    }

    fn visit(
        &mut self,
        tables: &MarketTables,
        economy: &EconomyView<'_>,
        control: &mut [u32],
        parameters: &EconomyParameters,
        buyer: &MatchingBuyer,
        broker: u32,
    ) {
        let config = economy.ledger.config;
        let desk = Broker::lookup(config, tables, broker);
        if broker != buyer.id && desk.listed {
            let class = listing_class(economy, parameters, buyer.id);
            let eligible = desk
                .broker
                .get(tables, comptime!(BrokerField::EligibleListings));
            let offered = BrokerListings {
                broker,
                mask: class_listings(eligible, class),
            };
            self.visit_listings(tables, economy, control, parameters, buyer, &offered);
        }
    }

    fn visit_listings(
        &mut self,
        tables: &MarketTables,
        economy: &EconomyView<'_>,
        control: &mut [u32],
        parameters: &EconomyParameters,
        buyer: &MatchingBuyer,
        offered: &BrokerListings,
    ) {
        let config = economy.ledger.config;
        let broker = offered.broker;
        let mask = offered.mask;
        if mask != 0 {
            let desk = Broker::of(config, tables, broker);
            let rate = relationships::commission_rate(config, tables, broker);
            let capacity = desk.get(tables, comptime!(BrokerField::QuotedUnits));
            let wanted = minimum(buyer.demand.wanted, ticks(capacity, 0));
            let mut listings = SetBits::new(mask);
            let book = RouteBook::of(config, &desk, parameters.traded_good());
            while listings.any() {
                let slot = listings.take_lowest();
                let listing = Listing::quoted(tables, &book, &desk, slot);
                let trip = economy.actors.distance(buyer.id, listing.seller);
                let maximum = minimum(wanted, listing.stock);
                let shortage = positive(buyer.input_target, maximum);
                let floor = ticks(listing.ask, shortage.extract(LOW_WORD));
                let competitive =
                    buyer.input_target.extract(HIGH_WORD) > 0 || !lt(self.score, floor);
                if listing.seller != buyer.id && trip <= config.search_radius && competitive {
                    let terms = OfferTerms {
                        trip,
                        total: maximum,
                        rate,
                    };
                    let offer =
                        listing.candidate(tables, economy, control, parameters, buyer, &terms);
                    let tied = equal(offer.score, self.score);
                    if offer.eligible
                        && (lt(offer.score, self.score)
                            || (tied
                                && (broker < self.venue
                                    || (broker == self.venue && listing.seller < self.seller))))
                    {
                        self.venue = broker;
                        self.seller = listing.seller;
                        self.slot = slot;
                        self.ask = listing.ask;
                        self.amount = offer.quantity;
                        self.score = offer.score;
                    }
                }
            }
        }
    }
}

#[cube]
fn remember(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    good: u32,
    buyer: &MatchingBuyer,
    choice: &RequestChoice,
) {
    let cells = FirmCells::of(config, buyer.id);
    cells.set(tables, comptime!(Column::Venue), choice.venue);
    cells.set(tables, comptime!(Column::Seller), choice.seller);
    let venue = RouteBook::new(config, tables, choice.venue, good);
    let listing = Listing::stored(tables, &venue, choice.slot);
    listing.referral.record(tables, &cells);
    let risk = congestion::risk(config, tables, buyer.id, choice.seller);
    cells.set(tables, comptime!(Column::Risk), risk);
    cells.set(tables, comptime!(Column::Ask), choice.ask);
    cells.set(tables, comptime!(Column::Proven), listing.proven);
    cells.set(
        tables,
        comptime!(Column::RequestQuantity),
        choice.amount.extract(LOW_WORD),
    );
    cells.set_wide(tables, comptime!(WideColumn::Quantity), choice.amount);
    cells.set(
        tables,
        comptime!(Column::UnitScore),
        choice.score.extract(LOW_WORD),
    );
    cells.set_wide(
        tables,
        comptime!(WideColumn::PriceTarget),
        buyer.input_target,
    );
}

#[cube]
pub(super) fn quoted_score(config: &EconomyConfig, tables: &MarketTables, buyer: u32) -> Ticks {
    let cells = FirmCells::of(config, buyer);
    let mut score = ticks(u32::MAX, u32::MAX);
    let amount = cells.get(tables, comptime!(Column::QuantityLow));
    if cells.get(tables, comptime!(Column::Venue)) < config.actors && amount > 0 {
        let target = cells.get_wide(tables, comptime!(WideColumn::PriceTarget));
        score = ticks(
            cells.get(tables, comptime!(Column::UnitScore)),
            positive(
                target,
                congestion::expected(ticks(amount, 0), cells.get(tables, comptime!(Column::Risk))),
            )
            .extract(LOW_WORD),
        );
    }
    score
}

#[cube]
fn buyer(
    economy: &EconomyView<'_>,
    searches: &Words,
    parameters: &EconomyParameters,
    id: u32,
) -> MatchingBuyer {
    let config = economy.ledger.config;
    let demand = BuyerDemand::load(searches, config.actors, id);
    let input_target = candidates::input_target(economy, parameters, id, demand.wanted);
    MatchingBuyer {
        id,
        demand,
        input_target,
        access: BuyerLocation::new(&economy.actors, config, id).access,
        maximum_delivery_cost: zero(),
    }
}

#[cube]
fn request_slots(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    actor: u32,
    good: u32,
    #[comptime] lanes: BrokerLanes,
    members: &Members,
) -> u32 {
    let cells = FirmCells::of(config, actor);
    let plane = comptime!(lanes == BrokerLanes::Plane);
    let mut suppliers = 0u32;
    let mut brokers = 0u32;
    if !plane || members.unit == 0 {
        refresh_topology(config, tables, actor);
        suppliers = cells.topology(tables, good);
        brokers = cells.topology(
            tables,
            relationships::code(good, comptime!(Connection::Broker)),
        );
    }
    match comptime!(lanes) {
        BrokerLanes::Plane => plane_broadcast(suppliers | brokers, 0u32) & (1u32 << members.unit),
        BrokerLanes::Serial => suppliers | brokers,
    }
}

#[derive(CubeType)]
struct PlaneBest {
    score: Ticks,
    chosen: bool,
}

#[cube]
fn plane_best(score: Ticks, venue: u32, seller: u32) -> PlaneBest {
    let high = score.extract(HIGH_WORD);
    let low = score.extract(LOW_WORD);
    let best_high = plane_min(high);
    let best_low = plane_min(select(high == best_high, low, u32::MAX));
    let tied = high == best_high && low == best_low;
    let best_venue = plane_min(select(tied, venue, u32::MAX));
    let same_venue = tied && venue == best_venue;
    let best_seller = plane_min(select(same_venue, seller, u32::MAX));
    PlaneBest {
        score: ticks(best_low, best_high),
        chosen: same_venue && seller == best_seller,
    }
}

#[cube]
fn plane_choice(choice: &RequestChoice) -> RequestChoice {
    let best = plane_best(choice.score, choice.venue, choice.seller);
    let lane = plane_min(select(best.chosen, UNIT_POS_PLANE, u32::MAX));
    RequestChoice {
        venue: plane_shuffle(choice.venue, lane),
        seller: plane_shuffle(choice.seller, lane),
        slot: plane_shuffle(choice.slot, lane),
        ask: plane_shuffle(choice.ask, lane),
        amount: ticks(
            plane_shuffle(choice.amount.extract(LOW_WORD), lane),
            plane_shuffle(choice.amount.extract(HIGH_WORD), lane),
        ),
        score: best.score,
    }
}

#[derive(CubeType)]
struct DirectWinner {
    lane: u32,
    score: Ticks,
}

#[cube]
impl DirectWinner {
    fn select(choice: &RequestChoice, #[comptime] lanes: BrokerLanes, members: &Members) -> Self {
        match comptime!(lanes) {
            BrokerLanes::Plane => {
                let best = plane_best(choice.score, choice.venue, choice.seller);
                DirectWinner {
                    lane: plane_min(select(best.chosen, members.unit, u32::MAX)),
                    score: best.score,
                }
            }
            BrokerLanes::Serial => DirectWinner {
                lane: members.unit,
                score: choice.score,
            },
        }
    }
}

#[derive(CubeType)]
struct ListingOffers {
    best: RequestChoice,
    direct: RequestChoice,
    reliable: bool,
}

#[cube]
impl ListingOffers {
    fn consider_direct(
        &mut self,
        tables: &mut MarketTables,
        economy: &EconomyView<'_>,
        control: &mut [u32],
        parameters: &EconomyParameters,
        buyer: &MatchingBuyer,
        peer: u32,
        volume: Vector<u32, Const<2>>,
    ) {
        let config = economy.ledger.config;
        let actor = buyer.id;
        let good = parameters.traded_good();
        let supply = congestion::supply(tables, economy, peer, good);
        let offer = buyer
            .request(peer, economy.actors.distance(actor, peer))
            .with_supply(tables, economy, control, parameters, &supply);
        if offer.eligible
            && (lt(offer.score, self.direct.score)
                || (equal(offer.score, self.direct.score) && peer < self.direct.seller))
        {
            self.direct.seller = peer;
            self.direct.amount = offer.quantity;
            self.direct.score = offer.score;
            self.reliable = !lt(
                congestion::expected(
                    offer.quantity,
                    congestion::risk(config, tables, actor, peer),
                ),
                buyer.demand.wanted,
            ) && !lt(
                recent_volume(config, tables, actor, peer, good, parameters.day, volume),
                buyer.demand.wanted,
            );
        }
    }
}

#[derive(CubeType)]
pub struct ExchangeRequests<'a> {
    state: Words,
    actors: ActorTable,
    config: &'a EconomyConfig,
    tables: MarketTables,
    searches: Words,
    control: Box<[u32]>,
    parameters: &'a EconomyParameters,
    #[cube(comptime)]
    program: SearchProgram,
    directory: DirectoryIndex<'a>,
}

#[cube]
impl<'a> ExchangeRequests<'a> {
    pub(crate) fn new(input: &'a MarketSearch) -> Self {
        ExchangeRequests::<'a> {
            state: input.state.clone(),
            actors: input.actors.clone(),
            config: &input.config,
            tables: input.tables.clone(),
            searches: input.searches.clone(),
            control: input.control.clone(),
            parameters: &input.parameters,
            program: comptime!(input.program),
            directory: DirectoryIndex::of(input),
        }
    }

    pub(crate) fn request(&mut self, members: &Members) {
        let plane = comptime!(self.program.lanes == BrokerLanes::Plane);
        let slot = if plane { members.group } else { members.item };
        let count = self.control[SEARCHES_WORD];
        if slot < count {
            let actor = queued_buyer(&self.searches, self.config.actors, slot, JobQueue::Searches);
            if actor >= self.config.first_firm && actor < self.config.actors {
                self.request_listings(actor, members);
            }
            if comptime!(plane) {
                sync_storage();
            }
            if !plane || members.unit == 0 {
                self.plan_discovery(slot, actor);
            }
        }
    }

    fn request_listings(&mut self, actor: u32, members: &Members) {
        let buyer = self.buyer_of(actor);
        let mut offers = ListingOffers {
            best: RequestChoice::empty(),
            direct: RequestChoice::empty(),
            reliable: false,
        };
        self.visit_relationships(actor, &buyer, &mut offers, members);
        if comptime!(self.program.lanes == BrokerLanes::Plane) {
            let chosen = plane_choice(&offers.best);
            offers.best.venue = chosen.venue;
            offers.best.seller = chosen.seller;
            offers.best.slot = chosen.slot;
            offers.best.ask = chosen.ask;
            offers.best.amount = chosen.amount;
            offers.best.score = chosen.score;
        }
        let winner = DirectWinner::select(&offers.direct, comptime!(self.program.lanes), members);
        self.record_direct(actor, &offers, &winner, members);
        self.remember_venue(actor, &buyer, &offers.best, &winner);
    }

    fn buyer_of(&self, actor: u32) -> MatchingBuyer {
        let economy = EconomyView::new(&self.state, &self.actors, self.config);
        buyer(&economy, &self.searches, self.parameters, actor)
    }

    fn visit_relationships(
        &mut self,
        actor: u32,
        buyer: &MatchingBuyer,
        offers: &mut ListingOffers,
        members: &Members,
    ) {
        let lanes = comptime!(self.program.lanes);
        let config = self.config;
        let parameters = self.parameters;
        let tables = &mut self.tables;
        let control: &mut [u32] = &mut self.control;
        let economy = EconomyView::new(&self.state, &self.actors, config);
        let good = parameters.traded_good();
        let mut slots = SetBits::new(request_slots(
            config,
            tables,
            actor,
            good,
            comptime!(lanes),
            members,
        ));
        while slots.any() {
            let index = slots.take_lowest();
            let relation = Relationship::at(config, tables, actor, parameters.day, index, good);
            let peer = relation.peer;
            if relation.code == good
                && (peer < config.first_firm || operating(&economy.ledger, peer))
            {
                offers.consider_direct(
                    tables,
                    &economy,
                    control,
                    parameters,
                    buyer,
                    peer,
                    relation.volume,
                );
            }
            if relation.code == relationships::code(good, comptime!(Connection::Broker))
                && peer >= config.first_firm
            {
                offers
                    .best
                    .visit(tables, &economy, control, parameters, buyer, peer);
            }
        }
    }

    fn record_direct(
        &mut self,
        actor: u32,
        offers: &ListingOffers,
        winner: &DirectWinner,
        members: &Members,
    ) {
        let cells = FirmCells::of(self.config, actor);
        let tables = &mut self.tables;
        if members.unit == winner.lane && offers.direct.seller != NO_ACTOR {
            cells.set(
                tables,
                comptime!(Column::DirectSeller),
                offers.direct.seller,
            );
            cells.set_wide(
                tables,
                comptime!(WideColumn::DirectQuantity),
                offers.direct.amount,
            );
            cells.set_wide(
                tables,
                comptime!(WideColumn::DirectScore),
                offers.direct.score,
            );
            cells.set(
                tables,
                comptime!(Column::DirectReliable),
                u32::cast_from(offers.reliable),
            );
        }
    }

    fn remember_venue(
        &mut self,
        actor: u32,
        buyer: &MatchingBuyer,
        best: &RequestChoice,
        winner: &DirectWinner,
    ) {
        let config = self.config;
        let tables = &mut self.tables;
        if best.venue < config.actors && lt(best.score, winner.score) {
            remember(config, tables, self.parameters.traded_good(), buyer, best);
            FirmCells::of(config, actor).set(tables, comptime!(Column::KnownVenue), best.venue);
        }
    }

    fn discovery_plan(&mut self, actor: u32) -> u32 {
        let config = self.config;
        let cells = FirmCells::of(config, actor);
        let tables = &mut self.tables;
        let economy = EconomyView::new(&self.state, &self.actors, config);
        let buyer = buyer(&economy, &self.searches, self.parameters, actor);
        let direct = cells.get_wide(tables, comptime!(WideColumn::DirectScore));
        let offer = quoted_score(config, tables, actor);
        let known = lt(offer, direct);
        let chosen = minimum(offer, direct);
        let mut amount = zero();
        let mut reliable = false;
        if known {
            amount = cells.get_wide(tables, comptime!(WideColumn::Quantity));
            reliable = reliable_quote(config, tables, actor, buyer.demand.wanted);
        } else if cells.get(tables, comptime!(Column::DirectSeller)) < config.actors {
            amount = cells.get_wide(tables, comptime!(WideColumn::DirectQuantity));
            reliable = cells.get(tables, comptime!(Column::DirectReliable)) == 1;
        }
        let mut plan = code_word::<DiscoveryPlan>(DiscoveryPlan::Fill);
        if reliable && !lt(amount, buyer.demand.wanted) && self.parameters.matching_round == 0 {
            let venue = select(
                known,
                cells.get(tables, comptime!(Column::Venue)),
                no_actor(),
            );
            plan = select(
                explore(
                    &economy,
                    self.parameters,
                    &buyer,
                    chosen.extract(LOW_WORD),
                    venue,
                ),
                code_word::<DiscoveryPlan>(DiscoveryPlan::Compare),
                code_word::<DiscoveryPlan>(DiscoveryPlan::Skip),
            );
        }
        cells.set(tables, comptime!(Column::DiscoveryPlan), plan);
        select(
            plan != code_word::<DiscoveryPlan>(DiscoveryPlan::Skip),
            actor,
            NO_ACTOR,
        )
    }

    fn plan_discovery(&mut self, slot: u32, actor: u32) {
        let mut discovered = no_actor();
        if actor >= self.config.first_firm && actor < self.config.actors {
            discovered = self.discovery_plan(actor);
        }
        let config = self.config;
        if comptime!(config.commercial_networks != CommercialNetworks::Relationships) {
            self.tables.price_table[PriceTable::new(config).discoveries() + slot as usize] =
                discovered;
        }
    }

    pub(crate) fn enqueue(&mut self, members: &Members) {
        if comptime!(matches!(
            self.config.commercial_networks,
            CommercialNetworks::Enabled | CommercialNetworks::Information
        )) {
            self.directory.index(members);
        }
        self.queue_discoveries(members);
    }

    fn queue_discoveries(&mut self, members: &Members) {
        let config = self.config;
        let tables = &mut self.tables;
        if comptime!(config.commercial_networks != CommercialNetworks::Relationships) {
            let count = self.control[SEARCHES_WORD];
            let entries = PriceTable::new(config).discoveries();
            let span = members.width * comptime!(QUEUE_RUN);
            let chunk = max(members.group, 1) - 1;
            let start = chunk * span;
            if members.group > 0 && start < max(count, 1) {
                let end = min(start + span, count);
                let listed =
                    discovered_before(tables, entries, start, self.parameters.scan, members);
                let first = start + members.unit * comptime!(QUEUE_RUN);
                let mut own = 0u32;
                #[unroll]
                for offset in 0..QUEUE_RUN {
                    let slot = first + offset;
                    own += u32::cast_from(
                        slot < end
                            && tables.price_table[entries + min(slot, max(end, 1) - 1) as usize]
                                != NO_ACTOR,
                    );
                }
                let prefix = parallel::scan_prefix(own, comptime!(self.parameters.scan), members);
                let mut at = listed + prefix.inclusive - own;
                #[unroll]
                for offset in 0..QUEUE_RUN {
                    let slot = first + offset;
                    let actor = tables.price_table[entries + min(slot, max(end, 1) - 1) as usize];
                    if comptime!(config.commercial_networks != CommercialNetworks::Relationships)
                        && slot < end
                        && actor != NO_ACTOR
                    {
                        tables.price_table[queue(config) + at as usize] = actor;
                    }
                    at += u32::cast_from(slot < end && actor != NO_ACTOR);
                }
                if members.unit == 0 && chunk == max(ceildiv(count, span), 1) - 1 {
                    tables.price_table[counter(config, comptime!(Counter::Discoveries))] =
                        listed + prefix.total;
                }
            }
        }
    }

    pub(crate) fn discover(&mut self, #[comptime] buyers: SearchBuyers, members: &Members) {
        let slot = members.group;
        let count = match comptime!(buyers) {
            SearchBuyers::BrokerRetries => retries(self.config, &self.tables),
            SearchBuyers::Prepared => discoveries(self.config, &self.tables),
        };
        let actor = queued(self.config, &self.tables, min(slot, max(count, 1) - 1));
        if slot < count {
            self.discover_buyer(actor, buyers, members);
        }
    }

    fn discover_buyer(&mut self, actor: u32, #[comptime] buyers: SearchBuyers, members: &Members) {
        let buyer = self.buyer_of(actor);
        let incumbent = self.incumbent(actor, buyers);
        let mut best = RequestChoice::empty();
        best.score = incumbent;
        if comptime!(buyers == SearchBuyers::BrokerRetries) {
            self.visit_brokers(actor, &buyer, &mut best, members);
        }
        self.visit_regions(actor, &buyer, &mut best, buyers, members);
        if self.won(&best, members) && best.venue < self.config.actors && lt(best.score, incumbent)
        {
            let config = self.config;
            let tables = &mut self.tables;
            remember(config, tables, self.parameters.traded_good(), &buyer, &best);
        }
        sync_cube();
    }

    fn incumbent(&self, actor: u32, #[comptime] buyers: SearchBuyers) -> Ticks {
        let config = self.config;
        let tables = &self.tables;
        if comptime!(buyers == SearchBuyers::BrokerRetries) {
            minimum(
                fallback_score(config, tables, actor),
                held_score(config, tables, actor),
            )
        } else {
            minimum(
                FirmCells::of(config, actor).get_wide(tables, comptime!(WideColumn::DirectScore)),
                quoted_score(config, tables, actor),
            )
        }
    }

    fn visit_brokers(
        &mut self,
        actor: u32,
        buyer: &MatchingBuyer,
        best: &mut RequestChoice,
        members: &Members,
    ) {
        let config = self.config;
        let cells = FirmCells::of(config, actor);
        let tables = &mut self.tables;
        let economy = EconomyView::new(&self.state, &self.actors, config);
        let held = cells.held(tables, comptime!(Column::Venue));
        let good = self.parameters.traded_good();
        let code = relationships::code(good, comptime!(Connection::Broker));
        let mut peers = SetBits::new(cells.topology(tables, code));
        while peers.any() {
            let index = peers.take_lowest();
            let member = Relationship::at(config, tables, actor, self.parameters.day, index, good);
            if member.code == code
                && member.peer >= config.first_firm
                && member.peer != held
                && broker_index(config, tables, member.peer) % 32 == members.unit
            {
                best.visit(
                    tables,
                    &economy,
                    &mut self.control,
                    self.parameters,
                    buyer,
                    member.peer,
                );
            }
        }
    }

    fn visit_regions(
        &mut self,
        actor: u32,
        buyer: &MatchingBuyer,
        best: &mut RequestChoice,
        #[comptime] buyers: SearchBuyers,
        members: &Members,
    ) {
        let retry = comptime!(buyers == SearchBuyers::BrokerRetries);
        let config = self.config;
        let cells = FirmCells::of(config, actor);
        let tables = &mut self.tables;
        let economy = EconomyView::new(&self.state, &self.actors, config);
        let region = observation::histogram_region(&economy.actors, config, actor);
        let side = comptime!(regions::SIDE as u32);
        let x = region % side;
        let y = region / side;
        let known = cells.get(tables, comptime!(Column::KnownVenue));
        let held = cells.held(tables, comptime!(Column::Venue));
        let class = listing_class(&economy, self.parameters, actor);
        for row_y in max(y, 1) - 1..min(y + 2, side) {
            let first = (row_y * side + max(x, 1) - 1) as usize;
            let past = (row_y * side + min(x + 2, side)) as usize;
            let offsets = BrokerTable::new(config).region_offsets();
            let start = tables.commercial().brokers[offsets + first];
            let end = tables.commercial().brokers[offsets + past];
            let mut entry = start + members.unit;
            while entry < end {
                let broker = tables.commercial().brokers
                    [BrokerTable::new(config).members() + entry as usize];
                let available = !retry
                    || Broker::of(config, tables, broker)
                        .get(tables, comptime!(BrokerField::QuotedUnits))
                        > 0;
                let eligible =
                    tables.commercial().brokers[BrokerTable::new(config).masks() + entry as usize];
                let mask = class_listings(eligible, class);
                if available && broker != actor && broker != known && (!retry || broker != held) {
                    let offered = BrokerListings { broker, mask };
                    best.visit_listings(
                        tables,
                        &economy,
                        &mut self.control,
                        self.parameters,
                        buyer,
                        &offered,
                    );
                }
                entry += members.width;
            }
        }
    }

    fn won(&self, best: &RequestChoice, members: &Members) -> bool {
        let score = native(best.score);
        if comptime!(self.parameters.scan == parallel::ScanMode::Plane)
            && members.width <= PLANE_DIM
        {
            plane_best(best.score, best.venue, best.seller).chosen
        } else {
            let lowest = parallel::reduce::<u64>(score, comptime!(Reduction::Minimum), members);
            let route = pack_pair(best.venue, best.seller);
            let preferred = parallel::reduce::<u64>(
                select(score == lowest, route, u64::MAX),
                comptime!(Reduction::Minimum),
                members,
            );
            score == lowest && route == preferred
        }
    }
}

#[cube]
fn reliable_quote(
    config: &EconomyConfig,
    tables: &MarketTables,
    buyer: u32,
    wanted: Ticks,
) -> bool {
    let cells = FirmCells::of(config, buyer);
    let predicted = congestion::expected(
        cells.get_wide(tables, comptime!(WideColumn::Quantity)),
        cells.get(tables, comptime!(Column::Risk)),
    );
    let proven = ticks(cells.get(tables, comptime!(Column::Proven)), 0);
    !lt(minimum(predicted, proven), wanted)
}

#[cube]
fn discovered_before(
    tables: &MarketTables,
    entries: usize,
    start: u32,
    #[comptime] scan: parallel::ScanMode,
    members: &Members,
) -> u32 {
    let mut found = 0u32;
    let mut base = members.unit * comptime!(QUEUE_RUN);
    while base < start {
        #[unroll]
        for offset in 0..QUEUE_RUN {
            let slot = base + offset;
            found += u32::cast_from(
                slot < start
                    && tables.price_table[entries + min(slot, start - 1) as usize] != NO_ACTOR,
            );
        }
        base += members.width * comptime!(QUEUE_RUN);
    }
    parallel::scan_prefix(found, scan, members).total
}

#[cube]
pub fn queued(config: &EconomyConfig, tables: &MarketTables, slot: u32) -> u32 {
    tables.price_table[queue(config) + slot as usize]
}

#[cube]
pub fn retries(config: &EconomyConfig, tables: &MarketTables) -> u32 {
    tables.price_table[counter(config, comptime!(Counter::Retries))]
}

#[cube]
pub fn discoveries(config: &EconomyConfig, tables: &MarketTables) -> u32 {
    tables.price_table[counter(config, comptime!(Counter::Discoveries))]
}

#[derive(CubeType)]
pub struct CommercialMatch {
    pub(crate) broker: u32,
    pub(crate) score: Ticks,
    pub(crate) complete: bool,
    pub(crate) compare_market: bool,
}

#[cube]
fn explore(
    economy: &EconomyView<'_>,
    parameters: &EconomyParameters,
    buyer: &MatchingBuyer,
    price: u32,
    venue: u32,
) -> bool {
    let config = economy.ledger.config;
    let benchmark = wholesale::reference_price(economy, buyer.id, parameters.traded_good(), price);
    let savings = max(
        max(price, benchmark) - benchmark,
        max(price / SAVINGS_FLOOR_DIVISOR, 1),
    );
    let wage = economy.ledger.number(Field::Wage, buyer.id);
    let cost = max(
        select(wage > 0, wage, config.starting_wage)
            * select(
                venue < config.actors,
                KNOWN_VENUE_MINUTES,
                NEW_VENUE_MINUTES,
            ),
        1,
    );
    let volume = minimum(buyer.demand.wanted, ticks(u32::MAX / savings, 0)).extract(LOW_WORD);
    let benefit = max(volume * savings, 1);
    let interval = min(
        LONGEST_EXPLORATION_DAYS,
        max(SHORTEST_EXPLORATION_DAYS, ceildiv(cost, benefit) + 1),
    );
    (parameters.day + buyer.id).is_multiple_of(interval)
}

#[cube]
pub fn consider(
    tables: &MarketTables,
    economy: &EconomyView<'_>,
    parameters: &EconomyParameters,
    buyer: &MatchingBuyer,
    selection: &mut ranking::MatchSelection,
) -> CommercialMatch {
    let config = economy.ledger.config;
    let cells = FirmCells::of(config, buyer.id);
    let good = parameters.traded_good();
    let mut commercial = CommercialMatch {
        broker: no_actor(),
        score: ticks(u32::MAX, u32::MAX),
        complete: false,
        compare_market: false,
    };
    if buyer.id >= config.first_firm && active_good(config, tables, good) {
        let direct = cells.get(tables, comptime!(Column::DirectSeller));
        if direct < config.actors {
            let score = cells.get_wide(tables, comptime!(WideColumn::DirectScore));
            if selection.proposal.peer == NO_ACTOR || lt(score, selection.score) {
                selection.proposal.peer = direct;
                selection.proposal.quantity =
                    cells.get_wide(tables, comptime!(WideColumn::DirectQuantity));
                selection.proposal.trip = economy.actors.distance(buyer.id, direct);
                selection.score = score;
            }
        }
        let venue = cells.get(tables, comptime!(Column::Venue));
        if venue < config.actors {
            let amount = cells.get_wide(tables, comptime!(WideColumn::Quantity));
            if !equal(amount, zero()) {
                let unit = cells.get(tables, comptime!(Column::UnitScore));
                let score = supply_score(
                    economy,
                    parameters,
                    buyer.id,
                    buyer.demand.wanted,
                    congestion::expected(amount, cells.get(tables, comptime!(Column::Risk))),
                    ticks(unit, 0),
                );
                if selection.proposal.peer == NO_ACTOR || lt(score, selection.score) {
                    commercial.score = score;
                    commercial.broker = venue;
                }
            }
        }
        let plan = Code::<DiscoveryPlan>::load(cells.get(tables, comptime!(Column::DiscoveryPlan)));
        let assured = reliable_quote(config, tables, buyer.id, buyer.demand.wanted);
        let complete_broker = commercial.broker < config.actors
            && assured
            && plan.is(DiscoveryPlan::Fill)
            && !explore(
                economy,
                parameters,
                buyer,
                commercial.score.extract(LOW_WORD),
                commercial.broker,
            );
        let expected_fill = if commercial.broker < config.actors {
            assured
        } else {
            !lt(
                congestion::expected(
                    selection.proposal.quantity,
                    congestion::risk(config, tables, buyer.id, selection.proposal.peer),
                ),
                buyer.demand.wanted,
            )
        };
        commercial.complete = (plan.is(DiscoveryPlan::Skip) || complete_broker) && expected_fill;
        commercial.compare_market = (commercial.broker < config.actors && !assured)
            || plan.is(DiscoveryPlan::Compare)
            || plan.is(DiscoveryPlan::Retry);
    }
    commercial
}

#[cube]
pub fn introduction(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    actors: &ActorTable,
    buyer: u32,
    broker: u32,
) -> MarketProposal {
    let cells = FirmCells::of(config, buyer);
    cells.set(tables, comptime!(Column::Matched), broker);
    let seller = cells.get(tables, comptime!(Column::Seller));
    MarketProposal {
        peer: seller,
        quantity: cells.get_wide(tables, comptime!(WideColumn::Quantity)),
        trip: actors.distance(buyer, seller),
    }
}

#[cube]
pub fn mark(config: &EconomyConfig, tables: &mut MarketTables, buyer: u32, broker: u32) {
    FirmCells::of(config, buyer).set(tables, comptime!(Column::Matched), broker);
}

#[cube]
pub fn list_request(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    parameters: &EconomyParameters,
    job: u32,
    jobs: u32,
    buyer: u32,
) {
    if comptime!(
        config.commercial_networks == CommercialNetworks::Enabled && brokered(parameters.market)
    ) {
        tables.price_table[queue(config) + job as usize] = buyer;
        if job == 0 {
            tables.price_table[counter(config, comptime!(Counter::InitialOrders))] = jobs;
        }
    }
}

#[system(raw)]
#[access(reads(
    Actor::basic_labor_minutes,
    Actor::basic_output_ticks,
    Firm::brokerage,
    Actor::cartage_payable,
    Actor::delivery_escrow,
    Actor::demand,
    Actor::enterprise_model,
    Actor::enterprise_status,
    Actor::farm_hectares,
    Actor::first_input,
    Actor::food_need,
    Actor::goods_transit,
    Actor::grain_quote,
    Actor::grain_reserve,
    Actor::grain_sales,
    Actor::input_ticks,
    Actor::inventory,
    Actor::labor_minutes,
    Actor::living_members,
    Actor::occupied_plots,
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
pub(crate) fn request_listed_offers(
    books: Books,
    control: Control,
    input: Config<SearchInput>,
    space: &Partitioning,
) {
    let search = MarketSearch::open(books, control, input.value);
    let active = match comptime!(search.program.lanes) {
        BrokerLanes::Plane => search.control[SEARCHES_WORD],
        BrokerLanes::Serial => search.queued_groups(space),
    };
    for group in active_walk(space, active) {
        for unit in &group {
            let members = Members::of(space, &unit);
            if search.running() {
                ExchangeRequests::new(&search).request(&members);
            }
        }
        match comptime!(search.program.lanes) {
            BrokerLanes::Plane => sync_cube(),
            BrokerLanes::Serial => (),
        }
    }
}

#[system(threads)]
pub(crate) fn enqueue_discoveries(
    books: Books,
    control: Control,
    input: Config<SearchInput>,
    members: Members,
) {
    let search = MarketSearch::open(books, control, input.value);
    if search.running() {
        ExchangeRequests::new(&search).enqueue(&members);
    }
}

#[system(raw)]
#[access(reads(
    Actor::basic_labor_minutes,
    Actor::basic_output_ticks,
    Actor::cartage_payable,
    Actor::delivery_escrow,
    Actor::demand,
    Actor::enterprise_model,
    Actor::enterprise_status,
    Actor::farm_hectares,
    Actor::first_input,
    Actor::goods_transit,
    Actor::grain_quote,
    Actor::grain_sales,
    Actor::input_ticks,
    Actor::inventory,
    Actor::labor_minutes,
    Actor::occupied_plots,
    Actor::output_ticks,
    Actor::pipeline,
    Actor::price,
    Firm::retail_quote,
    Actor::sales,
    Actor::wage
))]
pub(crate) fn discover_brokers(
    books: Books,
    control: Control,
    input: Config<SearchInput>,
    space: &Partitioning,
) {
    let search = MarketSearch::open(books, control, input.value);
    match comptime!(search.program.stage) {
        SearchStage::Exchange(ExchangeStep::Discover(buyers)) => {
            let active = match comptime!(buyers) {
                SearchBuyers::BrokerRetries => retries(&search.config, &search.tables),
                SearchBuyers::Prepared => discoveries(&search.config, &search.tables),
            };
            for group in active_walk(space, active) {
                for unit in &group {
                    let members = Members::of(space, &unit);
                    if search.running() {
                        ExchangeRequests::new(&search).discover(buyers, &members);
                    }
                }
                sync_cube();
            }
        }
        _ => (),
    }
}
