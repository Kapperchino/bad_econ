use super::*;

#[cube]
fn record_listings(tables: &mut MarketTables, broker: &Broker, local_dirty: u32, count: u32) {
    broker.set(tables, comptime!(BrokerField::LocalDirty), local_dirty);
    broker.set(
        tables,
        comptime!(BrokerField::Listings),
        (1u32 << count) - 1,
    );
}

#[cube]
pub(in crate::simulation::economy::market::search) fn reset(
    input: &mut SearchTiles,
    members: &Members,
) {
    let slot = members.item;
    let config = &input.config;
    let tables = &mut input.tables;
    let firm = config.first_firm + slot;
    if slot < config.brokers {
        tables.commercial_mut().brokers
            [BrokerTable::new(config).row(slot) + comptime!(BrokerField::Active as usize)] = 0u32;
    }
    if slot == 0 {
        for field in comptime!([
            Counter::InitialOrders as usize,
            Counter::SellerRetries as usize,
            Counter::RetryRequests as usize,
            Counter::Retries as usize,
            Counter::Discoveries as usize
        ]) {
            tables.price_table[PriceTable::new(config).base() + field] = 0;
        }
        tables.price_table[PriceTable::new(config).requests()] = 0u32;
        clear_list(config, tables, comptime!(BrokerList::Published));
        clear_list(config, tables, comptime!(BrokerList::SellerRetries));
        tables.price_table[counter(config, comptime!(Counter::MarketGood))] =
            input.parameters.traded_good();
    }
    let good = input.parameters.traded_good();
    if slot < config.first_firm && congestion::household_good(good) {
        let economy = EconomyView::new(&input.state, &input.actors, config);
        congestion::refresh_household(tables, &economy, &input.parameters, slot);
    }
    if firm < config.actors {
        let economy = EconomyView::new(&input.state, &input.actors, config);
        congestion::refresh(tables, &economy, &input.parameters, firm);
        let cells = FirmCells::of(config, firm);
        cells.clear_held(tables);
        cells.set(tables, comptime!(Column::Venue), no_actor());
        cells.set(tables, comptime!(Column::Matched), no_actor());
        cells.set(tables, comptime!(Column::DirectSeller), no_actor());
        cells.set(tables, comptime!(Column::DirectScoreLow), u32::MAX);
        cells.set(tables, comptime!(Column::DirectScoreHigh), u32::MAX);
        cells.set(tables, comptime!(Column::KnownVenue), no_actor());
        cells.set(
            tables,
            comptime!(Column::DiscoveryPlan),
            code_word::<DiscoveryPlan>(DiscoveryPlan::Unset),
        );
        cells.set(tables, comptime!(Column::Shortfall), 0);
        cells.set(
            tables,
            comptime!(Column::Settlement),
            code_word::<BrokerSettlement>(BrokerSettlement::Pending),
        );
        if input.parameters.matching_round == 0 {
            cells.set(tables, comptime!(Column::FailedSeller), NO_ACTOR);
        }
    }
}

#[derive(CubeType)]
struct ListingClasses {
    distributors: u32,
    factories: u32,
    farms: u32,
}

#[cube]
impl ListingClasses {
    fn none() -> ListingClasses {
        ListingClasses {
            distributors: 0u32,
            factories: 0u32,
            farms: 0u32,
        }
    }

    fn publish(
        &mut self,
        tables: &mut MarketTables,
        economy: &EconomyView<'_>,
        book: &RouteBook,
        broker: &Broker,
        good: u32,
        slot: u32,
    ) {
        let mut listing = Listing::stored(tables, book, slot);
        listing.resolve(tables, economy, good);
        listing.publish_terms(tables, broker, slot);
        let seller = listing.seller;
        let output = economy.actors.kind(seller).bits();
        self.distributors |= u32::cast_from(pricing::distributor(&economy.ledger, seller)) << slot;
        self.factories |=
            u32::cast_from(output > 0 && !pricing::merchant(&economy.ledger, seller)) << slot;
        if good == good_word(Good::Grain) {
            self.farms |= u32::cast_from(
                farming::FarmSite::new(seller, output).sells_direct(&economy.ledger),
            ) << slot;
        }
    }

    fn across_plane(&self) -> ListingClasses {
        ListingClasses {
            distributors: plane_sum(self.distributors),
            factories: plane_sum(self.factories),
            farms: plane_sum(self.farms),
        }
    }

    fn eligible(&self, all: u32) -> u32 {
        all | (self.distributors << code_word::<ListingClass>(ListingClass::Distributors))
            | ((self.distributors | self.factories)
                << code_word::<ListingClass>(ListingClass::Factories))
            | ((self.distributors | self.farms) << code_word::<ListingClass>(ListingClass::Farms))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::simulation::economy::market::search) enum Propagation {
    First,
    Second,
    Third,
}

impl Propagation {
    const fn upstream(self) -> BrokerField {
        match self {
            Self::First => BrokerField::LocalDirty,
            Self::Second => BrokerField::FirstDirty,
            Self::Third => BrokerField::SecondDirty,
        }
    }

    const fn downstream(self) -> BrokerField {
        match self {
            Self::First => BrokerField::FirstDirty,
            Self::Second | Self::Third => BrokerField::SecondDirty,
        }
    }

    const fn output(self) -> u32 {
        match self {
            Self::First => 3 * DIRECT_LISTINGS as u32,
            Self::Second => LISTINGS as u32,
            Self::Third => DIRECT_LISTINGS as u32,
        }
    }

    const fn sources(self) -> u32 {
        match self {
            Self::First => DIRECT_LISTINGS as u32,
            Self::Second | Self::Third => LISTINGS as u32,
        }
    }

    const fn skipped(self) -> u32 {
        match self {
            Self::First => 0,
            Self::Second => 2 * DIRECT_LISTINGS as u32,
            Self::Third => DIRECT_LISTINGS as u32,
        }
    }
}

#[cube]
fn source_listing(member: u32, #[comptime] pass: Propagation) -> u32 {
    match comptime!(pass) {
        Propagation::First => member,
        _ => {
            member
                + select(
                    member >= comptime!(DIRECT_LISTINGS as u32),
                    comptime!(pass.skipped()),
                    0,
                )
        }
    }
}

#[derive(CubeType)]
struct DeskInputs {
    settled: u32,
    minutes: u32,
    output: u32,
    capacity: u32,
}

#[cube]
impl DeskInputs {
    fn load(tables: &MarketTables, ledger: &Ledger<'_>, broker: u32) -> Self {
        let config = ledger.config;
        DeskInputs {
            settled: tables.commercial().portfolios
                [relationships::portfolio(config, broker) + comptime!(SETTLED_ORDERS)],
            minutes: ledger.number(Field::BasicLaborMinutes, broker),
            output: ledger.number(Field::BasicOutputTicks, broker),
            capacity: minimum(capacity(ledger, broker), ticks(u32::MAX - 1, 0)).extract(LOW_WORD),
        }
    }

    fn labor(&self) -> BrokerLabor {
        BrokerLabor {
            capacity: self.capacity,
            prior_orders: self.settled,
            minutes: max(self.minutes, 1),
            output: self.output,
        }
    }

    fn record(&self, tables: &mut MarketTables, broker: &Broker) {
        broker.set(tables, comptime!(BrokerField::SettledBefore), self.settled);
        broker.set(tables, comptime!(BrokerField::PriorOrders), self.settled);
        broker.set(tables, comptime!(BrokerField::LaborMinutes), self.minutes);
        broker.set(tables, comptime!(BrokerField::Output), self.output);
        broker.set(tables, comptime!(BrokerField::Capacity), self.capacity);
    }
}

#[derive(CubeType)]
struct ListingTerms {
    broker: u32,
    good: u32,
    rate: u32,
    spare: Ticks,
    own: index::Supply,
    margin: u32,
    labor: BrokerLabor,
}

#[cube]
impl ListingTerms {
    fn new(
        tables: &MarketTables,
        economy: &EconomyView<'_>,
        broker: u32,
        good: u32,
        spare: Ticks,
        labor: BrokerLabor,
    ) -> Self {
        let config = economy.ledger.config;
        let rate = relationships::commission_rate(config, tables, broker);
        let own = congestion::supply(tables, economy, broker, good);
        let cost = economy.ledger.number_at(
            pricing::cost_field(config, economy.actors.kind(broker).bits(), good),
            broker,
        );
        let basis = select(cost > 0, cost, tables.opening_price(good - 1));
        let margin = own.quote - min(own.quote, basis);
        ListingTerms {
            broker,
            good,
            rate,
            spare,
            own,
            margin,
            labor,
        }
    }

    fn words(&self, economy: &EconomyView<'_>, day: u32, quoted: u32) -> Array<u32> {
        let config = economy.ledger.config;
        let mut values = Array::<u32>::new(comptime!(BrokerTerms::WORDS));
        values[comptime!(BrokerTerms::QUOTED)] = quoted;
        values[comptime!(BrokerTerms::MARGIN)] = self.margin;
        values[comptime!(BrokerTerms::STOCK)] = self.own.available.extract(LOW_WORD);
        values[comptime!(BrokerTerms::STOCK + 1)] = self.own.available.extract(HIGH_WORD);
        values[comptime!(BrokerTerms::RATE)] = self.rate;
        values[comptime!(BrokerTerms::ADMINISTRATION)] =
            self.labor.administration(self.labor.prior_orders, 1) as u32;
        values[comptime!(BrokerTerms::X)] = economy.actors.x(self.broker);
        values[comptime!(BrokerTerms::Y)] = economy.actors.y(self.broker);
        values[comptime!(BrokerTerms::FREIGHT_EPOCH)] =
            select(config.railway.has_routes(), day + 1, 0);
        values[comptime!(BrokerTerms::SHIPMENT_SPEED)] = config.shipment_speed;
        values
    }

    fn accepts(&self, config: &EconomyConfig, supply: &index::Supply) -> bool {
        let volume = minimum(self.spare, supply.available);
        let revenue = commission(supply.quote, volume, self.rate);
        supply.offered
            && self
                .labor
                .serves(config, self.own.available, self.margin, volume, revenue)
    }

    fn forward(
        &self,
        tables: &MarketTables,
        economy: &EconomyView<'_>,
        direct: &Array<u32>,
        listing: &mut Listing,
        relation: &Relationship,
    ) -> LaneOffer {
        let config = economy.ledger.config;
        let mut accepted = false;
        let mut rank = 0u64;
        if listing.forwardable(config, self.broker) {
            listing.resolve(tables, economy, self.good);
            let duplicate = listed(direct, listing.seller);
            let volume = minimum(listing.stock, self.spare);
            let gross = commission(listing.ask, volume, self.rate);
            let income = net_of_referral(gross);
            if !duplicate
                && self
                    .labor
                    .serves(config, self.own.available, self.margin, volume, income)
            {
                listing.forward(relation.peer, relation.volume);
                rank = listing.forwarding_cost(tables, economy, self.broker, self.spare, income);
                accepted = true;
            }
        }
        LaneOffer { accepted, rank }
    }

    fn direct(
        &self,
        tables: &MarketTables,
        economy: &EconomyView<'_>,
        day: u32,
        suppliers: u32,
        slot: u32,
    ) -> DirectCandidate {
        let config = economy.ledger.config;
        let mut eligible = false;
        let mut listing = Listing::direct(no_actor(), 0, zero(), 0);
        if (suppliers >> slot) & 1 != 0 {
            let relationship = Relationship::at(config, tables, self.broker, day, slot, self.good);
            let seller = relationship.peer;
            if relationship.code == self.good
                && (seller < config.first_firm || operating(&economy.ledger, seller))
            {
                let supply = congestion::supply(tables, economy, seller, self.good);
                eligible = self.accepts(config, &supply);
                listing.seller = seller;
                listing.ask = supply.quote;
                listing.stock = supply.available;
                listing.proven = proven_volume(
                    config,
                    tables,
                    self.broker,
                    seller,
                    self.good,
                    day,
                    relationship.volume,
                );
            }
        }
        DirectCandidate { eligible, listing }
    }
}

#[derive(CubeType)]
struct DirectCandidate {
    eligible: bool,
    listing: Listing,
}

#[cube]
fn listed(direct: &Array<u32>, seller: u32) -> bool {
    let mut duplicate = false;
    for prior in 0..comptime!(DIRECT_LISTINGS) {
        duplicate |= direct[prior] == seller;
    }
    duplicate
}

#[cube]
fn forwarding_partner(
    config: &EconomyConfig,
    tables: &MarketTables,
    relation: &Relationship,
    code: u32,
) -> bool {
    relation.code == code
        && relation.peer >= config.first_firm
        && relation.peer < config.actors
        && Broker::of(config, tables, relation.peer).slot < config.brokers
}

#[derive(CubeType)]
struct LaneOffer {
    accepted: bool,
    rank: u64,
}

#[cube]
impl LaneOffer {
    fn shuffled_rank(&self, source: u32) -> u64 {
        (u64::cast_from(plane_shuffle((self.rank >> 32) as u32, source)) << 32)
            | u64::cast_from(plane_shuffle(self.rank as u32, source))
    }
}

#[derive(CubeType)]
struct ForwardedListing {
    listing: Listing,
    offer: LaneOffer,
}

#[derive(CubeType)]
struct Forwarding {
    terms: ListingTerms,
    direct: Array<u32>,
    partners: u32,
    day: u32,
}

#[cube]
impl Forwarding {
    fn candidates(&self, #[comptime] pass: Propagation) -> u32 {
        self.partners.count_ones() * comptime!(pass.sources())
    }

    fn candidate(
        &self,
        tables: &MarketTables,
        economy: &EconomyView<'_>,
        candidate: u32,
        #[comptime] pass: Propagation,
    ) -> ForwardedListing {
        let config = economy.ledger.config;
        let broker = self.terms.broker;
        let good = self.terms.good;
        let sources = comptime!(pass.sources());
        let mut listing = Listing::route(NO_ACTOR, Referral::direct(), 0);
        let mut accepted = false;
        let mut rank = 0u64;
        if candidate < self.candidates(comptime!(pass)) {
            let mut remaining = self.partners;
            for _ in 0..candidate / sources {
                remaining &= remaining - 1;
            }
            let relation = Relationship::at(
                config,
                tables,
                broker,
                self.day,
                remaining.trailing_zeros(),
                good,
            );
            let code = relationships::code(good, comptime!(Connection::Broker));
            if forwarding_partner(config, tables, &relation, code) {
                let source = RouteBook::new(config, tables, relation.peer, good);
                let stored = Listing::stored(
                    tables,
                    &source,
                    source_listing(candidate % sources, comptime!(pass)),
                );
                listing.adopt_route(&stored);
                let offer =
                    self.terms
                        .forward(tables, economy, &self.direct, &mut listing, &relation);
                accepted = offer.accepted;
                rank = offer.rank;
            }
        }
        ForwardedListing {
            listing,
            offer: LaneOffer { accepted, rank },
        }
    }
}

#[derive(CubeType)]
struct LaneListings {
    sellers: Array<u32>,
    firsts: Array<u32>,
    seconds: Array<u32>,
    thirds: Array<u32>,
    provens: Array<u32>,
    ranks: Array<u64>,
    count: u32,
}

#[cube]
impl LaneListings {
    fn new() -> Self {
        LaneListings {
            sellers: Array::<u32>::new(comptime!(DIRECT_LISTINGS)),
            firsts: Array::<u32>::new(comptime!(DIRECT_LISTINGS)),
            seconds: Array::<u32>::new(comptime!(DIRECT_LISTINGS)),
            thirds: Array::<u32>::new(comptime!(DIRECT_LISTINGS)),
            provens: Array::<u32>::new(comptime!(DIRECT_LISTINGS)),
            ranks: Array::<u64>::new(comptime!(DIRECT_LISTINGS)),
            count: 0u32,
        }
    }

    fn route(&self, slot: u32, proven: u32) -> Listing {
        Listing::route(
            self.sellers[slot as usize],
            Referral {
                first: self.firsts[slot as usize],
                second: self.seconds[slot as usize],
                third: self.thirds[slot as usize],
            },
            proven,
        )
    }

    fn compete(&mut self, listing: &Listing, cost: u64) {
        let count = self.count;
        let mut worst = 0u32;
        let mut same = u32::new(comptime!(DIRECT_LISTINGS as i64));
        for prior in 0..count {
            let previous = self.route(prior, 0);
            if previous.seller == listing.seller {
                same = prior;
            }
            let weakest = self.route(worst, 0);
            if weakest.precedes(
                self.ranks[worst as usize],
                &previous,
                self.ranks[prior as usize],
            ) {
                worst = prior;
            }
        }
        let limit = comptime!(DIRECT_LISTINGS as u32);
        let dest = select(same < limit, same, select(count < limit, count, worst));
        let mut replace = dest == count;
        if dest < count {
            let previous = self.route(dest, 0);
            replace = listing.precedes(cost, &previous, self.ranks[dest as usize]);
        }
        if replace {
            self.hold(dest, listing, cost);
        }
    }

    fn hold(&mut self, slot: u32, listing: &Listing, rank: u64) {
        self.sellers[slot as usize] = listing.seller;
        self.firsts[slot as usize] = listing.referral.first;
        self.seconds[slot as usize] = listing.referral.second;
        self.thirds[slot as usize] = listing.referral.third;
        self.provens[slot as usize] = listing.proven;
        self.ranks[slot as usize] = rank;
        self.count += u32::cast_from(slot == self.count);
    }

    fn store(&self, tables: &mut MarketTables, book: &RouteBook, output: u32, slot: u32) {
        self.route(slot, self.provens[slot as usize])
            .store(tables, book, output + slot);
    }
}

#[derive(CubeType)]
struct Partners {
    actor: u32,
    good: u32,
    day: u32,
    mask: u32,
}

#[cube]
impl Partners {
    fn of(tables: &MarketTables, cells: &FirmCells, actor: u32, good: u32, day: u32) -> Partners {
        Partners {
            actor,
            good,
            day,
            mask: cells.topology(
                tables,
                relationships::code(good, comptime!(Connection::Broker)),
            ),
        }
    }

    fn track(
        &self,
        config: &EconomyConfig,
        tables: &mut MarketTables,
        book: &RouteBook,
        slot: u32,
    ) -> bool {
        let member = (self.mask & ((1u32 << slot) - 1)).count_ones();
        let mut changed = false;
        if (self.mask >> slot) & 1 != 0 && member < comptime!(PARTNER_CAP as u32) {
            let relation = Relationship::at(config, tables, self.actor, self.day, slot, self.good);
            let code = relationships::code(self.good, comptime!(Connection::Broker));
            changed = book.track_partner(tables, member as usize, &relation, code);
        }
        changed
    }
}

#[cube]
pub(in crate::simulation::economy::market::search) fn list(
    input: &mut SearchTiles,
    members: &Members,
) {
    let config = &input.config;
    let tables = &mut input.tables;
    let slot = members.item;
    if slot < config.brokers {
        let broker = Broker::at(config, tables, slot);
        let actor = broker.actor;
        refresh_topology(config, tables, actor);
        for field in 0..comptime!(BrokerField::COUNT) {
            tables.commercial_mut().brokers[broker.row + field] = 0;
        }
        if input.parameters.matching_round == 0 {
            for zone in 0..comptime!(CUSTOMER_ZONES) {
                broker.clear_customers(tables, zone);
            }
        }
        let good = input.parameters.traded_good();
        let day = input.parameters.day;
        let cells = FirmCells::of(config, actor);
        let book = RouteBook::of(config, &broker, good);
        let cold = book.track(tables, comptime!(RouteFields::OWNER), actor + 1);
        let mut dirty = cold;
        let mut count = 0u32;
        let mut quoted_units = 0u32;
        let economy = EconomyView::new(&input.state, &input.actors, config);
        let ledger = &economy.ledger;
        if pricing::distributor(ledger, actor) && operating(ledger, actor) {
            let desk = DeskInputs::load(tables, ledger, actor);
            desk.record(tables, &broker);
            let labor = desk.labor();
            let quoted = labor.quote(config, tables, actor, day, desk.capacity);
            broker.set(tables, comptime!(BrokerField::QuotedUnits), quoted);
            quoted_units = quoted;
            let spare = ticks(quoted, 0);
            if !equal(spare, zero()) {
                let terms = ListingTerms::new(tables, &economy, actor, good, spare, labor);
                let words = terms.words(&economy, day, quoted);
                for i in 0..comptime!(BrokerTerms::WORDS) {
                    let modified = book.track(tables, comptime!(RouteFields::TERMS) + i, words[i]);
                    dirty |= modified;
                }
                let mask = cells.topology(tables, good);
                let mut suppliers = SetBits::new(mask);
                while suppliers.any() {
                    let candidate = terms.direct(tables, &economy, day, mask, suppliers.next());
                    if candidate.eligible && count < comptime!(DIRECT_LISTINGS as u32) {
                        let changed = candidate.listing.changed(tables, &economy, &book, count);
                        let stale = cold || changed;
                        if stale {
                            candidate.listing.store(tables, &book, count);
                        }
                        dirty |= stale;
                        count += 1;
                    }
                }
            }
        }
        for slot in count..comptime!(DIRECT_LISTINGS as u32) {
            let removed = book.track_vacancy(tables, slot);
            dirty |= removed;
        }
        let toggled = book.track(
            tables,
            comptime!(RouteFields::ENABLED),
            u32::cast_from(quoted_units > 0),
        );
        dirty |= toggled;
        let partners = Partners::of(tables, &cells, actor, good, day);
        let mut partner_slots = SetBits::new(partners.mask);
        while partner_slots.any() {
            let changed = partners.track(config, tables, &book, partner_slots.next());
            dirty |= changed;
        }
        let linked = min(partners.mask.count_ones(), comptime!(PARTNER_CAP as u32));
        dirty |= partners.mask.count_ones() > comptime!(PARTNER_CAP as u32);
        for member in linked..comptime!(PARTNER_CAP as u32) {
            let removed = book.track_partner_vacancy(tables, member as usize);
            dirty |= removed;
        }
        record_listings(tables, &broker, u32::cast_from(dirty), count);
    }
}

#[cube]
pub(in crate::simulation::economy::market::search) fn list_plane(
    input: &mut SearchTiles,
    members: &Members,
) {
    let config = &input.config;
    let tables = &mut input.tables;
    let slot = members.item / comptime!(PORTFOLIO_SLOTS as u32);
    let lane = UNIT_POS_PLANE;
    if slot < config.brokers {
        let broker = Broker::at(config, tables, slot);
        let actor = broker.actor;
        if lane == 0 {
            refresh_topology(config, tables, actor);
        }
        if lane < comptime!(BrokerField::COUNT as u32) {
            tables.commercial_mut().brokers[broker.row + lane as usize] = 0u32;
        }
        if input.parameters.matching_round == 0 && lane < comptime!(CUSTOMER_ZONES as u32) {
            broker.clear_customers(tables, lane as usize);
        }
        sync_plane_storage();
        let good = input.parameters.traded_good();
        let day = input.parameters.day;
        let cells = FirmCells::of(config, actor);
        let book = RouteBook::of(config, &broker, good);
        let mut first = false;
        if lane == 0 {
            first = book.track(tables, comptime!(RouteFields::OWNER), actor + 1);
        }
        let cold = plane_any(first);
        let mut dirty = cold;
        let mut count = 0u32;
        let mut quoted_units = 0u32;
        let economy = EconomyView::new(&input.state, &input.actors, config);
        let ledger = &economy.ledger;
        if pricing::distributor(ledger, actor) && operating(ledger, actor) {
            let desk = DeskInputs::load(tables, ledger, actor);
            if lane == 0 {
                desk.record(tables, &broker);
            }
            let labor = desk.labor();
            let quoted = labor.quote(config, tables, actor, day, desk.capacity);
            if lane == 0 {
                broker.set(tables, comptime!(BrokerField::QuotedUnits), quoted);
            }
            quoted_units = quoted;
            let spare = ticks(quoted, 0);
            if !equal(spare, zero()) {
                let terms = ListingTerms::new(tables, &economy, actor, good, spare, labor);
                let words = terms.words(&economy, day, quoted);
                if lane < comptime!(BrokerTerms::WORDS as u32) {
                    let modified = book.track(
                        tables,
                        comptime!(RouteFields::TERMS) + lane as usize,
                        words[lane as usize],
                    );
                    dirty |= modified;
                }
                let mask = cells.topology(tables, good);
                let candidate = terms.direct(tables, &economy, day, mask, lane);
                let rank = plane_exclusive_sum(u32::cast_from(candidate.eligible));
                count = min(
                    plane_sum(u32::cast_from(candidate.eligible)),
                    comptime!(DIRECT_LISTINGS as u32),
                );
                if candidate.eligible && rank < comptime!(DIRECT_LISTINGS as u32) {
                    let changed = candidate.listing.changed(tables, &economy, &book, rank);
                    let stale = cold || changed;
                    if stale {
                        candidate.listing.store(tables, &book, rank);
                    }
                    dirty |= stale;
                }
            }
        }
        if lane >= count && lane < comptime!(DIRECT_LISTINGS as u32) {
            let removed = book.track_vacancy(tables, lane);
            dirty |= removed;
        }
        if lane == 0 {
            let toggled = book.track(
                tables,
                comptime!(RouteFields::ENABLED),
                u32::cast_from(quoted_units > 0),
            );
            dirty |= toggled;
        }
        let partners = Partners::of(tables, &cells, actor, good, day);
        let changed = partners.track(config, tables, &book, lane);
        dirty |= changed;
        let linked = min(partners.mask.count_ones(), comptime!(PARTNER_CAP as u32));
        dirty |= partners.mask.count_ones() > comptime!(PARTNER_CAP as u32);
        if lane >= linked && lane < comptime!(PARTNER_CAP as u32) {
            let removed = book.track_partner_vacancy(tables, lane as usize);
            dirty |= removed;
        }
        let rebuilt = plane_any(dirty);
        if lane == 0 {
            record_listings(tables, &broker, u32::cast_from(rebuilt), count);
        }
    }
}

#[cube]
fn publish_listings(tables: &mut MarketTables, broker: &Broker, published: u32) -> u32 {
    let listings = broker.get(tables, comptime!(BrokerField::Listings)) | published;
    broker.set(tables, comptime!(BrokerField::Listings), listings);
    listings
}

#[derive(CubeType)]
struct ShareDesk {
    broker: Broker,
    good: u32,
    partners: u32,
    available: u32,
    book: RouteBook,
}

#[cube]
impl ShareDesk {
    fn at(config: &EconomyConfig, tables: &MarketTables, slot: u32, good: u32) -> ShareDesk {
        let broker = Broker::at(config, tables, slot);
        let partners = FirmCells::of(config, broker.actor).topology(
            tables,
            relationships::code(good, comptime!(Connection::Broker)),
        );
        let available = broker.get(tables, comptime!(BrokerField::QuotedUnits));
        let book = RouteBook::of(config, &broker, good);
        ShareDesk {
            broker,
            good,
            partners,
            available,
            book,
        }
    }

    fn forwards(&self) -> bool {
        self.partners != 0 && self.available > 0
    }

    fn forwarding(&self, tables: &MarketTables, economy: &EconomyView<'_>, day: u32) -> Forwarding {
        let labor = BrokerLabor::load(tables, &self.broker);
        let terms = ListingTerms::new(
            tables,
            economy,
            self.broker.actor,
            self.good,
            ticks(self.available, 0),
            labor,
        );
        let direct = self.book.sellers(tables);
        Forwarding {
            terms,
            direct,
            partners: self.partners,
            day,
        }
    }
}

#[cube]
pub(in crate::simulation::economy::market::search) fn share(
    input: &mut SearchTiles,
    #[comptime] pass: Propagation,
    members: &Members,
) {
    let config = &input.config;
    let tables = &mut input.tables;
    if members.item < config.brokers {
        let desk = ShareDesk::at(config, tables, members.item, input.parameters.traded_good());
        let broker = &desk.broker;
        let book = &desk.book;
        let economy = EconomyView::new(&input.state, &input.actors, config);
        let mut dirty = broker.get(tables, comptime!(BrokerField::LocalDirty)) != 0;
        if comptime!(pass == Propagation::First)
            && input.parameters.matching_round == 0
            && desk.forwards()
        {
            for zone in 0..comptime!(CUSTOMER_ZONES) {
                let modified =
                    book.track_zone(config, tables, &economy, broker.customers(zone), zone);
                dirty |= modified;
            }
        }
        if comptime!(pass != Propagation::First) {
            dirty |= broker.get(tables, comptime!(BrokerField::FirstDirty)) != 0;
        }
        for partner in 0..PARTNER_CAP {
            let upstream = book.upstream_dirty(config, tables, partner, comptime!(pass.upstream()));
            dirty |= upstream;
        }
        if comptime!(pass != Propagation::Third) {
            broker.set(tables, comptime!(pass.downstream()), u32::cast_from(dirty));
        }
        let output = comptime!(pass.output());
        if dirty {
            for i in 0..comptime!(DIRECT_LISTINGS as u32) {
                book.vacate(tables, output + i);
            }
            if comptime!(pass == Propagation::Third) {
                book.publish(tables, 0);
            }
        }
        if desk.forwards() && dirty {
            let forwarding = desk.forwarding(tables, &economy, input.parameters.day);
            let mut held = LaneListings::new();
            for candidate in 0..forwarding.candidates(comptime!(pass)) {
                let forwarded = forwarding.candidate(tables, &economy, candidate, comptime!(pass));
                if forwarded.offer.accepted {
                    held.compete(&forwarded.listing, forwarded.offer.rank);
                }
            }
            for slot in 0..held.count {
                held.store(tables, book, output, slot);
            }
            if comptime!(pass == Propagation::Third) {
                book.publish(tables, ((1u32 << held.count) - 1) << output);
            }
        }
        if comptime!(pass == Propagation::Third) {
            let published = book.published(tables);
            let all = publish_listings(tables, broker, published);
            broker.set(
                tables,
                comptime!(BrokerField::Active),
                u32::cast_from(all != 0),
            );
            let mut listings = SetBits::new(all);
            let mut classes = ListingClasses::none();
            while listings.any() {
                classes.publish(tables, &economy, book, broker, desk.good, listings.next());
            }
            broker.set(
                tables,
                comptime!(BrokerField::EligibleListings),
                classes.eligible(all),
            );
        }
    }
}

#[cube]
pub(in crate::simulation::economy::market::search) fn share_plane(
    input: &mut SearchTiles,
    #[comptime] pass: Propagation,
    members: &Members,
) {
    let config = &input.config;
    let tables = &mut input.tables;
    let index = members.item / comptime!(PORTFOLIO_SLOTS as u32);
    let lane = UNIT_POS_PLANE;
    if index < config.brokers {
        let desk = ShareDesk::at(config, tables, index, input.parameters.traded_good());
        let broker = &desk.broker;
        let book = &desk.book;
        let economy = EconomyView::new(&input.state, &input.actors, config);
        let mut dirty = broker.get(tables, comptime!(BrokerField::LocalDirty)) != 0;
        if comptime!(pass == Propagation::First)
            && input.parameters.matching_round == 0
            && desk.forwards()
            && lane < comptime!(CUSTOMER_ZONES as u32)
        {
            let zone = lane as usize;
            let modified = book.track_zone(config, tables, &economy, broker.customers(zone), zone);
            dirty |= modified;
        }
        if comptime!(pass != Propagation::First) {
            dirty |= broker.get(tables, comptime!(BrokerField::FirstDirty)) != 0;
        }
        if lane < comptime!(PARTNER_CAP as u32) {
            let upstream =
                book.upstream_dirty(config, tables, lane as usize, comptime!(pass.upstream()));
            dirty |= upstream;
        }
        let dirty = plane_any(dirty);
        if comptime!(pass != Propagation::Third) && lane == 0 {
            broker.set(tables, comptime!(pass.downstream()), u32::cast_from(dirty));
        }
        let output = comptime!(pass.output());
        if dirty {
            if lane < comptime!(DIRECT_LISTINGS as u32) {
                book.vacate(tables, output + lane);
            }
            if comptime!(pass == Propagation::Third) && lane == 0 {
                book.publish(tables, 0);
            }
        }
        if desk.forwards() && dirty {
            let forwarding = desk.forwarding(tables, &economy, input.parameters.day);
            let mut held = LaneListings::new();
            let total = forwarding.candidates(comptime!(pass));
            let mut batch = 0u32;
            while batch < total {
                let forwarded =
                    forwarding.candidate(tables, &economy, batch + lane, comptime!(pass));
                let flags = u32::cast_from(forwarded.offer.accepted);
                for source in 0..comptime!(PORTFOLIO_SLOTS as u32) {
                    if plane_shuffle(flags, source) != 0 {
                        held.compete(
                            &forwarded.listing.shuffled(source),
                            forwarded.offer.shuffled_rank(source),
                        );
                    }
                }
                batch += comptime!(PORTFOLIO_SLOTS as u32);
            }
            if lane < held.count {
                held.store(tables, book, output, lane);
            }
            if comptime!(pass == Propagation::Third) && lane == 0 {
                book.publish(tables, ((1u32 << held.count) - 1) << output);
            }
        }
        if comptime!(pass == Propagation::Third) {
            let mut all = 0u32;
            if lane == 0 {
                let published = book.published(tables);
                all = publish_listings(tables, broker, published);
                broker.set(
                    tables,
                    comptime!(BrokerField::Active),
                    u32::cast_from(all != 0),
                );
            }
            let all = plane_broadcast(all, 0u32);
            sync_plane_storage();
            let mut classes = ListingClasses::none();
            if (all >> lane) & 1 != 0 {
                classes.publish(tables, &economy, book, broker, desk.good, lane);
            }
            let totals = classes.across_plane();
            if lane == 0 {
                broker.set(
                    tables,
                    comptime!(BrokerField::EligibleListings),
                    totals.eligible(all),
                );
            }
        }
    }
}
