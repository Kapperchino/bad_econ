use super::*;

#[derive(CubeType)]
pub(super) struct RouteBook {
    pub(super) start: usize,
    pub(super) stride: usize,
}

#[cube]
impl RouteBook {
    pub(super) fn new(
        config: &EconomyConfig,
        tables: &MarketTables,
        broker: u32,
        good: u32,
    ) -> Self {
        let table = BrokerTable::new(config);
        let start = table.route_book(broker_slot(config, tables, broker), good);
        RouteBook {
            start,
            stride: config.brokers as usize,
        }
    }

    pub(super) fn at(&self, field: usize) -> usize {
        self.start + self.stride * field
    }

    pub(super) fn track(&self, tables: &mut MarketTables, field: usize, value: u32) -> bool {
        changed(tables, self.at(field), value)
    }

    pub(super) fn track_zone(
        &self,
        config: &EconomyConfig,
        tables: &mut MarketTables,
        economy: &EconomyView<'_>,
        from: usize,
        zone: usize,
    ) -> bool {
        let to = comptime!(RouteFields::ZONES) + zone * comptime!(ZoneDependency::WORDS);
        let buyer = tables.commercial().brokers[from + comptime!(CustomerZone::BUYER)];
        let mut zone_changed = false;
        for j in 0..CustomerZone::WORDS {
            let value = tables.commercial().brokers[from + j];
            let modified = self.track(tables, to + j, value);
            zone_changed |= modified;
        }
        if buyer < config.actors {
            let x = self.track(
                tables,
                to + comptime!(ZoneDependency::X),
                economy.actors.x(buyer),
            );
            let y = self.track(
                tables,
                to + comptime!(ZoneDependency::Y),
                economy.actors.y(buyer),
            );
            let model = self.track(
                tables,
                to + comptime!(ZoneDependency::MODEL),
                economy.ledger.number(Field::EnterpriseModel, buyer),
            );
            zone_changed |= x || y || model;
        }
        zone_changed
    }

    fn track_site(
        &self,
        tables: &mut MarketTables,
        economy: &EconomyView<'_>,
        slot: u32,
        seller: u32,
        ask: u32,
        stock: Ticks,
    ) -> bool {
        let site = comptime!(RouteFields::SITES) + comptime!(SiteDependency::WORDS) * slot as usize;
        let mut attributes = Array::<u32>::new(comptime!(SiteDependency::WORDS));
        attributes[comptime!(SiteDependency::X)] = economy.actors.x(seller);
        attributes[comptime!(SiteDependency::Y)] = economy.actors.y(seller);
        attributes[comptime!(SiteDependency::ASK)] = ask;
        attributes[comptime!(SiteDependency::STOCK)] = stock.extract(LOW_WORD);
        attributes[comptime!(SiteDependency::STOCK + 1)] = stock.extract(HIGH_WORD);
        attributes[comptime!(SiteDependency::MODEL)] =
            economy.ledger.number(Field::EnterpriseModel, seller);
        let mut terms_changed = false;
        for i in 0..comptime!(SiteDependency::WORDS) {
            let modified = self.track(tables, site + i, attributes[i]);
            terms_changed |= modified;
        }
        terms_changed
    }

    pub(super) fn track_vacancy(&self, tables: &mut MarketTables, slot: u32) -> bool {
        self.track(tables, slot as usize * comptime!(Route::WORDS), NO_ACTOR)
    }

    pub(super) fn track_partner_vacancy(&self, tables: &mut MarketTables, partner: usize) -> bool {
        self.track(
            tables,
            comptime!(RouteFields::PARTNERS) + partner * comptime!(PartnerDependency::WORDS),
            0,
        )
    }

    pub(super) fn upstream_dirty(
        &self,
        config: &EconomyConfig,
        tables: &MarketTables,
        partner: usize,
        #[comptime] field: BrokerField,
    ) -> bool {
        let member = tables.commercial().brokers[self
            .at(comptime!(RouteFields::PARTNERS) + comptime!(PartnerDependency::WORDS) * partner)];
        let mut dirty = false;
        if member > config.first_firm
            && member <= config.actors
            && broker_slot(config, tables, member - 1) < config.brokers
        {
            dirty = broker_value(config, tables, member - 1, field) != 0;
        }
        dirty
    }

    pub(super) fn sellers(&self, tables: &MarketTables) -> Array<u32> {
        let mut sellers = Array::<u32>::new(comptime!(DIRECT_LISTINGS));
        for prior in 0..comptime!(DIRECT_LISTINGS) {
            sellers[prior] = tables.commercial().brokers[self.at(prior * comptime!(Route::WORDS))];
        }
        sellers
    }

    pub(super) fn track_partner_slot(
        &self,
        config: &EconomyConfig,
        tables: &mut MarketTables,
        broker: u32,
        good: u32,
        day: u32,
        partners: u32,
        slot: u32,
    ) -> bool {
        let member = (partners & ((1u32 << slot) - 1)).count_ones();
        let mut changed = false;
        if (partners >> slot) & 1 != 0 && member < comptime!(PARTNER_CAP as u32) {
            let relation = Relationship::at(config, tables, broker, day, slot, good);
            let code = relationships::code(good, comptime!(Connection::Broker));
            changed = self.track_partner(tables, member as usize, &relation, code);
        }
        changed
    }

    pub(super) fn vacate(&self, tables: &mut MarketTables, slot: u32) {
        tables.commercial_mut().brokers[self.at(slot as usize * comptime!(Route::WORDS))] =
            NO_ACTOR;
    }

    pub(super) fn publish(&self, tables: &mut MarketTables, published: u32) {
        tables.commercial_mut().brokers[self.at(comptime!(RouteFields::PUBLISHED))] = published;
    }

    pub(super) fn published(&self, tables: &MarketTables) -> u32 {
        tables.commercial().brokers[self.at(comptime!(RouteFields::PUBLISHED))]
    }

    fn track_partner(
        &self,
        tables: &mut MarketTables,
        partner: usize,
        relation: &Relationship,
        code: u32,
    ) -> bool {
        let record =
            comptime!(RouteFields::PARTNERS) + partner * comptime!(PartnerDependency::WORDS);
        let peer = self.track(
            tables,
            record,
            select(relation.code == code, relation.peer + 1, 0),
        );
        let low = self.track(
            tables,
            record + comptime!(PartnerDependency::VOLUME),
            relation.volume.extract(LOW_WORD),
        );
        let high = self.track(
            tables,
            record + comptime!(PartnerDependency::VOLUME + 1),
            relation.volume.extract(HIGH_WORD),
        );
        peer || low || high
    }
}

#[cube]
fn changed(tables: &mut MarketTables, at: usize, value: u32) -> bool {
    let differs = tables.commercial().brokers[at] != value;
    if differs {
        tables.commercial_mut().brokers[at] = value;
    }
    differs
}

#[cube]
pub(super) fn recent_volume(
    config: &EconomyConfig,
    tables: &MarketTables,
    buyer: u32,
    seller: u32,
    good: u32,
    day: u32,
    volume: Ticks,
) -> Ticks {
    ratio_fixed(
        volume,
        relationships::fulfillment_age(config, tables, buyer, seller, good, day),
        comptime!(crate::domain::commerce::RECOVERY_DAYS),
    )
    .value
}

#[cube]
pub(super) fn proven_volume(
    config: &EconomyConfig,
    tables: &MarketTables,
    broker: u32,
    seller: u32,
    good: u32,
    day: u32,
    volume: Ticks,
) -> u32 {
    min(
        native(congestion::expected(
            recent_volume(config, tables, broker, seller, good, day, volume),
            congestion::risk(config, tables, broker, seller),
        )),
        u64::cast_from(u32::MAX),
    ) as u32
}

#[derive(CubeType)]
pub(super) struct Listing {
    pub(super) seller: u32,
    pub(super) referral: Referral,
    pub(super) ask: u32,
    pub(super) stock: Ticks,
    pub(super) proven: u32,
}

#[cube]
impl Listing {
    pub(super) fn stored(tables: &MarketTables, book: &RouteBook, slot: u32) -> Self {
        let start = slot as usize * comptime!(Route::WORDS);
        let routes = &tables.commercial().brokers;
        Listing {
            seller: routes[book.at(start)],
            referral: Referral {
                first: routes[book.at(start + comptime!(Route::REFERRAL))],
                second: routes[book.at(start + comptime!(Route::REFERRAL + 1))],
                third: routes[book.at(start + comptime!(Route::REFERRAL + 2))],
            },
            ask: 0,
            proven: routes[book.at(start + comptime!(Route::PROVEN))],
            stock: zero(),
        }
    }

    pub(super) fn store(&self, tables: &mut MarketTables, book: &RouteBook, slot: u32) {
        let start = slot as usize * comptime!(Route::WORDS);
        let routes = &mut tables.commercial_mut().brokers;
        routes[book.at(start)] = self.seller;
        routes[book.at(start + comptime!(Route::PROVEN))] = self.proven;
        routes[book.at(start + comptime!(Route::REFERRAL))] = self.referral.first;
        routes[book.at(start + comptime!(Route::REFERRAL + 1))] = self.referral.second;
        routes[book.at(start + comptime!(Route::REFERRAL + 2))] = self.referral.third;
    }

    pub(super) fn route(seller: u32, referral: Referral, proven: u32) -> Self {
        Listing {
            seller,
            referral,
            ask: 0,
            stock: zero(),
            proven,
        }
    }

    pub(super) fn direct(seller: u32, ask: u32, stock: Ticks, proven: u32) -> Self {
        Listing {
            seller,
            referral: Referral::direct(),
            ask,
            stock,
            proven,
        }
    }

    pub(super) fn changed(
        &self,
        tables: &mut MarketTables,
        economy: &EconomyView<'_>,
        book: &RouteBook,
        slot: u32,
    ) -> bool {
        let old = Listing::stored(tables, book, slot);
        let terms_changed =
            book.track_site(tables, economy, slot, self.seller, self.ask, self.stock);
        old.seller != self.seller || old.proven != self.proven || terms_changed
    }

    pub(super) fn shuffled(&self, source: u32) -> Listing {
        Listing::route(
            plane_shuffle(self.seller, source),
            Referral {
                first: plane_shuffle(self.referral.first, source),
                second: plane_shuffle(self.referral.second, source),
                third: plane_shuffle(self.referral.third, source),
            },
            plane_shuffle(self.proven, source),
        )
    }

    pub(super) fn adopt_route(&mut self, other: &Listing) {
        self.seller = other.seller;
        self.referral.first = other.referral.first;
        self.referral.second = other.referral.second;
        self.referral.third = other.referral.third;
        self.proven = other.proven;
    }

    pub(super) fn forwardable(&self, config: &EconomyConfig, broker: u32) -> bool {
        self.seller < config.actors && self.seller != broker && !self.referral.includes(broker)
    }

    pub(super) fn forward(&mut self, partner: u32, volume: Ticks) {
        self.referral.third = self.referral.second;
        self.referral.second = self.referral.first;
        self.referral.first = partner;
        self.proven = min(
            self.proven,
            min(native(volume), u64::cast_from(u32::MAX)) as u32,
        );
    }

    pub(super) fn resolve(&mut self, tables: &MarketTables, economy: &EconomyView<'_>, good: u32) {
        let supply = congestion::supply(tables, economy, self.seller, good);
        self.ask = supply.quote;
        self.stock = select(supply.offered, supply.available, zero());
    }

    pub(super) fn publish_terms(&self, tables: &mut MarketTables, row: usize, slot: u32) {
        let at =
            row + comptime!(BrokerRow::QUOTES) + slot as usize * comptime!(ListingQuote::WORDS);
        let terms = &mut tables.commercial_mut().brokers;
        terms[at + comptime!(ListingQuote::ASK)] = self.ask;
        store_tick_pair(terms, at, comptime!(ListingQuote::STOCK), self.stock);
    }

    pub(super) fn quoted(tables: &MarketTables, book: &RouteBook, row: usize, slot: u32) -> Self {
        let at =
            row + comptime!(BrokerRow::QUOTES) + slot as usize * comptime!(ListingQuote::WORDS);
        let terms = &tables.commercial().brokers;
        Listing {
            seller: terms[book.at(slot as usize * comptime!(Route::WORDS))],
            ask: terms[at + comptime!(ListingQuote::ASK)],
            stock: load_tick_pair(terms, at, comptime!(ListingQuote::STOCK)),
            referral: Referral::direct(),
            proven: 0,
        }
    }

    pub(super) fn precedes(&self, cost: u64, other: &Listing, other_cost: u64) -> bool {
        let route = pack_pair(self.referral.first, self.referral.second);
        let alternative = pack_pair(other.referral.first, other.referral.second);
        let earlier = route < alternative
            || (route == alternative && self.referral.third < other.referral.third);
        let preferred = self.seller < other.seller || (self.seller == other.seller && earlier);
        cost < other_cost || (cost == other_cost && preferred)
    }

    pub(super) fn forwarding_cost(
        &self,
        tables: &MarketTables,
        economy: &EconomyView<'_>,
        broker: u32,
        spare: Ticks,
        income: Ticks,
    ) -> u64 {
        let config = economy.ledger.config;
        let zones = CustomerZones::of(broker_row(config, tables, broker));
        let mut costs = Array::<u64>::new(comptime!(CUSTOMER_ZONES));
        let mut weights = Array::<u64>::new(comptime!(CUSTOMER_ZONES));
        let mut demand = 0u64;
        let mut greatest = 0u64;
        for zone in 0..comptime!(CUSTOMER_ZONES) {
            let at = zones.zone(zone);
            let weight = native(load_tick_pair(
                &tables.commercial().brokers,
                at,
                comptime!(CustomerZone::DEMAND),
            ));
            let mut cost = 0u64;
            if weight > 0 {
                let buyer = tables.commercial().brokers[at + comptime!(CustomerZone::BUYER)];
                cost = self.delivery_cost(economy, buyer);
            }
            weights[zone] = weight;
            costs[zone] = cost;
            demand += weight;
            greatest = max(greatest, cost);
        }
        let delivery = if demand > 0 {
            let bits = (64 - demand.leading_zeros()) + (64 - greatest.leading_zeros());
            let shift = u64::cast_from(max(bits, 64) - 64);
            let mut weighted = 0u64;
            for zone in 0..comptime!(CUSTOMER_ZONES) {
                weighted += weights[zone] * (costs[zone] >> shift);
            }
            (weighted / demand) << shift
        } else {
            self.delivery_cost(economy, broker)
        };
        let target = max(native(spare), 1);
        let reliable = min(min(native(self.stock), target), u64::cast_from(self.proven));
        let risk = u64::cast_from(self.ask) * (target - reliable) / target;
        let delivered = u64::cast_from(self.ask) + delivery;
        let earnings = native(income) / target;
        delivered + risk - min(earnings, delivered)
    }

    fn delivery_cost(&self, economy: &EconomyView<'_>, destination: u32) -> u64 {
        let config = economy.ledger.config;
        let freight = cartage::TransportQuote::new(
            economy,
            &railway::DeliveryRequest {
                buyer: destination,
                seller: self.seller,
                trip: economy.actors.distance(destination, self.seller),
                buyer_access: BuyerLocation::new(&economy.actors, config, destination).access,
            },
        );
        u64::cast_from(freight.payment.buyer_rate)
            + u64::cast_from(freight.payment.seller_rate)
            + u64::cast_from(freight.route.days) * u64::cast_from(config.delivery_penalty)
    }

    pub(super) fn candidate(
        &self,
        tables: &MarketTables,
        economy: &EconomyView<'_>,
        control: &mut [u32],
        parameters: &EconomyParameters,
        buyer: &MatchingBuyer,
        trip: u32,
        total: Ticks,
        rate: u32,
    ) -> Candidate {
        let request = buyer.request(self.seller, trip);
        let mut offer = Candidate::empty();
        if candidates::input_counterparty(
            tables,
            economy,
            parameters,
            buyer.id,
            self.seller,
            self.ask,
            trip,
        ) {
            let shipment = cartage::TransportQuote::new(
                economy,
                &railway::DeliveryRequest {
                    buyer: buyer.id,
                    seller: self.seller,
                    trip,
                    buyer_access: buyer.access,
                },
            );
            let budget = shipment.budget_price(self.ask);
            let amount =
                funded_quantity(self.ask, rate, budget, buyer.demand.purchasing_power, total);
            let fee = if rate <= comptime!(POLICY_SCALE) {
                select(
                    equal(amount, zero()),
                    0,
                    divide_fixed(times32(self.ask, rate), comptime!(POLICY_SCALE))
                        .extract(LOW_WORD),
                )
            } else {
                unit_fee(commission(self.ask, amount, rate), amount)
            };
            let supply = index::Supply {
                quote: self.ask,
                available: amount,
                offered: !equal(amount, zero()),
                producer: true,
            };
            let mut price = candidates::OfferPrice::delivered(self.ask, &shipment, fee);
            price.budget = budget;
            offer.replace(request.with_broker_price(
                tables,
                economy,
                control,
                parameters,
                &supply,
                &price,
                buyer.input_target,
            ));
        }
        offer
    }
}
