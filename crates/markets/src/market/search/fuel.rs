use super::*;

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ScanPopulation {
    Original = 0,
    Stocked = 1,
}
}

#[derive(CubeType)]
struct FuelBuyer {
    id: u32,
    wanted: Ticks,
    purchasing_power: Ticks,
    location: BuyerLocation,
    columns: SearchAxis,
    rows: SearchAxis,
    knowledge: ShopKnowledge,
    indexed: bool,
    stocked: u32,
    affordable: bool,
    population: Code<ScanPopulation>,
    lowest_price: u32,
    priority: u32,
}

#[derive(CubeType)]
struct FuelCell {
    scan: CellScan,
    cursor: u32,
}

#[derive(CubeType)]
struct EmptyRoute {
    region: u32,
    local: bool,
    cacheable: bool,
}

#[derive(CubeType)]
struct FuelOffers {
    chosen: u32,
    trip: u32,
    price: u32,
    available: Ticks,
    best: u32,
    remaining: u32,
    seen_supply: bool,
    empty_seller: u32,
    empty_trip: u32,
    empty_price: u32,
    empty_score: u32,
    known_seller: u32,
    known_trip: u32,
    known_price: u32,
    known_available: Ticks,
}

#[cube]
impl FuelOffers {
    fn new(#[comptime] pooled: bool) -> FuelOffers {
        FuelOffers {
            chosen: no_actor(),
            trip: 0u32,
            price: 0u32,
            available: zero(),
            best: max_word(),
            remaining: select(pooled, u32::MAX, DISCOVERY_CANDIDATES),
            seen_supply: false,
            empty_seller: no_actor(),
            empty_trip: 0u32,
            empty_price: 0u32,
            empty_score: max_word(),
            known_seller: no_actor(),
            known_trip: 0u32,
            known_price: 0u32,
            known_available: zero(),
        }
    }

    fn record(
        &mut self,
        firm: u32,
        distance: u32,
        supply: &index::Supply,
        acquainted: bool,
        lowest_price: u32,
        #[comptime] pooled: bool,
    ) {
        let score = supply.quote;
        if supply.offered {
            self.remaining = select(
                pooled && acquainted && score == lowest_price,
                0,
                self.remaining - 1,
            );
            if self.chosen == NO_ACTOR || score < self.best {
                self.chosen = firm;
                self.trip = distance;
                self.best = score;
                self.price = supply.quote;
                self.available = supply.available;
            }
        }
        if comptime!(pooled)
            && supply.offered
            && acquainted
            && (self.known_seller == NO_ACTOR || score < self.known_price)
        {
            self.known_seller = firm;
            self.known_trip = distance;
            self.known_price = supply.quote;
            self.known_available = supply.available;
        }
        if !supply.offered && (self.empty_seller == NO_ACTOR || score < self.empty_score) {
            self.empty_seller = firm;
            self.empty_trip = distance;
            self.empty_score = score;
            self.empty_price = supply.quote;
        }
    }

    fn prefer_known(&mut self) {
        if self.known_seller != NO_ACTOR {
            self.chosen = self.known_seller;
            self.trip = self.known_trip;
            self.price = self.known_price;
            self.available = self.known_available;
        }
    }

    fn adopt_empty(&mut self) -> bool {
        let mut missing_supply = false;
        if self.chosen == NO_ACTOR && self.empty_seller != NO_ACTOR {
            self.chosen = self.empty_seller;
            self.trip = self.empty_trip;
            missing_supply = true;
        }
        missing_supply
    }
}

#[derive(CubeType)]
pub struct FuelMatching<'a> {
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
}

#[cube]
impl<'a> FuelMatching<'a> {
    pub(super) fn new(input: &'a SearchInput) -> Self {
        FuelMatching::<'a> {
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
        }
    }

    pub(super) fn match_fuel(&mut self, members: &Members) {
        let pooled = comptime!(self.parameters.market == MarketFlag::Household);
        let job = members.item;
        let jobs = self.control[SEARCHES_WORD];
        let spatial_order = jobs > self.config.actors / 8;
        let count = select(spatial_order, self.config.actors, jobs);
        if job < count {
            let id = self.queued(job, spatial_order);
            if self.active(id, spatial_order) {
                let buyer = self.begin(id);
                let mut offers = FuelOffers::new(pooled);
                if buyer.stocked > 0 && buyer.affordable {
                    self.scan(&buyer, &mut offers);
                }
                if comptime!(pooled) {
                    offers.prefer_known();
                }
                if buyer.indexed && offers.chosen == NO_ACTOR && buyer.affordable {
                    self.query_empty(&buyer, &mut offers);
                }
                self.place(&buyer, &mut offers);
            }
        }
    }

    fn queued(&self, job: u32, spatial_order: bool) -> u32 {
        if spatial_order {
            QueryTiles::new(&self.spatial, self.config).member(job)
        } else {
            Columns::<SearchColumn>::new(&self.searches, self.config.actors)
                .get(SearchColumn::Jobs, job)
        }
    }

    fn active(&self, id: u32, spatial_order: bool) -> bool {
        let demand_columns = Columns::<SearchColumn>::new(&self.searches, self.config.actors);
        !spatial_order
            || demand_columns.get(SearchColumn::WantedLow, id) != 0
            || demand_columns.get(SearchColumn::WantedHigh, id) != 0
    }

    fn begin(&self, id: u32) -> FuelBuyer {
        let suppliers = comptime!(self.program.suppliers);
        let pooled = comptime!(self.parameters.market == MarketFlag::Household);
        let economy = EconomyView::new(&self.state, &self.actors, self.config);
        let sellers = SpatialView::new(&self.spatial, self.config);
        let indexed = comptime!(matches!(self.parameters.market, MarketFlag::Consumer(_)))
            && sellers.seller_count() <= empty::LIMIT;
        let demand = BuyerDemand::load(&self.searches, self.config.actors, id);
        let location = BuyerLocation::new(&economy.actors, self.config, id);
        let empty_suppliers = empty::EmptySuppliers::new(
            self.config,
            &self.spatial,
            &self.scratch,
            sellers.seller_count(),
        );
        let mut stocked = sellers.seller_count();
        let mut affordable = true;
        if indexed {
            stocked = empty_suppliers.stocked_count();
            affordable = empty_suppliers.affordable(demand.purchasing_power);
        }
        let population = Code::<ScanPopulation>::select(
            indexed && stocked * 2 < sellers.seller_count() && empty_suppliers.compacted(),
            Code::<ScanPopulation>::of(ScanPopulation::Stocked),
            Code::<ScanPopulation>::of(ScanPopulation::Original),
        );
        let mut lowest_price = 0u32;
        let mut priority = 0u32;
        if pooled {
            lowest_price = self.control[MINIMUM_QUOTE_WORD];
            priority = Columns::<BreadColumn>::new(&self.searches, self.config.actors)
                .get(BreadColumn::Priority, id);
        }
        FuelBuyer {
            id,
            wanted: demand.wanted,
            purchasing_power: demand.purchasing_power,
            columns: SearchAxis::for_suppliers(location.x, self.config, suppliers),
            rows: SearchAxis::for_suppliers(location.y, self.config, suppliers),
            knowledge: ShopKnowledge::in_market(&economy.ledger, self.parameters, id),
            location,
            indexed,
            stocked,
            affordable,
            population,
            lowest_price,
            priority,
        }
    }

    fn scan(&self, buyer: &FuelBuyer, offers: &mut FuelOffers) {
        let mut y = buyer.rows.first;
        while y <= buyer.rows.last && offers.remaining > 0 {
            let mut x = buyer.columns.first;
            while x <= buyer.columns.last && offers.remaining > 0 {
                self.scan_cell(buyer, offers, x, y);
                x += 1;
            }
            y += 1;
        }
    }

    fn scan_cell(&self, buyer: &FuelBuyer, offers: &mut FuelOffers, x: u32, y: u32) {
        let cell = self.cell(buyer, x, y);
        let scan = cell.scan;
        let begin = scan.begin;
        let end = scan.end;
        let limit = scan.limit;
        let mut cursor = cell.cursor;
        let mut j = begin;
        if buyer.columns.distance_to(x) + buyer.rows.distance_to(y) > self.config.search_radius {
            j = end;
        }
        while j < limit && offers.remaining > 0 {
            let previous = j;
            let skipped = self.skip(buyer, &*offers, &scan, cursor, j);
            if skipped == 0 {
                let width = select(j == begin, 8u32, 32u32);
                let mut offset = 0u32;
                while offset < min(width, limit - j) && offers.remaining > 0 {
                    let member = self.member(buyer, &scan, cursor, offset);
                    self.consider(buyer, offers, member);
                    offset += 1;
                }
                j += width;
            }
            j += skipped;
            scan.advance(
                &mut cursor,
                j - previous,
                comptime!(CursorWrap::UnitStrideSubtract),
            );
        }
    }

    fn cell(&self, buyer: &FuelBuyer, x: u32, y: u32) -> FuelCell {
        let pooled = comptime!(self.parameters.market == MarketFlag::Household);
        let sellers = SpatialView::new(&self.spatial, self.config);
        let cell = y * self.config.spatial_side + x;
        let begin = sellers.cell_start(cell);
        let end = sellers.cell_end(cell);
        let original_length = end - begin;
        let mut length = original_length;
        let mut cursor = (self.parameters.settlement_rotation + buyer.id) % max(original_length, 1);
        if buyer.population.is(ScanPopulation::Stocked) {
            length = buyer.stocked;
            cursor = empty::EmptySuppliers::new(
                self.config,
                &self.spatial,
                &self.scratch,
                sellers.seller_count(),
            )
            .stock_cursor(&self.searches, buyer.stocked, cursor);
        }
        FuelCell {
            scan: CellScan {
                begin,
                end,
                limit: begin
                    + select(
                        pooled,
                        length,
                        supplier_samples(self.config, self.parameters, length),
                    ),
                length,
                stride: 1u32,
            },
            cursor,
        }
    }

    fn skip(
        &self,
        buyer: &FuelBuyer,
        offers: &FuelOffers,
        scan: &CellScan,
        cursor: u32,
        j: u32,
    ) -> u32 {
        let pooled = comptime!(self.parameters.market == MarketFlag::Household);
        let rotated = scan.rotated(cursor);
        let block = rotated / index::BLOCK;
        let mut skipped = 0u32;
        if buyer.population.is(ScanPopulation::Original) {
            let unavailable = if buyer.indexed {
                index::SupplierBlock::new(&self.scratch, self.config, block)
                    .skip_stocked(&buyer.location, buyer.purchasing_power)
            } else {
                let price_limit = select(
                    pooled && offers.known_seller != NO_ACTOR,
                    ticks(offers.known_price - 1, 0),
                    buyer.purchasing_power,
                );
                index::SupplierBlock::new(&self.scratch, self.config, block).skip(
                    &buyer.location,
                    price_limit,
                    offers.chosen,
                    ticks(
                        offers.empty_score,
                        select(offers.empty_seller == NO_ACTOR, u32::MAX, 0),
                    ),
                    u32::cast_from(
                        offers.seen_supply
                            || comptime!(self.parameters.market != MarketFlag::Household),
                    ),
                )
            };
            skipped = select(
                unavailable,
                scan.block_tail(rotated, block, j, index::BLOCK, SkipBound::Limit),
                0,
            );
        }
        skipped
    }

    fn member(&self, buyer: &FuelBuyer, scan: &CellScan, cursor: u32, offset: u32) -> u32 {
        let position = cursor + offset;
        match comptime!(self.parameters.market) {
            MarketFlag::Household => scan.strided(cursor, offset),
            _ => {
                let slot = select(position < scan.length, position, position - scan.length);
                let mut member = scan.begin + slot;
                if buyer.population.is(ScanPopulation::Stocked) {
                    member = Columns::<ConsumerColumn>::new(&self.searches, self.config.actors)
                        .get(ConsumerColumn::StockedMembers, slot);
                }
                member
            }
        }
    }

    fn consider(&self, buyer: &FuelBuyer, offers: &mut FuelOffers, member: u32) {
        let pooled = comptime!(self.parameters.market == MarketFlag::Household);
        let economy = EconomyView::new(&self.state, &self.actors, self.config);
        let sellers = SpatialView::new(&self.spatial, self.config);
        let radius = self.config.search_radius;
        let firm = sellers.seller(member);
        let supply = index::Supply::load(&self.scratch, member);
        let distance = if comptime!(pooled) {
            let shops = Columns::<ShopColumn>::new(&self.searches, self.config.actors);
            let seller_x = shops.get(ShopColumn::X, member);
            let seller_y = shops.get(ShopColumn::Y, member);
            buyer.location.distance_to(seller_x, seller_y)
        } else {
            economy.actors.distance(buyer.id, firm)
        };
        let open = !pooled
            || buyer.priority
                <= Columns::<BreadColumn>::new(&self.searches, self.config.actors)
                    .get(BreadColumn::Threshold, member);
        if comptime!(pooled) {
            offers.seen_supply =
                offers.seen_supply || (open && distance <= radius && supply.offered);
        }
        let empty = !buyer.indexed && supply.producer && offers.chosen == NO_ACTOR;
        if open
            && (supply.offered || empty)
            && firm != buyer.id
            && distance <= radius
            && supply.quote > 0
            && !lt(buyer.purchasing_power, ticks(supply.quote, 0))
            && !equal(buyer.wanted, zero())
        {
            let mut acquainted = true;
            if comptime!(pooled) {
                acquainted = buyer.knowledge.knows(firm);
            }
            offers.record(
                firm,
                distance,
                &supply,
                acquainted,
                buyer.lowest_price,
                pooled,
            );
        }
    }

    fn query_empty(&mut self, buyer: &FuelBuyer, offers: &mut FuelOffers) {
        let route = self.empty_route(buyer);
        let offer = self.empty_offer(buyer, &route);
        offers.empty_seller = offer.actor;
        offers.empty_trip = offer.trip;
    }

    fn empty_route(&self, buyer: &FuelBuyer) -> EmptyRoute {
        let collection = comptime!(self.program.options.collection);
        let sellers = SpatialView::new(&self.spatial, self.config);
        let empty_suppliers = empty::EmptySuppliers::new(
            self.config,
            &self.spatial,
            &self.scratch,
            sellers.seller_count(),
        );
        let cells = indexing::market_grid(self.config).cell_count();
        let mut route = EmptyRoute {
            region: 0u32,
            local: false,
            cacheable: cells == 1
                && empty_suppliers.cache_fits(&self.searches)
                && (buyer.stocked == 0
                    || self.parameters.traded_good() != good_word(Good::Bread)
                        && empty_suppliers.compacted()),
        };
        if comptime!(collection == OrderCollection::ConsumerMask)
            && cells == 1
            && self.config.actors >= comptime!(road::CANDIDATE_BUYERS as u32)
            && buyer.stocked <= road::STOCKED_LIMIT
        {
            route.region = road::candidates(self.config, buyer.location.x, buyer.location.y);
            route.local = road::available(&self.searches, route.region);
        }
        route
    }

    fn empty_offer(&mut self, buyer: &FuelBuyer, route: &EmptyRoute) -> empty::Offer {
        let economy = EconomyView::new(&self.state, &self.actors, self.config);
        let sellers = SpatialView::new(&self.spatial, self.config);
        let empty_suppliers = empty::EmptySuppliers::new(
            self.config,
            &self.spatial,
            &self.scratch,
            sellers.seller_count(),
        );
        let shopper = empty::Buyer::new(
            buyer.id,
            buyer.location,
            buyer.purchasing_power,
            self.parameters.settlement_rotation,
        );
        let mut offer = empty::Offer {
            actor: no_actor(),
            trip: 0u32,
        };
        if route.local {
            let selected = road::query(
                &economy.actors,
                self.config,
                &self.spatial,
                &self.scratch,
                &self.searches,
                route.region,
                &shopper,
            );
            offer.actor = selected.actor;
            offer.trip = selected.trip;
        } else if route.cacheable {
            let cached = empty_suppliers.cached_query(
                &economy.actors,
                &mut self.searches,
                &shopper,
                self.parameters.traded_good(),
            );
            offer.actor = cached.actor;
            offer.trip = cached.trip;
        } else {
            let queried = empty_suppliers.query(&economy.actors, &shopper);
            offer.actor = queried.actor;
            offer.trip = queried.trip;
        }
        offer
    }

    fn place(&mut self, buyer: &FuelBuyer, offers: &mut FuelOffers) {
        let missing_supply = offers.adopt_empty();
        let quantity = self.quantity(buyer, offers, missing_supply);
        self.record_search(buyer, &*offers, missing_supply, quantity);
    }

    fn quantity(
        &mut self,
        buyer: &FuelBuyer,
        offers: &mut FuelOffers,
        missing_supply: bool,
    ) -> Ticks {
        let collection = comptime!(self.program.options.collection);
        let economy = EconomyView::new(&self.state, &self.actors, self.config);
        let mut quantity = zero();
        if offers.chosen != NO_ACTOR {
            if missing_supply {
                offers.price = offers.empty_price;
                if buyer.indexed {
                    offers.price = pricing::posted_price(
                        &economy,
                        offers.chosen,
                        self.parameters.traded_good(),
                    );
                }
            }
            let affordable = minimum(
                buyer.wanted,
                divide(buyer.purchasing_power, max(offers.price, 1)),
            );
            quantity = select(
                missing_supply,
                affordable,
                minimum(affordable, offers.available),
            );
            if comptime!(collection == OrderCollection::ConsumerMask) && !missing_supply {
                filter::sample_order(
                    &economy,
                    &mut self.successes,
                    self.parameters,
                    buyer.id,
                    offers.chosen,
                    quantity,
                );
            }
        }
        quantity
    }

    fn record_search(
        &mut self,
        buyer: &FuelBuyer,
        offers: &FuelOffers,
        missing_supply: bool,
        quantity: Ticks,
    ) {
        let collection = comptime!(self.program.options.collection);
        let mut economy = EconomyView::new(&self.state, &self.actors, self.config);
        if comptime!(self.parameters.market == MarketFlag::Household) {
            let result = FoodSearchResult {
                seller: offers.chosen,
                seen_supply: offers.seen_supply,
                used_fallback: missing_supply,
            };
            result.record(
                &mut economy.ledger,
                buyer.id,
                buyer.wanted,
                buyer.purchasing_power,
            );
        }
        MarketProposal {
            peer: offers.chosen,
            quantity,
            trip: offers.trip,
        }
        .store(&mut self.proposals, buyer.id);
        if offers.chosen != NO_ACTOR {
            if comptime!(collection != OrderCollection::ConsumerMask) {
                record_success(
                    economy.ledger.config.actors,
                    &self.searches,
                    &mut self.successes,
                    self.parameters,
                    buyer.id,
                );
            }
            record_wide_order(&mut self.control, self.parameters, quantity);
        }
    }
}
