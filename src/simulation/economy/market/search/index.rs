use super::*;
use crate::simulation::storage::rows::{RecordView, RecordViewMut, word_layout};
use spatial::Bounds;

const FIELDS: u32 = 10;
pub(super) const BLOCK: u32 = 32;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(in crate::simulation) enum SupplySource {
    State,
    Listed,
    Exchange,
    Grain,
    Index,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum SupplyRead {
    Congestion,
    Recorded,
    Ledger,
}

impl SupplyRead {
    const fn of(source: SupplySource, market: MarketFlag) -> Self {
        match (source, market) {
            (SupplySource::Exchange, _) => Self::Congestion,
            (SupplySource::State, MarketFlag::Consumer(_) | MarketFlag::Household) => {
                Self::Recorded
            }
            (SupplySource::State, _) => Self::Ledger,
            _ => Self::Recorded,
        }
    }
}

#[derive(Clone, Copy)]
enum BlockField {
    StockedPrice,
    EmptyPrice,
    MinX,
    MaxX,
    MinY,
    MaxY,
    Stocked,
    MinAccess,
    MaximumAvailable,
    MaximumQuote,
}

word_layout!(#[derive(Debug)] pub(in crate::simulation) struct SupplyRecord {
    quote: u32 => QUOTE,
    available: crate::ledger::TickLayout => AVAILABLE,
    flags: u32 => FLAGS,
});

impl SupplyRecord {
    const OFFERED_BIT: u32 = 1;
    const PRODUCER_SHIFT: u32 = 1;
    const PRODUCER_BIT: u32 = 1 << Self::PRODUCER_SHIFT;

    pub(in crate::simulation) fn offered(&self) -> bool {
        self.flags & Self::OFFERED_BIT != 0
    }

    pub(in crate::simulation) fn unstocked_producer(&self) -> bool {
        self.flags & (Self::OFFERED_BIT | Self::PRODUCER_BIT) == Self::PRODUCER_BIT
    }
}

#[derive(CubeType, Clone, Copy)]
pub(super) struct Supply {
    pub quote: u32,
    pub available: Ticks,
    pub offered: bool,
    pub producer: bool,
}

#[cube]
impl Supply {
    pub fn for_search(
        tables: &MarketTables,
        economy: &EconomyView<'_>,
        scratch: &Words,
        parameters: &EconomyParameters,
        member: u32,
        actor: u32,
        #[comptime] source: SupplySource,
    ) -> Self {
        match comptime!(SupplyRead::of(source, parameters.market)) {
            SupplyRead::Congestion => {
                exchange::congestion::supply(tables, economy, actor, parameters.traded_good())
            }
            SupplyRead::Recorded => Self::load(scratch, member),
            SupplyRead::Ledger => Self::new(tables, economy, actor, parameters.traded_good()),
        }
    }

    pub fn new(tables: &MarketTables, economy: &EconomyView<'_>, actor: u32, good: u32) -> Self {
        let kind = economy.actors.kind(actor);
        let producer = !kind.is_household()
            && (kind.output() == good || pricing::merchant(&economy.ledger, actor));
        let supplier = household_production::supplier(economy, actor, good);
        let terms = household_production::TradeFields::new(
            &economy.actors,
            economy.ledger.config,
            actor,
            good,
        );
        let available = positive(
            economy.ledger.value_at(terms.stock, actor),
            household_production::reserve(tables, economy, actor, good),
        );
        Supply {
            quote: economy.ledger.number_at(terms.price, actor),
            available,
            offered: supplier && !equal(available, zero()),
            producer,
        }
    }

    pub(super) fn store(&self, scratch: &mut Words, member: u32) {
        let mut record = RecordViewMut::at(scratch, supply_record(member));
        record.set_number(SupplyRecord::QUOTE, self.quote);
        record.set_amount(SupplyRecord::AVAILABLE, self.available);
        record.set_number(
            SupplyRecord::FLAGS,
            u32::cast_from(self.offered)
                | (u32::cast_from(self.producer) << comptime!(SupplyRecord::PRODUCER_SHIFT)),
        );
    }

    pub fn empty_listing(&self) -> bool {
        self.producer && !self.offered && self.quote > 0
    }

    pub fn load(scratch: &Words, member: u32) -> Self {
        let record = RecordView::at(scratch, supply_record(member));
        let flags = record.number(SupplyRecord::FLAGS);
        Supply {
            quote: record.number(SupplyRecord::QUOTE),
            available: record.amount(SupplyRecord::AVAILABLE),
            offered: flags & comptime!(SupplyRecord::OFFERED_BIT) != 0,
            producer: flags & comptime!(SupplyRecord::PRODUCER_BIT) != 0,
        }
    }
}

#[cube]
fn supply_record(member: u32) -> usize {
    (member * comptime!(SupplyRecord::WORDS as u32)) as usize
}

#[cube]
fn reduce_minimum(value: u32, #[comptime] reduction: parallel::ScanMode, members: &Members) -> u32 {
    match comptime!(reduction) {
        parallel::ScanMode::Shared => {
            parallel::reduce::<u32>(value, comptime!(Reduction::Minimum), members)
        }
        parallel::ScanMode::Plane => plane_min(value),
    }
}

#[derive(CubeType)]
struct SupplierBlockStats {
    stocked_price: u32,
    empty_price: u32,
    bounds: Bounds,
    stocked: u32,
    min_access: u32,
    maximum_available: u32,
    maximum_quote: u32,
}

#[cube]
impl SupplierBlockStats {
    fn new() -> Self {
        let missing = max_word();
        SupplierBlockStats {
            stocked_price: missing,
            empty_price: missing,
            bounds: Bounds::starting(missing),
            stocked: 0,
            min_access: missing,
            maximum_available: 0,
            maximum_quote: 0,
        }
    }

    fn collect(&mut self, supply: &Supply, x: u32, y: u32, access: u32) {
        let quote = supply.quote;
        let offered = supply.offered;
        let price = select(quote > 0, quote, u32::MAX);
        self.stocked_price = min(self.stocked_price, select(offered, price, u32::MAX));
        self.empty_price = min(
            self.empty_price,
            select(supply.producer && !offered, price, u32::MAX),
        );
        self.bounds.include(x, y);
        self.stocked = max(self.stocked, u32::cast_from(offered));
        self.min_access = min(self.min_access, access);
        self.maximum_available = max(
            self.maximum_available,
            select(
                supply.available.extract(HIGH_WORD) > 0,
                u32::MAX,
                supply.available.extract(LOW_WORD),
            ),
        );
        self.maximum_quote = max(self.maximum_quote, select(offered, quote, 0));
    }

    fn reduce(
        &mut self,
        config: &EconomyConfig,
        #[comptime] reduction: parallel::ScanMode,
        members: &Members,
    ) {
        self.stocked_price = reduce_minimum(self.stocked_price, comptime!(reduction), members);
        self.empty_price = reduce_minimum(self.empty_price, comptime!(reduction), members);
        self.bounds.min_x = reduce_minimum(self.bounds.min_x, comptime!(reduction), members);
        self.bounds.max_x = !reduce_minimum(!self.bounds.max_x, comptime!(reduction), members);
        self.bounds.min_y = reduce_minimum(self.bounds.min_y, comptime!(reduction), members);
        self.bounds.max_y = !reduce_minimum(!self.bounds.max_y, comptime!(reduction), members);
        self.stocked = !reduce_minimum(!self.stocked, comptime!(reduction), members);
        self.maximum_available =
            !reduce_minimum(!self.maximum_available, comptime!(reduction), members);
        self.maximum_quote = !reduce_minimum(!self.maximum_quote, comptime!(reduction), members);
        if config.railway.has_routes() {
            self.min_access = reduce_minimum(self.min_access, comptime!(reduction), members);
        }
    }

    fn store(&self, scratch: &mut Words, actors: u32, block: u32) {
        let base = comptime!(ScratchRegion::BLOCK_STATS.column()) * actors + block * FIELDS;
        scratch.set(
            base + comptime!(BlockField::StockedPrice as u32),
            self.stocked_price,
        );
        scratch.set(
            base + comptime!(BlockField::EmptyPrice as u32),
            self.empty_price,
        );
        scratch.set(base + comptime!(BlockField::MinX as u32), self.bounds.min_x);
        scratch.set(base + comptime!(BlockField::MaxX as u32), self.bounds.max_x);
        scratch.set(base + comptime!(BlockField::MinY as u32), self.bounds.min_y);
        scratch.set(base + comptime!(BlockField::MaxY as u32), self.bounds.max_y);
        scratch.set(base + comptime!(BlockField::Stocked as u32), self.stocked);
        scratch.set(
            base + comptime!(BlockField::MinAccess as u32),
            self.min_access,
        );
        scratch.set(
            base + comptime!(BlockField::MaximumAvailable as u32),
            self.maximum_available,
        );
        scratch.set(
            base + comptime!(BlockField::MaximumQuote as u32),
            self.maximum_quote,
        );
    }
}

#[cube]
impl SearchTiles {
    pub(super) fn list_input_offers(&mut self, members: &Members) {
        let member = members.item;
        let sellers = SpatialView::new(&self.spatial, &self.config);
        if member < sellers.seller_count() {
            let firm = sellers.seller(member);
            let economy = EconomyView::new(&self.state, &self.actors, &self.config);
            Supply::new(&self.tables, &economy, firm, self.parameters.traded_good())
                .store(&mut self.scratch, member);
        }
    }

    pub(super) fn fold_quotes(&mut self, members: &Members) {
        let good = self.parameters.traded_good();
        if comptime!(matches!(
            self.parameters.market,
            MarketFlag::Input(_) | MarketFlag::Household
        )) && good == good_word(Good::Bread)
        {
            let count = SpatialView::new(&self.spatial, &self.config).seller_count();
            let groups = ceildiv(count, DISCOVERY_BLOCK);
            let mut lowest = max_word();
            let mut group = members.unit;
            while group < groups {
                lowest = min(
                    lowest,
                    self.scratch
                        .get(crate::simulation::storage::scratch::block_slot(
                            0u32,
                            self.config.actors,
                            group,
                        )),
                );
                group += members.width;
            }
            let lowest = parallel::reduce::<u32>(lowest, comptime!(Reduction::Minimum), members);
            if members.unit == 0 {
                self.control[MINIMUM_QUOTE_WORD] = min(self.control[MINIMUM_QUOTE_WORD], lowest);
            }
        }
    }

    pub(super) fn build_supplier_index(&mut self, members: &Members) {
        let view = EconomyView::new(&self.state, &self.actors, &self.config);
        let economy = &view;
        let spatial = &mut self.spatial;
        let scratch = &mut self.scratch;
        let searches = &mut self.searches;
        let successes: &mut [u32] = &mut self.successes;
        let parameters = &self.parameters;
        let collection = comptime!(self.program.collection);
        let config = economy.ledger.config;
        let reduction = comptime!(parameters.scan);
        let slots = indexing::SellerSlots::new(config);
        let count = SpatialView::new(&*spatial, config).seller_count();
        if comptime!(self.program.quote_source != QuoteSource::FromLedger) {
            pricing::index_offer_prices(&self.tables, economy, spatial, parameters, members);
        }
        let start = members.group * (DISCOVERY_BLOCK / BLOCK);
        let end = min(start + DISCOVERY_BLOCK / BLOCK, ceildiv(count, BLOCK));
        let width = match comptime!(reduction) {
            parallel::ScanMode::Plane => min(PLANE_DIM, members.width),
            parallel::ScanMode::Shared => members.width,
        };
        let lane = match comptime!(reduction) {
            parallel::ScanMode::Plane => UNIT_POS_PLANE,
            parallel::ScanMode::Shared => members.unit,
        };
        let step = ceildiv(members.width, width);
        let mut block = start
            + match comptime!(reduction) {
                parallel::ScanMode::Plane => members.unit / PLANE_DIM,
                parallel::ScanMode::Shared => 0u32,
            };
        let good = parameters.traded_good();
        let mut minimum_quote = max_word();
        let mut minimum_eligible = max_word();
        let sellers = SpatialView::new(&*spatial, config);
        while block < end {
            let mut stats = SupplierBlockStats::new();
            let mut member = block * BLOCK + lane;
            while member < min((block + 1) * BLOCK, count) {
                let actor = sellers.seller(member);
                if comptime!(
                    parameters.empty_orders == EmptyOrderMode::FeedbackOnly
                        && matches!(parameters.market, MarketFlag::Consumer(_))
                ) {
                    successes[orders::filtered_count(config.actors, actor) as usize] = 0;
                    if comptime!(collection == OrderCollection::ConsumerMask) {
                        let slot = filter::prefix_slot(&*successes, config.actors, actor);
                        successes[slot] = 0;
                        successes[slot + 1] = 0;
                    }
                }
                let supply = Supply::new(&self.tables, economy, actor, good);
                supply.store(scratch, member);
                let quote = supply.quote;
                if good == good_word(Good::Bread) {
                    minimum_quote = min(minimum_quote, quote);
                }
                let offered = supply.offered;
                if good == good_word(Good::Bread)
                    && quote > 0
                    && (offered
                        || (comptime!(matches!(parameters.market, MarketFlag::Input(_)))
                            && supply.producer))
                {
                    minimum_eligible = min(minimum_eligible, quote);
                }
                let x = economy.actors.x(actor);
                let y = economy.actors.y(actor);
                if comptime!(parameters.market == MarketFlag::Household) {
                    let mut shops = ColumnsMut::<ShopColumn>::new(searches, config.actors);
                    shops.set(ShopColumn::X, member, x);
                    shops.set(ShopColumn::Y, member, y);
                    let cell = indexing::market_grid(config).cell_at(x, y);
                    let begin = sellers.cell_start(cell);
                    let length = sellers.cell_end(cell) - begin;
                    let offset = member - begin;
                    if length > HOUSEHOLD_SEARCH_SAMPLES && offset < length / 2 {
                        ColumnsMut::<ShopColumn>::new(searches, config.actors).set(
                            ShopColumn::Stride,
                            member,
                            coprime_stride(length, offset),
                        );
                    }
                }
                if comptime!(
                    matches!(parameters.market, MarketFlag::Consumer(_))
                        && self.program.directory != ShopDirectory::Reuse
                ) {
                    ColumnsMut::<ScratchRegion>::new(scratch, config.actors).set(
                        ScratchRegion::EMPTY_KEYS,
                        member,
                        empty::key(config, x, y),
                    );
                }
                let mut access = max_word();
                if config.railway.has_routes() {
                    access = rail_access(config, actor);
                }
                stats.collect(&supply, x, y, access);
                member += width;
            }
            stats.reduce(config, comptime!(reduction), members);
            if lane == 0 {
                stats.store(scratch, config.actors, block);
            }
            block += step;
        }
        if comptime!(matches!(
            parameters.market,
            MarketFlag::Input(_) | MarketFlag::Household
        )) && good == good_word(Good::Bread)
        {
            let minimum =
                parallel::reduce::<u32>(minimum_eligible, comptime!(Reduction::Minimum), members);
            if members.unit == 0 {
                scratch.set(
                    crate::simulation::storage::scratch::block_slot(
                        0u32,
                        config.actors,
                        members.group,
                    ),
                    minimum,
                );
            }
        }
        if good == good_word(Good::Bread) {
            let minimum =
                parallel::reduce::<u32>(minimum_quote, comptime!(Reduction::Minimum), members);
            if members.unit == 0 && members.group * DISCOVERY_BLOCK < count {
                spatial.set(slots.discovery_quote(members.group) as u32, minimum);
            }
        }
    }
}

#[derive(CubeType)]
pub(super) struct SupplierBlock<'a> {
    config: &'a EconomyConfig,
    words: &'a Words,
    base: u32,
}

#[cube]
impl<'a> SupplierBlock<'a> {
    pub(super) fn new(words: &'a Words, config: &'a EconomyConfig, block: u32) -> Self {
        SupplierBlock::<'a> {
            config,
            words,
            base: comptime!(ScratchRegion::BLOCK_STATS.column()) * config.actors + block * FIELDS,
        }
    }

    fn field(&self, #[comptime] field: BlockField) -> u32 {
        self.words.get(self.base + comptime!(field as u32))
    }

    fn distance(&self, buyer: &BuyerLocation) -> u32 {
        buyer.distance_to_bounds(&Bounds {
            min_x: self.field(comptime!(BlockField::MinX)),
            max_x: self.field(comptime!(BlockField::MaxX)),
            min_y: self.field(comptime!(BlockField::MinY)),
            max_y: self.field(comptime!(BlockField::MaxY)),
        })
    }

    fn delivery_days(&self, buyer: &BuyerLocation, distance: u32) -> u32 {
        let config = self.config;
        let mut days = road_days(config, distance);
        if config.railway.has_routes() {
            let seller_access = self.field(comptime!(BlockField::MinAccess));
            days = min(days, rail_days(config, buyer.access + seller_access));
        }
        days
    }

    pub(super) fn maximum_available(&self) -> u32 {
        self.field(comptime!(BlockField::MaximumAvailable))
    }

    pub(super) fn partial_input_price_floor(
        &self,
        buyer: &BuyerLocation,
        maximum_delivery_cost: Ticks,
    ) -> u32 {
        let minimum_quote = self.field(comptime!(BlockField::StockedPrice));
        let maximum_quote = self.field(comptime!(BlockField::MaximumQuote));
        let days = self.delivery_days(buyer, self.distance(buyer));
        partial_input_price_floor(
            self.config,
            minimum_quote,
            maximum_quote,
            days,
            maximum_delivery_cost,
        )
    }

    pub(super) fn skip(
        &self,
        buyer: &BuyerLocation,
        cash: Ticks,
        chosen: u32,
        empty_score: Ticks,
        visibility: u32,
    ) -> bool {
        let stocked_price = self.field(comptime!(BlockField::StockedPrice));
        let empty_price = self.field(comptime!(BlockField::EmptyPrice));
        let stocked = self.field(comptime!(BlockField::Stocked));
        let distance = self.distance(buyer);
        let lower_score = ticks(empty_price, 0);
        let stock_possible = stocked_price != u32::MAX && !lt(cash, ticks(stocked_price, 0));
        let empty_improves = chosen == NO_ACTOR
            && empty_price != u32::MAX
            && !lt(cash, ticks(empty_price, 0))
            && lt(lower_score, empty_score);
        let unseen_stock = stocked > 0 && visibility == 0;
        distance > self.config.search_radius || !(stock_possible || empty_improves || unseen_stock)
    }

    pub(super) fn skip_stocked(&self, buyer: &BuyerLocation, cash: Ticks) -> bool {
        let price = self.field(comptime!(BlockField::StockedPrice));
        self.distance(buyer) > self.config.search_radius
            || price == u32::MAX
            || lt(cash, ticks(price, 0))
    }
}
