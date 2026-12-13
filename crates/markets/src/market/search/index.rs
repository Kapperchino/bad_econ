use super::*;
use bad_econ_compute::storage::rows::{RecordView, RecordViewMut, word_layout};

pub(super) const BLOCK: u32 = 32;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum SupplySource {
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
            (SupplySource::State, _) => Self::Ledger,
            _ => Self::Recorded,
        }
    }
}

word_layout!(struct BlockRecord {
    stocked_price: u32 => STOCKED_PRICE,
    empty_price: u32 => EMPTY_PRICE,
    min_x: u32 => MIN_X,
    max_x: u32 => MAX_X,
    min_y: u32 => MIN_Y,
    max_y: u32 => MAX_Y,
    stocked: u32 => STOCKED,
    min_access: u32 => MIN_ACCESS,
    maximum_available: u32 => MAXIMUM_AVAILABLE,
    maximum_quote: u32 => MAXIMUM_QUOTE,
});

word_layout!(#[derive(Debug)] pub(crate) struct SupplyRecord {
    quote: u32 => QUOTE,
    available: bad_econ_domain::ledger::TickLayout => AVAILABLE,
    flags: u32 => FLAGS,
});

impl SupplyRecord {
    const OFFERED_BIT: u32 = 1;
    const PRODUCER_SHIFT: u32 = 1;
    const PRODUCER_BIT: u32 = 1 << Self::PRODUCER_SHIFT;
}

#[derive(CubeType, Clone, Copy)]
pub(crate) struct Supply {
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
            && (kind.bits() == good || pricing::merchant(&economy.ledger, actor));
        let supplier = eligibility::supplier(economy, actor, good);
        let terms =
            eligibility::TradeFields::new(&economy.actors, economy.ledger.config, actor, good);
        let available = positive(
            economy.ledger.value_at(terms.stock, actor),
            eligibility::reserve(tables, economy, actor, good),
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
struct IndexLanes {
    first: u32,
    end: u32,
    width: u32,
    lane: u32,
    step: u32,
}

#[cube]
impl IndexLanes {
    fn new(members: &Members, count: u32, #[comptime] reduction: parallel::ScanMode) -> IndexLanes {
        let start = members.group * (DISCOVERY_BLOCK / BLOCK);
        let width = match comptime!(reduction) {
            parallel::ScanMode::Plane => min(PLANE_DIM, members.width),
            parallel::ScanMode::Shared => members.width,
        };
        IndexLanes {
            first: start
                + match comptime!(reduction) {
                    parallel::ScanMode::Plane => members.unit / PLANE_DIM,
                    parallel::ScanMode::Shared => 0u32,
                },
            end: min(start + DISCOVERY_BLOCK / BLOCK, ceildiv(count, BLOCK)),
            width,
            lane: match comptime!(reduction) {
                parallel::ScanMode::Plane => UNIT_POS_PLANE,
                parallel::ScanMode::Shared => members.unit,
            },
            step: ceildiv(members.width, width),
        }
    }
}

#[derive(CubeType)]
struct BreadQuotes {
    minimum_quote: u32,
    minimum_eligible: u32,
}

#[cube]
impl BreadQuotes {
    fn new() -> BreadQuotes {
        BreadQuotes {
            minimum_quote: max_word(),
            minimum_eligible: max_word(),
        }
    }

    fn track(&mut self, supply: &Supply, good: u32, #[comptime] input_market: bool) {
        let quote = supply.quote;
        if good == good_word(Good::Bread) {
            self.minimum_quote = min(self.minimum_quote, quote);
        }
        if good == good_word(Good::Bread)
            && quote > 0
            && (supply.offered || (input_market && supply.producer))
        {
            self.minimum_eligible = min(self.minimum_eligible, quote);
        }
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
        if routing::networked(config) {
            self.min_access = reduce_minimum(self.min_access, comptime!(reduction), members);
        }
    }

    fn store(&self, scratch: &mut Words, actors: u32, block: u32) {
        let mut record = RecordViewMut::at(scratch, block_record(actors, block));
        record.set_number(BlockRecord::STOCKED_PRICE, self.stocked_price);
        record.set_number(BlockRecord::EMPTY_PRICE, self.empty_price);
        record.set_number(BlockRecord::MIN_X, self.bounds.min_x);
        record.set_number(BlockRecord::MAX_X, self.bounds.max_x);
        record.set_number(BlockRecord::MIN_Y, self.bounds.min_y);
        record.set_number(BlockRecord::MAX_Y, self.bounds.max_y);
        record.set_number(BlockRecord::STOCKED, self.stocked);
        record.set_number(BlockRecord::MIN_ACCESS, self.min_access);
        record.set_number(BlockRecord::MAXIMUM_AVAILABLE, self.maximum_available);
        record.set_number(BlockRecord::MAXIMUM_QUOTE, self.maximum_quote);
    }
}

#[derive(CubeType)]
pub(super) struct SupplierListings<'a> {
    state: Words,
    actors: ActorTable,
    config: &'a EconomyConfig,
    tables: MarketTables,
    scratch: Words,
}

#[cube]
impl<'a> SupplierListings<'a> {
    pub(super) fn of(input: &'a MarketSearch) -> Self {
        SupplierListings::<'a> {
            state: input.state.clone(),
            actors: input.actors.clone(),
            config: &input.config,
            tables: input.tables.clone(),
            scratch: input.scratch.clone(),
        }
    }

    pub(super) fn refresh_supply(
        &mut self,
        sellers: &SpatialView,
        member: u32,
        good: u32,
    ) -> Supply {
        let economy = EconomyView::new(&self.state, &self.actors, self.config);
        let supply = Supply::new(&self.tables, &economy, sellers.seller(member), good);
        supply.store(&mut self.scratch, member);
        supply
    }
}

#[derive(CubeType)]
pub struct SupplyIndex<'a> {
    state: Words,
    actors: ActorTable,
    config: &'a EconomyConfig,
    tables: MarketTables,
    spatial: Words,
    searches: Words,
    successes: Box<[u32]>,
    scratch: Words,
    control: Box<[u32]>,
    parameters: &'a EconomyParameters,
    #[cube(comptime)]
    program: SearchProgram,
    listings: SupplierListings<'a>,
}

#[cube]
impl<'a> SupplyIndex<'a> {
    pub(super) fn new(input: &'a MarketSearch) -> Self {
        SupplyIndex::<'a> {
            state: input.state.clone(),
            actors: input.actors.clone(),
            config: &input.config,
            tables: input.tables.clone(),
            spatial: input.spatial.clone(),
            searches: input.searches.clone(),
            successes: input.successes.clone(),
            scratch: input.scratch.clone(),
            control: input.control.clone(),
            parameters: &input.parameters,
            program: comptime!(input.program),
            listings: SupplierListings::of(input),
        }
    }

    pub(super) fn list_input_offers(&mut self, members: &Members) {
        let sellers = SpatialView::new(&self.spatial, self.config);
        if members.item < sellers.seller_count() {
            let good = self.parameters.traded_good();
            self.listings.refresh_supply(&sellers, members.item, good);
        }
    }

    pub(super) fn fold_quotes(&mut self, members: &Members) {
        let good = self.parameters.traded_good();
        if comptime!(matches!(
            self.parameters.market,
            MarketFlag::Input(_) | MarketFlag::Household
        )) && good == good_word(Good::Bread)
        {
            let count = SpatialView::new(&self.spatial, self.config).seller_count();
            let groups = ceildiv(count, DISCOVERY_BLOCK);
            let mut lowest = max_word();
            let mut group = members.unit;
            while group < groups {
                lowest = min(
                    lowest,
                    self.scratch
                        .get(crate::scratch::block_slot(0u32, self.config.actors, group)),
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
        self.index_prices(members);
        let count = SpatialView::new(&self.spatial, self.config).seller_count();
        let lanes = IndexLanes::new(members, count, comptime!(self.parameters.scan));
        let mut quotes = BreadQuotes::new();
        let mut block = lanes.first;
        while block < lanes.end {
            let mut stats = SupplierBlockStats::new();
            let mut member = block * BLOCK + lanes.lane;
            while member < min((block + 1) * BLOCK, count) {
                self.list_member(member, &mut stats, &mut quotes);
                member += lanes.width;
            }
            stats.reduce(self.config, comptime!(self.parameters.scan), members);
            if lanes.lane == 0 {
                stats.store(&mut self.scratch, self.config.actors, block);
            }
            block += lanes.step;
        }
        self.publish_quotes(&quotes, count, members);
    }

    fn index_prices(&mut self, members: &Members) {
        if comptime!(self.program.options.quote_source != QuoteSource::FromLedger) {
            let economy = EconomyView::new(&self.state, &self.actors, self.config);
            quotes::index_offer_prices(
                &self.tables,
                &economy,
                &mut self.spatial,
                self.parameters,
                members,
            );
        }
    }

    fn list_member(
        &mut self,
        member: u32,
        stats: &mut SupplierBlockStats,
        quotes: &mut BreadQuotes,
    ) {
        let good = self.parameters.traded_good();
        let sellers = SpatialView::new(&self.spatial, self.config);
        let actor = sellers.seller(member);
        self.clear_filtered(actor);
        let supply = self.listings.refresh_supply(&sellers, member, good);
        let economy = EconomyView::new(&self.state, &self.actors, self.config);
        quotes.track(
            &supply,
            good,
            comptime!(matches!(self.parameters.market, MarketFlag::Input(_))),
        );
        let x = economy.actors.x(actor);
        let y = economy.actors.y(actor);
        self.record_location(member, x, y);
        let mut access = max_word();
        if routing::networked(self.config) {
            access = routing::access(self.config, actor);
        }
        stats.collect(&supply, x, y, access);
    }

    fn clear_filtered(&mut self, actor: u32) {
        if comptime!(
            self.parameters.empty_orders == EmptyOrderMode::FeedbackOnly
                && matches!(self.parameters.market, MarketFlag::Consumer(_))
        ) {
            self.successes[orders::filtered_count(self.config.actors, actor) as usize] = 0;
            if comptime!(self.program.options.collection == OrderCollection::ConsumerMask) {
                let slot = filter::prefix_slot(&self.successes, self.config.actors, actor);
                self.successes[slot] = 0;
                self.successes[slot + 1] = 0;
            }
        }
    }

    fn record_location(&mut self, member: u32, x: u32, y: u32) {
        if comptime!(self.parameters.market == MarketFlag::Household) {
            let mut shops = ColumnsMut::<ShopColumn>::new(&self.searches, self.config.actors);
            shops.set(ShopColumn::X, member, x);
            shops.set(ShopColumn::Y, member, y);
        }
        if comptime!(
            matches!(self.parameters.market, MarketFlag::Consumer(_))
                && self.program.options.directory != ShopDirectory::Reuse
        ) {
            ColumnsMut::<ScratchRegion>::new(&self.scratch, self.config.actors).set(
                ScratchRegion::EmptyKeys,
                member,
                empty::key(self.config, x, y),
            );
        }
    }

    fn publish_quotes(&mut self, quotes: &BreadQuotes, count: u32, members: &Members) {
        let good = self.parameters.traded_good();
        if comptime!(matches!(
            self.parameters.market,
            MarketFlag::Input(_) | MarketFlag::Household
        )) && good == good_word(Good::Bread)
        {
            let minimum = parallel::reduce::<u32>(
                quotes.minimum_eligible,
                comptime!(Reduction::Minimum),
                members,
            );
            if members.unit == 0 {
                self.scratch.set(
                    crate::scratch::block_slot(0u32, self.config.actors, members.group),
                    minimum,
                );
            }
        }
        if good == good_word(Good::Bread) {
            let minimum = parallel::reduce::<u32>(
                quotes.minimum_quote,
                comptime!(Reduction::Minimum),
                members,
            );
            if members.unit == 0 && members.group * DISCOVERY_BLOCK < count {
                self.spatial.set(
                    indexing::SellerSlots::new(self.config).discovery_quote(members.group),
                    minimum,
                );
            }
        }
    }
}

#[cube]
fn block_record(actors: u32, block: u32) -> usize {
    (comptime!(ScratchRegion::BlockStats.column()) * actors
        + block * comptime!(BlockRecord::WORDS as u32)) as usize
}

#[derive(CubeType)]
pub(super) struct SupplierBlock<'a> {
    config: &'a EconomyConfig,
    record: RecordView,
}

#[cube]
impl<'a> SupplierBlock<'a> {
    pub(super) fn new(words: &'a Words, config: &'a EconomyConfig, block: u32) -> Self {
        SupplierBlock::<'a> {
            config,
            record: RecordView::at(words, block_record(config.actors, block)),
        }
    }

    fn distance(&self, buyer: &BuyerLocation) -> u32 {
        buyer.distance_to_bounds(&Bounds {
            min_x: self.record.number(BlockRecord::MIN_X),
            max_x: self.record.number(BlockRecord::MAX_X),
            min_y: self.record.number(BlockRecord::MIN_Y),
            max_y: self.record.number(BlockRecord::MAX_Y),
        })
    }

    fn delivery_days(&self, buyer: &BuyerLocation, distance: u32) -> u32 {
        let config = self.config;
        let mut days = road_days(config, distance);
        if routing::networked(config) {
            let seller_access = self.record.number(BlockRecord::MIN_ACCESS);
            days = min(
                days,
                routing::network_days(config, buyer.access + seller_access),
            );
        }
        days
    }

    pub(super) fn maximum_available(&self) -> u32 {
        self.record.number(BlockRecord::MAXIMUM_AVAILABLE)
    }

    pub(super) fn partial_input_price_floor(
        &self,
        buyer: &BuyerLocation,
        maximum_delivery_cost: Ticks,
    ) -> u32 {
        let minimum_quote = self.record.number(BlockRecord::STOCKED_PRICE);
        let maximum_quote = self.record.number(BlockRecord::MAXIMUM_QUOTE);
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
        let stocked_price = self.record.number(BlockRecord::STOCKED_PRICE);
        let empty_price = self.record.number(BlockRecord::EMPTY_PRICE);
        let stocked = self.record.number(BlockRecord::STOCKED);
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
        let price = self.record.number(BlockRecord::STOCKED_PRICE);
        self.distance(buyer) > self.config.search_radius
            || price == u32::MAX
            || lt(cash, ticks(price, 0))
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
pub(super) fn index_suppliers(
    books: Books,
    control: Control,
    input: Config<SearchInput>,
    members: Members,
) {
    let search = MarketSearch::open(books, control, input.value);
    if search.running() {
        SupplyIndex::new(&search).build_supplier_index(&members);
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
pub(super) fn list_input_offers(
    books: Books,
    control: Control,
    input: Config<SearchInput>,
    members: Members,
) {
    let search = MarketSearch::open(books, control, input.value);
    if search.running() {
        WholesaleOffers::new(&search).refresh_offers(&members);
        SupplyIndex::new(&search).list_input_offers(&members);
    }
}

#[system(threads)]
pub(super) fn fold_minimum_quotes(
    books: Books,
    control: Control,
    input: Config<SearchInput>,
    members: Members,
) {
    let search = MarketSearch::open(books, control, input.value);
    if search.running() {
        SupplyIndex::new(&search).fold_quotes(&members);
    }
}

#[system(threads)]
pub(super) fn mask_shop_quotes(
    books: Books,
    control: Control,
    input: Config<SearchInput>,
    members: Members,
) {
    let mut search = MarketSearch::open(books, control, input.value);
    if search.running() {
        let firms = SpatialView::single_cell(&search.spatial, &search.config).firm_count();
        quotes::index_quote_masks(
            &mut search.spatial,
            firms,
            comptime!(search.parameters.market),
            &members,
        );
    }
}
