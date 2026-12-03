pub(in crate::simulation) use super::demand::ConsumerReserves;
use super::demand::FoodSearchResult;
use crate::simulation::economy::configuration::Configuration;
use crate::simulation::economy::*;
use crate::simulation::system::Kernel;
use crate::simulation::{
    orders::{LATCH_WORD, SEARCHES_WORD},
    storage::flags::InputMarket,
};
mod bread;
mod candidates;
mod demand;
pub(in crate::simulation) mod diagnostics;
mod matching;
use matching::record_purchase;
mod prepare;
mod queue;
mod ranking;
mod spatial;
pub(in crate::simulation) mod wholesale;
use candidates::*;
pub(in crate::simulation::economy) use candidates::{
    OfferRequest, accepts_input_quote, input_counterparty, supplier_samples, supplier_start,
    supplier_stride, supply_score,
};
use demand::BuyerDemand;
pub(super) use spatial::SearchAxis;
mod empty;
pub(in crate::simulation) mod exchange;
mod layout;
use crate::simulation::storage::rows::{ColumnIndex, Columns, ColumnsMut};
use layout::*;
pub(in crate::simulation) use layout::{SearchColumn, SupplyRegion};
mod filter;
mod fuel;
pub(in crate::simulation) mod grain;
mod index;
pub(super) mod local;
pub(in crate::simulation::economy) mod relationships;
pub(in crate::simulation) use index::SupplySource;
pub(in crate::simulation) use local::LOCAL_SIDE;
mod road;
pub(in crate::simulation) use pricing::{QUOTE_MASK_WORDS, QuoteSource};
pub(in crate::simulation) use road::SIDE as ROAD_TILE_SIDE;

pub(in crate::simulation) const MINIMUM_QUOTE_WORD: usize = CONTROL_WORDS + 7;
pub(in crate::simulation) const INPUT_RAIL_WORD: usize = orders::WIDE_ORDERS_WORD;
pub(in crate::simulation) const UNMATCHED_WORD: usize = CONTROL_WORDS + 9;
pub(in crate::simulation) const MAX_CHECKOUT_ORDERS: usize = 8 * sorting::CHECKOUT_TILE;
pub(in crate::simulation) const BREAD_INDEX_WORD: usize = UNMATCHED_WORD;
const UNMATCHED_FIELD: u32 = 13;
pub(in crate::simulation::economy) const BREAD_PRIORITY_FIELD: u32 = 10;
pub(in crate::simulation) const INPUT_BUYERS_FIELD: u32 = 12;
pub(in crate::simulation) const GRAIN_FIRMS_WORD: usize = CONTROL_WORDS + 8;

#[cfg(test)]
mod tests;

#[derive(Clone, Copy)]
#[repr(u32)]
enum Preparation {
    Demand,
    Inventory,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PreparationRound {
    First,
    Capture,
    Selected,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(in crate::simulation) enum StatusReset {
    Full,
    Active,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(in crate::simulation) enum SearchStage {
    Index,
    QuoteMasks,
    EmptySort,
    EmptyBounds,
    Prepare,
    ContinueBreadOrders,
    PrepareCandidates,
    PrepareSelected,
    Search,
    ListInputOffers,
    SearchInputOffers,
    IndexStapleShops,
    IndexLocalShops,
    ResetExchangeQuotes,
    BuildExchangeQuotes,
    BuildExchangeQuotesPlane,
    LocateBrokerCustomers,
    ShareExchangeListings,
    ForwardExchangeListings,
    ExtendExchangeListings,
    ShareExchangeListingsPlane,
    ForwardExchangeListingsPlane,
    ExtendExchangeListingsPlane,
    RequestBroker,
    RequestBrokerPlane,
    QueueBrokerDiscovery,
    DiscoverBrokers,
    QueueBrokerShortfalls,
    RetryBrokerCapacity,
    DiscoverRetryBrokers,
    PublishBrokerOrders,
    ReserveBrokerCapacity,
    CollectStaple,
    SearchIndexed,
    CollectLocal,
    SearchUnmatched,
    SearchStapleFirms,
    GrainFirms,
    RefreshGrainSupply,
    SearchGrain,
    #[cfg_attr(not(test), allow(dead_code))]
    SearchFuel,
    #[cfg_attr(not(test), allow(dead_code))]
    SearchHousehold,
    SearchSpatialFuel,
    SearchBreadPool,
    RefreshBreadOffers,
    PlaceBreadOrders,
    SortOrderTiles,
    MergeOrderTiles,
    FillBreadOrders,
    PostBreadOrders,
    OrderShopsByPrice,
    ListBreadOffers,
    SearchBreadOffers,
    FilterEmpty,
    FilterBuyers,
    StockLimits,
    RoadCandidates,
    FinishFiltered,
    Compact,
    ScanBrokerRelationships,
    ScanRegionalBrokers,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(in crate::simulation::economy) enum SupplierSearch {
    Inactive,
    SingleCell { shipment_speed: u32 },
    Neighborhood { shipment_speed: u32 },
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(in crate::simulation) enum OrderCollection {
    Bitmap,
    InputTile,
    InputQueue,
    ConsumerMask,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(in crate::simulation) enum ShopDirectory {
    Build,
    Save,
    Reuse,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(in crate::simulation) enum SearchBuyers {
    Prepared,
    BrokerRetries,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(in crate::simulation) struct SearchProgram {
    pub(in crate::simulation) buyers: SearchBuyers,
    pub(in crate::simulation) directory: ShopDirectory,
    pub(in crate::simulation) local_shops: Feature,
    pub(in crate::simulation) quote_source: QuoteSource,
    pub(in crate::simulation) input_offers: SupplySource,
    pub(in crate::simulation) allocation_reference: Feature,
    pub(in crate::simulation) commercial_metrics: configuration::Feature,
    pub(in crate::simulation) consumer_reserves: ConsumerReserves,
    collection: OrderCollection,
    stage: SearchStage,
    suppliers: SupplierSearch,
}

impl SearchProgram {
    pub(in crate::simulation) fn collecting(self, collection: OrderCollection) -> Self {
        Self { collection, ..self }
    }
}

impl SearchStage {
    pub(in crate::simulation) fn program(self, config: &Configuration) -> SearchProgram {
        let shipment_speed = config.shipment_speed;
        let suppliers = match self {
            Self::Search
            | Self::SearchInputOffers
            | Self::SearchUnmatched
            | Self::SearchStapleFirms
            | Self::SearchGrain
            | Self::SearchIndexed
            | Self::SearchFuel
            | Self::SearchHousehold
            | Self::SearchBreadOffers
            | Self::SearchBreadPool
            | Self::SearchSpatialFuel => {
                match config.spatial_side == 1 && config.map_size <= config.search_radius {
                    true => SupplierSearch::SingleCell { shipment_speed },
                    false => SupplierSearch::Neighborhood { shipment_speed },
                }
            }
            _ => SupplierSearch::Inactive,
        };
        SearchProgram {
            buyers: SearchBuyers::Prepared,
            directory: ShopDirectory::Build,
            local_shops: Feature::Disabled,
            quote_source: QuoteSource::FromLedger,
            input_offers: SupplySource::Listed,
            allocation_reference: Feature::Disabled,
            commercial_metrics: configuration::Feature::Disabled,
            consumer_reserves: ConsumerReserves::Ledger,
            collection: OrderCollection::Bitmap,
            stage: self,
            suppliers,
        }
    }
}

pub(in crate::simulation) fn empty_bounds_invocations(
    members: usize,
    mode: parallel::ScanMode,
) -> usize {
    let lanes = match mode {
        parallel::ScanMode::Plane => 32,
        parallel::ScanMode::Shared => 1,
    };
    members
        .min(empty::LIMIT as usize)
        .div_ceil(empty::BLOCK as usize)
        * lanes
}

#[derive(CubeType, CubeLaunch)]
pub(in crate::simulation) struct SearchInput {
    pub state: Box<[u32]>,
    pub actors: Box<[u32]>,
    pub config: EconomyConfig,
    pub spatial: Box<[u32]>,
    pub proposals: Box<[u32]>,
    pub searches: Box<[u32]>,
    pub successes: Box<[Atomic<u32>]>,
    pub scratch: Box<[u32]>,
    pub control: Box<[Atomic<u32>]>,
    pub parameters: EconomyParameters,
    #[cube(comptime)]
    pub status_reset: StatusReset,
    #[cube(comptime)]
    pub program: SearchProgram,
}

pub(in crate::simulation) struct MarketSearch;

#[cube]
impl SearchInput {
    fn rebase_lane(&mut self) {
        self.control = lane_window(
            &self.control,
            self.config.lane_table(),
            comptime!(LaneSlot::Control as u32),
        );
        self.proposals = lane_window(
            &self.proposals,
            self.config.lane_table(),
            comptime!(LaneSlot::Proposals as u32),
        );
        self.scratch = lane_window(
            &self.scratch,
            self.config.lane_table(),
            comptime!(LaneSlot::Scratch as u32),
        );
        self.searches = lane_window(
            &self.searches,
            self.config.lane_table(),
            comptime!(LaneSlot::Requests as u32),
        );
        self.successes = lane_window(
            &self.successes,
            self.config.lane_table(),
            comptime!(LaneSlot::Successes as u32),
        );
        self.spatial = lane_window(
            &self.spatial,
            self.config.lane_table(),
            comptime!(LaneSlot::Spatial as u32),
        );
        self.config.price_table = lane_window(
            &self.config.price_table,
            self.config.lane_table(),
            comptime!(LaneSlot::Prices as u32),
        );
        self.config.market_table = lane_window(
            &self.config.market_table,
            self.config.lane_table(),
            comptime!(LaneSlot::Markets as u32),
        );
        self.config.rebase_brokers();
    }
}

#[cube]
impl Kernel for MarketSearch {
    type Input = SearchInput;

    fn execute(mut input: SearchInput) {
        if comptime!(input.config.lane_mode == LaneMode::Batched) {
            input.rebase_lane();
        }
        match comptime!(input.program.suppliers) {
            SupplierSearch::SingleCell { shipment_speed } => {
                input.config.spatial_side = 1;
                input.config.shipment_speed = shipment_speed;
            }
            SupplierSearch::Neighborhood { shipment_speed } => {
                input.config.shipment_speed = shipment_speed;
            }
            SupplierSearch::Inactive => (),
        }
        input.parameters.refresh(&mut input.config);
        if input.control[LATCH_WORD].load() == 0 {
            match comptime!(input.program.stage) {
                SearchStage::Index => input.build_supplier_index(),
                SearchStage::QuoteMasks => {
                    let firms = input.spatial[(2 * (2 + input.config.actors) + 1) as usize];
                    pricing::index_quote_masks(
                        &mut input.spatial,
                        firms,
                        comptime!(input.parameters.market),
                    );
                }
                SearchStage::EmptySort => empty::sort(
                    &input.config,
                    &input.spatial,
                    &mut input.scratch,
                    &mut input.searches,
                    comptime!(input.parameters.scan),
                    comptime!(input.program.directory),
                ),
                SearchStage::EmptyBounds => empty::bounds(
                    &ActorTable::new(&input.actors),
                    &input.config,
                    &input.spatial,
                    &mut input.scratch,
                    comptime!(input.parameters.scan),
                ),
                SearchStage::Prepare
                | SearchStage::ContinueBreadOrders
                | SearchStage::PrepareCandidates
                | SearchStage::PrepareSelected => {
                    let mut group = grid_cube() as u32;
                    let groups = match comptime!(input.program.stage) {
                        SearchStage::PrepareSelected => {
                            let clear = ceildiv(input.config.actors, 32)
                                + ceildiv(input.config.actors, orders::COMPACTION_BLOCK);
                            ceildiv(
                                max(clear, input.control[orders::PREPARATION_ACTORS_WORD].load()),
                                CUBE_DIM,
                            )
                        }
                        _ => grid_cubes() as u32,
                    };
                    while group < groups {
                        input.prepare_buyer(group * CUBE_DIM + UNIT_POS);
                        group += grid_cubes() as u32;
                        sync_cube();
                    }
                }
                SearchStage::RefreshGrainSupply => grain::refresh_supply(
                    &EconomyView::new(&mut input.state, &input.actors, &input.config),
                    &input.spatial,
                    &mut input.scratch,
                ),
                SearchStage::GrainFirms => grain::collect_firms(
                    &EconomyView::new(&mut input.state, &input.actors, &input.config),
                    &input.spatial,
                    &mut input.searches,
                    &mut input.scratch,
                    &input.control,
                ),
                SearchStage::ListInputOffers => {
                    wholesale::refresh_offers(&mut input);
                    input.list_input_offers();
                }
                SearchStage::ResetExchangeQuotes => {
                    if comptime!(input.program.input_offers == SupplySource::Exchange) {
                        wholesale::refresh_offers(&mut input);
                    }
                    exchange::reset(&mut input);
                }
                SearchStage::BuildExchangeQuotes => exchange::list(&mut input),
                SearchStage::BuildExchangeQuotesPlane => exchange::list_plane(&mut input),
                SearchStage::ShareExchangeListings => {
                    exchange::share(&mut input, comptime!(exchange::Propagation::First))
                }
                SearchStage::ForwardExchangeListings => {
                    exchange::share(&mut input, comptime!(exchange::Propagation::Second))
                }
                SearchStage::ExtendExchangeListings => {
                    exchange::share(&mut input, comptime!(exchange::Propagation::Third))
                }
                SearchStage::ShareExchangeListingsPlane => {
                    exchange::share_plane(&mut input, comptime!(exchange::Propagation::First))
                }
                SearchStage::ForwardExchangeListingsPlane => {
                    exchange::share_plane(&mut input, comptime!(exchange::Propagation::Second))
                }
                SearchStage::ExtendExchangeListingsPlane => {
                    exchange::share_plane(&mut input, comptime!(exchange::Propagation::Third))
                }
                SearchStage::LocateBrokerCustomers => exchange::locate_customers(&input),
                SearchStage::RequestBroker
                | SearchStage::RequestBrokerPlane
                | SearchStage::ScanBrokerRelationships => exchange::request(&mut input),
                SearchStage::QueueBrokerDiscovery => exchange::enqueue(&mut input),
                SearchStage::QueueBrokerShortfalls => exchange::queue_shortfalls(&input),
                SearchStage::RetryBrokerCapacity => exchange::retry_capacity(&input),
                SearchStage::DiscoverBrokers
                | SearchStage::DiscoverRetryBrokers
                | SearchStage::ScanRegionalBrokers => exchange::discover(&mut input),
                SearchStage::PublishBrokerOrders => exchange::publish(&mut input),
                SearchStage::ReserveBrokerCapacity => exchange::reserve(&mut input),
                SearchStage::IndexLocalShops => local::index_pickups(&mut input),
                SearchStage::IndexStapleShops => {
                    wholesale::refresh_offers(&mut input);
                    local::index_staple_shops(&mut input);
                }
                SearchStage::CollectStaple | SearchStage::CollectLocal => input.collect_local(),
                SearchStage::Search
                | SearchStage::SearchInputOffers
                | SearchStage::SearchUnmatched
                | SearchStage::SearchStapleFirms
                | SearchStage::SearchGrain
                | SearchStage::SearchIndexed => input.match_suppliers(),
                SearchStage::SearchFuel
                | SearchStage::SearchHousehold
                | SearchStage::SearchBreadPool
                | SearchStage::SearchSpatialFuel => input.match_fuel(),
                SearchStage::RefreshBreadOffers => bread::refresh(&mut input),
                SearchStage::PlaceBreadOrders => bread::place(&mut input),
                SearchStage::SortOrderTiles => queue::sort(&mut input),
                SearchStage::MergeOrderTiles => queue::merge(&mut input),
                SearchStage::FillBreadOrders => bread::fill(&mut input),
                SearchStage::PostBreadOrders => bread::post(&mut input),
                SearchStage::OrderShopsByPrice => bread::order_shops(&mut input),
                SearchStage::ListBreadOffers => bread::list_offers(&mut input),
                SearchStage::SearchBreadOffers => {
                    if bread::indexed(&input) {
                        bread::search(&mut input);
                    } else {
                        input.match_fuel();
                    }
                }
                SearchStage::RoadCandidates => road::prepare(
                    &ActorTable::new(&input.actors),
                    &input.config,
                    &input.spatial,
                    &input.scratch,
                    &mut input.searches,
                    &input.control,
                ),
                SearchStage::StockLimits => filter::stock_limits(
                    &Ledger::new(&mut input.state, &input.config),
                    &input.spatial,
                    &input.scratch,
                    &input.successes,
                ),
                SearchStage::FilterBuyers => filter::buyers(
                    &EconomyView::new(&mut input.state, &input.actors, &input.config),
                    &input.proposals,
                    &input.searches,
                    &input.successes,
                    &input.control,
                    &input.parameters,
                ),
                SearchStage::FilterEmpty => filter::orders(
                    &EconomyView::new(&mut input.state, &input.actors, &input.config),
                    &input.proposals,
                    &input.successes,
                    &input.control,
                    &input.parameters,
                ),
                SearchStage::FinishFiltered => filter::finish(
                    &input.config,
                    &input.spatial,
                    &input.successes,
                    &input.control,
                    &input.parameters,
                    comptime!(input.program.collection),
                ),
                SearchStage::Compact => {
                    let mut economy =
                        EconomyView::new(&mut input.state, &input.actors, &input.config);
                    if input.control[crate::simulation::storage::flags::FAULT_WORD].load() == 0 {
                        compact(
                            &input.proposals,
                            &input.searches,
                            &input.successes,
                            &mut input.scratch,
                            &input.control,
                            &input.parameters,
                            grid_position() as u32,
                        );
                        if comptime!(matches!(
                            input.parameters.market,
                            MarketFlag::Consumer(_) | MarketFlag::Household
                        )) {
                            let job = grid_position() as u32;
                            if job < input.control[SEARCHES_WORD].load() {
                                let actor = Columns::<SearchColumn>::new(
                                    &input.searches,
                                    input.config.actors,
                                )
                                .get(SearchColumn::Jobs, job);
                                let peer = input.proposals[actor as usize * ProposalLayout::WORDS
                                    + ProposalLayout::ACTOR];
                                if peer != NO_ACTOR {
                                    let mut status = clearing::buyer_settlement(
                                        &mut economy,
                                        &mut input.proposals,
                                        &input.control,
                                        &input.parameters,
                                        actor,
                                        peer,
                                        comptime!(scheduler::Posting::CheckActor),
                                    );
                                    if comptime!(
                                        input.parameters.empty_orders
                                            == crate::simulation::economy::parameters::EmptyOrderMode::FeedbackOnly
                                    ) {
                                        let position = (actor + input.parameters.count
                                            - input.parameters.settlement_rotation)
                                            % input.parameters.count;
                                        let kept = input.successes[(position / 32) as usize].load()
                                            & (1u32 << (position % 32));
                                        if kept == 0 {
                                            status.replace(clearing::empty_seller_settlement(
                                                &mut economy,
                                                &input.proposals,
                                                &input.control,
                                                &input.parameters,
                                                actor,
                                                peer,
                                                &status,
                                            ));
                                        }
                                    }
                                    status.store(
                                        &mut input.scratch,
                                        column_word::<OrderRegion>(
                                            OrderRegion::EventStatus,
                                            input.parameters.count,
                                            actor,
                                        ),
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cube]
fn order_position(requests: &[u32], parameters: &EconomyParameters, actor: u32) -> u32 {
    match comptime!(parameters.market) {
        MarketFlag::Household => {
            Columns::<BreadColumn>::new(requests, parameters.count)
                .get(BreadColumn::Priority, actor)
                - 1
        }
        _ => (actor + parameters.count - parameters.settlement_rotation) % parameters.count,
    }
}

#[cube]
pub(in crate::simulation::economy) fn record_success(
    requests: &[u32],
    successes: &[Atomic<u32>],
    parameters: &EconomyParameters,
    actor: u32,
) {
    let position = order_position(requests, parameters, actor);
    let masks = ceildiv(parameters.count, 32);
    successes[(position / 32) as usize].fetch_or(1u32 << (position % 32));
    successes[(masks + position / orders::COMPACTION_BLOCK) as usize].fetch_add(1);
}

#[cube]
pub(in crate::simulation::economy) fn record_wide_order(
    control: &[Atomic<u32>],
    parameters: &EconomyParameters,
    quantity: Ticks,
) {
    if comptime!(
        parameters.empty_orders
            == crate::simulation::economy::parameters::EmptyOrderMode::FeedbackOnly
    ) && (quantity.extract(HIGH_WORD) > 0 || equal(quantity, zero()))
    {
        control[orders::WIDE_ORDERS_WORD].fetch_or(select(
            quantity.extract(HIGH_WORD) > 0,
            1u32,
            2u32,
        ));
    }
}

#[cube]
pub(in crate::simulation::economy) fn compact(
    proposals: &[u32],
    searches: &[u32],
    successes: &[Atomic<u32>],
    scratch: &mut [u32],
    control: &[Atomic<u32>],
    parameters: &EconomyParameters,
    job: u32,
) {
    let count = parameters.count;
    let masks = ceildiv(count, 32);
    let blocks = ceildiv(count, orders::COMPACTION_BLOCK);
    if job == 0 {
        control[CONSTRUCTED_EVENTS_WORD].store(successes[(masks + blocks - 1) as usize].load());
    }
    if job < control[SEARCHES_WORD].load() {
        let actor = Columns::<SearchColumn>::new(searches, count).get(SearchColumn::Jobs, job);
        let peer = proposals[actor as usize * ProposalLayout::WORDS + ProposalLayout::ACTOR];
        if peer != NO_ACTOR {
            KernelEventStatus::new(comptime!(EventStatus::Inactive)).store(
                scratch,
                column_word::<OrderRegion>(OrderRegion::EventStatus, count, actor),
            );
            let position = order_position(searches, parameters, actor);
            let block = position / orders::COMPACTION_BLOCK;
            let word = position / 32;
            let kept = successes[word as usize].load();
            let bit = 1u32 << (position % 32);
            if kept & bit != 0 {
                let mut slot = 0u32;
                if block > 0 {
                    slot = successes[(masks + block - 1) as usize].load();
                }
                for preceding in block * (orders::COMPACTION_BLOCK / 32)..word {
                    slot += successes[preceding as usize].load().count_ones();
                }
                slot += (kept & (bit - 1)).count_ones();
                let mut regions = ColumnsMut::<OrderRegion>::new(scratch, count);
                regions.set(OrderRegion::Peers, slot, peer);
                regions.set(OrderRegion::Buyers, slot, actor);
            }
        }
    }
}
