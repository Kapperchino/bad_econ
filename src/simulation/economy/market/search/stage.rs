use super::*;
use crate::domain::{Good, Market};
use crate::simulation::capabilities::{Backend, Capabilities, PlaneWidth};
use crate::simulation::parallel::ScanMode;

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Preparation {
    Demand = 0,
    Inventory = 1,
}
}

impl Preparation {
    pub(super) const DEMAND_WORD: u32 = Self::Demand as u32;
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) enum PreparationRound {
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
    pub(super) collection: OrderCollection,
    pub(super) stage: SearchStage,
    pub(super) suppliers: SupplierSearch,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(in crate::simulation) struct ProgramOptions {
    pub(in crate::simulation) collection: OrderCollection,
    pub(in crate::simulation) buyers: SearchBuyers,
    pub(in crate::simulation) directory: ShopDirectory,
    pub(in crate::simulation) local_shops: Feature,
    pub(in crate::simulation) quote_source: QuoteSource,
    pub(in crate::simulation) input_offers: SupplySource,
    pub(in crate::simulation) allocation_reference: Feature,
    pub(in crate::simulation) commercial_metrics: configuration::Feature,
    pub(in crate::simulation) consumer_reserves: ConsumerReserves,
}

impl Default for ProgramOptions {
    fn default() -> Self {
        Self {
            collection: OrderCollection::Bitmap,
            buyers: SearchBuyers::Prepared,
            directory: ShopDirectory::Build,
            local_shops: Feature::Disabled,
            quote_source: QuoteSource::FromLedger,
            input_offers: SupplySource::Listed,
            allocation_reference: Feature::Disabled,
            commercial_metrics: configuration::Feature::Disabled,
            consumer_reserves: ConsumerReserves::Ledger,
        }
    }
}

impl SearchStage {
    #[cfg(test)]
    pub(in crate::simulation) fn program(self, config: &Configuration) -> SearchProgram {
        self.configured(config, ProgramOptions::default())
    }

    pub(in crate::simulation) fn configured(
        self,
        config: &Configuration,
        options: ProgramOptions,
    ) -> SearchProgram {
        let defaults = ProgramOptions::default();
        let staged = match self {
            Self::ResetExchangeQuotes | Self::SearchInputOffers => ProgramOptions {
                input_offers: options.input_offers,
                ..defaults
            },
            Self::Index | Self::EmptySort => ProgramOptions {
                directory: options.directory,
                ..defaults
            },
            Self::PrepareCandidates | Self::PrepareSelected => ProgramOptions {
                consumer_reserves: options.consumer_reserves,
                local_shops: options.local_shops,
                ..defaults
            },
            _ => defaults,
        };
        SearchProgram {
            buyers: options.buyers,
            directory: staged.directory,
            local_shops: staged.local_shops,
            quote_source: options.quote_source,
            input_offers: staged.input_offers,
            allocation_reference: options.allocation_reference,
            commercial_metrics: options.commercial_metrics,
            consumer_reserves: staged.consumer_reserves,
            collection: options.collection,
            stage: self,
            suppliers: self.suppliers(config),
        }
    }

    fn suppliers(self, config: &Configuration) -> SupplierSearch {
        let shipment_speed = config.shipment_speed;
        match self {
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
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum SearchStep {
    Supply(SupplyStep),
    Prepare(PreparationPlan),
    Match(MatchPlan),
    Fuel(FuelPlan),
    BreadOffers(FuelPlan),
    Collect(LocalCollection),
    Checkout(CheckoutStep),
    Exchange(ExchangeStep),
    Filter(FilterStep),
    Compact,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) enum SupplyStep {
    Index,
    QuoteMasks,
    EmptySort,
    EmptyBounds,
    ListInputOffers,
    IndexStapleShops,
    IndexLocalShops,
    GrainFirms,
    RefreshGrain,
    RoadCandidates,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) enum BreadPriority {
    Assign,
    Continue,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) struct PreparationPlan {
    pub(super) round: PreparationRound,
    pub(super) priority: BreadPriority,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) enum JobQueue {
    Searches,
    Unmatched,
}

impl JobQueue {
    pub(super) const fn count_word(self) -> usize {
        match self {
            Self::Searches => SEARCHES_WORD,
            Self::Unmatched => UNMATCHED_WORD,
        }
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) struct MatchPlan {
    pub(super) source: SupplySource,
    pub(super) queue: JobQueue,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) enum SearchOrder {
    Compact,
    Spatial,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) enum Pooling {
    Sampled,
    Pooled,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) struct FuelPlan {
    pub(super) order: SearchOrder,
    pub(super) pooling: Pooling,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) enum LocalCollection {
    Staple,
    Local,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) enum OfferListing {
    Refresh,
    Indexed,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) enum CheckoutStep {
    OrderShops,
    RefreshOffers,
    ListOffers,
    Place,
    SortTiles,
    MergeTiles,
    Fill,
    Post,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ExchangeStep {
    Reset,
    List,
    ListPlane,
    Share(exchange::Propagation),
    SharePlane(exchange::Propagation),
    LocateCustomers,
    Request,
    Enqueue,
    QueueShortfalls,
    RetryCapacity,
    Discover,
    Publish,
    Reserve,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) enum FilterStep {
    StockLimits,
    Buyers,
    Orders,
    Finish,
}

impl SearchProgram {
    pub(super) fn step(self) -> SearchStep {
        use SearchStage::*;
        let spatial = FuelPlan {
            order: SearchOrder::Spatial,
            pooling: Pooling::Sampled,
        };
        let pooled = FuelPlan {
            pooling: Pooling::Pooled,
            ..spatial
        };
        let matched =
            |source: SupplySource, queue: JobQueue| SearchStep::Match(MatchPlan { source, queue });
        let prepared = |round: PreparationRound, priority: BreadPriority| {
            SearchStep::Prepare(PreparationPlan { round, priority })
        };
        match self.stage {
            Index => SearchStep::Supply(SupplyStep::Index),
            QuoteMasks => SearchStep::Supply(SupplyStep::QuoteMasks),
            EmptySort => SearchStep::Supply(SupplyStep::EmptySort),
            EmptyBounds => SearchStep::Supply(SupplyStep::EmptyBounds),
            ListInputOffers => SearchStep::Supply(SupplyStep::ListInputOffers),
            IndexStapleShops => SearchStep::Supply(SupplyStep::IndexStapleShops),
            IndexLocalShops => SearchStep::Supply(SupplyStep::IndexLocalShops),
            GrainFirms => SearchStep::Supply(SupplyStep::GrainFirms),
            RefreshGrainSupply => SearchStep::Supply(SupplyStep::RefreshGrain),
            RoadCandidates => SearchStep::Supply(SupplyStep::RoadCandidates),
            Prepare => prepared(PreparationRound::First, BreadPriority::Assign),
            ContinueBreadOrders => prepared(PreparationRound::First, BreadPriority::Continue),
            PrepareCandidates => prepared(PreparationRound::Capture, BreadPriority::Assign),
            PrepareSelected => prepared(PreparationRound::Selected, BreadPriority::Continue),
            Search => matched(SupplySource::State, JobQueue::Searches),
            SearchInputOffers => matched(self.input_offers, JobQueue::Searches),
            SearchUnmatched => matched(SupplySource::State, JobQueue::Unmatched),
            SearchStapleFirms => matched(SupplySource::Listed, JobQueue::Unmatched),
            SearchGrain => matched(SupplySource::Grain, JobQueue::Searches),
            SearchIndexed => matched(SupplySource::Index, JobQueue::Searches),
            SearchFuel | SearchHousehold => SearchStep::Fuel(FuelPlan {
                order: SearchOrder::Compact,
                ..spatial
            }),
            SearchSpatialFuel => SearchStep::Fuel(spatial),
            SearchBreadPool => SearchStep::Fuel(pooled),
            SearchBreadOffers => SearchStep::BreadOffers(pooled),
            CollectStaple => SearchStep::Collect(LocalCollection::Staple),
            CollectLocal => SearchStep::Collect(LocalCollection::Local),
            OrderShopsByPrice => SearchStep::Checkout(CheckoutStep::OrderShops),
            ListBreadOffers => SearchStep::Checkout(CheckoutStep::ListOffers),
            RefreshBreadOffers => SearchStep::Checkout(CheckoutStep::RefreshOffers),
            PlaceBreadOrders => SearchStep::Checkout(CheckoutStep::Place),
            SortOrderTiles => SearchStep::Checkout(CheckoutStep::SortTiles),
            MergeOrderTiles => SearchStep::Checkout(CheckoutStep::MergeTiles),
            FillBreadOrders => SearchStep::Checkout(CheckoutStep::Fill),
            PostBreadOrders => SearchStep::Checkout(CheckoutStep::Post),
            ResetExchangeQuotes => SearchStep::Exchange(ExchangeStep::Reset),
            BuildExchangeQuotes => SearchStep::Exchange(ExchangeStep::List),
            BuildExchangeQuotesPlane => SearchStep::Exchange(ExchangeStep::ListPlane),
            ShareExchangeListings => {
                SearchStep::Exchange(ExchangeStep::Share(exchange::Propagation::First))
            }
            ForwardExchangeListings => {
                SearchStep::Exchange(ExchangeStep::Share(exchange::Propagation::Second))
            }
            ExtendExchangeListings => {
                SearchStep::Exchange(ExchangeStep::Share(exchange::Propagation::Third))
            }
            ShareExchangeListingsPlane => {
                SearchStep::Exchange(ExchangeStep::SharePlane(exchange::Propagation::First))
            }
            ForwardExchangeListingsPlane => {
                SearchStep::Exchange(ExchangeStep::SharePlane(exchange::Propagation::Second))
            }
            ExtendExchangeListingsPlane => {
                SearchStep::Exchange(ExchangeStep::SharePlane(exchange::Propagation::Third))
            }
            LocateBrokerCustomers => SearchStep::Exchange(ExchangeStep::LocateCustomers),
            RequestBroker | RequestBrokerPlane | ScanBrokerRelationships => {
                SearchStep::Exchange(ExchangeStep::Request)
            }
            QueueBrokerDiscovery => SearchStep::Exchange(ExchangeStep::Enqueue),
            QueueBrokerShortfalls => SearchStep::Exchange(ExchangeStep::QueueShortfalls),
            RetryBrokerCapacity => SearchStep::Exchange(ExchangeStep::RetryCapacity),
            DiscoverBrokers | DiscoverRetryBrokers | ScanRegionalBrokers => {
                SearchStep::Exchange(ExchangeStep::Discover)
            }
            PublishBrokerOrders => SearchStep::Exchange(ExchangeStep::Publish),
            ReserveBrokerCapacity => SearchStep::Exchange(ExchangeStep::Reserve),
            StockLimits => SearchStep::Filter(FilterStep::StockLimits),
            FilterBuyers => SearchStep::Filter(FilterStep::Buyers),
            FilterEmpty => SearchStep::Filter(FilterStep::Orders),
            FinishFiltered => SearchStep::Filter(FilterStep::Finish),
            Compact => SearchStep::Compact,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::simulation) enum Workgroup {
    Device,
    Fixed(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::simulation) enum ExchangeSlots {
    Firms,
    FirmsOrHomes,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::simulation) enum Population {
    Buyers,
    BuyerMasks,
    Members,
    IndexLanes,
    EmptyBoundsLanes,
    SortedOrders,
    Brokers,
    BrokerSlots,
    Exchange(ExchangeSlots),
    LocalTiles,
    Firms,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::simulation) enum Grid {
    Fixed(u32),
    Elements(Population),
    Elementwise,
    Groups {
        population: Population,
        limit: usize,
    },
    Capped {
        population: Population,
        limit: usize,
    },
    CheckoutTiles,
    Jobs,
    Queued(usize),
    Discovery(SearchStage),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::simulation) struct StageLaunch {
    pub(in crate::simulation) workgroup: Workgroup,
    pub(in crate::simulation) grid: Grid,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::simulation) enum SearchRound {
    Opening,
    Repeat,
}

impl SearchRound {
    pub(in crate::simulation) fn new(index: usize) -> Self {
        match index {
            0 => Self::Opening,
            _ => Self::Repeat,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::simulation) struct LaunchContext {
    pub(in crate::simulation) backend: Backend,
    pub(in crate::simulation) buyers: SearchBuyers,
    pub(in crate::simulation) round: SearchRound,
    pub(in crate::simulation) market: Market,
}

impl SearchStage {
    pub(in crate::simulation) fn specialized(
        self,
        capabilities: Capabilities,
        scan: ScanMode,
    ) -> Self {
        use SearchStage::*;
        match (self, capabilities.backend, scan, capabilities.plane_width()) {
            (RequestBroker, Backend::Metal, ScanMode::Plane, PlaneWidth::Fixed(32)) => {
                RequestBrokerPlane
            }
            (BuildExchangeQuotes, Backend::Metal, _, PlaneWidth::Fixed(32)) => {
                BuildExchangeQuotesPlane
            }
            (ShareExchangeListings, Backend::Metal, _, PlaneWidth::Fixed(32)) => {
                ShareExchangeListingsPlane
            }
            (ForwardExchangeListings, Backend::Metal, _, PlaneWidth::Fixed(32)) => {
                ForwardExchangeListingsPlane
            }
            (ExtendExchangeListings, Backend::Metal, _, PlaneWidth::Fixed(32)) => {
                ExtendExchangeListingsPlane
            }
            _ => self,
        }
    }

    pub(in crate::simulation) fn launch(self, context: LaunchContext) -> StageLaunch {
        let stage = self.dispatched_as();
        StageLaunch {
            workgroup: stage.workgroup(context.backend),
            grid: match context.buyers {
                SearchBuyers::BrokerRetries => Self::retry_grid(context.backend),
                SearchBuyers::Prepared => stage.grid(context),
            },
        }
    }

    fn dispatched_as(self) -> Self {
        match self {
            Self::ScanBrokerRelationships => Self::RequestBroker,
            Self::ScanRegionalBrokers => Self::DiscoverBrokers,
            _ => self,
        }
    }

    fn workgroup(self, backend: Backend) -> Workgroup {
        use SearchStage::*;
        match (self, backend) {
            (PrepareSelected | SortOrderTiles | RefreshBreadOffers, Backend::Metal) => {
                Workgroup::Fixed(256)
            }
            (
                Search | SearchInputOffers | SearchUnmatched | SearchStapleFirms | SearchGrain
                | FillBreadOrders | RequestBrokerPlane | DiscoverBrokers | DiscoverRetryBrokers
                | ScanRegionalBrokers,
                _,
            ) => Workgroup::Fixed(32),
            (SearchIndexed | EmptySort | FilterBuyers | Prepare | PrepareCandidates, _) => {
                Workgroup::Fixed(256)
            }
            _ => Workgroup::Device,
        }
    }

    fn retry_grid(backend: Backend) -> Grid {
        match backend {
            Backend::Metal => Grid::Jobs,
            _ => Grid::Discovery(Self::DiscoverRetryBrokers),
        }
    }

    fn discovery_limit(self, market: Market) -> usize {
        match (self, market) {
            (Self::DiscoverBrokers, Market::Input(Good::Grain | Good::Flour)) => 4096,
            _ => 1024,
        }
    }

    fn grid(self, context: LaunchContext) -> Grid {
        use SearchStage::*;
        let groups = |population: Population, limit: usize| Grid::Groups { population, limit };
        match (self, context.backend, context.round) {
            (RetryBrokerCapacity, _, _) => groups(Population::Brokers, 32),
            (SearchBreadPool | SearchBreadOffers, Backend::Metal, SearchRound::Repeat) => {
                groups(Population::SortedOrders, 1024)
            }
            (SearchBreadPool | SearchBreadOffers | SearchSpatialFuel, Backend::Metal, _) => {
                groups(Population::Buyers, 1024)
            }
            (
                SearchBreadPool | SearchBreadOffers | SearchSpatialFuel | GrainFirms
                | RefreshGrainSupply,
                _,
                _,
            ) => Grid::Elements(Population::Buyers),
            (RoadCandidates, _, _) => Grid::Fixed(ROAD_TILE_SIDE.pow(2)),
            (MergeOrderTiles, Backend::Metal, _) => groups(Population::SortedOrders, 64),
            (PlaceBreadOrders | MergeOrderTiles | PostBreadOrders, _, _) => {
                Grid::Elements(Population::SortedOrders)
            }
            (FillBreadOrders, _, _) => Grid::Capped {
                population: Population::Members,
                limit: 256,
            },
            (SortOrderTiles, _, _) => Grid::CheckoutTiles,
            (EmptySort | OrderShopsByPrice | ListBreadOffers | RefreshBreadOffers, _, _) => {
                Grid::Fixed(1)
            }
            (EmptyBounds, _, _) => Grid::Elements(Population::EmptyBoundsLanes),
            (FilterEmpty, _, _) => Grid::Elements(Population::BuyerMasks),
            (FinishFiltered | StockLimits | QuoteMasks, _, _) => {
                Grid::Elements(Population::Members)
            }
            (Index, _, _) => Grid::Elements(Population::IndexLanes),
            (Prepare | ContinueBreadOrders | FilterBuyers | PrepareCandidates, _, _) => {
                Grid::Elementwise
            }
            (PrepareSelected, Backend::Metal, _) => groups(Population::Buyers, 512),
            (PrepareSelected, _, _) => Grid::Queued(orders::PREPARATION_DISPATCH),
            (ResetExchangeQuotes, _, _) => {
                Grid::Elements(Population::Exchange(match context.market {
                    Market::Input(Good::Grain | Good::Bread) => ExchangeSlots::FirmsOrHomes,
                    _ => ExchangeSlots::Firms,
                }))
            }
            (
                BuildExchangeQuotesPlane
                | ShareExchangeListingsPlane
                | ForwardExchangeListingsPlane
                | ExtendExchangeListingsPlane,
                _,
                _,
            ) => Grid::Elements(Population::BrokerSlots),
            (
                BuildExchangeQuotes
                | ShareExchangeListings
                | ForwardExchangeListings
                | ExtendExchangeListings
                | ReserveBrokerCapacity,
                _,
                _,
            ) => Grid::Elements(Population::Brokers),
            (
                LocateBrokerCustomers
                | RequestBroker
                | ScanBrokerRelationships
                | QueueBrokerDiscovery
                | QueueBrokerShortfalls
                | PublishBrokerOrders,
                Backend::Metal,
                _,
            ) => groups(Population::Buyers, 32),
            (
                LocateBrokerCustomers
                | RequestBroker
                | ScanBrokerRelationships
                | QueueBrokerDiscovery
                | QueueBrokerShortfalls
                | PublishBrokerOrders,
                _,
                _,
            ) => Grid::Queued(orders::SEARCH_COMPACT_DISPATCH),
            (RequestBrokerPlane, _, _)
            | (DiscoverBrokers | DiscoverRetryBrokers | ScanRegionalBrokers, Backend::Metal, _) => {
                Grid::Capped {
                    population: Population::Firms,
                    limit: self.discovery_limit(context.market),
                }
            }
            (DiscoverBrokers | DiscoverRetryBrokers | ScanRegionalBrokers, _, _) => {
                Grid::Discovery(self)
            }
            (IndexLocalShops, _, _) => Grid::Elements(Population::LocalTiles),
            (ListInputOffers | IndexStapleShops, _, _) => Grid::Elements(Population::Members),
            (CollectStaple | CollectLocal, _, _) => groups(Population::Buyers, 512),
            (
                Search | SearchInputOffers | SearchUnmatched | SearchStapleFirms | SearchGrain
                | SearchIndexed,
                _,
                _,
            ) => Grid::Jobs,
            (SearchFuel | SearchHousehold | Compact, _, _) => {
                Grid::Queued(orders::SEARCH_COMPACT_DISPATCH)
            }
        }
    }
}
