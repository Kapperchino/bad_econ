use super::order::MemberOrder;
use super::*;
use bad_econ_compute::capabilities::{Backend, Platform};
use bad_econ_compute::parallel::ScanMode;
use bad_econ_domain::{Good, Market};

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
pub enum StatusReset {
    Full,
    Active,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum SearchStage {
    Index(IndexStep),
    Prepare(PreparationRound),
    Match(MatchPlan),
    Retail(OfferList),
    Collect(LocalCollection),
    Checkout(CheckoutStep),
    Exchange(ExchangeStep),
    Filter(FilterStep),
    Compact,
    Append(AppendSet),
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum IndexStep {
    Records(SupplyRecords),
    Order(MemberOrder),
    PriceLists,
    EmptyBounds,
    MinimumQuotes,
    QuoteMasks,
    LocalShops,
    RoadTiles,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum SupplyRecords {
    Indexed,
    Listed,
    Staple,
    Grain(FirmList),
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum FirmList {
    Collect,
    Retain,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum OfferList {
    Spatial,
    PriceRanked,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum PreparationRound {
    First,
    Continue,
    Capture,
    Selected,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) enum BreadPriority {
    Assign,
    Continue,
}

impl PreparationRound {
    pub(super) const fn priority(self) -> BreadPriority {
        match self {
            Self::First | Self::Capture => BreadPriority::Assign,
            Self::Continue | Self::Selected => BreadPriority::Continue,
        }
    }

    pub(super) const fn append_block(self) -> AppendBlock {
        match self {
            Self::Selected => AppendBlock::Plane,
            Self::First | Self::Continue | Self::Capture => AppendBlock::Group,
        }
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum JobQueue {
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
pub struct MatchPlan {
    pub source: SupplySource,
    pub queue: JobQueue,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum LocalCollection {
    Staple,
    Local,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum CheckoutStep {
    Rank,
    Allot,
    SortTiles,
    SortRanged,
    MergeTiles,
    Fill,
    Post,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum ExchangeStep {
    Reset,
    List,
    Share(exchange::Propagation),
    Request,
    Enqueue,
    QueueShortfalls,
    RetryCapacity,
    Discover(SearchBuyers),
    Publish,
    Reserve,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum FilterStep {
    StockLimits,
    Buyers,
    Orders,
    Finish,
    Fold,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum BrokerLanes {
    Serial,
    Plane,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(crate) enum SupplierSearch {
    Inactive,
    SingleCell { shipment_speed: u32 },
    Neighborhood { shipment_speed: u32 },
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum OrderCollection {
    Bitmap,
    InputTile,
    InputQueue,
    ConsumerMask,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum ShopDirectory {
    Build,
    Save,
    Reuse,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum StapleShops {
    Indexed,
    Scanned,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum SearchBuyers {
    Prepared,
    BrokerRetries,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub struct ProgramOptions {
    pub collection: OrderCollection,
    pub buyers: SearchBuyers,
    pub directory: ShopDirectory,
    pub local_shops: StapleShops,
    pub quote_source: QuoteSource,
    pub input_offers: SupplySource,
    pub consumer_reserves: ConsumerReserves,
}

impl Default for ProgramOptions {
    fn default() -> Self {
        Self {
            collection: OrderCollection::Bitmap,
            buyers: SearchBuyers::Prepared,
            directory: ShopDirectory::Build,
            local_shops: StapleShops::Scanned,
            quote_source: QuoteSource::FromLedger,
            input_offers: SupplySource::Listed,
            consumer_reserves: ConsumerReserves::Ledger,
        }
    }
}

impl ProgramOptions {
    fn masked(self, stage: SearchStage) -> Self {
        let defaults = Self {
            collection: self.collection,
            buyers: self.buyers,
            quote_source: self.quote_source,
            ..Self::default()
        };
        match stage {
            SearchStage::Exchange(ExchangeStep::Reset) => Self {
                input_offers: self.input_offers,
                ..defaults
            },
            SearchStage::Index(
                IndexStep::Records(SupplyRecords::Indexed)
                | IndexStep::Order(MemberOrder::Location),
            ) => Self {
                directory: self.directory,
                ..defaults
            },
            SearchStage::Prepare(_) => Self {
                consumer_reserves: self.consumer_reserves,
                local_shops: self.local_shops,
                ..defaults
            },
            _ => defaults,
        }
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub struct SearchProgram {
    pub stage: SearchStage,
    pub options: ProgramOptions,
    pub(super) lanes: BrokerLanes,
    pub(super) suppliers: SupplierSearch,
}

impl SearchStage {
    #[cfg(any(test, feature = "testing"))]
    pub fn program(self, config: &Configuration) -> SearchProgram {
        self.configured(config, ProgramOptions::default(), BrokerLanes::Serial)
    }

    pub fn configured(
        self,
        config: &Configuration,
        options: ProgramOptions,
        lanes: BrokerLanes,
    ) -> SearchProgram {
        SearchProgram {
            stage: self,
            options: options.masked(self),
            lanes,
            suppliers: self.suppliers(config),
        }
    }

    fn suppliers(self, config: &Configuration) -> SupplierSearch {
        let shipment_speed = config.shipment_speed;
        match self {
            Self::Match(_) | Self::Retail(_) => match config.spatial_side {
                1 if config.map_size <= config.search_radius => {
                    SupplierSearch::SingleCell { shipment_speed }
                }
                _ => SupplierSearch::Neighborhood { shipment_speed },
            },
            _ => SupplierSearch::Inactive,
        }
    }

    pub fn lanes(self, platform: Platform, scan: ScanMode) -> BrokerLanes {
        match (platform, self, scan) {
            (Platform::MetalSimdgroups, Self::Exchange(ExchangeStep::Request), ScanMode::Plane)
            | (
                Platform::MetalSimdgroups,
                Self::Exchange(ExchangeStep::List | ExchangeStep::Share(_)),
                _,
            ) => BrokerLanes::Plane,
            _ => BrokerLanes::Serial,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Workgroup {
    Device,
    Fixed(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExchangeSlots {
    Firms,
    FirmsOrHomes,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Population {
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
    AppendRuns,
    DiscoveryRuns,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Grid {
    Fixed(u32),
    Elements(Population),
    Elementwise,
    Units(Population),
    Groups(Population),
    PersistentUnits(Population),
    PersistentGroups(Population),
    CheckoutTiles,
    Jobs,
    Queued(usize),
    Discovery(SearchBuyers),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageLaunch {
    pub workgroup: Workgroup,
    pub grid: Grid,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaunchContext {
    pub backend: Backend,
    pub buyers: SearchBuyers,
    pub market: Market,
    pub lanes: BrokerLanes,
}

const PLANE_WORKGROUP: u32 = 32;
const WIDE_WORKGROUP: u32 = 256;

impl SearchStage {
    pub(crate) fn appends(
        self,
        collection: OrderCollection,
        buyers: SearchBuyers,
    ) -> Option<AppendSet> {
        let staged = matches!(
            (collection, buyers),
            (
                OrderCollection::InputTile | OrderCollection::InputQueue,
                SearchBuyers::Prepared
            )
        );
        match (self, staged) {
            (Self::Prepare(PreparationRound::First | PreparationRound::Continue), _) => {
                Some(AppendSet::Prepared)
            }
            (Self::Prepare(PreparationRound::Capture), _) => Some(AppendSet::Candidates),
            (Self::Prepare(PreparationRound::Selected), _) => Some(AppendSet::Selected),
            (Self::Collect(_), _) => Some(AppendSet::Local),
            (Self::Index(IndexStep::Records(SupplyRecords::Grain(FirmList::Collect))), _) => {
                Some(AppendSet::GrainFirms)
            }
            (
                Self::Match(MatchPlan {
                    queue: JobQueue::Searches,
                    ..
                }),
                true,
            ) => Some(AppendSet::Purchases),
            (Self::Exchange(ExchangeStep::Publish), true) => Some(AppendSet::Published),
            (
                Self::Match(MatchPlan {
                    queue: JobQueue::Unmatched,
                    ..
                }),
                true,
            ) => Some(AppendSet::UnmatchedPurchases),
            _ => None,
        }
    }

    pub fn followups(self, collection: OrderCollection, buyers: SearchBuyers) -> Vec<SearchStage> {
        match self {
            Self::Filter(FilterStep::Finish) => vec![Self::Filter(FilterStep::Fold)],
            _ => self
                .appends(collection, buyers)
                .map(|set| vec![Self::Append(set)])
                .unwrap_or_default(),
        }
    }

    pub fn launch(self, context: LaunchContext) -> StageLaunch {
        StageLaunch {
            workgroup: self.workgroup(context),
            grid: match (context.buyers, context.backend) {
                (SearchBuyers::BrokerRetries, Backend::Metal) => Grid::Jobs,
                (SearchBuyers::BrokerRetries, _) => Grid::Discovery(SearchBuyers::BrokerRetries),
                (SearchBuyers::Prepared, _) => self.grid(context),
            },
        }
    }

    pub fn workgroup(self, context: LaunchContext) -> Workgroup {
        use SearchStage::*;
        match (self, context.backend, context.lanes) {
            (
                Prepare(PreparationRound::Selected)
                | Checkout(CheckoutStep::SortTiles | CheckoutStep::SortRanged),
                Backend::Metal,
                _,
            )
            | (
                Match(MatchPlan {
                    source: SupplySource::Index,
                    ..
                })
                | Index(IndexStep::Order(MemberOrder::Location))
                | Filter(FilterStep::Buyers)
                | Prepare(PreparationRound::First | PreparationRound::Capture)
                | Checkout(CheckoutStep::Allot)
                | Append(_)
                | Exchange(ExchangeStep::Enqueue),
                _,
                _,
            ) => Workgroup::Fixed(WIDE_WORKGROUP),
            (
                Match(_) | Checkout(CheckoutStep::Fill) | Exchange(ExchangeStep::Discover(_)),
                _,
                _,
            )
            | (Exchange(ExchangeStep::Request), _, BrokerLanes::Plane) => {
                Workgroup::Fixed(PLANE_WORKGROUP)
            }
            _ => Workgroup::Device,
        }
    }

    fn grid(self, context: LaunchContext) -> Grid {
        use Population::*;
        let backend = context.backend;
        match self {
            Self::Index(step) => match step {
                IndexStep::Records(SupplyRecords::Indexed) => Grid::Elements(IndexLanes),
                IndexStep::Records(SupplyRecords::Listed | SupplyRecords::Staple)
                | IndexStep::QuoteMasks => Grid::Elements(Members),
                IndexStep::Records(SupplyRecords::Grain(_)) => Grid::Elements(Buyers),
                IndexStep::Order(_) | IndexStep::PriceLists | IndexStep::MinimumQuotes => {
                    Grid::Fixed(1)
                }
                IndexStep::EmptyBounds => Grid::Elements(EmptyBoundsLanes),
                IndexStep::LocalShops => Grid::Elements(LocalTiles),
                IndexStep::RoadTiles => Grid::Fixed(road::SIDE.pow(2)),
            },
            Self::Prepare(round) => match (round, backend) {
                (PreparationRound::Selected, Backend::Metal) => Grid::PersistentUnits(Buyers),
                (PreparationRound::Selected, _) => Grid::Queued(orders::PREPARATION_DISPATCH),
                _ => Grid::Elementwise,
            },
            Self::Match(_) => Grid::Jobs,
            Self::Retail(_) => Grid::Elements(Buyers),
            Self::Collect(_) => match backend {
                Backend::Metal => Grid::PersistentUnits(Buyers),
                _ => Grid::Units(Buyers),
            },
            Self::Checkout(step) => match step {
                CheckoutStep::Allot => Grid::Fixed(1),
                CheckoutStep::Rank => Grid::Elements(Buyers),
                CheckoutStep::SortTiles | CheckoutStep::SortRanged => Grid::CheckoutTiles,
                CheckoutStep::MergeTiles | CheckoutStep::Post => Grid::Elements(SortedOrders),
                CheckoutStep::Fill => match backend {
                    Backend::Metal => Grid::PersistentGroups(SortedOrders),
                    _ => Grid::Groups(SortedOrders),
                },
            },
            Self::Exchange(step) => match (step, backend, context.lanes) {
                (ExchangeStep::Reset, _, _) => Grid::Elements(Exchange(match context.market {
                    Market::Input(Good::Grain | Good::Bread) => ExchangeSlots::FirmsOrHomes,
                    _ => ExchangeSlots::Firms,
                })),
                (ExchangeStep::List | ExchangeStep::Share(_), _, BrokerLanes::Plane) => {
                    Grid::Elements(BrokerSlots)
                }
                (ExchangeStep::List | ExchangeStep::Share(_) | ExchangeStep::Reserve, _, _) => {
                    Grid::Elements(Brokers)
                }
                (ExchangeStep::RetryCapacity, _, _) => Grid::Units(Brokers),
                (ExchangeStep::Enqueue, _, _) => Grid::Units(DiscoveryRuns),
                (ExchangeStep::Request, Backend::Metal, BrokerLanes::Plane) => {
                    Grid::PersistentGroups(Buyers)
                }
                (ExchangeStep::Request, _, BrokerLanes::Plane) => Grid::Groups(Buyers),
                (
                    ExchangeStep::Request | ExchangeStep::QueueShortfalls | ExchangeStep::Publish,
                    Backend::Metal,
                    _,
                ) => Grid::PersistentUnits(Buyers),
                (
                    ExchangeStep::Request | ExchangeStep::QueueShortfalls | ExchangeStep::Publish,
                    _,
                    _,
                ) => Grid::Queued(orders::SEARCH_COMPACT_DISPATCH),
                (ExchangeStep::Discover(_), Backend::Metal, _) => Grid::PersistentGroups(Firms),
                (ExchangeStep::Discover(buyers), _, _) => Grid::Discovery(buyers),
            },
            Self::Filter(step) => match step {
                FilterStep::StockLimits | FilterStep::Finish => Grid::Elements(Members),
                FilterStep::Buyers => Grid::Elementwise,
                FilterStep::Orders => Grid::Elements(BuyerMasks),
                FilterStep::Fold => Grid::Fixed(1),
            },
            Self::Compact => Grid::Queued(orders::SEARCH_COMPACT_DISPATCH),
            Self::Append(_) => Grid::Units(AppendRuns),
        }
    }
}
