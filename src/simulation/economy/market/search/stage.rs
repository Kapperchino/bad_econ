use super::*;
use crate::domain::{Good, Market};
use crate::simulation::capabilities::{Backend, Platform};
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
pub(in crate::simulation) enum StatusReset {
    Full,
    Active,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(in crate::simulation) enum SearchStage {
    Supply(SupplyStep),
    Prepare(PreparationRound),
    Match(MatchPlan),
    Fuel,
    BreadOffers,
    Collect(LocalCollection),
    Checkout(CheckoutStep),
    Exchange(ExchangeStep),
    Filter(FilterStep),
    Compact,
    Append(AppendSet),
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(in crate::simulation) enum SupplyStep {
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
    FoldQuotes,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(in crate::simulation) enum PreparationRound {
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
pub(in crate::simulation) enum JobQueue {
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
pub(in crate::simulation) struct MatchPlan {
    pub(in crate::simulation) source: SupplySource,
    pub(in crate::simulation) queue: JobQueue,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(in crate::simulation) enum LocalCollection {
    Staple,
    Local,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) enum OfferListing {
    Refresh,
    Indexed,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(in crate::simulation) enum CheckoutStep {
    OrderShops,
    RefreshOffers,
    ListOffers,
    Place,
    SortTiles,
    SortRanged,
    MergeTiles,
    Fill,
    Post,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(in crate::simulation) enum ExchangeStep {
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
pub(in crate::simulation) enum FilterStep {
    StockLimits,
    Buyers,
    Orders,
    Finish,
    Fold,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(in crate::simulation) enum BrokerLanes {
    Serial,
    Plane,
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
pub(in crate::simulation) struct ProgramOptions {
    pub(in crate::simulation) collection: OrderCollection,
    pub(in crate::simulation) buyers: SearchBuyers,
    pub(in crate::simulation) directory: ShopDirectory,
    pub(in crate::simulation) local_shops: Feature,
    pub(in crate::simulation) quote_source: QuoteSource,
    pub(in crate::simulation) input_offers: SupplySource,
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
            SearchStage::Supply(SupplyStep::Index | SupplyStep::EmptySort) => Self {
                directory: self.directory,
                ..defaults
            },
            SearchStage::Prepare(PreparationRound::Capture | PreparationRound::Selected) => Self {
                consumer_reserves: self.consumer_reserves,
                local_shops: self.local_shops,
                ..defaults
            },
            _ => defaults,
        }
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(in crate::simulation) struct SearchProgram {
    pub(in crate::simulation) stage: SearchStage,
    pub(in crate::simulation) options: ProgramOptions,
    pub(super) lanes: BrokerLanes,
    pub(super) suppliers: SupplierSearch,
}

impl SearchStage {
    #[cfg(test)]
    pub(in crate::simulation) fn program(self, config: &Configuration) -> SearchProgram {
        self.configured(config, ProgramOptions::default(), BrokerLanes::Serial)
    }

    pub(in crate::simulation) fn configured(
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
            Self::Match(_) | Self::Fuel | Self::BreadOffers => match config.spatial_side {
                1 if config.map_size <= config.search_radius => {
                    SupplierSearch::SingleCell { shipment_speed }
                }
                _ => SupplierSearch::Neighborhood { shipment_speed },
            },
            _ => SupplierSearch::Inactive,
        }
    }

    pub(in crate::simulation) fn lanes(self, platform: Platform, scan: ScanMode) -> BrokerLanes {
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
    AppendRuns,
    DiscoveryRuns,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::simulation) enum Grid {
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
pub(in crate::simulation) struct StageLaunch {
    pub(in crate::simulation) workgroup: Workgroup,
    pub(in crate::simulation) grid: Grid,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::simulation) struct LaunchContext {
    pub(in crate::simulation) backend: Backend,
    pub(in crate::simulation) buyers: SearchBuyers,
    pub(in crate::simulation) market: Market,
    pub(in crate::simulation) lanes: BrokerLanes,
}

const PLANE_WORKGROUP: u32 = 32;
const WIDE_WORKGROUP: u32 = 256;

impl SearchStage {
    pub(in crate::simulation) fn appends(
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
            (Self::Checkout(CheckoutStep::Place), _) => Some(AppendSet::Placed),
            (Self::Supply(SupplyStep::GrainFirms), _) => Some(AppendSet::GrainFirms),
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

    pub(in crate::simulation) fn followups(
        self,
        collection: OrderCollection,
        buyers: SearchBuyers,
    ) -> Vec<SearchStage> {
        match self {
            Self::Filter(FilterStep::Finish) => vec![Self::Filter(FilterStep::Fold)],
            _ => self
                .appends(collection, buyers)
                .map(|set| vec![Self::Append(set)])
                .unwrap_or_default(),
        }
    }

    pub(in crate::simulation) fn launch(self, context: LaunchContext) -> StageLaunch {
        StageLaunch {
            workgroup: self.workgroup(context),
            grid: match (context.buyers, context.backend) {
                (SearchBuyers::BrokerRetries, Backend::Metal) => Grid::Jobs,
                (SearchBuyers::BrokerRetries, _) => Grid::Discovery(SearchBuyers::BrokerRetries),
                (SearchBuyers::Prepared, _) => self.grid(context),
            },
        }
    }

    fn workgroup(self, context: LaunchContext) -> Workgroup {
        use SearchStage::*;
        match (self, context.backend, context.lanes) {
            (
                Prepare(PreparationRound::Selected)
                | Checkout(
                    CheckoutStep::SortTiles
                    | CheckoutStep::SortRanged
                    | CheckoutStep::RefreshOffers,
                ),
                Backend::Metal,
                _,
            )
            | (
                Match(MatchPlan {
                    source: SupplySource::Index,
                    ..
                })
                | Supply(SupplyStep::EmptySort)
                | Filter(FilterStep::Buyers)
                | Prepare(PreparationRound::First | PreparationRound::Capture)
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
            Self::Supply(step) => match step {
                SupplyStep::Index => Grid::Elements(IndexLanes),
                SupplyStep::QuoteMasks
                | SupplyStep::ListInputOffers
                | SupplyStep::IndexStapleShops => Grid::Elements(Members),
                SupplyStep::EmptySort | SupplyStep::FoldQuotes => Grid::Fixed(1),
                SupplyStep::EmptyBounds => Grid::Elements(EmptyBoundsLanes),
                SupplyStep::IndexLocalShops => Grid::Elements(LocalTiles),
                SupplyStep::GrainFirms | SupplyStep::RefreshGrain => Grid::Elements(Buyers),
                SupplyStep::RoadCandidates => Grid::Fixed(road::SIDE.pow(2)),
            },
            Self::Prepare(round) => match (round, backend) {
                (PreparationRound::Selected, Backend::Metal) => Grid::PersistentUnits(Buyers),
                (PreparationRound::Selected, _) => Grid::Queued(orders::PREPARATION_DISPATCH),
                _ => Grid::Elementwise,
            },
            Self::Match(_) => Grid::Jobs,
            Self::Fuel | Self::BreadOffers => Grid::Elements(Buyers),
            Self::Collect(_) => match backend {
                Backend::Metal => Grid::PersistentUnits(Buyers),
                _ => Grid::Units(Buyers),
            },
            Self::Checkout(step) => match step {
                CheckoutStep::OrderShops
                | CheckoutStep::ListOffers
                | CheckoutStep::RefreshOffers => Grid::Fixed(1),
                CheckoutStep::Place => Grid::Elements(Buyers),
                CheckoutStep::SortTiles | CheckoutStep::SortRanged => Grid::CheckoutTiles,
                CheckoutStep::MergeTiles | CheckoutStep::Post => Grid::Elements(SortedOrders),
                CheckoutStep::Fill => Grid::Groups(Members),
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
