use super::MarketRound;
use crate::runtime::ProfileChannel;
use crate::simulation::capabilities::{Backend, PlaneWidth};
use crate::simulation::gpu::lanes::LaneMode;
use crate::simulation::system::ITEMS;
use crate::{
    domain::{Economy, Good, Market, commerce::PORTFOLIO_SLOTS},
    simulation::{
        Simulation, Trace,
        economy::{
            EconomyStage,
            configuration::Feature,
            market::{
                indexing, orders,
                search::{
                    self, ExchangeSlots, Grid, LaunchContext, MarketSearch, OrderCollection,
                    Population, ProgramOptions, SearchBuyers, SearchColumn, SearchInputLaunch,
                    SearchRound, SearchStage, StatusReset, Workgroup,
                },
                sorting::CHECKOUT_TILE,
            },
            parameters::EmptyOrderMode,
            policy::RETAINED_LABOR_ROUND,
        },
        parallel::{self, ScanMode},
        runtime::profiling::MarketProfile,
        storage::{
            flags,
            layout::{DISCOVERY_BLOCK, QUERY_GRID, SpatialGrid},
        },
        system::{AsBufferArg, System, Tiling},
    },
};
use anyhow::Result;
use std::time::Instant;

mod frozen;

struct OrderSearch<'a> {
    round: MarketRound<'a>,
    collection: OrderCollection,
    members: usize,
    buyers: SearchBuyers,
    reservation: Reservation,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Reservation {
    Immediate,
    Deferred,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BrokerSearch {
    Disabled,
    Requests,
    Listings,
    Allocations,
}

impl BrokerSearch {
    fn new(simulation: &Simulation, round: &MarketRound<'_>) -> Self {
        use crate::domain::enterprise::CommercialNetworks;
        let networks = simulation.economy.config.commercial_networks;
        let exchange = search::exchange::applies(networks, round.market)
            && round.parameters.discovery.indexed();
        match (exchange, networks) {
            (false, _) => Self::Disabled,
            (true, CommercialNetworks::Enabled) => Self::Allocations,
            (true, CommercialNetworks::Information) => Self::Listings,
            (true, _) => Self::Requests,
        }
    }

    fn requests(self) -> bool {
        self != Self::Disabled
    }

    fn listings(self) -> bool {
        matches!(self, Self::Listings | Self::Allocations)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StapleShops {
    Indexed,
    Scanned,
}

impl StapleShops {
    const fn local_shops(self) -> Feature {
        match self {
            Self::Indexed => Feature::Enabled,
            Self::Scanned => Feature::Disabled,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum GrainSearch {
    Standard,
    FirmIndex,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Preparation {
    First,
    Repeat,
    RetainedLabor,
}

impl Preparation {
    fn new(market: Market, round: usize) -> Self {
        match (market, round) {
            (Market::Labor, RETAINED_LABOR_ROUND) => Self::RetainedLabor,
            (_, 0) => Self::First,
            _ => Self::Repeat,
        }
    }
}

impl MarketRound<'_> {
    pub(super) fn order_collection(&self, simulation: &Simulation) -> OrderCollection {
        let capabilities = simulation.device.capabilities;
        match (
            self.market,
            self.trace,
            capabilities.backend,
            self.parameters.scan,
            capabilities.plane_width(),
        ) {
            (
                Market::Consumer(
                    Good::Linen | Good::Cloth | Good::Clothes | Good::Furniture | Good::Glass,
                ),
                Trace::Discard,
                Backend::Metal,
                ScanMode::Plane,
                PlaneWidth::Fixed(32),
            ) => OrderCollection::ConsumerMask,
            _ => OrderCollection::Bitmap,
        }
    }

    pub(super) fn prepare_orders(
        self,
        simulation: &mut Simulation,
        collection: OrderCollection,
    ) -> Result<()> {
        let grain = self.prepare_supply(simulation, collection)?;
        self.collect_orders(simulation, collection, Reservation::Immediate, grain)
    }

    pub(super) fn prepare_supply(
        self,
        simulation: &mut Simulation,
        collection: OrderCollection,
    ) -> Result<GrainSearch> {
        let search = OrderSearch::new(self, simulation, collection);
        search.refresh_index(simulation, Preparation::new(self.market, self.index));
        let grain = search.grain_search(simulation);
        search.prepare_suppliers(simulation, grain)?;
        Ok(grain)
    }

    pub(super) fn collect_orders(
        self,
        simulation: &mut Simulation,
        collection: OrderCollection,
        reservation: Reservation,
        grain: GrainSearch,
    ) -> Result<()> {
        let search = OrderSearch {
            reservation,
            ..OrderSearch::new(self, simulation, collection)
        };
        let boundary = match self.market {
            Market::Labor | Market::Payroll | Market::Distribution => {
                self.prepare_proposals(simulation, Preparation::new(self.market, self.index));
                Boundary::Pending
            }
            _ => search.collect(simulation, grain)?,
        };
        match (simulation.economy.config.lanes.mode, collection, boundary) {
            (_, _, Boundary::Prepared)
            | (
                LaneMode::Batched,
                OrderCollection::Bitmap | OrderCollection::ConsumerMask,
                Boundary::Pending,
            ) => Ok(()),
            _ => simulation.each_lane(|simulation| {
                self.launch_stage(simulation, EconomyStage::MarketBoundary, 1);
                Ok(())
            }),
        }
    }

    pub(super) fn finish_collection(
        self,
        simulation: &mut Simulation,
        collection: OrderCollection,
    ) -> Result<()> {
        match collection {
            OrderCollection::Bitmap | OrderCollection::ConsumerMask => {
                match OrderSearch::new(self, simulation, collection).finish_orders(simulation)? {
                    Boundary::Pending => {
                        self.launch_stage(simulation, EconomyStage::MarketBoundary, 1)
                    }
                    Boundary::Prepared => (),
                }
                Ok(())
            }
            OrderCollection::InputTile | OrderCollection::InputQueue => Ok(()),
        }
    }

    pub(super) fn checkout_tile(mut self, simulation: &Simulation) -> u32 {
        self.parameters.sort_source =
            orders::ScratchRegion::AlternatePeers.start(self.count) as u32;
        let search = OrderSearch::new(self, simulation, OrderCollection::Bitmap);
        for stage in [
            SearchStage::RefreshBreadOffers,
            SearchStage::PlaceBreadOrders,
        ] {
            search.launch(simulation, stage);
        }
        self.sort_tiles(simulation, &search, self.parameters.sort_count as usize);
        search.launch(simulation, SearchStage::FillBreadOrders);
        search.launch(simulation, SearchStage::PostBreadOrders);
        self.parameters.sort_source
    }

    pub(super) fn fill_checkout(self, simulation: &Simulation) {
        OrderSearch::new(self, simulation, OrderCollection::Bitmap)
            .launch(simulation, SearchStage::FillBreadOrders);
    }

    pub(super) fn sort_input_queue(mut self, simulation: &Simulation, limit: usize) -> u32 {
        self.parameters.sort_count = limit as u32;
        let search = OrderSearch::new(self, simulation, OrderCollection::InputQueue);
        self.parameters.sort_source =
            orders::ScratchRegion::AlternatePeers.start(self.count) as u32;
        self.sort_tiles(simulation, &search, limit);
        self.parameters.sort_source
    }

    fn sort_tiles(&self, simulation: &Simulation, search: &OrderSearch<'_>, limit: usize) {
        match TileSort::new(limit) {
            TileSort::Single => search.launch(simulation, SearchStage::SortRangedTile),
            TileSort::Merged => {
                search.launch(simulation, SearchStage::SortOrderTiles);
                search.launch(simulation, SearchStage::MergeOrderTiles);
                self.launch_stage(simulation, EconomyStage::QueueRanges, limit);
            }
        }
    }

    fn prepare_proposals(self, simulation: &Simulation, preparation: Preparation) {
        let stage = match preparation {
            Preparation::RetainedLabor => EconomyStage::ProposeRetainedCompact,
            _ => EconomyStage::ProposeCompact,
        };
        self.launch_stage(simulation, stage, self.count);
        parallel::scan(
            &simulation.device,
            &simulation.market.work.scratch,
            orders::ScratchRegion::Totals.start(self.count),
            self.count.div_ceil(simulation.device.workgroup as usize),
        );
        self.launch_stage(simulation, EconomyStage::GroupCompactFill, self.count);
    }

    pub(super) fn reserve_broker_capacity(
        self,
        simulation: &Simulation,
        collection: OrderCollection,
    ) {
        if let BrokerSearch::Allocations = BrokerSearch::new(simulation, &self) {
            OrderSearch::new(self, simulation, collection)
                .launch(simulation, SearchStage::ReserveBrokerCapacity);
        }
    }

    pub(super) fn compact_sparse_input(self, simulation: &Simulation) {
        let search = OrderSearch::new(self, simulation, OrderCollection::Bitmap);
        search.scan_successes(simulation);
        search.launch(simulation, SearchStage::Compact);
    }
}

impl<'a> OrderSearch<'a> {
    fn new(round: MarketRound<'a>, simulation: &Simulation, collection: OrderCollection) -> Self {
        let members = match (round.market, simulation.economy.config.home_mode) {
            (
                Market::Household | Market::Consumer(Good::Bread) | Market::Input(Good::Bread),
                Feature::Disabled,
            ) => round.count,
            _ => simulation.metadata.actors.firms(),
        };
        Self {
            round,
            collection,
            members,
            buyers: SearchBuyers::Prepared,
            reservation: Reservation::Immediate,
        }
    }

    fn shop_directory(&self, simulation: &Simulation) -> search::ShopDirectory {
        use search::{ConsumerReserves, ShopDirectory};
        match (
            simulation.economy.config.separate_stores,
            self.round.consumer_reserves(simulation),
        ) {
            (Feature::Enabled, ConsumerReserves::Capture) => ShopDirectory::Save,
            (Feature::Enabled, ConsumerReserves::Cached) => ShopDirectory::Reuse,
            _ => ShopDirectory::Build,
        }
    }

    fn refresh_index(&self, simulation: &Simulation, preparation: Preparation) {
        let refresh = match (self.round.market, preparation) {
            (Market::Household, Preparation::Repeat) => {
                simulation.economy.config.separate_stores == Feature::Disabled
            }
            (
                Market::Labor
                | Market::Household
                | Market::Input(Good::Bread)
                | Market::Consumer(Good::Bread),
                Preparation::First | Preparation::Repeat,
            )
            | (Market::Input(_) | Market::Consumer(_), Preparation::First) => true,
            _ => false,
        };
        if refresh && self.shop_directory(simulation) != search::ShopDirectory::Reuse {
            let cells = SpatialGrid::market(simulation.scenario.config()).cells() as usize;
            self.round
                .launch_stage(simulation, EconomyStage::IndexCount, self.members);
            self.round
                .profile
                .measure(&simulation.device, "SEARCH", "BuildSupplierIndex", || {
                    parallel::scan(
                        &simulation.device,
                        &simulation.market.work.scratch,
                        self.round.count,
                        self.members.div_ceil(simulation.device.workgroup as usize),
                    );
                    indexing::MarketIndex::launch_tiled(
                        &simulation.device,
                        Tiling::whole(
                            ITEMS,
                            self.members.max(cells + 1),
                            simulation.device.workgroup,
                        ),
                        |_| indexing::IndexInputLaunch {
                            config: simulation.economy.config.launch(),
                            spatial: simulation.economy.spatial.buffer_arg(),
                            scratch: simulation.market.work.scratch.buffer_arg(),
                            control: simulation.economy.control.buffer_arg(),
                            parameters: self.round.parameters.launch(),
                        },
                    );
                });
        }
    }

    fn indexes_bread(&self, simulation: &Simulation) -> bool {
        self.round.pools_checkout(simulation)
            && simulation.economy.config.spatial_side == 1
            && simulation.device.capabilities.metal()
    }

    fn input_offers(&self, simulation: &Simulation) -> Option<search::SupplySource> {
        match (
            self.round.market,
            self.round.count,
            simulation.device.capabilities.backend,
            BrokerSearch::new(simulation, &self.round),
        ) {
            (Market::Input(Good::Bread | Good::Grain | Good::Flour), _, _, _) => None,
            (Market::Input(_), 4096.., Backend::Metal, BrokerSearch::Disabled) => {
                Some(search::SupplySource::Listed)
            }
            (Market::Input(_), 4096.., Backend::Metal, _) => Some(search::SupplySource::Exchange),
            _ => None,
        }
    }

    fn staple_shops(&self, simulation: &Simulation) -> StapleShops {
        let config = &simulation.economy.config;
        let capabilities = simulation.device.capabilities;
        match (
            (self.round.market, config.economy),
            capabilities.backend,
            capabilities.plane_width(),
            (config.home_mode, config.separate_stores),
            self.round.trace,
            self.round.count,
            config.spatial_side,
        ) {
            (
                (Market::Input(Good::Flour), _) | (Market::Input(Good::Grain), Economy::Industrial),
                Backend::Metal,
                PlaneWidth::Fixed(32),
                (Feature::Enabled, Feature::Enabled),
                Trace::Discard,
                4096..,
                1,
            ) => StapleShops::Indexed,
            _ => StapleShops::Scanned,
        }
    }

    fn grain_search(&self, simulation: &Simulation) -> GrainSearch {
        match (
            self.round.market,
            simulation.economy.config.home_mode,
            simulation.economy.config.spatial_side,
            self.round.count,
            self.round.parameters.scan,
            simulation.device.capabilities.planes.min,
        ) {
            (Market::Input(Good::Grain), Feature::Enabled, 1, 4096.., ScanMode::Plane, 32)
                if simulation.economy.config.economy != Economy::Industrial =>
            {
                GrainSearch::FirmIndex
            }
            _ => GrainSearch::Standard,
        }
    }

    fn quote_source(&self, simulation: &Simulation) -> search::QuoteSource {
        use search::QuoteSource;
        let capacity = self.round.count / self.members.max(1);
        match (
            self.round.market,
            self.round.count,
            simulation.economy.config.spatial_side,
            capacity,
        ) {
            (
                Market::Consumer(
                    Good::Wood | Good::Coal | Good::LuxuryClothes | Good::LuxuryFurniture,
                ),
                4096..,
                side,
                words,
            ) => match (side, words) {
                (1, words) if words >= 3 + search::QUOTE_MASK_WORDS as usize => QuoteSource::Masked,
                (_, 3..) => QuoteSource::Indexed,
                _ => QuoteSource::FromLedger,
            },
            _ => QuoteSource::FromLedger,
        }
    }

    fn prepare_suppliers(&self, simulation: &mut Simulation, grain: GrainSearch) -> Result<()> {
        if matches!(
            self.round.market,
            Market::Input(Good::Bread) | Market::Consumer(_) | Market::Household
        ) {
            self.launch(simulation, SearchStage::Index);
            if let Market::Input(Good::Bread) | Market::Household = self.round.market {
                self.launch(simulation, SearchStage::FoldQuotes);
            }
            if self.quote_source(simulation) == search::QuoteSource::Masked {
                self.launch(simulation, SearchStage::QuoteMasks);
            }
        }
        if self.input_offers(simulation) == Some(search::SupplySource::Listed) {
            self.launch(simulation, SearchStage::ListInputOffers);
        }
        if self.indexes_bread(simulation) {
            if self.round.index == 0 {
                self.launch(simulation, SearchStage::OrderShopsByPrice);
            }
            self.launch(simulation, SearchStage::ListBreadOffers);
        }
        if let StapleShops::Indexed = self.staple_shops(simulation) {
            if self.round.index == 0 {
                self.launch(simulation, SearchStage::IndexLocalShops);
            }
            self.launch(simulation, SearchStage::IndexStapleShops);
        }
        if let GrainSearch::FirmIndex = grain {
            let stage = match self.round.index {
                0 => SearchStage::GrainFirms,
                _ => SearchStage::RefreshGrainSupply,
            };
            self.launch(simulation, stage);
        }
        if let Market::Consumer(_) = self.round.market {
            self.launch(simulation, SearchStage::EmptySort);
            self.launch(simulation, SearchStage::EmptyBounds);
            self.report_supply(simulation)?;
        }
        Ok(())
    }

    fn collect(&self, simulation: &mut Simulation, grain: GrainSearch) -> Result<Boundary> {
        use SearchStage::*;
        let preparation = match (
            self.round.market,
            self.round.index,
            simulation.matching_rounds(self.round.market),
            self.round.trace,
        ) {
            (Market::Household, 0, _, _) if self.round.pools_checkout(simulation) => {
                PrepareCandidates
            }
            (Market::Household, _, _, _) if self.round.pools_checkout(simulation) => {
                PrepareSelected
            }
            (Market::Household, 1.., _, _) => ContinueBreadOrders,
            (Market::Input(_), 0, 1, Trace::Discard) => Prepare,
            (Market::Input(_) | Market::Consumer(_), 0, _, _) => PrepareCandidates,
            (Market::Input(_) | Market::Consumer(_), _, _, _) => PrepareSelected,
            _ => Prepare,
        };
        let brokers = BrokerSearch::new(simulation, &self.round);
        if brokers.requests() {
            self.launch(simulation, ResetExchangeQuotes);
        }
        if brokers.listings() {
            self.launch(simulation, BuildExchangeQuotes);
        }
        self.launch_prepared(simulation, preparation)?;
        if brokers.listings() {
            if self.round.index == 0 {
                simulation.each_lane(|simulation| {
                    self.round.profile.measure(
                        &simulation.device,
                        "SEARCH",
                        "LocateCustomers",
                        || search::exchange::locate_customers(simulation, &self.round.parameters),
                    );
                    Ok(())
                })?;
            }
            self.launch(simulation, ShareExchangeListings);
            self.launch(simulation, ForwardExchangeListings);
            self.launch(simulation, ExtendExchangeListings);
        }
        if brokers.requests() {
            self.search_brokers(simulation, RequestBroker)?;
            self.launch(simulation, QueueBrokerDiscovery);
        }
        if brokers.listings() {
            self.search_brokers(simulation, DiscoverBrokers)?;
        }
        self.report_input_quotes(simulation)?;
        if let (OrderCollection::ConsumerMask, 262_144.., 1) = (
            self.collection,
            self.round.count,
            simulation.economy.config.spatial_side,
        ) {
            self.launch(simulation, RoadCandidates);
        }
        let stage = match (self.round.market, grain) {
            _ if self.input_offers(simulation).is_some() => SearchInputOffers,
            _ if self.indexes_bread(simulation) => SearchBreadOffers,
            (Market::Household, _) => SearchBreadPool,
            (Market::Consumer(_), _) => SearchSpatialFuel,
            (Market::Input(Good::Bread), _) => SearchIndexed,
            _ if self.staple_shops(simulation) == StapleShops::Indexed => {
                self.launch(simulation, CollectStaple);
                SearchStapleFirms
            }
            (Market::Input(Good::Grain), GrainSearch::FirmIndex) => SearchGrain,
            (Market::Input(Good::Flour | Good::Grain), GrainSearch::Standard)
                if self.round.count >= 262_144 && simulation.device.capabilities.metal() =>
            {
                self.launch(simulation, CollectLocal);
                SearchUnmatched
            }
            _ => Search,
        };
        self.launch(simulation, stage);
        if let BrokerSearch::Allocations = brokers {
            simulation.each_lane(|simulation| self.allocate_broker_requests(simulation))?;
            self.launch(simulation, QueueBrokerShortfalls);
            self.launch(simulation, RetryBrokerCapacity);
            self.launch(simulation, DiscoverRetryBrokers);
            let retry = Self {
                buyers: SearchBuyers::BrokerRetries,
                ..*self
            };
            retry.launch(simulation, stage);
            simulation.each_lane(|simulation| retry.allocate_broker_requests(simulation))?;
            self.launch(simulation, PublishBrokerOrders);
            match self.reservation {
                Reservation::Immediate => self.launch(simulation, ReserveBrokerCapacity),
                Reservation::Deferred => (),
            }
        }
        self.filter_orders(simulation)?;
        match (simulation.economy.config.lanes.mode, self.collection) {
            (LaneMode::Batched, OrderCollection::Bitmap | OrderCollection::ConsumerMask) => {
                Ok(Boundary::Pending)
            }
            _ => self.finish_orders(simulation),
        }
    }

    fn finish_orders(&self, simulation: &mut Simulation) -> Result<Boundary> {
        use SearchStage::*;
        if matches!(
            self.collection,
            OrderCollection::Bitmap | OrderCollection::ConsumerMask
        ) {
            simulation.each_lane(|simulation| {
                self.scan_successes(simulation);
                self.launch(simulation, Compact);
                Ok(())
            })?;
        }
        let boundary = match (
            self.round.parameters.empty_orders,
            simulation.economy.config.lanes.mode,
        ) {
            (EmptyOrderMode::FeedbackOnly, LaneMode::Single) => {
                self.launch_filtered(simulation);
                Boundary::Prepared
            }
            (EmptyOrderMode::FeedbackOnly, LaneMode::Batched) => {
                self.launch(simulation, FinishFiltered);
                Boundary::Pending
            }
            (EmptyOrderMode::Settle, _) => Boundary::Pending,
        };
        self.report_orders(simulation)?;
        Ok(boundary)
    }

    fn launch_filtered(&self, simulation: &Simulation) {
        let stage = SearchStage::FinishFiltered;
        let started = Instant::now();
        self.round
            .profile
            .measure(&simulation.device, "SEARCH", stage, || {
                self.dispatch(simulation, stage);
                let device = &simulation.device;
                let count = self.round.count;
                search::FilteredBoundary::launch_tiled(
                    device,
                    Tiling::whole(ITEMS, device.workgroup as usize, device.workgroup),
                    |_| search::FilteredBoundaryInputLaunch {
                        config: simulation.economy.config.launch(),
                        spatial: simulation.economy.spatial.buffer_arg(),
                        scratch: simulation.market.work.scratch.buffer_arg(),
                        control: simulation.economy.control.buffer_arg(),
                        dispatches: simulation.market.searches.dispatches.buffer_arg(),
                        parameters: self.round.parameters.launch(),
                        preparation_resets: orders::preparation_resets(count),
                        shape: orders::DispatchShape::new(
                            device,
                            count,
                            orders::PreparationWorkgroup::Native,
                        ),
                    },
                );
            });
        self.round
            .report_stage(simulation, "SEARCH", stage, started);
    }

    fn allocate_broker_requests(&self, simulation: &Simulation) -> Result<()> {
        match (self.round.profile, self.buyers) {
            (MarketProfile::Frozen, SearchBuyers::Prepared) => self.compare_allocators(simulation),
            (_, buyers) => {
                let stage = match buyers {
                    SearchBuyers::Prepared => "AllocateSelected",
                    SearchBuyers::BrokerRetries => "AllocateRetries",
                };
                self.round
                    .profile
                    .measure(&simulation.device, "BROKER", stage, || {
                        simulation
                            .economy
                            .config
                            .commercial_orders
                            .allocate_grouped(simulation.gpu(), &self.round.parameters, self.buyers)
                    });
                Ok(())
            }
        }
    }

    fn filter_orders(&self, simulation: &mut Simulation) -> Result<()> {
        match (self.round.parameters.empty_orders, self.collection) {
            (EmptyOrderMode::FeedbackOnly, OrderCollection::ConsumerMask) => {
                self.reduce_successes(simulation, SuccessRegion::Samples)?;
                self.launch(simulation, SearchStage::StockLimits);
                self.launch(simulation, SearchStage::FilterBuyers);
                self.reduce_successes(simulation, SuccessRegion::Filters)
            }
            (EmptyOrderMode::FeedbackOnly, _) => {
                self.launch(simulation, SearchStage::FilterEmpty);
                self.reduce_successes(simulation, SuccessRegion::Filters)
            }
            (EmptyOrderMode::Settle, _) => Ok(()),
        }
    }

    fn reduce_successes(&self, simulation: &mut Simulation, region: SuccessRegion) -> Result<()> {
        simulation.each_lane(|simulation| {
            self.round
                .profile
                .measure(&simulation.device, "SEARCH", region, || {
                    sort_success_region(simulation, region, self.collection)
                });
            Ok(())
        })
    }

    fn scan_successes(&self, simulation: &Simulation) {
        self.round
            .profile
            .measure(&simulation.device, "SEARCH", "ScanSuccesses", || {
                search::assemble_successes(
                    &simulation.device,
                    &simulation.market.searches.successes,
                    self.round.count,
                    simulation.economy.config.actors,
                );
                parallel::scan(
                    &simulation.device,
                    &simulation.market.searches.successes,
                    orders::search_counts_offset(self.round.count),
                    orders::search_blocks(self.round.count),
                )
            });
    }

    fn launch_prepared(&self, simulation: &mut Simulation, stage: SearchStage) -> Result<()> {
        match (
            simulation.economy.config.lanes.mode,
            search::BoundarySet::of(stage),
        ) {
            (LaneMode::Single, Some(set)) => {
                self.launch_bounded(simulation, stage, set);
                Ok(())
            }
            _ => {
                self.launch(simulation, stage);
                simulation.each_lane(|simulation| {
                    self.round
                        .launch_stage(simulation, EconomyStage::MarketBoundary, 1);
                    Ok(())
                })
            }
        }
    }

    fn launch_bounded(
        &self,
        simulation: &Simulation,
        stage: SearchStage,
        set: search::BoundarySet,
    ) {
        let started = Instant::now();
        let family = match self.buyers {
            SearchBuyers::Prepared => "SEARCH",
            SearchBuyers::BrokerRetries => "RETRY_SEARCH",
        };
        self.round
            .profile
            .measure(&simulation.device, family, stage, || {
                self.dispatch(simulation, stage);
                self.dispatch_boundary(simulation, set);
            });
        self.round.report_stage(simulation, family, stage, started);
    }

    fn dispatch_boundary(&self, simulation: &Simulation, set: search::BoundarySet) {
        let device = &simulation.device;
        let launch = SearchStage::Append(set.set()).launch(LaunchContext {
            backend: device.capabilities.backend,
            buyers: self.buyers,
            round: SearchRound::new(self.round.index),
            market: self.round.market,
        });
        let workgroup = match launch.workgroup {
            Workgroup::Device => device.workgroup,
            Workgroup::Fixed(size) => size,
        };
        let count = self.round.count;
        search::AppendBoundary::launch_tiled(
            device,
            self.grid(simulation, launch.grid, workgroup),
            |_| search::BoundaryInputLaunch {
                scratch: simulation.market.work.scratch.buffer_arg(),
                searches: simulation.market.searches.requests.buffer_arg(),
                control: simulation.economy.control.buffer_arg(),
                dispatches: simulation.market.searches.dispatches.buffer_arg(),
                actors: simulation.economy.config.actors,
                preparation_resets: orders::preparation_resets(count),
                set,
                scan: self.round.parameters.scan,
                collection: self.collection,
                shape: orders::DispatchShape::new(
                    device,
                    count,
                    orders::PreparationWorkgroup::Native,
                ),
            },
        );
    }

    fn launch(&self, simulation: &Simulation, stage: SearchStage) {
        let started = Instant::now();
        let family = match self.buyers {
            SearchBuyers::Prepared => "SEARCH",
            SearchBuyers::BrokerRetries => "RETRY_SEARCH",
        };
        self.round
            .profile
            .measure(&simulation.device, family, stage, || {
                self.dispatch(simulation, stage);
                stage
                    .followups(self.collection, self.buyers)
                    .into_iter()
                    .for_each(|followup| self.dispatch(simulation, followup));
            });
        self.round.report_stage(simulation, family, stage, started);
    }

    fn dispatch(&self, simulation: &Simulation, stage: SearchStage) {
        let capabilities = simulation.device.capabilities;
        let stage = stage.specialized(capabilities, self.round.parameters.scan);
        let launch = stage.launch(LaunchContext {
            backend: capabilities.backend,
            buyers: self.buyers,
            round: SearchRound::new(self.round.index),
            market: self.round.market,
        });
        let workgroup = match launch.workgroup {
            Workgroup::Device => simulation.device.workgroup,
            Workgroup::Fixed(size) => size,
        };
        let status_reset = match (self.round.market, self.round.trace) {
            (Market::Input(_) | Market::Consumer(Good::Coal | Good::Wood), _)
            | (_, Trace::Discard) => StatusReset::Active,
            (_, Trace::Record) => StatusReset::Full,
        };
        let program =
            stage.configured(&simulation.economy.config, self.program_options(simulation));
        MarketSearch::launch_tiled(
            &simulation.device,
            simulation
                .economy
                .config
                .lanes
                .spread(self.grid(simulation, launch.grid, workgroup)),
            |_| SearchInputLaunch {
                state: simulation.economy.state.buffer_arg(),
                actors: simulation.economy.actors.buffer_arg(),
                config: simulation.economy.config.launch(),
                tables: simulation.economy.config.commercial_tables(),
                spatial: simulation.economy.spatial.buffer_arg(),
                proposals: simulation.market.work.proposals.buffer_arg(),
                searches: simulation.market.searches.requests.buffer_arg(),
                successes: simulation.market.searches.successes.buffer_arg(),
                scratch: simulation.market.work.scratch.buffer_arg(),
                control: simulation.economy.control.buffer_arg(),
                parameters: self.round.parameters.launch(),
                program,
                status_reset,
            },
        );
    }

    fn program_options(&self, simulation: &Simulation) -> ProgramOptions {
        ProgramOptions {
            collection: self.collection,
            buyers: self.buyers,
            directory: self.shop_directory(simulation),
            local_shops: self.staple_shops(simulation).local_shops(),
            quote_source: self.quote_source(simulation),
            input_offers: self
                .input_offers(simulation)
                .unwrap_or(search::SupplySource::Listed),
            commercial_metrics: self.round.parameters.commercial_metrics,
            consumer_reserves: self.round.consumer_reserves(simulation),
        }
    }

    fn population(&self, simulation: &Simulation, population: Population) -> usize {
        let config = &simulation.economy.config;
        let count = self.round.count;
        let homes = config.first_firm as usize;
        match population {
            Population::Buyers => count,
            Population::BuyerMasks => count.div_ceil(32),
            Population::Members => self.members,
            Population::IndexLanes => {
                self.members.div_ceil(DISCOVERY_BLOCK as usize)
                    * simulation.device.workgroup as usize
            }
            Population::EmptyBoundsLanes => {
                search::empty_bounds_invocations(self.members, self.round.parameters.scan)
            }
            Population::SortedOrders => self.round.parameters.sort_count as usize,
            Population::Brokers => config.broker_directory.actors.len(),
            Population::BrokerSlots => config.broker_directory.actors.len() * PORTFOLIO_SLOTS,
            Population::Exchange(ExchangeSlots::Firms) => (count - homes).max(256),
            Population::Exchange(ExchangeSlots::FirmsOrHomes) => {
                (count - homes).max(homes).max(256)
            }
            Population::LocalTiles => QUERY_GRID.pow(2) as usize,
            Population::Firms => count - homes,
            Population::AppendRuns => count.div_ceil(search::APPEND_RUN as usize),
            Population::DiscoveryRuns => {
                count.div_ceil(search::APPEND_RUN as usize)
                    + crate::simulation::gpu::device::MAX_WORKGROUP_SIZE as usize
            }
        }
    }

    fn grid(&self, simulation: &Simulation, grid: Grid, workgroup: u32) -> Tiling {
        let device = &simulation.device;
        let dispatches = &simulation.market.searches.dispatches;
        let count = self.round.count;
        let groups = |groups: usize| Tiling::whole(ITEMS, groups * workgroup as usize, workgroup);
        match grid {
            Grid::Fixed(count) => groups(count as usize),
            Grid::Elements(population) => Tiling::whole(
                ITEMS,
                self.population(simulation, population),
                device.workgroup,
            ),
            Grid::Elementwise => Tiling::whole(ITEMS, count, workgroup),
            Grid::Units(population) => {
                Tiling::whole(ITEMS, self.population(simulation, population), workgroup)
            }
            Grid::Groups(population) => groups(self.population(simulation, population)),
            Grid::PersistentUnits(population) => self.persistent(
                simulation,
                Tiling::whole(ITEMS, self.population(simulation, population), workgroup),
            ),
            Grid::PersistentGroups(population) => {
                self.persistent(simulation, groups(self.population(simulation, population)))
            }
            Grid::CheckoutTiles => groups(
                self.round
                    .parameters
                    .sort_count
                    .div_ceil(CHECKOUT_TILE as u32) as usize,
            ),
            Grid::Jobs => {
                let tiling = Tiling::whole(ITEMS, count * workgroup as usize, workgroup);
                match device.capabilities.backend {
                    Backend::Metal => self.persistent(simulation, tiling),
                    _ => orders::dispatch(dispatches, orders::SEARCH_DISPATCH, tiling),
                }
            }
            Grid::Queued(slot) => orders::dispatch(
                dispatches,
                slot,
                Tiling::whole(
                    ITEMS,
                    count.div_ceil(workgroup as usize) * workgroup as usize,
                    workgroup,
                ),
            ),
            Grid::Discovery(stage) => simulation
                .economy
                .config
                .commercial_orders
                .discovery_dispatch(device, &simulation.economy.config, stage, workgroup),
        }
    }

    fn persistent(&self, simulation: &Simulation, tiling: Tiling) -> Tiling {
        match simulation.economy.config.lanes.mode {
            LaneMode::Batched => tiling,
            LaneMode::Single => tiling.persistent(&simulation.device),
        }
    }

    fn report_supply(&self, simulation: &mut Simulation) -> Result<()> {
        if simulation.profiling(ProfileChannel::Supply) {
            let suppliers = simulation.device.read_range(
                &simulation.economy.spatial,
                SpatialGrid::market(simulation.scenario.config()).cells() as usize,
                1,
            )?[0];
            let words = simulation.device.read_range(
                &simulation.market.work.scratch,
                0,
                suppliers as usize * search::SupplyRecord::WORDS,
            )?;
            let records: &[search::SupplyRecord] = bytemuck::cast_slice(&words);
            let stocked = records.iter().filter(|record| record.offered()).count();
            let empty = records
                .iter()
                .filter(|record| record.unstocked_producer())
                .count();
            eprintln!(
                "SUPPLY {:?} {} suppliers={suppliers} stocked={stocked} empty={empty}",
                self.round.market, self.round.index,
            );
        }
        Ok(())
    }

    fn report_input_quotes(&self, simulation: &mut Simulation) -> Result<()> {
        if let (Market::Input(Good::Bread), true) = (
            self.round.market,
            simulation.profiling(ProfileChannel::Supply),
        ) {
            let count = self.round.count;
            let words = simulation.device.read_range(
                &simulation.economy.control,
                0,
                search::MINIMUM_QUOTE_WORD + 1,
            )?;
            let column = |column: SearchColumn| column as usize * count;
            let requests = simulation.device.read_range(
                &simulation.market.searches.requests,
                0,
                column(SearchColumn::Prepared),
            )?;
            let minimum_quote = u64::from(words[search::MINIMUM_QUOTE_WORD]);
            let searches = words[orders::SEARCHES_WORD];
            let jobs = column(SearchColumn::Jobs);
            let unaffordable = requests[jobs..jobs + searches as usize]
                .iter()
                .filter(|&&buyer| {
                    let buyer = buyer as usize;
                    let cash = u64::from(requests[column(SearchColumn::PowerLow) + buyer])
                        | (u64::from(requests[column(SearchColumn::PowerHigh) + buyer]) << 32);
                    cash < minimum_quote
                })
                .count();
            eprintln!(
                "INPUT_QUOTE {:?} {} minimum={minimum_quote} searches={searches} unaffordable={unaffordable}",
                self.round.market, self.round.index,
            );
        }
        Ok(())
    }

    fn report_orders(&self, simulation: &mut Simulation) -> Result<()> {
        if simulation.profiling(ProfileChannel::Supply) {
            let words = simulation.device.read_range(
                &simulation.economy.control,
                0,
                orders::EMPTY_ORDERS_WORD + 1,
            )?;
            eprintln!(
                "ORDER_STATS {:?} {} mode={:?} fallback={} searches={} constructed={} completed={} frontier={}",
                self.round.market,
                self.round.index,
                self.round.parameters.empty_orders,
                words[orders::WIDE_ORDERS_WORD] | words[orders::EMPTY_ORDERS_WORD],
                words[orders::SEARCHES_WORD],
                words[flags::CONSTRUCTED_EVENTS_WORD],
                words[flags::COMPLETED_WORD],
                words[flags::PROGRESS_WORD],
            );
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
enum Boundary {
    Pending,
    Prepared,
}

#[derive(Clone, Copy, Debug)]
enum TileSort {
    Single,
    Merged,
}

impl TileSort {
    fn new(limit: usize) -> Self {
        match limit > CHECKOUT_TILE {
            true => Self::Merged,
            false => Self::Single,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum SuccessRegion {
    Samples,
    Filters,
}

fn sort_success_region(
    simulation: &Simulation,
    region: SuccessRegion,
    collection: OrderCollection,
) {
    use crate::simulation::gpu::tensor::word_slice;
    use crate::simulation::parallel::scatter::{
        Fold, Folds, ScatterGroups, ScatterSink, SinkOffsets,
    };
    let actors = simulation.economy.config.actors as usize;
    let successes = &simulation.market.searches.successes;
    let prefix = (successes.meta.num_elements() - 2 * actors) as u32;
    let device = &simulation.device;
    match region {
        SuccessRegion::Samples => {
            let items = orders::sample_items(actors);
            ScatterGroups::over(
                word_slice(
                    successes,
                    orders::success_samples_offset(actors),
                    ScatterGroups::words(items, actors),
                ),
                items,
                actors,
            )
            .reduce(
                device,
                Folds {
                    first: Fold::Sum,
                    second: Fold::Maximum,
                },
                ScatterSink::Pair,
                successes,
                SinkOffsets {
                    primary: prefix,
                    secondary: 0,
                },
            )
        }
        SuccessRegion::Filters => ScatterGroups::over(
            word_slice(
                successes,
                orders::success_filters_offset(actors),
                ScatterGroups::words(actors, actors),
            ),
            actors,
            actors,
        )
        .reduce(
            device,
            Folds {
                first: Fold::Sum,
                second: Fold::Sum,
            },
            match collection {
                OrderCollection::ConsumerMask => ScatterSink::CountsAndKept,
                _ => ScatterSink::Counts,
            },
            successes,
            SinkOffsets {
                primary: orders::filtered_counts_offset(actors) as u32,
                secondary: prefix,
            },
        ),
    }
}
