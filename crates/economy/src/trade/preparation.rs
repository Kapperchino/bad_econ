use super::{CheckoutPool, LargeTier, MarketRound, MarketScale};
use crate::scratch;
use crate::{
    EconomyStage,
    configuration::HomeProduction,
    market::{
        indexing, orders,
        search::{
            self, BrokerLanes, CheckoutStep, ExchangeSlots, ExchangeStep, FilterStep, Grid,
            JobQueue, LaunchContext, LocalCollection, MarketSearch, MatchPlan, OrderCollection,
            Population, PreparationRound, ProgramOptions, SearchBuyers, SearchInputLaunch,
            SearchStage, StapleShops, StatusReset, SupplySource, SupplyStep, Workgroup,
            exchange::Propagation,
            quotes::{QUOTE_MASK_WORDS, QuoteSource},
        },
        sorting::CHECKOUT_TILE,
    },
    parameters::EmptyOrderMode,
    policy::RETAINED_LABOR_ROUND,
    spatial::{DISCOVERY_BLOCK, QUERY_GRID, SpatialGrid},
    subsystem::Trace,
    world::World,
};
use anyhow::Result;
use bad_econ_compute::capabilities::{Backend, Platform};
use bad_econ_compute::system::ITEMS;
use bad_econ_compute::{
    parallel::{self, ScanMode},
    system::{AsBufferArg, System, Tiling},
};
use bad_econ_domain::{Economy, Good, Market, StoreNetwork, commerce::PORTFOLIO_SLOTS};

struct OrderSearch {
    round: MarketRound,
    collection: OrderCollection,
    members: usize,
    buyers: SearchBuyers,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BrokerSearch {
    Disabled,
    Requests,
    Listings,
    Allocations,
}

impl BrokerSearch {
    fn new(world: &World, round: &MarketRound) -> Self {
        use bad_econ_domain::enterprise::CommercialNetworks;
        let networks = world.economy.config.commercial_networks;
        let exchange = search::exchange::applies(networks, round.market);
        match (exchange, networks) {
            (false, _) => Self::Disabled,
            (true, CommercialNetworks::Enabled) => Self::Allocations,
            (true, CommercialNetworks::Information) => Self::Listings,
            (true, _) => Self::Requests,
        }
    }

    fn opening(self) -> &'static [ExchangeStep] {
        match self {
            Self::Disabled => &[],
            Self::Requests => &[ExchangeStep::Reset],
            Self::Listings | Self::Allocations => &[ExchangeStep::Reset, ExchangeStep::List],
        }
    }

    fn closing(self) -> &'static [ExchangeStep] {
        match self {
            Self::Disabled => &[],
            Self::Requests => &[ExchangeStep::Request, ExchangeStep::Enqueue],
            Self::Listings | Self::Allocations => &[
                ExchangeStep::Share(Propagation::First),
                ExchangeStep::Share(Propagation::Second),
                ExchangeStep::Share(Propagation::Third),
                ExchangeStep::Request,
                ExchangeStep::Enqueue,
                ExchangeStep::Discover(SearchBuyers::Prepared),
            ],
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

#[derive(Clone, Copy)]
pub(super) struct OrderPreparation {
    pub(super) round: MarketRound,
}

impl OrderPreparation {
    pub(super) fn order_collection(&self, world: &World) -> OrderCollection {
        let capabilities = world.device.capabilities;
        match (
            self.round.market,
            self.round.trace,
            capabilities.platform,
            self.round.parameters.scan,
        ) {
            (
                Market::Consumer(
                    Good::Linen | Good::Cloth | Good::Clothes | Good::Furniture | Good::Glass,
                ),
                Trace::Discard,
                Platform::MetalSimdgroups,
                ScanMode::Plane,
            ) => OrderCollection::ConsumerMask,
            _ => OrderCollection::Bitmap,
        }
    }

    pub(super) fn prepare_orders(
        self,
        world: &mut World,
        collection: OrderCollection,
    ) -> Result<()> {
        let search = OrderSearch::new(self.round, world, collection);
        let preparation = Preparation::new(self.round.market, self.round.round.index());
        search.refresh_index(world, preparation);
        let grain = search.grain_search(world);
        search.prepare_suppliers(world, grain);
        let boundary = match self.round.market {
            Market::Labor | Market::Payroll => {
                self.prepare_proposals(world, preparation);
                Boundary::Pending
            }
            _ => search.collect(world, grain)?,
        };
        match boundary {
            Boundary::Prepared => (),
            Boundary::Pending => self.round.launch_market_boundary(world),
        }
        Ok(())
    }

    pub(super) fn checkout_tile(mut self, world: &World) -> u32 {
        self.round.parameters.sort_source =
            scratch::ScratchRegion::AlternatePeers.start(self.round.count) as u32;
        let search = OrderSearch::new(self.round, world, OrderCollection::Bitmap);
        for step in [CheckoutStep::RefreshOffers, CheckoutStep::Place] {
            search.launch(world, SearchStage::Checkout(step));
        }
        self.sort_tiles(world, &search, self.round.parameters.sort_count as usize);
        search.launch(world, SearchStage::Checkout(CheckoutStep::Fill));
        search.launch(world, SearchStage::Checkout(CheckoutStep::Post));
        self.round.parameters.sort_source
    }

    pub(super) fn fill_checkout(self, world: &World) {
        OrderSearch::new(self.round, world, OrderCollection::Bitmap)
            .launch(world, SearchStage::Checkout(CheckoutStep::Fill));
    }

    pub(super) fn sort_input_queue(mut self, world: &World, limit: usize) -> u32 {
        self.round.parameters.sort_count = limit as u32;
        let search = OrderSearch::new(self.round, world, OrderCollection::InputQueue);
        self.round.parameters.sort_source =
            scratch::ScratchRegion::AlternatePeers.start(self.round.count) as u32;
        self.sort_tiles(world, &search, limit);
        self.round.parameters.sort_source
    }

    fn sort_tiles(&self, world: &World, search: &OrderSearch, limit: usize) {
        match TileSort::new(limit) {
            TileSort::Single => {
                search.launch(world, SearchStage::Checkout(CheckoutStep::SortRanged))
            }
            TileSort::Merged => {
                search.launch(world, SearchStage::Checkout(CheckoutStep::SortTiles));
                search.launch(world, SearchStage::Checkout(CheckoutStep::MergeTiles));
                self.round
                    .launch_stage(world, EconomyStage::QueueRanges, limit);
            }
        }
    }

    fn prepare_proposals(self, world: &World, preparation: Preparation) {
        let stage = match preparation {
            Preparation::RetainedLabor => EconomyStage::ProposeRetainedCompact,
            _ => EconomyStage::ProposeCompact,
        };
        self.round.launch_stage(world, stage, self.round.count);
        parallel::scan(
            &world.device,
            &world.market.work.scratch,
            scratch::ScratchRegion::Totals.start(self.round.count),
            self.round.count.div_ceil(world.device.workgroup() as usize),
        );
        self.round
            .launch_stage(world, EconomyStage::GroupCompactFill, self.round.count);
    }

    pub(super) fn compact_sparse_input(self, world: &World) {
        let search = OrderSearch::new(self.round, world, OrderCollection::Bitmap);
        search.scan_successes(world);
        search.launch(world, SearchStage::Compact);
    }
}
impl OrderSearch {
    fn new(round: MarketRound, world: &World, collection: OrderCollection) -> Self {
        let members = match (round.market, world.economy.config.home_production) {
            (
                Market::Household | Market::Consumer(Good::Bread) | Market::Input(Good::Bread),
                HomeProduction::Unavailable,
            ) => round.count,
            _ => world.metadata.actors.firms(),
        };
        Self {
            round,
            collection,
            members,
            buyers: SearchBuyers::Prepared,
        }
    }

    fn shop_directory(&self, world: &World) -> search::ShopDirectory {
        use crate::market::demand::ConsumerReserves;
        use search::ShopDirectory;
        match (
            world.economy.config.store_network,
            self.round.consumer_reserves(),
        ) {
            (StoreNetwork::Separate, ConsumerReserves::Capture) => ShopDirectory::Save,
            (StoreNetwork::Separate, ConsumerReserves::Cached) => ShopDirectory::Reuse,
            _ => ShopDirectory::Build,
        }
    }

    fn refresh_index(&self, world: &World, preparation: Preparation) {
        let refresh = match (self.round.market, preparation) {
            (Market::Household, Preparation::Repeat) => {
                world.economy.config.store_network == StoreNetwork::Combined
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
        if refresh && self.shop_directory(world) != search::ShopDirectory::Reuse {
            let cells = SpatialGrid::market(world.scenario.config()).cells() as usize;
            self.round
                .launch_stage(world, EconomyStage::IndexCount, self.members);
            parallel::scan(
                &world.device,
                &world.market.work.scratch,
                self.round.count,
                self.members.div_ceil(world.device.workgroup() as usize),
            );
            indexing::MarketIndex::launch_tiled(
                &world.device,
                Tiling::whole(ITEMS, self.members.max(cells + 1), world.device.workgroup()),
                |_| indexing::IndexInputLaunch {
                    config: world.economy.config.launch(),
                    spatial: world.economy.spatial.buffer_arg(),
                    scratch: world.market.work.scratch.buffer_arg(),
                    control: world.economy.control.buffer_arg(),
                    parameters: self.round.parameters.launch(),
                },
            );
        }
    }

    fn bread_offers(&self, world: &World) -> BreadOffers {
        match (
            self.round.checkout,
            world.economy.config.spatial_side,
            world.device.capabilities.backend,
        ) {
            (CheckoutPool::Pooled, 1, Backend::Metal) => BreadOffers::Indexed,
            _ => BreadOffers::Scanned,
        }
    }

    fn input_offers(&self, world: &World) -> Option<SupplySource> {
        match (
            self.round.market,
            self.round.scale,
            world.device.capabilities.backend,
            BrokerSearch::new(world, &self.round),
        ) {
            (Market::Input(Good::Bread | Good::Grain | Good::Flour), _, _, _) => None,
            (Market::Input(_), MarketScale::Large(_), Backend::Metal, BrokerSearch::Disabled) => {
                Some(SupplySource::Listed)
            }
            (Market::Input(_), MarketScale::Large(_), Backend::Metal, _) => {
                Some(SupplySource::Exchange)
            }
            _ => None,
        }
    }

    fn staple_shops(&self, world: &World) -> StapleShops {
        let config = &world.economy.config;
        let capabilities = world.device.capabilities;
        match (
            (self.round.market, config.economy),
            capabilities.platform,
            (config.home_production, config.store_network),
            self.round.scale,
            config.spatial_side,
        ) {
            (
                (Market::Input(Good::Flour), _) | (Market::Input(Good::Grain), Economy::Industrial),
                Platform::MetalSimdgroups,
                (HomeProduction::Available, StoreNetwork::Separate),
                MarketScale::Large(_),
                1,
            ) => StapleShops::Indexed,
            _ => StapleShops::Scanned,
        }
    }

    fn grain_search(&self, world: &World) -> GrainSearch {
        match (
            self.round.market,
            world.economy.config.home_production,
            world.economy.config.spatial_side,
            self.round.scale,
            self.round.parameters.scan,
            world.device.capabilities.planes.min,
        ) {
            (
                Market::Input(Good::Grain),
                HomeProduction::Available,
                1,
                MarketScale::Large(_),
                ScanMode::Plane,
                32,
            ) if world.economy.config.economy != Economy::Industrial => GrainSearch::FirmIndex,
            _ => GrainSearch::Standard,
        }
    }

    fn quote_source(&self, world: &World) -> QuoteSource {
        let capacity = self.round.count / self.members.max(1);
        match (
            self.round.market,
            self.round.scale,
            world.economy.config.spatial_side,
            capacity,
        ) {
            (
                Market::Consumer(
                    Good::Wood | Good::Coal | Good::LuxuryClothes | Good::LuxuryFurniture,
                ),
                MarketScale::Large(_),
                side,
                words,
            ) => match (side, words) {
                (1, words) if words >= 3 + QUOTE_MASK_WORDS as usize => QuoteSource::Masked,
                (_, 3..) => QuoteSource::Indexed,
                _ => QuoteSource::FromLedger,
            },
            _ => QuoteSource::FromLedger,
        }
    }

    fn prepare_suppliers(&self, world: &World, grain: GrainSearch) {
        if matches!(
            self.round.market,
            Market::Input(Good::Bread) | Market::Consumer(_) | Market::Household
        ) {
            self.launch(world, SearchStage::Supply(SupplyStep::Index));
            if let Market::Input(Good::Bread) | Market::Household = self.round.market {
                self.launch(world, SearchStage::Supply(SupplyStep::FoldQuotes));
            }
            if self.quote_source(world) == QuoteSource::Masked {
                self.launch(world, SearchStage::Supply(SupplyStep::QuoteMasks));
            }
        }
        if self.input_offers(world) == Some(SupplySource::Listed) {
            self.launch(world, SearchStage::Supply(SupplyStep::ListInputOffers));
        }
        if self.bread_offers(world) == BreadOffers::Indexed {
            if self.round.round.index() == 0 {
                self.launch(world, SearchStage::Checkout(CheckoutStep::OrderShops));
            }
            self.launch(world, SearchStage::Checkout(CheckoutStep::ListOffers));
        }
        if let StapleShops::Indexed = self.staple_shops(world) {
            if self.round.round.index() == 0 {
                self.launch(world, SearchStage::Supply(SupplyStep::IndexLocalShops));
            }
            self.launch(world, SearchStage::Supply(SupplyStep::IndexStapleShops));
        }
        if let GrainSearch::FirmIndex = grain {
            let step = match self.round.round.index() {
                0 => SupplyStep::GrainFirms,
                _ => SupplyStep::RefreshGrain,
            };
            self.launch(world, SearchStage::Supply(step));
        }
        if let Market::Consumer(_) = self.round.market {
            self.launch(world, SearchStage::Supply(SupplyStep::EmptySort));
            self.launch(world, SearchStage::Supply(SupplyStep::EmptyBounds));
        }
    }

    fn collect(&self, world: &mut World, grain: GrainSearch) -> Result<Boundary> {
        let round = match (
            self.round.market,
            self.round.checkout,
            self.round.round.index(),
            world.markets().matching_rounds(self.round.market),
            self.round.trace,
        ) {
            (Market::Household, CheckoutPool::Pooled, 0, _, _) => PreparationRound::Capture,
            (Market::Household, CheckoutPool::Pooled, _, _, _) => PreparationRound::Selected,
            (Market::Household, _, 1.., _, _) => PreparationRound::Continue,
            (Market::Input(_), _, 0, 1, Trace::Discard) => PreparationRound::First,
            (Market::Input(_) | Market::Consumer(_), _, 0, _, _) => PreparationRound::Capture,
            (Market::Input(_) | Market::Consumer(_), _, _, _, _) => PreparationRound::Selected,
            _ => PreparationRound::First,
        };
        let brokers = BrokerSearch::new(world, &self.round);
        brokers
            .opening()
            .iter()
            .for_each(|&step| self.launch(world, SearchStage::Exchange(step)));
        self.launch_prepared(world, SearchStage::Prepare(round));
        if let (BrokerSearch::Listings | BrokerSearch::Allocations, 0) =
            (brokers, self.round.round.index())
        {
            search::exchange::locate_customers(world, &self.round.parameters)?;
        }
        brokers
            .closing()
            .iter()
            .for_each(|&step| self.launch(world, SearchStage::Exchange(step)));
        if let (OrderCollection::ConsumerMask, MarketScale::Large(LargeTier::Regional), 1) = (
            self.collection,
            self.round.scale,
            world.economy.config.spatial_side,
        ) {
            self.launch(world, SearchStage::Supply(SupplyStep::RoadCandidates));
        }
        let matched = |source, queue| SearchStage::Match(MatchPlan { source, queue });
        let stage = match (self.round.market, grain, self.input_offers(world)) {
            (_, _, Some(source)) => matched(source, JobQueue::Searches),
            _ if self.bread_offers(world) == BreadOffers::Indexed => SearchStage::BreadOffers,
            (Market::Household | Market::Consumer(_), _, _) => SearchStage::Fuel,
            (Market::Input(Good::Bread), _, _) => matched(SupplySource::Index, JobQueue::Searches),
            _ if self.staple_shops(world) == StapleShops::Indexed => {
                self.launch(world, SearchStage::Collect(LocalCollection::Staple));
                matched(SupplySource::Listed, JobQueue::Unmatched)
            }
            (Market::Input(Good::Grain), GrainSearch::FirmIndex, _) => {
                matched(SupplySource::Grain, JobQueue::Searches)
            }
            (Market::Input(Good::Flour | Good::Grain), GrainSearch::Standard, _)
                if matches!(
                    (self.round.scale, world.device.capabilities.backend),
                    (MarketScale::Large(LargeTier::Regional), Backend::Metal)
                ) =>
            {
                self.launch(world, SearchStage::Collect(LocalCollection::Local));
                matched(SupplySource::State, JobQueue::Unmatched)
            }
            _ => matched(SupplySource::State, JobQueue::Searches),
        };
        self.launch(world, stage);
        if let BrokerSearch::Allocations = brokers {
            self.allocate_broker_requests(world);
            self.launch(world, SearchStage::Exchange(ExchangeStep::QueueShortfalls));
            self.launch(world, SearchStage::Exchange(ExchangeStep::RetryCapacity));
            self.launch(
                world,
                SearchStage::Exchange(ExchangeStep::Discover(SearchBuyers::BrokerRetries)),
            );
            let retry = Self {
                buyers: SearchBuyers::BrokerRetries,
                ..*self
            };
            retry.launch(world, stage);
            retry.allocate_broker_requests(world);
            self.launch(world, SearchStage::Exchange(ExchangeStep::Publish));
            self.launch(world, SearchStage::Exchange(ExchangeStep::Reserve));
        }
        self.filter_orders(world);
        Ok(self.finish_orders(world))
    }

    fn finish_orders(&self, world: &World) -> Boundary {
        if matches!(
            self.collection,
            OrderCollection::Bitmap | OrderCollection::ConsumerMask
        ) {
            self.scan_successes(world);
            self.launch(world, SearchStage::Compact);
        }
        match self.round.parameters.empty_orders {
            EmptyOrderMode::FeedbackOnly => {
                self.launch_filtered(world);
                Boundary::Prepared
            }
            EmptyOrderMode::Settle => Boundary::Pending,
        }
    }

    fn launch_filtered(&self, world: &World) {
        self.dispatch(world, SearchStage::Filter(FilterStep::Finish));
        let device = &world.device;
        let count = self.round.count;
        search::FilteredBoundary::launch_tiled(
            device,
            Tiling::whole(ITEMS, device.workgroup() as usize, device.workgroup()),
            |_| search::FilteredBoundaryInputLaunch {
                config: world.economy.config.launch(),
                spatial: world.economy.spatial.buffer_arg(),
                scratch: world.market.work.scratch.buffer_arg(),
                control: world.economy.control.buffer_arg(),
                dispatches: world.market.searches.dispatches.buffer_arg(),
                parameters: self.round.parameters.launch(),
                preparation_resets: orders::preparation_resets(count),
                shape: orders::DispatchShape::new(device, count),
            },
        );
    }

    fn allocate_broker_requests(&self, world: &World) {
        search::exchange::allocate_grouped(world.gpu(), &self.round.parameters, self.buyers);
    }

    fn filter_orders(&self, world: &World) {
        match (self.round.parameters.empty_orders, self.collection) {
            (EmptyOrderMode::FeedbackOnly, OrderCollection::ConsumerMask) => {
                self.reduce_successes(world, SuccessRegion::Samples);
                self.launch(world, SearchStage::Filter(FilterStep::StockLimits));
                self.launch(world, SearchStage::Filter(FilterStep::Buyers));
                self.reduce_successes(world, SuccessRegion::Filters);
            }
            (EmptyOrderMode::FeedbackOnly, _) => {
                self.launch(world, SearchStage::Filter(FilterStep::Orders));
                self.reduce_successes(world, SuccessRegion::Filters);
            }
            (EmptyOrderMode::Settle, _) => (),
        }
    }

    fn reduce_successes(&self, world: &World, region: SuccessRegion) {
        sort_success_region(world, region, self.collection);
    }

    fn scan_successes(&self, world: &World) {
        search::assemble_successes(
            &world.device,
            &world.market.searches.successes,
            self.round.count,
            world.economy.config.actors,
        );
        parallel::scan(
            &world.device,
            &world.market.searches.successes,
            orders::search_counts_offset(self.round.count),
            orders::search_blocks(self.round.count),
        );
    }

    fn launch_prepared(&self, world: &World, stage: SearchStage) {
        match search::BoundarySet::of(stage) {
            Some(set) => self.launch_bounded(world, stage, set),
            None => {
                self.launch(world, stage);
                self.round.launch_market_boundary(world);
            }
        }
    }

    fn launch_bounded(&self, world: &World, stage: SearchStage, set: search::BoundarySet) {
        self.dispatch(world, stage);
        self.dispatch_boundary(world, set);
    }

    fn dispatch_boundary(&self, world: &World, set: search::BoundarySet) {
        let device = &world.device;
        let launch = SearchStage::Append(set.set()).launch(LaunchContext {
            backend: device.capabilities.backend,
            buyers: self.buyers,
            market: self.round.market,
            lanes: BrokerLanes::Serial,
        });
        let workgroup = match launch.workgroup {
            Workgroup::Device => device.workgroup(),
            Workgroup::Fixed(size) => size,
        };
        let count = self.round.count;
        search::AppendBoundary::launch_tiled(
            device,
            self.grid(world, launch.grid, workgroup),
            |_| search::BoundaryInputLaunch {
                scratch: world.market.work.scratch.buffer_arg(),
                searches: world.market.searches.requests.buffer_arg(),
                control: world.economy.control.buffer_arg(),
                dispatches: world.market.searches.dispatches.buffer_arg(),
                actors: world.economy.config.actors,
                preparation_resets: orders::preparation_resets(count),
                set,
                scan: self.round.parameters.scan,
                collection: self.collection,
                shape: orders::DispatchShape::new(device, count),
            },
        );
    }

    fn launch(&self, world: &World, stage: SearchStage) {
        self.dispatch(world, stage);
        stage
            .followups(self.collection, self.buyers)
            .into_iter()
            .for_each(|followup| self.dispatch(world, followup));
    }

    fn dispatch(&self, world: &World, stage: SearchStage) {
        let capabilities = world.device.capabilities;
        let lanes = stage.lanes(capabilities.platform, self.round.parameters.scan);
        let launch = stage.launch(LaunchContext {
            backend: capabilities.backend,
            buyers: self.buyers,
            market: self.round.market,
            lanes,
        });
        let workgroup = match launch.workgroup {
            Workgroup::Device => world.device.workgroup(),
            Workgroup::Fixed(size) => size,
        };
        let status_reset = match (self.round.market, self.round.trace) {
            (Market::Input(_) | Market::Consumer(Good::Coal | Good::Wood), _)
            | (_, Trace::Discard) => StatusReset::Active,
            (_, Trace::Record) => StatusReset::Full,
        };
        let program = stage.configured(&world.economy.config, self.program_options(world), lanes);
        MarketSearch::launch_tiled(
            &world.device,
            self.grid(world, launch.grid, workgroup),
            |_| SearchInputLaunch {
                state: world.economy.state.buffer_arg(),
                actors: world.economy.actors.buffer_arg(),
                config: world.economy.config.launch(),
                tables: world.economy.config.commercial_tables(),
                spatial: world.economy.spatial.buffer_arg(),
                proposals: world.market.work.proposals.buffer_arg(),
                searches: world.market.searches.requests.buffer_arg(),
                successes: world.market.searches.successes.buffer_arg(),
                scratch: world.market.work.scratch.buffer_arg(),
                control: world.economy.control.buffer_arg(),
                parameters: self.round.parameters.launch(),
                program,
                status_reset,
            },
        );
    }

    fn program_options(&self, world: &World) -> ProgramOptions {
        ProgramOptions {
            collection: self.collection,
            buyers: self.buyers,
            directory: self.shop_directory(world),
            local_shops: self.staple_shops(world),
            quote_source: self.quote_source(world),
            input_offers: self.input_offers(world).unwrap_or(SupplySource::Listed),
            consumer_reserves: self.round.consumer_reserves(),
        }
    }

    fn population(&self, world: &World, population: Population) -> usize {
        let config = &world.economy.config;
        let count = self.round.count;
        let homes = config.first_firm as usize;
        match population {
            Population::Buyers => count,
            Population::BuyerMasks => count.div_ceil(32),
            Population::Members => self.members,
            Population::IndexLanes => {
                self.members.div_ceil(DISCOVERY_BLOCK as usize) * world.device.workgroup() as usize
            }
            Population::EmptyBoundsLanes => {
                search::empty_bounds_invocations(self.members, self.round.parameters.scan)
            }
            Population::SortedOrders => self.round.parameters.sort_count as usize,
            Population::Brokers => config.broker_directory.len(),
            Population::BrokerSlots => config.broker_directory.len() * PORTFOLIO_SLOTS,
            Population::Exchange(ExchangeSlots::Firms) => (count - homes).max(256),
            Population::Exchange(ExchangeSlots::FirmsOrHomes) => {
                (count - homes).max(homes).max(256)
            }
            Population::LocalTiles => QUERY_GRID.pow(2) as usize,
            Population::Firms => count - homes,
            Population::AppendRuns => count.div_ceil(search::APPEND_RUN as usize),
            Population::DiscoveryRuns => {
                count.div_ceil(search::APPEND_RUN as usize)
                    + bad_econ_compute::gpu::device::MAX_WORKGROUP_SIZE as usize
            }
        }
    }

    fn grid(&self, world: &World, grid: Grid, workgroup: u32) -> Tiling {
        let device = &world.device;
        let dispatches = &world.market.searches.dispatches;
        let count = self.round.count;
        let groups = |groups: usize| Tiling::whole(ITEMS, groups * workgroup as usize, workgroup);
        match grid {
            Grid::Fixed(count) => groups(count as usize),
            Grid::Elements(population) => Tiling::whole(
                ITEMS,
                self.population(world, population),
                device.workgroup(),
            ),
            Grid::Elementwise => Tiling::whole(ITEMS, count, workgroup),
            Grid::Units(population) => {
                Tiling::whole(ITEMS, self.population(world, population), workgroup)
            }
            Grid::Groups(population) => groups(self.population(world, population)),
            Grid::PersistentUnits(population) => self.persistent(
                world,
                Tiling::whole(ITEMS, self.population(world, population), workgroup),
            ),
            Grid::PersistentGroups(population) => {
                self.persistent(world, groups(self.population(world, population)))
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
                    Backend::Metal => self.persistent(world, tiling),
                    _ => tiling.indirect(dispatches, orders::SEARCH_DISPATCH),
                }
            }
            Grid::Queued(slot) => Tiling::whole(
                ITEMS,
                count.div_ceil(workgroup as usize) * workgroup as usize,
                workgroup,
            )
            .indirect(dispatches, slot),
            Grid::Discovery(buyers) => search::exchange::discovery_dispatch(
                device,
                &world.economy.config,
                dispatches,
                buyers,
                workgroup,
            ),
        }
    }

    fn persistent(&self, world: &World, tiling: Tiling) -> Tiling {
        tiling.persistent(&world.device)
    }
}

#[derive(Clone, Copy, Debug)]
enum Boundary {
    Pending,
    Prepared,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BreadOffers {
    Indexed,
    Scanned,
}

#[derive(Clone, Copy, Debug)]
enum TileSort {
    Single,
    Merged,
}

impl TileSort {
    fn new(limit: usize) -> Self {
        match limit {
            ..=CHECKOUT_TILE => Self::Single,
            _ => Self::Merged,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum SuccessRegion {
    Samples,
    Filters,
}

fn sort_success_region(world: &World, region: SuccessRegion, collection: OrderCollection) {
    use bad_econ_compute::gpu::tensor::word_slice;
    use bad_econ_compute::parallel::{
        Reduction,
        scatter::{Folds, ScatterGroups, ScatterSink, SinkOffsets},
    };
    let actors = world.economy.config.actors as usize;
    let successes = &world.market.searches.successes;
    let prefix = (successes.meta.num_elements() - 2 * actors) as u32;
    let device = &world.device;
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
                    first: Reduction::Sum,
                    second: Reduction::Maximum,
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
                first: Reduction::Sum,
                second: Reduction::Sum,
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
