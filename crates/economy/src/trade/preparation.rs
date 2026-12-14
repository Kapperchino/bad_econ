use super::sellers::{GrainSearch, InputOffers, SellerIndex};
use super::{LargeTier, MarketRound, MarketScale};
use super::{Markets, MarketsRef};
use crate::scratch;
use crate::{
    EconomyStage,
    configuration::HomeProduction,
    market::{
        assignment::SellerRows,
        hiring, indexing, orders,
        search::{
            self, BrokerLanes, CheckoutStep, ExchangeSlots, ExchangeStep, FilterStep, Grid,
            JobQueue, LaunchContext, LocalCollection, MatchPlan, OfferList, OrderCollection,
            Population, PreparationRound, ProgramOptions, SearchBuyers, SearchInputLaunch,
            SearchStage, StapleShops, StatusReset, SupplySource, Workgroup, exchange::Propagation,
        },
        sorting::CHECKOUT_TILE,
    },
    parameters::EmptyOrderMode,
    policy::RETAINED_LABOR_ROUND,
    spatial::{DISCOVERY_BLOCK, QUERY_GRID, SpatialGrid},
    subsystem::Trace,
};
use anyhow::Result;
use bad_econ_compute::capabilities::{Backend, Platform};
use bad_econ_compute::system::ITEMS;
use bad_econ_compute::{
    parallel::{self, ScanMode},
    system::{AsBufferArg, Tiling},
};
use bad_econ_domain::{Good, Market, StoreNetwork, commerce::PORTFOLIO_SLOTS};

struct OrderSearch {
    round: MarketRound,
    collection: OrderCollection,
    members: usize,
    buyers: SearchBuyers,
    index: SellerIndex,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum BrokerSearch {
    Disabled,
    Requests,
    Listings,
    Allocations,
}

impl BrokerSearch {
    pub(super) fn new(markets: MarketsRef<'_>, round: &MarketRound) -> Self {
        use bad_econ_domain::enterprise::CommercialNetworks;
        let networks = markets.world.economy.config.commercial_networks;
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
    pub(super) fn order_collection(&self, markets: MarketsRef<'_>) -> OrderCollection {
        let capabilities = markets.world.device.capabilities;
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
        markets: &mut Markets<'_>,
        collection: OrderCollection,
    ) -> Result<()> {
        let search = OrderSearch::new(self.round, markets.shared(), collection);
        let preparation = Preparation::new(self.round.market, self.round.round.index());
        search.refresh_index(markets.shared(), preparation);
        search.prepare_suppliers(markets.shared());
        let boundary = match self.round.market {
            Market::Labor if preparation != Preparation::RetainedLabor => {
                hiring::offer_jobs(
                    &self.round.host(markets.shared()),
                    &markets.runtime.market,
                    &self.round.parameters,
                )?;
                self.submit_orders(markets.shared());
                Boundary::Prepared
            }
            Market::Labor | Market::Payroll => {
                self.prepare_proposals(markets.shared(), preparation);
                Boundary::Pending
            }
            _ => search.collect(markets)?,
        };
        match boundary {
            Boundary::Prepared => (),
            Boundary::Pending => self.round.launch_market_boundary(markets.shared()),
        }
        Ok(())
    }

    pub(super) fn prepare_buyers(self, markets: MarketsRef<'_>) {
        let search = OrderSearch::new(self.round, markets, OrderCollection::Bitmap);
        search.refresh_index(
            markets,
            Preparation::new(self.round.market, self.round.round.index()),
        );
        search.prepare_quotes(markets);
        search.launch_prepared(markets, SearchStage::Prepare(search.preparation()));
    }

    pub(super) fn open_exchange(self, markets: MarketsRef<'_>) {
        let search = OrderSearch::new(self.round, markets, OrderCollection::Bitmap);
        if search::exchange::applies(
            markets.world.economy.config.commercial_networks,
            self.round.market,
        ) {
            search.launch(markets, SearchStage::Exchange(ExchangeStep::Reset));
        }
    }

    pub(super) fn submit_orders(self, markets: MarketsRef<'_>) {
        let search = OrderSearch::new(self.round, markets, OrderCollection::Bitmap);
        self.round.launch_market_boundary(markets);
        search.scan_successes(markets);
        search.launch(markets, SearchStage::Compact);
        self.round.launch_market_boundary(markets);
    }

    pub(super) fn sellers(self, markets: MarketsRef<'_>) -> SellerRows {
        let config = &markets.world.economy.config;
        let first = match (self.round.market, config.home_production) {
            (
                Market::Household | Market::Consumer(Good::Bread) | Market::Input(Good::Bread),
                HomeProduction::Unavailable,
            ) => 0,
            _ => config.first_firm as usize,
        };
        SellerRows {
            first,
            count: self.round.count - first,
        }
    }

    pub(super) fn sort_input_queue(mut self, markets: MarketsRef<'_>, limit: usize) -> u32 {
        self.round.parameters.sort_count = limit as u32;
        let search = OrderSearch::new(self.round, markets, OrderCollection::InputQueue);
        self.round.parameters.sort_source =
            scratch::ScratchRegion::AlternatePeers.start(self.round.count) as u32;
        self.sort_tiles(markets, &search, limit);
        self.round.parameters.sort_source
    }

    fn sort_tiles(&self, markets: MarketsRef<'_>, search: &OrderSearch, limit: usize) {
        match TileSort::new(limit) {
            TileSort::Single => {
                search.launch(markets, SearchStage::Checkout(CheckoutStep::SortRanged))
            }
            TileSort::Merged => {
                search.launch(markets, SearchStage::Checkout(CheckoutStep::SortTiles));
                search.launch(markets, SearchStage::Checkout(CheckoutStep::MergeTiles));
                self.round
                    .launch_stage(markets, EconomyStage::QueueRanges, limit);
            }
        }
    }

    fn prepare_proposals(self, markets: MarketsRef<'_>, preparation: Preparation) {
        let stage = match preparation {
            Preparation::RetainedLabor => EconomyStage::ProposeRetainedCompact,
            _ => EconomyStage::ProposeCompact,
        };
        self.round.launch_stage(markets, stage, self.round.count);
        parallel::scan(
            &markets.world.device,
            &markets.runtime.market.work.scratch,
            scratch::ScratchRegion::Totals.start(self.round.count),
            self.round
                .count
                .div_ceil(markets.world.device.workgroup() as usize),
        );
        self.round
            .launch_stage(markets, EconomyStage::GroupCompactFill, self.round.count);
    }

    pub(super) fn compact_sparse_input(self, markets: MarketsRef<'_>) {
        let search = OrderSearch::new(self.round, markets, OrderCollection::Bitmap);
        search.scan_successes(markets);
        search.launch(markets, SearchStage::Compact);
    }
}
impl OrderSearch {
    fn new(round: MarketRound, markets: MarketsRef<'_>, collection: OrderCollection) -> Self {
        let members = match (round.market, markets.world.economy.config.home_production) {
            (
                Market::Household | Market::Consumer(Good::Bread) | Market::Input(Good::Bread),
                HomeProduction::Unavailable,
            ) => round.count,
            _ => markets.world.metadata.actors.firms(),
        };
        Self {
            round,
            collection,
            members,
            buyers: SearchBuyers::Prepared,
            index: SellerIndex::new(&round, markets, members, collection),
        }
    }

    pub fn shop_directory(&self, markets: MarketsRef<'_>) -> search::ShopDirectory {
        use crate::market::demand::ConsumerReserves;
        pub use search::ShopDirectory;
        match (
            markets.world.economy.config.store_network,
            self.round.consumer_reserves(),
        ) {
            (StoreNetwork::Separate, ConsumerReserves::Capture) => ShopDirectory::Save,
            (StoreNetwork::Separate, ConsumerReserves::Cached) => ShopDirectory::Reuse,
            _ => ShopDirectory::Build,
        }
    }

    fn refresh_index(&self, markets: MarketsRef<'_>, preparation: Preparation) {
        let refresh = match (self.round.market, preparation) {
            (Market::Household, Preparation::Repeat) => {
                markets.world.economy.config.store_network == StoreNetwork::Combined
            }
            (
                Market::Household | Market::Input(Good::Bread) | Market::Consumer(Good::Bread),
                Preparation::First | Preparation::Repeat,
            )
            | (Market::Input(_) | Market::Consumer(_), Preparation::First) => true,
            _ => false,
        };
        if refresh && self.shop_directory(markets) != search::ShopDirectory::Reuse {
            let cells = SpatialGrid::market(markets.world.scenario.config()).cells() as usize;
            self.round
                .launch_stage(markets, EconomyStage::IndexCount, self.members);
            parallel::scan(
                &markets.world.device,
                &markets.runtime.market.work.scratch,
                scratch::ScratchRegion::IndexBlocks.start(self.round.count),
                self.members
                    .div_ceil(markets.world.device.workgroup() as usize),
            );
            markets
                .context()
                .market_buffers()
                .hosted(&self.round.parameters)
                .dispatch::<_, indexing::IndexInput>(
                    indexing::index_market_sellers,
                    Tiling::whole(
                        ITEMS,
                        self.members.max(cells + 1),
                        markets.world.device.workgroup(),
                    ),
                    |_| indexing::IndexInputLaunch {
                        spatial: markets.world.economy.spatial.buffer_arg(),
                        scratch: markets.runtime.market.work.scratch.buffer_arg(),
                        parameters: self.round.parameters.launch(),
                    },
                );
        }
    }

    fn prepare_quotes(&self, markets: MarketsRef<'_>) {
        self.index
            .quoted_steps()
            .into_iter()
            .for_each(|step| self.launch(markets, SearchStage::Index(step)));
    }

    fn prepare_suppliers(&self, markets: MarketsRef<'_>) {
        self.index
            .supply_steps()
            .into_iter()
            .for_each(|step| self.launch(markets, SearchStage::Index(step)));
    }

    fn preparation(&self) -> PreparationRound {
        match (self.round.market, self.round.round.index()) {
            (Market::Household, 1..) => PreparationRound::Continue,
            (Market::Input(_) | Market::Consumer(_), 0) => PreparationRound::Capture,
            (Market::Input(_) | Market::Consumer(_), _) => PreparationRound::Selected,
            _ => PreparationRound::First,
        }
    }

    fn collect(&self, markets: &mut Markets<'_>) -> Result<Boundary> {
        let round = self.preparation();
        let brokers = BrokerSearch::new(markets.shared(), &self.round);
        brokers
            .opening()
            .iter()
            .for_each(|&step| self.launch(markets.shared(), SearchStage::Exchange(step)));
        self.launch_prepared(markets.shared(), SearchStage::Prepare(round));
        if let (BrokerSearch::Listings | BrokerSearch::Allocations, 0) =
            (brokers, self.round.round.index())
        {
            search::exchange::locate_customers(
                &markets.world.hosted()?,
                &mut markets.runtime.market,
                &self.round.parameters,
            )?;
        }
        brokers
            .closing()
            .iter()
            .for_each(|&step| self.launch(markets.shared(), SearchStage::Exchange(step)));
        self.index
            .prepared_steps()
            .iter()
            .for_each(|&step| self.launch(markets.shared(), SearchStage::Index(step)));
        let matched = |source, queue| SearchStage::Match(MatchPlan { source, queue });
        let stage = match (self.round.market, self.index.grain, self.index.input_offers) {
            (_, _, InputOffers::Listed) => matched(SupplySource::Listed, JobQueue::Searches),
            (_, _, InputOffers::Exchange) => matched(SupplySource::Exchange, JobQueue::Searches),
            (Market::Household | Market::Consumer(_), _, _) => {
                SearchStage::Retail(OfferList::Spatial)
            }
            (Market::Input(Good::Bread), _, _) => matched(SupplySource::Index, JobQueue::Searches),
            _ if self.index.staple == StapleShops::Indexed => {
                self.launch(
                    markets.shared(),
                    SearchStage::Collect(LocalCollection::Staple),
                );
                matched(SupplySource::Listed, JobQueue::Unmatched)
            }
            (Market::Input(Good::Grain), GrainSearch::FirmIndex, _) => {
                matched(SupplySource::Grain, JobQueue::Searches)
            }
            (Market::Input(Good::Flour | Good::Grain), GrainSearch::Standard, _)
                if matches!(
                    (self.round.scale, markets.world.device.capabilities.backend),
                    (MarketScale::Large(LargeTier::Regional), Backend::Metal)
                ) =>
            {
                self.launch(
                    markets.shared(),
                    SearchStage::Collect(LocalCollection::Local),
                );
                matched(SupplySource::State, JobQueue::Unmatched)
            }
            _ => matched(SupplySource::State, JobQueue::Searches),
        };
        if let Market::Household = self.round.market {
            self.plan_checkout(markets.shared());
        }
        self.launch(markets.shared(), stage);
        if let BrokerSearch::Allocations = brokers {
            self.allocate_broker_requests(markets.shared());
            self.launch(
                markets.shared(),
                SearchStage::Exchange(ExchangeStep::QueueShortfalls),
            );
            self.launch(
                markets.shared(),
                SearchStage::Exchange(ExchangeStep::RetryCapacity),
            );
            self.launch(
                markets.shared(),
                SearchStage::Exchange(ExchangeStep::Discover(SearchBuyers::BrokerRetries)),
            );
            let retry = Self {
                buyers: SearchBuyers::BrokerRetries,
                ..*self
            };
            retry.launch(markets.shared(), stage);
            retry.allocate_broker_requests(markets.shared());
            self.launch(
                markets.shared(),
                SearchStage::Exchange(ExchangeStep::Publish),
            );
            self.launch(
                markets.shared(),
                SearchStage::Exchange(ExchangeStep::Reserve),
            );
        }
        self.filter_orders(markets.shared());
        Ok(self.finish_orders(markets.shared()))
    }

    fn plan_checkout(&self, markets: MarketsRef<'_>) {
        let actors = markets.world.economy.config.actors as usize;
        markets
            .world
            .device
            .clear(&bad_econ_compute::gpu::tensor::word_slice(
                &markets.runtime.market.searches.requests,
                search::BreadColumn::ByPriority as usize * actors,
                actors,
            ));
        self.launch(markets, SearchStage::Checkout(CheckoutStep::Rank));
        self.launch(markets, SearchStage::Checkout(CheckoutStep::Allot));
    }

    fn finish_orders(&self, markets: MarketsRef<'_>) -> Boundary {
        if matches!(
            self.collection,
            OrderCollection::Bitmap | OrderCollection::ConsumerMask
        ) {
            self.scan_successes(markets);
            self.launch(markets, SearchStage::Compact);
        }
        match self.round.parameters.empty_orders {
            EmptyOrderMode::FeedbackOnly => {
                self.launch_filtered(markets);
                Boundary::Prepared
            }
            EmptyOrderMode::Settle => Boundary::Pending,
        }
    }

    fn launch_filtered(&self, markets: MarketsRef<'_>) {
        self.dispatch(markets, SearchStage::Filter(FilterStep::Finish));
        let device = &markets.world.device;
        let count = self.round.count;
        self.round
            .host(markets)
            .dispatch::<_, search::FilteredBoundaryInput>(
                search::fold_filtered_orders,
                Tiling::whole(ITEMS, device.workgroup() as usize, device.workgroup()),
                |_| search::FilteredBoundaryInputLaunch {
                    spatial: markets.world.economy.spatial.buffer_arg(),
                    scratch: markets.runtime.market.work.scratch.buffer_arg(),
                    dispatches: markets.runtime.market.searches.dispatches.buffer_arg(),
                    parameters: self.round.parameters.launch(),
                    preparation_resets: orders::preparation_resets(count),
                    shape: orders::DispatchShape::new(device, count),
                },
            );
    }

    fn allocate_broker_requests(&self, markets: MarketsRef<'_>) {
        search::exchange::allocate_grouped(
            &self.round.host(markets),
            &self.round.parameters,
            self.buyers,
        );
    }

    fn filter_orders(&self, markets: MarketsRef<'_>) {
        match (self.round.parameters.empty_orders, self.collection) {
            (EmptyOrderMode::FeedbackOnly, OrderCollection::ConsumerMask) => {
                self.reduce_successes(markets, SuccessRegion::Samples);
                self.launch(markets, SearchStage::Filter(FilterStep::StockLimits));
                self.launch(markets, SearchStage::Filter(FilterStep::Buyers));
                self.reduce_successes(markets, SuccessRegion::Filters);
            }
            (EmptyOrderMode::FeedbackOnly, _) => {
                self.launch(markets, SearchStage::Filter(FilterStep::Orders));
                self.reduce_successes(markets, SuccessRegion::Filters);
            }
            (EmptyOrderMode::Settle, _) => (),
        }
    }

    fn reduce_successes(&self, markets: MarketsRef<'_>, region: SuccessRegion) {
        sort_success_region(markets, region, self.collection);
    }

    fn scan_successes(&self, markets: MarketsRef<'_>) {
        search::assemble_successes(
            &self.round.host(markets),
            &markets.runtime.market.searches.successes,
            self.round.count,
            markets.world.economy.config.actors,
        );
        parallel::scan(
            &markets.world.device,
            &markets.runtime.market.searches.successes,
            orders::search_counts_offset(self.round.count),
            orders::search_blocks(self.round.count),
        );
    }

    fn launch_prepared(&self, markets: MarketsRef<'_>, stage: SearchStage) {
        match search::BoundarySet::of(stage) {
            Some(set) => self.launch_bounded(markets, stage, set),
            None => {
                self.launch(markets, stage);
                self.round.launch_market_boundary(markets);
            }
        }
    }

    fn launch_bounded(
        &self,
        markets: MarketsRef<'_>,
        stage: SearchStage,
        set: search::BoundarySet,
    ) {
        self.dispatch(markets, stage);
        self.dispatch_boundary(markets, set);
    }

    pub fn dispatch_boundary(&self, markets: MarketsRef<'_>, set: search::BoundarySet) {
        let device = &markets.world.device;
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
        self.round
            .host(markets)
            .dispatch::<_, search::BoundaryInput>(
                search::gather_prepared_buyers,
                self.grid(markets, launch.grid, workgroup),
                |_| search::BoundaryInputLaunch {
                    scratch: markets.runtime.market.work.scratch.buffer_arg(),
                    searches: markets.runtime.market.searches.requests.buffer_arg(),
                    dispatches: markets.runtime.market.searches.dispatches.buffer_arg(),
                    actors: markets.world.economy.config.actors,
                    preparation_resets: orders::preparation_resets(count),
                    set,
                    scan: self.round.parameters.scan,
                    collection: self.collection,
                    shape: orders::DispatchShape::new(device, count),
                },
            );
    }

    fn launch(&self, markets: MarketsRef<'_>, stage: SearchStage) {
        self.dispatch(markets, stage);
        stage
            .followups(self.collection, self.buyers)
            .into_iter()
            .for_each(|followup| self.dispatch(markets, followup));
    }

    fn dispatch(&self, markets: MarketsRef<'_>, stage: SearchStage) {
        let capabilities = markets.world.device.capabilities;
        let lanes = stage.lanes(capabilities.platform, self.round.parameters.scan);
        let launch = stage.launch(LaunchContext {
            backend: capabilities.backend,
            buyers: self.buyers,
            market: self.round.market,
            lanes,
        });
        let workgroup = match launch.workgroup {
            Workgroup::Device => markets.world.device.workgroup(),
            Workgroup::Fixed(size) => size,
        };
        let status_reset = match (self.round.market, self.round.trace) {
            (Market::Input(_) | Market::Consumer(Good::Coal | Good::Wood), _)
            | (_, Trace::Discard) => StatusReset::Active,
            (_, Trace::Record) => StatusReset::Full,
        };
        let program = stage.configured(
            &markets.world.economy.config,
            self.program_options(markets),
            lanes,
        );
        SearchInputLaunch {
            tables: markets.world.economy.config.commercial_tables(),
            spatial: markets.world.economy.spatial.buffer_arg(),
            proposals: markets.runtime.market.work.proposals.buffer_arg(),
            searches: markets.runtime.market.searches.requests.buffer_arg(),
            successes: markets.runtime.market.searches.successes.buffer_arg(),
            scratch: markets.runtime.market.work.scratch.buffer_arg(),
            parameters: self.round.parameters.launch(),
            program,
            status_reset,
        }
        .launch(
            &self.round.host(markets),
            self.grid(markets, launch.grid, workgroup),
        );
    }

    fn program_options(&self, markets: MarketsRef<'_>) -> ProgramOptions {
        ProgramOptions {
            collection: self.collection,
            buyers: self.buyers,
            directory: self.shop_directory(markets),
            local_shops: self.index.staple,
            quote_source: self.index.quotes,
            input_offers: self.index.input_offers.program_source(),
            consumer_reserves: self.round.consumer_reserves(),
        }
    }

    fn population(&self, markets: MarketsRef<'_>, population: Population) -> usize {
        let config = &markets.world.economy.config;
        let count = self.round.count;
        let homes = config.first_firm as usize;
        match population {
            Population::Buyers => count,
            Population::BuyerMasks => count.div_ceil(32),
            Population::Members => self.members,
            Population::IndexLanes => {
                self.members.div_ceil(DISCOVERY_BLOCK as usize)
                    * markets.world.device.workgroup() as usize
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

    fn grid(&self, markets: MarketsRef<'_>, grid: Grid, workgroup: u32) -> Tiling {
        let device = &markets.world.device;
        let dispatches = &markets.runtime.market.searches.dispatches;
        let count = self.round.count;
        let groups = |groups: usize| Tiling::whole(ITEMS, groups * workgroup as usize, workgroup);
        match grid {
            Grid::Fixed(count) => groups(count as usize),
            Grid::Elements(population) => Tiling::whole(
                ITEMS,
                self.population(markets, population),
                device.workgroup(),
            ),
            Grid::Elementwise => Tiling::whole(ITEMS, count, workgroup),
            Grid::Units(population) => {
                Tiling::whole(ITEMS, self.population(markets, population), workgroup)
            }
            Grid::Groups(population) => groups(self.population(markets, population)),
            Grid::PersistentUnits(population) => self.persistent(
                markets,
                Tiling::whole(ITEMS, self.population(markets, population), workgroup),
            ),
            Grid::PersistentGroups(population) => {
                self.persistent(markets, groups(self.population(markets, population)))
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
                    Backend::Metal => self.persistent(markets, tiling),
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
                &self.round.host(markets),
                dispatches,
                buyers,
                workgroup,
            ),
        }
    }

    fn persistent(&self, markets: MarketsRef<'_>, tiling: Tiling) -> Tiling {
        tiling.persistent(&markets.world.device)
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

fn sort_success_region(
    markets: MarketsRef<'_>,
    region: SuccessRegion,
    collection: OrderCollection,
) {
    use bad_econ_compute::gpu::tensor::word_slice;
    use bad_econ_compute::parallel::{
        Reduction,
        scatter::{Folds, ScatterGroups, ScatterSink, SinkOffsets},
    };
    let actors = markets.world.economy.config.actors as usize;
    let successes = &markets.runtime.market.searches.successes;
    let prefix = (successes.meta.num_elements() - 2 * actors) as u32;
    let device = &markets.world.device;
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
