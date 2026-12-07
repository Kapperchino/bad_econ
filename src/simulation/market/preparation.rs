use super::{CheckoutPool, LargeTier, MarketRound, MarketScale};
use crate::simulation::capabilities::{Backend, Platform};
use crate::simulation::economy::market::lanes::LaneMode;
use crate::simulation::economy::scratch;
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
                    self, BrokerLanes, CheckoutStep, ExchangeSlots, ExchangeStep, FilterStep, Grid,
                    JobQueue, LaunchContext, LocalCollection, MarketSearch, MatchPlan,
                    OrderCollection, Population, PreparationRound, ProgramOptions, SearchBuyers,
                    SearchInputLaunch, SearchStage, StatusReset, SupplySource, SupplyStep,
                    Workgroup,
                    exchange::Propagation,
                    quotes::{QUOTE_MASK_WORDS, QuoteSource},
                },
                sorting::CHECKOUT_TILE,
            },
            parameters::EmptyOrderMode,
            policy::RETAINED_LABOR_ROUND,
            spatial::{DISCOVERY_BLOCK, QUERY_GRID, SpatialGrid},
        },
        parallel::{self, ScanMode},
        system::{AsBufferArg, System, Tiling},
    },
};
use anyhow::Result;

struct OrderSearch {
    round: MarketRound,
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
    fn new(simulation: &Simulation, round: &MarketRound) -> Self {
        use crate::domain::enterprise::CommercialNetworks;
        let networks = simulation.economy.config.commercial_networks;
        let exchange = search::exchange::applies(networks, round.market);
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

impl MarketRound {
    pub(super) fn order_collection(&self, simulation: &Simulation) -> OrderCollection {
        let capabilities = simulation.device.capabilities;
        match (
            self.market,
            self.trace,
            capabilities.platform,
            self.parameters.scan,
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
        simulation: &mut Simulation,
        collection: OrderCollection,
    ) -> Result<()> {
        let grain = self.prepare_supply(simulation, collection);
        self.collect_orders(simulation, collection, Reservation::Immediate, grain)
    }

    pub(super) fn prepare_supply(
        self,
        simulation: &Simulation,
        collection: OrderCollection,
    ) -> GrainSearch {
        let search = OrderSearch::new(self, simulation, collection);
        search.refresh_index(
            simulation,
            Preparation::new(self.market, self.round.index()),
        );
        let grain = search.grain_search(simulation);
        search.prepare_suppliers(simulation, grain);
        grain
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
                self.prepare_proposals(
                    simulation,
                    Preparation::new(self.market, self.round.index()),
                );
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
                self.launch_market_boundary(simulation);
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
                    Boundary::Pending => self.launch_market_boundary(simulation),
                    Boundary::Prepared => (),
                }
                Ok(())
            }
            OrderCollection::InputTile | OrderCollection::InputQueue => Ok(()),
        }
    }

    pub(super) fn checkout_tile(mut self, simulation: &Simulation) -> u32 {
        self.parameters.sort_source =
            scratch::ScratchRegion::AlternatePeers.start(self.count) as u32;
        let search = OrderSearch::new(self, simulation, OrderCollection::Bitmap);
        for step in [CheckoutStep::RefreshOffers, CheckoutStep::Place] {
            search.launch(simulation, SearchStage::Checkout(step));
        }
        self.sort_tiles(simulation, &search, self.parameters.sort_count as usize);
        search.launch(simulation, SearchStage::Checkout(CheckoutStep::Fill));
        search.launch(simulation, SearchStage::Checkout(CheckoutStep::Post));
        self.parameters.sort_source
    }

    pub(super) fn fill_checkout(self, simulation: &Simulation) {
        OrderSearch::new(self, simulation, OrderCollection::Bitmap)
            .launch(simulation, SearchStage::Checkout(CheckoutStep::Fill));
    }

    pub(super) fn sort_input_queue(mut self, simulation: &Simulation, limit: usize) -> u32 {
        self.parameters.sort_count = limit as u32;
        let search = OrderSearch::new(self, simulation, OrderCollection::InputQueue);
        self.parameters.sort_source =
            scratch::ScratchRegion::AlternatePeers.start(self.count) as u32;
        self.sort_tiles(simulation, &search, limit);
        self.parameters.sort_source
    }

    fn sort_tiles(&self, simulation: &Simulation, search: &OrderSearch, limit: usize) {
        match TileSort::new(limit) {
            TileSort::Single => {
                search.launch(simulation, SearchStage::Checkout(CheckoutStep::SortRanged))
            }
            TileSort::Merged => {
                search.launch(simulation, SearchStage::Checkout(CheckoutStep::SortTiles));
                search.launch(simulation, SearchStage::Checkout(CheckoutStep::MergeTiles));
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
            scratch::ScratchRegion::Totals.start(self.count),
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
                .launch(simulation, SearchStage::Exchange(ExchangeStep::Reserve));
        }
    }

    pub(super) fn compact_sparse_input(self, simulation: &Simulation) {
        let search = OrderSearch::new(self, simulation, OrderCollection::Bitmap);
        search.scan_successes(simulation);
        search.launch(simulation, SearchStage::Compact);
    }
}

impl OrderSearch {
    fn new(round: MarketRound, simulation: &Simulation, collection: OrderCollection) -> Self {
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
        use crate::simulation::economy::market::demand::ConsumerReserves;
        use search::ShopDirectory;
        match (
            simulation.economy.config.separate_stores,
            self.round.consumer_reserves(),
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
        }
    }

    fn bread_offers(&self, simulation: &Simulation) -> BreadOffers {
        match (
            self.round.checkout,
            simulation.economy.config.spatial_side,
            simulation.device.capabilities.backend,
        ) {
            (CheckoutPool::Pooled, 1, Backend::Metal) => BreadOffers::Indexed,
            _ => BreadOffers::Scanned,
        }
    }

    fn input_offers(&self, simulation: &Simulation) -> Option<SupplySource> {
        match (
            self.round.market,
            self.round.scale,
            simulation.device.capabilities.backend,
            BrokerSearch::new(simulation, &self.round),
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

    fn staple_shops(&self, simulation: &Simulation) -> StapleShops {
        let config = &simulation.economy.config;
        let capabilities = simulation.device.capabilities;
        match (
            (self.round.market, config.economy),
            capabilities.platform,
            (config.home_mode, config.separate_stores),
            self.round.trace,
            self.round.scale,
            config.spatial_side,
        ) {
            (
                (Market::Input(Good::Flour), _) | (Market::Input(Good::Grain), Economy::Industrial),
                Platform::MetalSimdgroups,
                (Feature::Enabled, Feature::Enabled),
                Trace::Discard,
                MarketScale::Large(_),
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
            self.round.scale,
            self.round.parameters.scan,
            simulation.device.capabilities.planes.min,
        ) {
            (
                Market::Input(Good::Grain),
                Feature::Enabled,
                1,
                MarketScale::Large(_),
                ScanMode::Plane,
                32,
            ) if simulation.economy.config.economy != Economy::Industrial => GrainSearch::FirmIndex,
            _ => GrainSearch::Standard,
        }
    }

    fn quote_source(&self, simulation: &Simulation) -> QuoteSource {
        let capacity = self.round.count / self.members.max(1);
        match (
            self.round.market,
            self.round.scale,
            simulation.economy.config.spatial_side,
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

    fn prepare_suppliers(&self, simulation: &Simulation, grain: GrainSearch) {
        if matches!(
            self.round.market,
            Market::Input(Good::Bread) | Market::Consumer(_) | Market::Household
        ) {
            self.launch(simulation, SearchStage::Supply(SupplyStep::Index));
            if let Market::Input(Good::Bread) | Market::Household = self.round.market {
                self.launch(simulation, SearchStage::Supply(SupplyStep::FoldQuotes));
            }
            if self.quote_source(simulation) == QuoteSource::Masked {
                self.launch(simulation, SearchStage::Supply(SupplyStep::QuoteMasks));
            }
        }
        if self.input_offers(simulation) == Some(SupplySource::Listed) {
            self.launch(simulation, SearchStage::Supply(SupplyStep::ListInputOffers));
        }
        if self.bread_offers(simulation) == BreadOffers::Indexed {
            if self.round.round.index() == 0 {
                self.launch(simulation, SearchStage::Checkout(CheckoutStep::OrderShops));
            }
            self.launch(simulation, SearchStage::Checkout(CheckoutStep::ListOffers));
        }
        if let StapleShops::Indexed = self.staple_shops(simulation) {
            if self.round.round.index() == 0 {
                self.launch(simulation, SearchStage::Supply(SupplyStep::IndexLocalShops));
            }
            self.launch(
                simulation,
                SearchStage::Supply(SupplyStep::IndexStapleShops),
            );
        }
        if let GrainSearch::FirmIndex = grain {
            let step = match self.round.round.index() {
                0 => SupplyStep::GrainFirms,
                _ => SupplyStep::RefreshGrain,
            };
            self.launch(simulation, SearchStage::Supply(step));
        }
        if let Market::Consumer(_) = self.round.market {
            self.launch(simulation, SearchStage::Supply(SupplyStep::EmptySort));
            self.launch(simulation, SearchStage::Supply(SupplyStep::EmptyBounds));
        }
    }

    fn collect(&self, simulation: &mut Simulation, grain: GrainSearch) -> Result<Boundary> {
        let round = match (
            self.round.market,
            self.round.checkout,
            self.round.round.index(),
            simulation.matching_rounds(self.round.market),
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
        let brokers = BrokerSearch::new(simulation, &self.round);
        if brokers.requests() {
            self.launch(simulation, SearchStage::Exchange(ExchangeStep::Reset));
        }
        if brokers.listings() {
            self.launch(simulation, SearchStage::Exchange(ExchangeStep::List));
        }
        self.launch_prepared(simulation, SearchStage::Prepare(round))?;
        if brokers.listings() {
            if self.round.round.index() == 0 {
                simulation.each_lane(|simulation| {
                    search::exchange::locate_customers(simulation, &self.round.parameters);
                    Ok(())
                })?;
            }
            for propagation in [Propagation::First, Propagation::Second, Propagation::Third] {
                self.launch(
                    simulation,
                    SearchStage::Exchange(ExchangeStep::Share(propagation)),
                );
            }
        }
        if brokers.requests() {
            self.launch(simulation, SearchStage::Exchange(ExchangeStep::Request));
            self.launch(simulation, SearchStage::Exchange(ExchangeStep::Enqueue));
        }
        if brokers.listings() {
            self.launch(
                simulation,
                SearchStage::Exchange(ExchangeStep::Discover(SearchBuyers::Prepared)),
            );
        }
        if let (
            OrderCollection::ConsumerMask,
            MarketScale::Large(LargeTier::Crossover | LargeTier::Regional),
            1,
        ) = (
            self.collection,
            self.round.scale,
            simulation.economy.config.spatial_side,
        ) {
            self.launch(simulation, SearchStage::Supply(SupplyStep::RoadCandidates));
        }
        let matched = |source, queue| SearchStage::Match(MatchPlan { source, queue });
        let stage = match (self.round.market, grain, self.input_offers(simulation)) {
            (_, _, Some(source)) => matched(source, JobQueue::Searches),
            _ if self.bread_offers(simulation) == BreadOffers::Indexed => SearchStage::BreadOffers,
            (Market::Household | Market::Consumer(_), _, _) => SearchStage::Fuel,
            (Market::Input(Good::Bread), _, _) => matched(SupplySource::Index, JobQueue::Searches),
            _ if self.staple_shops(simulation) == StapleShops::Indexed => {
                self.launch(simulation, SearchStage::Collect(LocalCollection::Staple));
                matched(SupplySource::Listed, JobQueue::Unmatched)
            }
            (Market::Input(Good::Grain), GrainSearch::FirmIndex, _) => {
                matched(SupplySource::Grain, JobQueue::Searches)
            }
            (Market::Input(Good::Flour | Good::Grain), GrainSearch::Standard, _)
                if matches!(
                    (self.round.scale, simulation.device.capabilities.backend),
                    (
                        MarketScale::Large(LargeTier::Crossover | LargeTier::Regional),
                        Backend::Metal
                    )
                ) =>
            {
                self.launch(simulation, SearchStage::Collect(LocalCollection::Local));
                matched(SupplySource::State, JobQueue::Unmatched)
            }
            _ => matched(SupplySource::State, JobQueue::Searches),
        };
        self.launch(simulation, stage);
        if let BrokerSearch::Allocations = brokers {
            simulation.each_lane(|simulation| self.allocate_broker_requests(simulation))?;
            self.launch(
                simulation,
                SearchStage::Exchange(ExchangeStep::QueueShortfalls),
            );
            self.launch(
                simulation,
                SearchStage::Exchange(ExchangeStep::RetryCapacity),
            );
            self.launch(
                simulation,
                SearchStage::Exchange(ExchangeStep::Discover(SearchBuyers::BrokerRetries)),
            );
            let retry = Self {
                buyers: SearchBuyers::BrokerRetries,
                ..*self
            };
            retry.launch(simulation, stage);
            simulation.each_lane(|simulation| retry.allocate_broker_requests(simulation))?;
            self.launch(simulation, SearchStage::Exchange(ExchangeStep::Publish));
            match self.reservation {
                Reservation::Immediate => {
                    self.launch(simulation, SearchStage::Exchange(ExchangeStep::Reserve))
                }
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
        if matches!(
            self.collection,
            OrderCollection::Bitmap | OrderCollection::ConsumerMask
        ) {
            simulation.each_lane(|simulation| {
                self.scan_successes(simulation);
                self.launch(simulation, SearchStage::Compact);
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
                self.launch(simulation, SearchStage::Filter(FilterStep::Finish));
                Boundary::Pending
            }
            (EmptyOrderMode::Settle, _) => Boundary::Pending,
        };
        Ok(boundary)
    }

    fn launch_filtered(&self, simulation: &Simulation) {
        self.dispatch(simulation, SearchStage::Filter(FilterStep::Finish));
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
                shape: orders::DispatchShape::new(device, count),
            },
        );
    }

    fn allocate_broker_requests(&self, simulation: &Simulation) -> Result<()> {
        search::exchange::allocate_grouped(simulation.gpu(), &self.round.parameters, self.buyers);
        Ok(())
    }

    fn filter_orders(&self, simulation: &mut Simulation) -> Result<()> {
        match (self.round.parameters.empty_orders, self.collection) {
            (EmptyOrderMode::FeedbackOnly, OrderCollection::ConsumerMask) => {
                self.reduce_successes(simulation, SuccessRegion::Samples)?;
                self.launch(simulation, SearchStage::Filter(FilterStep::StockLimits));
                self.launch(simulation, SearchStage::Filter(FilterStep::Buyers));
                self.reduce_successes(simulation, SuccessRegion::Filters)
            }
            (EmptyOrderMode::FeedbackOnly, _) => {
                self.launch(simulation, SearchStage::Filter(FilterStep::Orders));
                self.reduce_successes(simulation, SuccessRegion::Filters)
            }
            (EmptyOrderMode::Settle, _) => Ok(()),
        }
    }

    fn reduce_successes(&self, simulation: &mut Simulation, region: SuccessRegion) -> Result<()> {
        simulation.each_lane(|simulation| {
            sort_success_region(simulation, region, self.collection);
            Ok(())
        })
    }

    fn scan_successes(&self, simulation: &Simulation) {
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
        );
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
                    self.round.launch_market_boundary(simulation);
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
        self.dispatch(simulation, stage);
        self.dispatch_boundary(simulation, set);
    }

    fn dispatch_boundary(&self, simulation: &Simulation, set: search::BoundarySet) {
        let device = &simulation.device;
        let launch = SearchStage::Append(set.set()).launch(LaunchContext {
            backend: device.capabilities.backend,
            buyers: self.buyers,
            market: self.round.market,
            lanes: BrokerLanes::Serial,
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
                shape: orders::DispatchShape::new(device, count),
            },
        );
    }

    fn launch(&self, simulation: &Simulation, stage: SearchStage) {
        self.dispatch(simulation, stage);
        stage
            .followups(self.collection, self.buyers)
            .into_iter()
            .for_each(|followup| self.dispatch(simulation, followup));
    }

    fn dispatch(&self, simulation: &Simulation, stage: SearchStage) {
        let capabilities = simulation.device.capabilities;
        let lanes = stage.lanes(capabilities.platform, self.round.parameters.scan);
        let launch = stage.launch(LaunchContext {
            backend: capabilities.backend,
            buyers: self.buyers,
            market: self.round.market,
            lanes,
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
        let program = stage.configured(
            &simulation.economy.config,
            self.program_options(simulation),
            lanes,
        );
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
                .unwrap_or(SupplySource::Listed),
            consumer_reserves: self.round.consumer_reserves(),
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
                &simulation.economy.config,
                dispatches,
                buyers,
                workgroup,
            ),
        }
    }

    fn persistent(&self, simulation: &Simulation, tiling: Tiling) -> Tiling {
        match simulation.economy.config.lanes.mode {
            LaneMode::Batched => tiling,
            LaneMode::Single => tiling.persistent(&simulation.device),
        }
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

fn sort_success_region(
    simulation: &Simulation,
    region: SuccessRegion,
    collection: OrderCollection,
) {
    use crate::simulation::gpu::tensor::word_slice;
    use crate::simulation::parallel::{
        Reduction,
        scatter::{Folds, ScatterGroups, ScatterSink, SinkOffsets},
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
