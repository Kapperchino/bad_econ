use crate::simulation::gpu::lanes::LaneMode;
use super::{MarketRound, scope::Preparation};
use crate::{
    domain::{Good, Market},
    simulation::{
        Simulation, Trace,
        economy::{
            EconomyStage,
            configuration::Feature,
            market::{
                indexing, orders,
                search::{
                    self, MarketSearch, OrderCollection, SearchBuyers, SearchInputLaunch,
                    SearchStage, StatusReset,
                },
            },
            parameters::EmptyOrderMode,
        },
        parallel::{self, ScanMode},
        storage::{
            flags,
            layout::{DISCOVERY_BLOCK, WORD_BYTES},
        },
        system::{AsBufferArg, Dispatch, System},
    },
};
use anyhow::Result;
use cubecl::{CubeCount, CubeDim, Device};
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
pub(super) enum GrainSearch {
    Standard,
    FirmIndex,
}

impl MarketRound<'_> {
    pub(super) fn order_collection(&self, simulation: &Simulation) -> OrderCollection {
        let hardware = &simulation.device.client.properties().hardware;
        match (
            self.market,
            self.trace,
            &simulation.device.cube,
            self.parameters.scan,
            hardware.plane_size_min,
            hardware.plane_size_max,
        ) {
            (
                Market::Consumer(
                    Good::Linen | Good::Cloth | Good::Clothes | Good::Furniture | Good::Glass,
                ),
                Trace::Discard,
                Device::Metal(_),
                ScanMode::Plane,
                32,
                32,
            ) => OrderCollection::ConsumerMask,
            _ => OrderCollection::Bitmap,
        }
    }

    pub(super) fn prepare_orders(
        self,
        simulation: &mut Simulation,
        collection: OrderCollection,
    ) -> Result<()> {
        self.prepare_orders_with(simulation, collection, Reservation::Immediate)
    }

    pub(super) fn prepare_orders_with(
        self,
        simulation: &mut Simulation,
        collection: OrderCollection,
        reservation: Reservation,
    ) -> Result<()> {
        let grain = self.prepare_supply(simulation, collection)?;
        self.collect_orders(simulation, collection, reservation, grain)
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
        match self.market {
            Market::Labor | Market::Payroll | Market::Distribution => {
                self.prepare_proposals(simulation, Preparation::new(self.market, self.index))
            }
            _ => search.collect(simulation, grain)?,
        }
        match (simulation.config.lanes.mode, collection) {
            (LaneMode::Batched, OrderCollection::Bitmap | OrderCollection::ConsumerMask) => Ok(()),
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
        match (simulation.config.lanes.mode, collection) {
            (_, OrderCollection::Bitmap | OrderCollection::ConsumerMask) => {
                OrderSearch::new(self, simulation, collection).finish_orders(simulation)?;
                self.launch_stage(simulation, EconomyStage::MarketBoundary, 1);
                Ok(())
            }
            _ => Ok(()),
        }
    }

    pub(super) fn checkout_tile(mut self, simulation: &Simulation) -> u32 {
        self.parameters.sort_source = 2 * self.parameters.count;
        let search = OrderSearch::new(self, simulation, OrderCollection::Bitmap);
        for stage in [
            SearchStage::RefreshBreadOffers,
            SearchStage::PlaceBreadOrders,
            SearchStage::SortOrderTiles,
        ] {
            search.launch(simulation, stage);
        }
        if self.parameters.sort_count as usize
            > crate::simulation::economy::market::sorting::CHECKOUT_TILE
        {
            search.launch(simulation, SearchStage::MergeOrderTiles);
        }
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
        search.launch(simulation, SearchStage::SortOrderTiles);
        if limit > crate::simulation::economy::market::sorting::CHECKOUT_TILE {
            search.launch(simulation, SearchStage::MergeOrderTiles);
        }
        self.parameters.count * 2
    }

    fn prepare_proposals(self, simulation: &Simulation, preparation: Preparation) {
        let stage = match preparation {
            Preparation::RetainedLabor => EconomyStage::ProposeRetainedCompact,
            _ => EconomyStage::ProposeCompact,
        };
        self.launch_stage(simulation, stage, self.count);
        parallel::scan(
            &simulation.device,
            &simulation.work.scratch,
            7 * self.count,
            self.count.div_ceil(simulation.device.workgroup as usize),
        );
        self.launch_stage(simulation, EconomyStage::GroupCompactFill, self.count);
    }

    pub(super) fn reserve_broker_capacity(self, simulation: &Simulation, collection: OrderCollection) {
        use crate::domain::enterprise::CommercialNetworks;
        let exchange =
            search::exchange::applies(simulation.config.commercial_networks, self.market)
                && self.parameters.discovery.indexed();
        if exchange && simulation.config.commercial_networks == CommercialNetworks::Enabled {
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
        let members = match (round.market, simulation.config.home_mode) {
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
            simulation.config.separate_stores,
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
                simulation.config.separate_stores == Feature::Disabled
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
            let config = simulation.scenario.config();
            let side = config.map_size.div_ceil(config.search_radius);
            self.round
                .launch_stage(simulation, EconomyStage::IndexCount, self.members);
            let window = self.round.profile.start(&simulation.device);
            parallel::scan(
                &simulation.device,
                &simulation.work.scratch,
                self.round.count,
                self.members.div_ceil(simulation.device.workgroup as usize),
            );
            indexing::MarketIndex::launch_elements(
                &simulation.device,
                self.members.max((side * side + 1) as usize),
                indexing::IndexInputLaunch {
                    config: simulation.config.launch(),
                    spatial: simulation.spatial.buffer_arg(),
                    scratch: simulation.work.scratch.buffer_arg(),
                    control: simulation.control.buffer_arg(),
                    parameters: self.round.parameters.launch(),
                },
            );
            self.round
                .profile
                .end(&simulation.device, window, "SEARCH", "BuildSupplierIndex");
        }
    }

    fn indexes_bread(&self, simulation: &Simulation) -> bool {
        self.round.pools_checkout(simulation)
            && simulation.config.spatial_side == 1
            && matches!(simulation.device.cube, Device::Metal(_))
    }

    fn input_offers(&self, simulation: &Simulation) -> Option<search::SupplySource> {
        let listed = matches!(self.round.market, Market::Input(good) if !matches!(good, Good::Bread | Good::Grain | Good::Flour))
            && self.round.count >= 4096
            && matches!(simulation.device.cube, Device::Metal(_));
        match listed {
            true if self.round.parameters.discovery.indexed()
                && search::exchange::applies(
                    simulation.config.commercial_networks,
                    self.round.market,
                ) =>
            {
                Some(search::SupplySource::Exchange)
            }
            true => Some(search::SupplySource::Listed),
            false => None,
        }
    }

    fn caches_staple_shops(&self, simulation: &Simulation) -> bool {
        matches!(self.round.market, Market::Input(Good::Flour))
            || (self.round.market == Market::Input(Good::Grain)
                && simulation.config.economy == crate::domain::Economy::Industrial)
    }

    fn indexes_staple_shops(&self, simulation: &Simulation) -> bool {
        self.caches_staple_shops(simulation)
            && simulation
                .device
                .client
                .properties()
                .hardware
                .plane_size_min
                == 32
            && simulation
                .device
                .client
                .properties()
                .hardware
                .plane_size_max
                == 32
            && simulation.config.home_mode == Feature::Enabled
            && matches!(self.round.trace, Trace::Discard)
            && self.round.count >= 4096
            && simulation.config.spatial_side == 1
            && simulation.config.separate_stores == Feature::Enabled
            && matches!(simulation.device.cube, Device::Metal(_))
    }

    fn grain_search(&self, simulation: &Simulation) -> GrainSearch {
        match (
            self.round.market,
            simulation.config.home_mode,
            simulation.config.spatial_side,
            self.round.count,
            self.round.parameters.scan,
            simulation
                .device
                .client
                .properties()
                .hardware
                .plane_size_min,
        ) {
            (Market::Input(Good::Grain), Feature::Enabled, 1, 4096.., ScanMode::Plane, 32)
                if simulation.config.economy != crate::domain::Economy::Industrial =>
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
            simulation.config.spatial_side,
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
        if self.indexes_staple_shops(simulation) {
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

    fn collect(&self, simulation: &mut Simulation, grain: GrainSearch) -> Result<()> {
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
        let exchange =
            search::exchange::applies(simulation.config.commercial_networks, self.round.market)
                && self.round.parameters.discovery.indexed();
        use crate::domain::enterprise::CommercialNetworks;
        let listings = exchange
            && matches!(
                simulation.config.commercial_networks,
                CommercialNetworks::Information | CommercialNetworks::Enabled
            );
        if exchange {
            self.launch(simulation, ResetExchangeQuotes);
        }
        if listings {
            self.launch(simulation, BuildExchangeQuotes);
        }
        self.launch(simulation, preparation);
        simulation.each_lane(|simulation| {
            self.round
                .launch_stage(simulation, EconomyStage::MarketBoundary, 1);
            Ok(())
        })?;
        if listings {
            if self.round.index == 0 {
                self.launch(simulation, LocateBrokerCustomers);
            }
            self.launch(simulation, ShareExchangeListings);
            self.launch(simulation, ForwardExchangeListings);
            self.launch(simulation, ExtendExchangeListings);
        }
        if exchange {
            self.search_brokers(simulation, RequestBroker)?;
            self.launch(simulation, QueueBrokerDiscovery);
        }
        if listings {
            self.search_brokers(simulation, DiscoverBrokers)?;
        }
        self.report_input_quotes(simulation)?;
        if let (OrderCollection::ConsumerMask, 262_144.., 1) = (
            self.collection,
            self.round.count,
            simulation.config.spatial_side,
        ) {
            self.launch(simulation, RoadCandidates);
        }
        let stage = match (self.round.market, grain) {
            _ if self.input_offers(simulation).is_some() => SearchInputOffers,
            _ if self.indexes_bread(simulation) => SearchBreadOffers,
            (Market::Household, _) => SearchBreadPool,
            (Market::Consumer(_), _) => SearchSpatialFuel,
            (Market::Input(Good::Bread), _) => SearchIndexed,
            _ if self.indexes_staple_shops(simulation) => {
                self.launch(simulation, CollectStaple);
                SearchStapleFirms
            }
            (Market::Input(Good::Grain), GrainSearch::FirmIndex) => SearchGrain,
            (Market::Input(Good::Flour | Good::Grain), GrainSearch::Standard)
                if self.round.count >= 262_144
                    && matches!(simulation.device.cube, Device::Metal(_)) =>
            {
                self.launch(simulation, CollectLocal);
                SearchUnmatched
            }
            _ => Search,
        };
        self.launch(simulation, stage);
        if exchange && simulation.config.commercial_networks == CommercialNetworks::Enabled {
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
        self.filter_orders(simulation);
        match (simulation.config.lanes.mode, self.collection) {
            (LaneMode::Batched, OrderCollection::Bitmap | OrderCollection::ConsumerMask) => Ok(()),
            _ => self.finish_orders(simulation),
        }
    }

    fn finish_orders(&self, simulation: &mut Simulation) -> Result<()> {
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
        if let EmptyOrderMode::FeedbackOnly = self.round.parameters.empty_orders {
            self.launch(simulation, FinishFiltered);
        }
        self.report_orders(simulation)
    }

    fn allocate_broker_requests(&self, simulation: &Simulation) -> Result<()> {
        if matches!(
            (self.round.profile, self.buyers),
            (
                crate::simulation::runtime::profiling::MarketProfile::Frozen,
                SearchBuyers::Prepared
            )
        ) {
            self.compare_allocators(simulation)?;
        } else {
            let window = self.round.profile.start(&simulation.device);
            simulation.config.commercial_orders.allocate_grouped(
                simulation.gpu(),
                &self.round.parameters,
                self.buyers,
            );
            let stage = match self.buyers {
                SearchBuyers::Prepared => "AllocateSelected",
                SearchBuyers::BrokerRetries => "AllocateRetries",
            };
            self.round
                .profile
                .end(&simulation.device, window, "BROKER", stage);
        }
        Ok(())
    }

    fn filter_orders(&self, simulation: &Simulation) {
        match (self.round.parameters.empty_orders, self.collection) {
            (EmptyOrderMode::FeedbackOnly, OrderCollection::ConsumerMask) => {
                self.launch(simulation, SearchStage::StockLimits);
                self.launch(simulation, SearchStage::FilterBuyers);
            }
            (EmptyOrderMode::FeedbackOnly, _) => self.launch(simulation, SearchStage::FilterEmpty),
            (EmptyOrderMode::Settle, _) => (),
        }
    }

    fn scan_successes(&self, simulation: &Simulation) {
        let window = self.round.profile.start(&simulation.device);
        parallel::scan(
            &simulation.device,
            &simulation.searches.successes,
            orders::search_counts_offset(self.round.count),
            orders::search_blocks(self.round.count),
        );
        self.round
            .profile
            .end(&simulation.device, window, "SEARCH", "ScanSuccesses");
    }

    fn launch(&self, simulation: &Simulation, stage: SearchStage) {
        let started = Instant::now();
        let window = self.round.profile.start(&simulation.device);
        self.dispatch(simulation, stage);
        let family = match self.buyers {
            SearchBuyers::Prepared => "SEARCH",
            SearchBuyers::BrokerRetries => "RETRY_SEARCH",
        };
        self.round
            .profile
            .end(&simulation.device, window, family, stage);
        self.round.report_stage(simulation, family, stage, started);
    }

    fn dispatch(&self, simulation: &Simulation, stage: SearchStage) {
        use SearchStage::*;
        let hardware = &simulation.device.client.properties().hardware;
        let stage = match (
            stage,
            &simulation.device.cube,
            self.round.parameters.scan,
            hardware.plane_size_min,
            hardware.plane_size_max,
        ) {
            (RequestBroker, Device::Metal(_), ScanMode::Plane, 32, 32) => RequestBrokerPlane,
            (BuildExchangeQuotes, Device::Metal(_), _, 32, 32) => BuildExchangeQuotesPlane,
            (ShareExchangeListings, Device::Metal(_), _, 32, 32) => ShareExchangeListingsPlane,
            (ForwardExchangeListings, Device::Metal(_), _, 32, 32) => ForwardExchangeListingsPlane,
            (ExtendExchangeListings, Device::Metal(_), _, 32, 32) => ExtendExchangeListingsPlane,
            _ => stage,
        };
        let dispatch_stage = match stage {
            ScanBrokerRelationships => RequestBroker,
            ScanRegionalBrokers => DiscoverBrokers,
            _ => stage,
        };
        let workgroup = match (dispatch_stage, &simulation.device.cube) {
            (PrepareSelected | SortOrderTiles | RefreshBreadOffers, Device::Metal(_)) => 256,
            (
                Search | SearchInputOffers | SearchUnmatched | SearchStapleFirms | SearchGrain
                | FillBreadOrders | RequestBrokerPlane | DiscoverBrokers | DiscoverRetryBrokers,
                _,
            ) => 32,
            (SearchIndexed | EmptySort | FilterBuyers | Prepare | PrepareCandidates, _) => 256,
            _ => simulation.device.workgroup,
        };
        let status_reset = match (self.round.market, self.round.trace) {
            (Market::Input(_) | Market::Consumer(Good::Coal | Good::Wood), _)
            | (_, Trace::Discard) => StatusReset::Active,
            (_, Trace::Record) => StatusReset::Full,
        };
        let mut program = stage
            .program(&simulation.config)
            .collecting(self.collection);
        if matches!(
            self.round.profile,
            crate::simulation::runtime::profiling::MarketProfile::Frozen
        ) {
            program.allocation_reference = Feature::Enabled;
        }
        if matches!(stage, ResetExchangeQuotes | SearchInputOffers) {
            program.input_offers = self
                .input_offers(simulation)
                .unwrap_or(search::SupplySource::Listed);
        }
        program.buyers = self.buyers;
        program.quote_source = self.quote_source(simulation);
        program.commercial_metrics = self.round.parameters.commercial_metrics;
        if matches!(stage, Index | EmptySort) {
            program.directory = self.shop_directory(simulation);
        }
        if matches!(stage, PrepareCandidates | PrepareSelected) {
            program.consumer_reserves = self.round.consumer_reserves(simulation);
            if self.indexes_staple_shops(simulation) {
                program.local_shops = Feature::Enabled;
            }
        }
        MarketSearch::launch(
            &simulation.device,
            simulation
                .config
                .lanes
                .spread(self.dispatch_count(simulation, dispatch_stage, workgroup)),
            CubeDim::new_1d(workgroup),
            SearchInputLaunch {
                state: simulation.state.buffer_arg(),
                actors: simulation.actors.buffer_arg(),
                config: simulation.config.commercial_launch(),
                spatial: simulation.spatial.buffer_arg(),
                proposals: simulation.work.proposals.buffer_arg(),
                searches: simulation.searches.requests.buffer_arg(),
                successes: simulation.searches.successes.buffer_arg(),
                scratch: simulation.work.scratch.buffer_arg(),
                control: simulation.control.buffer_arg(),
                parameters: self.round.parameters.launch(),
                program,
                status_reset,
            },
        );
    }

    fn dispatch_count(
        &self,
        simulation: &Simulation,
        stage: SearchStage,
        workgroup: u32,
    ) -> Dispatch {
        use SearchStage::*;
        let device = &simulation.device;
        let count = self.round.count;
        let groups = count.div_ceil(workgroup as usize);
        let dispatches = &simulation.searches.dispatches;
        match (stage, &device.cube) {
            _ if self.buyers == SearchBuyers::BrokerRetries => match device.cube {
                Device::Metal(_) => orders::job_dispatch(dispatches, orders::SEARCH_DISPATCH, count),
                _ => simulation.config.commercial_orders.discovery_dispatch(
                    device,
                    &simulation.config,
                    SearchStage::DiscoverRetryBrokers,
                ),
            },
            (ScanBrokerRelationships | ScanRegionalBrokers, _) => unreachable!(),
            (RetryBrokerCapacity, _) => CubeCount::Static(
                (simulation.config.broker_directory.actors.len() as u32)
                    .div_ceil(workgroup)
                    .clamp(1, 32),
                1,
                1,
            )
            .into(),
            (SearchBreadPool | SearchBreadOffers, Device::Metal(_)) if self.round.index > 0 => {
                let limit = self.round.parameters.sort_count as usize;
                CubeCount::Static(
                    limit.div_ceil(workgroup as usize).clamp(1, 1024) as u32,
                    1,
                    1,
                )
                .into()
            }
            (SearchBreadPool | SearchBreadOffers | SearchSpatialFuel, Device::Metal(_)) => {
                CubeCount::Static(groups.clamp(1, 1024) as u32, 1, 1).into()
            }
            (
                SearchBreadPool | SearchBreadOffers | SearchSpatialFuel | GrainFirms
                | RefreshGrainSupply,
                _,
            ) => device.count(count).into(),
            (RoadCandidates, _) => CubeCount::Static(search::ROAD_TILE_SIDE.pow(2), 1, 1).into(),
            (MergeOrderTiles, Device::Metal(_)) => CubeCount::Static(
                self.round
                    .parameters
                    .sort_count
                    .div_ceil(workgroup)
                    .clamp(1, 64),
                1,
                1,
            )
            .into(),
            (PlaceBreadOrders | MergeOrderTiles | PostBreadOrders, _) => device
                .count(self.round.parameters.sort_count as usize)
                .into(),
            (FillBreadOrders, _) => {
                CubeCount::Static(self.members.clamp(1, 256) as u32, 1, 1).into()
            }
            (SortOrderTiles, _) => CubeCount::Static(
                self.round
                    .parameters
                    .sort_count
                    .div_ceil(crate::simulation::economy::market::sorting::CHECKOUT_TILE as u32),
                1,
                1,
            )
            .into(),
            (EmptySort | OrderShopsByPrice | ListBreadOffers | RefreshBreadOffers, _) => {
                CubeCount::Static(1, 1, 1).into()
            }
            (EmptyBounds, _) => device
                .count(search::empty_bounds_invocations(
                    self.members,
                    self.round.parameters.scan,
                ))
                .into(),
            (FilterEmpty, _) => device.count(count.div_ceil(32)).into(),
            (FinishFiltered | StockLimits, _) => device.count(self.members).into(),
            (QuoteMasks, _) => device.count(self.members).into(),
            (Index, _) => device
                .count(self.members.div_ceil(DISCOVERY_BLOCK as usize) * device.workgroup as usize)
                .into(),
            (Prepare | ContinueBreadOrders | FilterBuyers | PrepareCandidates, _) => {
                cubecl::calculate_cube_count_elemwise(
                    &device.client,
                    count.max(1),
                    CubeDim::new_1d(workgroup),
                )
                .into()
            }
            (PrepareSelected, Device::Metal(_)) => {
                CubeCount::Static(groups.clamp(1, 512) as u32, 1, 1).into()
            }
            (PrepareSelected, _) => {
                orders::dispatch(dispatches, orders::PREPARATION_DISPATCH, groups)
            }
            (ResetExchangeQuotes, _) => {
                let homes = simulation.config.first_firm as usize;
                let slots = match self.round.market {
                    Market::Input(Good::Grain | Good::Bread) => (count - homes).max(homes),
                    _ => count - homes,
                };
                device.count(slots.max(256)).into()
            }
            (
                BuildExchangeQuotesPlane
                | ShareExchangeListingsPlane
                | ForwardExchangeListingsPlane
                | ExtendExchangeListingsPlane,
                _,
            ) => device
                .count(
                    simulation.config.broker_directory.actors.len()
                        * crate::domain::commerce::PORTFOLIO_SLOTS,
                )
                .into(),
            (
                BuildExchangeQuotes
                | ShareExchangeListings
                | ForwardExchangeListings
                | ExtendExchangeListings
                | ReserveBrokerCapacity,
                _,
            ) => device
                .count(simulation.config.broker_directory.actors.len())
                .into(),
            (
                LocateBrokerCustomers
                | RequestBroker
                | QueueBrokerDiscovery
                | QueueBrokerShortfalls
                | PublishBrokerOrders,
                Device::Metal(_),
            ) => CubeCount::Static(groups.clamp(1, 32) as u32, 1, 1).into(),
            (
                LocateBrokerCustomers
                | RequestBroker
                | QueueBrokerDiscovery
                | QueueBrokerShortfalls
                | PublishBrokerOrders,
                _,
            ) => orders::dispatch(dispatches, orders::SEARCH_COMPACT_DISPATCH, groups),
            (RequestBrokerPlane, _)
            | (DiscoverBrokers | DiscoverRetryBrokers, Device::Metal(_)) => {
                let limit = match (stage, self.round.market) {
                    (RequestBrokerPlane, _) => 1024,
                    (DiscoverBrokers, Market::Input(Good::Grain | Good::Flour)) => 4096,
                    _ => 1024,
                };
                let firms = count - simulation.config.first_firm as usize;
                CubeCount::Static(firms.clamp(1, limit) as u32, 1, 1).into()
            }
            (DiscoverBrokers | DiscoverRetryBrokers, _) => simulation
                .config
                .commercial_orders
                .discovery_dispatch(device, &simulation.config, stage),
            (IndexLocalShops, _) => device.count(search::LOCAL_SIDE.pow(2) as usize).into(),
            (ListInputOffers | IndexStapleShops, _) => device.count(self.members).into(),
            (CollectStaple | CollectLocal, _) => {
                CubeCount::Static(groups.clamp(1, 512) as u32, 1, 1).into()
            }
            (
                Search | SearchInputOffers | SearchUnmatched | SearchStapleFirms | SearchGrain
                | SearchIndexed,
                _,
            ) => orders::job_dispatch(dispatches, orders::SEARCH_DISPATCH, count),
            (SearchFuel | SearchHousehold | Compact, _) => {
                orders::dispatch(dispatches, orders::SEARCH_COMPACT_DISPATCH, groups)
            }
        }
    }

    fn report_supply(&self, simulation: &mut Simulation) -> Result<()> {
        if simulation.market_profiling("BAD_ECON_PROFILE_SUPPLY") {
            let side = simulation.config.spatial_side;
            let suppliers =
                simulation
                    .device
                    .read_range(&simulation.spatial, (side * side) as usize, 1)?[0];
            let records = simulation.device.read_range(
                &simulation.work.scratch,
                0,
                suppliers as usize * 4,
            )?;
            simulation.readback_bytes += ((records.len() + 1) * WORD_BYTES) as u64;
            let stocked = records
                .chunks_exact(4)
                .filter(|record| record[3] & 1 != 0)
                .count();
            let empty = records
                .chunks_exact(4)
                .filter(|record| record[3] & 3 == 2)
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
            simulation.market_profiling("BAD_ECON_PROFILE_SUPPLY"),
        ) {
            let count = self.round.count;
            let words = simulation.device.read_range(
                &simulation.control,
                0,
                search::MINIMUM_QUOTE_WORD + 1,
            )?;
            let requests =
                simulation
                    .device
                    .read_range(&simulation.searches.requests, 0, 5 * count)?;
            simulation.readback_bytes += ((words.len() + requests.len()) * WORD_BYTES) as u64;
            let minimum_quote = u64::from(words[search::MINIMUM_QUOTE_WORD]);
            let searches = words[orders::SEARCHES_WORD];
            let unaffordable = requests[..searches as usize]
                .iter()
                .filter(|&&buyer| {
                    let buyer = buyer as usize;
                    let cash = u64::from(requests[3 * count + buyer])
                        | (u64::from(requests[4 * count + buyer]) << 32);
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
        if simulation.market_profiling("BAD_ECON_PROFILE_SUPPLY") {
            let words = simulation.device.read_range(
                &simulation.control,
                0,
                orders::WIDE_ORDERS_WORD + 1,
            )?;
            simulation.readback_bytes += (words.len() * WORD_BYTES) as u64;
            eprintln!(
                "ORDER_STATS {:?} {} mode={:?} fallback={} searches={} constructed={} completed={} frontier={}",
                self.round.market,
                self.round.index,
                self.round.parameters.empty_orders,
                words[orders::WIDE_ORDERS_WORD],
                words[orders::SEARCHES_WORD],
                words[flags::CONSTRUCTED_EVENTS_WORD],
                words[flags::COMPLETED_WORD],
                words[flags::PROGRESS_WORD],
            );
        }
        Ok(())
    }
}
