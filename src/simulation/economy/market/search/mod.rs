pub(in crate::simulation) use super::demand::ConsumerReserves;
use super::demand::FoodSearchResult;
use crate::domain::{
    Economy,
    codes::word_codes,
    enterprise::{CommercialNetworks, EnterpriseModel},
    food::FoodIncome,
};
use crate::simulation::economy::configuration::Configuration;
use crate::simulation::economy::parameters::EmptyOrderMode;
use crate::simulation::economy::*;
use crate::simulation::system::{Kernel, Partitioning, active_walk};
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
mod scan;
mod success;
pub(in crate::simulation::economy) use scan::{CellScan, CursorWrap, SkipBound};
use success::{SettlementRotation, SuccessBitmap};
mod stage;
use crate::simulation::storage::rows::{ColumnIndex, Columns, ColumnsMut};
pub(in crate::simulation) use layout::SearchColumn;
use layout::*;
use stage::*;
pub(in crate::simulation) use stage::{
    ExchangeSlots, Grid, LaunchContext, OrderCollection, Population, ProgramOptions, SearchBuyers,
    SearchRound, SearchStage, ShopDirectory, StatusReset, Workgroup,
};
mod filter;
mod fuel;
pub(in crate::simulation) mod grain;
mod index;
mod knowledge;
pub(in crate::simulation::economy) use knowledge::ShopKnowledge;
pub(super) mod local;
pub(in crate::simulation::economy) mod relationships;
pub(in crate::simulation) use index::{SupplyRecord, SupplySource};
mod road;
pub(in crate::simulation) use pricing::{QUOTE_MASK_WORDS, QuoteSource};
pub(in crate::simulation) use road::SIDE as ROAD_TILE_SIDE;

pub(in crate::simulation) use crate::simulation::storage::flags::{
    BREAD_INDEX_WORD, GRAIN_FIRMS_WORD, INPUT_RAIL_WORD, MINIMUM_QUOTE_WORD, UNMATCHED_WORD,
};
pub(in crate::simulation) const MAX_CHECKOUT_ORDERS: usize = 8 * sorting::CHECKOUT_TILE;
const UNMATCHED_FIELD: u32 = 13;
pub(in crate::simulation::economy) const BREAD_PRIORITY_FIELD: u32 = 10;
pub(in crate::simulation) const INPUT_BUYERS_FIELD: u32 = 12;

#[cfg(test)]
mod tests;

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
    pub config: EconomySettings,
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

#[derive(CubeType)]
pub(in crate::simulation) struct SearchTiles {
    pub state: Words,
    pub actors: ActorTable,
    pub config: EconomyConfig,
    pub spatial: Words,
    pub proposals: Words,
    pub searches: Words,
    pub successes: Box<[Atomic<u32>]>,
    pub scratch: Words,
    pub control: Box<[Atomic<u32>]>,
    pub parameters: EconomyParameters,
    #[cube(comptime)]
    pub status_reset: StatusReset,
    #[cube(comptime)]
    pub program: SearchProgram,
}

#[cube]
impl SearchTiles {
    pub(in crate::simulation) fn of(input: SearchInput) -> SearchTiles {
        SearchTiles {
            state: Words::buffer(&input.state),
            actors: ActorTable::buffer(&input.actors),
            config: EconomyConfig::of(input.config),
            spatial: Words::buffer(&input.spatial),
            proposals: Words::buffer(&input.proposals),
            searches: Words::buffer(&input.searches),
            successes: input.successes,
            scratch: Words::buffer(&input.scratch),
            control: input.control,
            parameters: input.parameters,
            status_reset: comptime!(input.status_reset),
            program: comptime!(input.program),
        }
    }
}

pub(in crate::simulation) struct MarketSearch;

#[cube]
impl SearchTiles {
    fn rebase_lane(&mut self, lane: u32) {
        let lanes = self.config.lane_table().clone();
        rebase_lane_buffer(&mut self.control, &lanes, lane, LaneSlot::Control);
        rebase_lane_words(&mut self.proposals, &lanes, lane, LaneSlot::Proposals);
        rebase_lane_words(&mut self.scratch, &lanes, lane, LaneSlot::Scratch);
        rebase_lane_words(&mut self.searches, &lanes, lane, LaneSlot::Requests);
        rebase_lane_buffer(&mut self.successes, &lanes, lane, LaneSlot::Successes);
        rebase_lane_words(&mut self.spatial, &lanes, lane, LaneSlot::Spatial);
        self.config.rebase_market_tables(lane);
    }
}

#[cube]
impl Kernel for MarketSearch {
    type Input = SearchInput;

    fn execute(input: SearchInput, space: &Partitioning) {
        let mut input = SearchTiles::of(input);
        if comptime!(input.config.lane_mode == LaneMode::Batched) {
            input.rebase_lane(space.walk().region(0usize).coord(LANES) as u32);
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
        let active = input.active_groups(space);
        for group in active_walk(space, active) {
            for unit in &group {
                let members = Members::of(space, &unit);
                if input.control[LATCH_WORD].load() == 0 {
                    match comptime!(input.program.step()) {
                        SearchStep::Supply(step) => input.index_supply(step, &members),
                        SearchStep::Prepare(plan) => input.prepare_buyers(plan, &members),
                        SearchStep::Match(plan) => input.match_suppliers(plan, &members),
                        SearchStep::Fuel(plan) => input.match_fuel(plan, &members),
                        SearchStep::BreadOffers(plan) => {
                            if bread::indexed(&input) {
                                bread::search(&mut input, &members);
                            } else {
                                input.match_fuel(plan, &members);
                            }
                        }
                        SearchStep::Collect(collection) => {
                            input.collect_local(collection, &members)
                        }
                        SearchStep::Checkout(step) => input.checkout(step, &members),
                        SearchStep::Exchange(step) => input.exchange_step(step, &members),
                        SearchStep::Filter(step) => input.filter_orders(step, &members),
                        SearchStep::Compact => input.compact_orders(&members),
                    }
                }
            }
            match comptime!((input.program.step(), input.program.stage)) {
                (SearchStep::Match(_), _)
                | (SearchStep::Prepare(_), _)
                | (SearchStep::Collect(_), _)
                | (SearchStep::Exchange(ExchangeStep::Discover), _)
                | (_, SearchStage::RequestBrokerPlane) => sync_cube(),
                _ => (),
            }
        }
    }
}

#[cube]
impl SearchTiles {
    fn active_groups(&self, space: &Partitioning) -> u32 {
        let work = comptime!(space.levels()[0].dimensions()[0]);
        let width = comptime!(space.levels()[0].tile(work).unwrap_or(1) as u32);
        let searches = self.control[SEARCHES_WORD].load();
        match comptime!((
            self.program.step(),
            self.config.lane_mode,
            self.program.stage
        )) {
            (SearchStep::Match(plan), LaneMode::Single, _) => {
                if comptime!(self.program.buyers == SearchBuyers::BrokerRetries) {
                    exchange::retries(&self.config)
                } else {
                    orders::job_count(&self.control, comptime!(plan.queue.count_word()))
                }
            }
            (
                SearchStep::Exchange(ExchangeStep::Request),
                LaneMode::Single,
                SearchStage::RequestBrokerPlane,
            ) => searches,
            (
                SearchStep::Exchange(
                    ExchangeStep::LocateCustomers
                    | ExchangeStep::Request
                    | ExchangeStep::QueueShortfalls
                    | ExchangeStep::Publish,
                ),
                LaneMode::Single,
                _,
            ) => ceildiv(searches, width),
            (
                SearchStep::Exchange(ExchangeStep::Discover),
                LaneMode::Single,
                SearchStage::DiscoverRetryBrokers,
            ) => exchange::retries(&self.config),
            (SearchStep::Exchange(ExchangeStep::Discover), LaneMode::Single, _) => {
                exchange::discoveries(&self.config)
            }
            (SearchStep::Prepare(plan), LaneMode::Single, _) => match comptime!(plan.round) {
                PreparationRound::Selected => {
                    let clear = ceildiv(self.config.actors, 32)
                        + ceildiv(self.config.actors, orders::COMPACTION_BLOCK);
                    ceildiv(
                        max(clear, self.control[orders::PREPARATION_ACTORS_WORD].load()),
                        width,
                    )
                }
                _ => u32::MAX.runtime(),
            },
            (SearchStep::Collect(_), LaneMode::Single, _) => ceildiv(searches, width),
            _ => u32::MAX.runtime(),
        }
    }

    fn index_supply(&mut self, #[comptime] step: SupplyStep, members: &Members) {
        match comptime!(step) {
            SupplyStep::Index => self.build_supplier_index(members),
            SupplyStep::QuoteMasks => {
                let firms = SpatialView::single_cell(&self.spatial, &self.config).firm_count();
                pricing::index_quote_masks(
                    &mut self.spatial,
                    firms,
                    comptime!(self.parameters.market),
                    members,
                );
            }
            SupplyStep::EmptySort => empty::sort(
                &self.config,
                &self.spatial,
                &mut self.scratch,
                &mut self.searches,
                comptime!(self.parameters.scan),
                comptime!(self.program.directory),
                members,
            ),
            SupplyStep::EmptyBounds => empty::bounds(
                &self.actors.clone(),
                &self.config,
                &self.spatial,
                &mut self.scratch,
                comptime!(self.parameters.scan),
                members,
            ),
            SupplyStep::RefreshGrain => grain::refresh_supply(
                &EconomyView::new(&self.state, &self.actors, &self.config),
                &self.spatial,
                &mut self.scratch,
                members,
            ),
            SupplyStep::GrainFirms => grain::collect_firms(
                &EconomyView::new(&self.state, &self.actors, &self.config),
                &self.spatial,
                &mut self.searches,
                &mut self.scratch,
                &self.control,
                members,
            ),
            SupplyStep::ListInputOffers => {
                wholesale::refresh_offers(self, members);
                self.list_input_offers(members);
            }
            SupplyStep::IndexLocalShops => local::index_pickups(self, members),
            SupplyStep::IndexStapleShops => {
                wholesale::refresh_offers(self, members);
                local::index_staple_shops(self, members);
            }
            SupplyStep::RoadCandidates => road::prepare(
                &self.actors.clone(),
                &self.config,
                &self.spatial,
                &self.scratch,
                &mut self.searches,
                &self.control,
                members,
            ),
        }
    }

    fn prepare_buyers(&mut self, #[comptime] plan: PreparationPlan, members: &Members) {
        match comptime!(plan.round) {
            PreparationRound::Selected => {
                let clear = ceildiv(self.config.actors, 32)
                    + ceildiv(self.config.actors, orders::COMPACTION_BLOCK);
                let groups = ceildiv(
                    max(clear, self.control[orders::PREPARATION_ACTORS_WORD].load()),
                    members.width,
                );
                if members.group < groups {
                    self.prepare_buyer(members.item, plan, members);
                }
            }
            _ => self.prepare_buyer(members.item, plan, members),
        }
    }

    fn checkout(&mut self, #[comptime] step: CheckoutStep, members: &Members) {
        match comptime!(step) {
            CheckoutStep::OrderShops => bread::order_shops(self, members),
            CheckoutStep::RefreshOffers => bread::refresh(self, members),
            CheckoutStep::ListOffers => {
                bread::list_offers(self, comptime!(OfferListing::Indexed), members)
            }
            CheckoutStep::Place => bread::place(self, members),
            CheckoutStep::SortTiles => queue::sort(self, members),
            CheckoutStep::MergeTiles => queue::merge(self, members),
            CheckoutStep::Fill => bread::fill(self, members),
            CheckoutStep::Post => bread::post(self, members),
        }
    }

    fn exchange_step(&mut self, #[comptime] step: ExchangeStep, members: &Members) {
        match comptime!(step) {
            ExchangeStep::Reset => {
                if comptime!(self.program.input_offers == SupplySource::Exchange) {
                    wholesale::refresh_offers(self, members);
                }
                exchange::reset(self, members);
            }
            ExchangeStep::List => exchange::list(self, members),
            ExchangeStep::ListPlane => exchange::list_plane(self, members),
            ExchangeStep::Share(propagation) => exchange::share(self, propagation, members),
            ExchangeStep::SharePlane(propagation) => {
                exchange::share_plane(self, propagation, members)
            }
            ExchangeStep::LocateCustomers => exchange::locate_customers(&*self, members),
            ExchangeStep::Request => exchange::request(self, members),
            ExchangeStep::Enqueue => exchange::enqueue(self, members),
            ExchangeStep::QueueShortfalls => exchange::queue_shortfalls(&*self, members),
            ExchangeStep::RetryCapacity => exchange::retry_capacity(&*self, members),
            ExchangeStep::Discover => exchange::discover(self, members),
            ExchangeStep::Publish => exchange::publish(self, members),
            ExchangeStep::Reserve => exchange::reserve(self, members),
        }
    }

    fn filter_orders(&mut self, #[comptime] step: FilterStep, members: &Members) {
        match comptime!(step) {
            FilterStep::StockLimits => filter::stock_limits(
                &Ledger::new(&self.state, &self.config),
                &self.spatial,
                &self.scratch,
                &self.successes,
                members,
            ),
            FilterStep::Buyers => filter::buyers(
                &EconomyView::new(&self.state, &self.actors, &self.config),
                &self.proposals,
                &self.searches,
                &self.successes,
                &self.control,
                &self.parameters,
                members,
            ),
            FilterStep::Orders => filter::orders(
                &EconomyView::new(&self.state, &self.actors, &self.config),
                &self.proposals,
                &self.successes,
                &self.control,
                &self.parameters,
                members,
            ),
            FilterStep::Finish => filter::finish(
                &self.config,
                &self.spatial,
                &self.successes,
                &self.control,
                &self.parameters,
                comptime!(self.program.collection),
                members,
            ),
        }
    }

    fn compact_orders(&mut self, members: &Members) {
        let mut economy = EconomyView::new(&self.state, &self.actors, &self.config);
        if self.control[FAULT_WORD].load() == 0 {
            compact(
                &self.proposals,
                &self.searches,
                &self.successes,
                &mut self.scratch,
                &self.control,
                &self.parameters,
                members.item,
            );
            if comptime!(matches!(
                self.parameters.market,
                MarketFlag::Consumer(_) | MarketFlag::Household
            )) {
                let job = members.item;
                if job < self.control[SEARCHES_WORD].load() {
                    let actor = Columns::<SearchColumn>::new(&self.searches, self.config.actors)
                        .get(SearchColumn::Jobs, job);
                    let peer = self.proposals.get(
                        actor * comptime!(ProposalLayout::WORDS as u32)
                            + comptime!(ProposalLayout::ACTOR as u32),
                    );
                    if peer != NO_ACTOR {
                        let mut status = clearing::buyer_settlement(
                            &mut economy,
                            &mut self.proposals,
                            &self.control,
                            &self.parameters,
                            actor,
                            peer,
                            comptime!(scheduler::Posting::CheckActor),
                        );
                        if comptime!(self.parameters.empty_orders == EmptyOrderMode::FeedbackOnly) {
                            let position = SettlementRotation::new(
                                self.parameters.settlement_rotation,
                                self.parameters.count,
                            )
                            .position(actor);
                            let kept = SuccessBitmap::new(&self.successes, self.parameters.count)
                                .flag(position);
                            if kept == 0 {
                                status.replace(clearing::empty_seller_settlement(
                                    &mut economy,
                                    &self.proposals,
                                    &self.control,
                                    &self.parameters,
                                    actor,
                                    peer,
                                    &status,
                                ));
                            }
                        }
                        status.store(
                            &mut self.scratch,
                            scratch_slot(ScratchRegion::Statuses, self.parameters.count, actor),
                        );
                    }
                }
            }
        }
    }
}

#[cube]
fn order_position(requests: &Words, parameters: &EconomyParameters, actor: u32) -> u32 {
    match comptime!(parameters.market) {
        MarketFlag::Household => {
            Columns::<BreadColumn>::new(requests, parameters.count)
                .get(BreadColumn::Priority, actor)
                - 1
        }
        _ => SettlementRotation::new(parameters.settlement_rotation, parameters.count)
            .position(actor),
    }
}

#[cube]
pub(in crate::simulation::economy) fn record_success(
    requests: &Words,
    successes: &[Atomic<u32>],
    parameters: &EconomyParameters,
    actor: u32,
) {
    let position = order_position(requests, parameters, actor);
    SuccessBitmap::new(successes, parameters.count).mark(position);
}

#[cube]
pub(in crate::simulation::economy) fn record_wide_order(
    control: &[Atomic<u32>],
    parameters: &EconomyParameters,
    quantity: Ticks,
) {
    if comptime!(parameters.empty_orders == EmptyOrderMode::FeedbackOnly)
        && (quantity.extract(HIGH_WORD) > 0 || equal(quantity, zero()))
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
    proposals: &Words,
    searches: &Words,
    successes: &[Atomic<u32>],
    scratch: &mut Words,
    control: &[Atomic<u32>],
    parameters: &EconomyParameters,
    job: u32,
) {
    let count = parameters.count;
    let bitmap = SuccessBitmap::new(successes, count);
    let blocks = ceildiv(count, orders::COMPACTION_BLOCK);
    if job == 0 {
        control[CONSTRUCTED_EVENTS_WORD].store(bitmap.block_total(blocks - 1));
    }
    if job < control[SEARCHES_WORD].load() {
        let actor = Columns::<SearchColumn>::new(searches, count).get(SearchColumn::Jobs, job);
        let peer = proposals.get(
            actor * comptime!(ProposalLayout::WORDS as u32)
                + comptime!(ProposalLayout::ACTOR as u32),
        );
        if peer != NO_ACTOR {
            KernelEventStatus::new(comptime!(EventStatus::Inactive))
                .store(scratch, scratch_slot(ScratchRegion::Statuses, count, actor));
            let position = order_position(searches, parameters, actor);
            let block = position / orders::COMPACTION_BLOCK;
            let word = position / 32;
            let kept = bitmap.word(word);
            let bit = 1u32 << (position % 32);
            if kept & bit != 0 {
                let mut slot = 0u32;
                if block > 0 {
                    slot = bitmap.block_total(block - 1);
                }
                for preceding in block * (orders::COMPACTION_BLOCK / 32)..word {
                    slot += bitmap.word(preceding).count_ones();
                }
                slot += (kept & (bit - 1)).count_ones();
                let mut regions = ColumnsMut::<ScratchRegion>::new(scratch, count);
                regions.set(ScratchRegion::Peers, slot, peer);
                regions.set(ScratchRegion::Buyers, slot, actor);
            }
        }
    }
}
