pub(in crate::simulation) use super::demand::ConsumerReserves;
use super::demand::FoodSearchResult;
use crate::domain::codes::{WordCode, word_codes};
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
mod scan;
mod success;
use scan::{CellScan, CursorWrap, SkipBound};
use success::{SettlementRotation, SuccessBitmap};
mod stage;
use crate::simulation::storage::rows::{ColumnIndex, Columns, ColumnsMut};
use layout::*;
pub(in crate::simulation) use layout::{SearchColumn, SupplyRegion};
pub(in crate::simulation::economy) use stage::SupplierSearch;
use stage::*;
pub(in crate::simulation) use stage::{
    ExchangeSlots, Grid, LaunchContext, OrderCollection, Population, ProgramOptions, SearchBuyers,
    SearchProgram, SearchRound, SearchStage, ShopDirectory, StatusReset, Workgroup,
};
mod filter;
mod fuel;
pub(in crate::simulation) mod grain;
mod index;
pub(super) mod local;
pub(in crate::simulation::economy) mod relationships;
pub(in crate::simulation) use index::{SupplyRecord, SupplySource};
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
        self.control = lane_slot_window(&self.control, self.config.lane_table(), LaneSlot::Control);
        self.proposals = lane_slot_window(
            &self.proposals,
            self.config.lane_table(),
            LaneSlot::Proposals,
        );
        self.scratch = lane_slot_window(&self.scratch, self.config.lane_table(), LaneSlot::Scratch);
        self.searches =
            lane_slot_window(&self.searches, self.config.lane_table(), LaneSlot::Requests);
        self.successes = lane_slot_window(
            &self.successes,
            self.config.lane_table(),
            LaneSlot::Successes,
        );
        self.spatial = lane_slot_window(&self.spatial, self.config.lane_table(), LaneSlot::Spatial);
        self.config.price_table = lane_slot_window(
            &self.config.price_table,
            self.config.lane_table(),
            LaneSlot::Prices,
        );
        self.config.market_table = lane_slot_window(
            &self.config.market_table,
            self.config.lane_table(),
            LaneSlot::Markets,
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
            match comptime!(input.program.step()) {
                SearchStep::Supply(step) => input.index_supply(step),
                SearchStep::Prepare(plan) => input.prepare_buyers(plan),
                SearchStep::Match(plan) => input.match_suppliers(plan),
                SearchStep::Fuel(plan) => input.match_fuel(plan),
                SearchStep::BreadOffers(plan) => {
                    if bread::indexed(&input) {
                        bread::search(&mut input);
                    } else {
                        input.match_fuel(plan);
                    }
                }
                SearchStep::Collect(collection) => input.collect_local(collection),
                SearchStep::Checkout(step) => input.checkout(step),
                SearchStep::Exchange(step) => input.exchange_step(step),
                SearchStep::Filter(step) => input.filter_orders(step),
                SearchStep::Compact => input.compact_orders(),
            }
        }
    }
}

#[cube]
impl SearchInput {
    fn index_supply(&mut self, #[comptime] step: SupplyStep) {
        match comptime!(step) {
            SupplyStep::Index => self.build_supplier_index(),
            SupplyStep::QuoteMasks => {
                let firms = self.spatial[(2 * (2 + self.config.actors) + 1) as usize];
                pricing::index_quote_masks(
                    &mut self.spatial,
                    firms,
                    comptime!(self.parameters.market),
                );
            }
            SupplyStep::EmptySort => empty::sort(
                &self.config,
                &self.spatial,
                &mut self.scratch,
                &mut self.searches,
                comptime!(self.parameters.scan),
                comptime!(self.program.directory),
            ),
            SupplyStep::EmptyBounds => empty::bounds(
                &ActorTable::new(&self.actors),
                &self.config,
                &self.spatial,
                &mut self.scratch,
                comptime!(self.parameters.scan),
            ),
            SupplyStep::RefreshGrain => grain::refresh_supply(
                &EconomyView::new(&mut self.state, &self.actors, &self.config),
                &self.spatial,
                &mut self.scratch,
            ),
            SupplyStep::GrainFirms => grain::collect_firms(
                &EconomyView::new(&mut self.state, &self.actors, &self.config),
                &self.spatial,
                &mut self.searches,
                &mut self.scratch,
                &self.control,
            ),
            SupplyStep::ListInputOffers => {
                wholesale::refresh_offers(self);
                self.list_input_offers();
            }
            SupplyStep::IndexLocalShops => local::index_pickups(self),
            SupplyStep::IndexStapleShops => {
                wholesale::refresh_offers(self);
                local::index_staple_shops(self);
            }
            SupplyStep::RoadCandidates => road::prepare(
                &ActorTable::new(&self.actors),
                &self.config,
                &self.spatial,
                &self.scratch,
                &mut self.searches,
                &self.control,
            ),
        }
    }

    fn prepare_buyers(&mut self, #[comptime] plan: PreparationPlan) {
        let mut group = grid_cube() as u32;
        let groups = match comptime!(plan.round) {
            PreparationRound::Selected => {
                let clear = ceildiv(self.config.actors, 32)
                    + ceildiv(self.config.actors, orders::COMPACTION_BLOCK);
                ceildiv(
                    max(clear, self.control[orders::PREPARATION_ACTORS_WORD].load()),
                    CUBE_DIM,
                )
            }
            _ => grid_cubes() as u32,
        };
        while group < groups {
            self.prepare_buyer(group * CUBE_DIM + UNIT_POS, plan);
            group += grid_cubes() as u32;
            sync_cube();
        }
    }

    fn checkout(&mut self, #[comptime] step: CheckoutStep) {
        match comptime!(step) {
            CheckoutStep::OrderShops => bread::order_shops(self),
            CheckoutStep::RefreshOffers => bread::refresh(self),
            CheckoutStep::ListOffers => bread::list_offers(self, comptime!(OfferListing::Indexed)),
            CheckoutStep::Place => bread::place(self),
            CheckoutStep::SortTiles => queue::sort(self),
            CheckoutStep::MergeTiles => queue::merge(self),
            CheckoutStep::Fill => bread::fill(self),
            CheckoutStep::Post => bread::post(self),
        }
    }

    fn exchange_step(&mut self, #[comptime] step: ExchangeStep) {
        match comptime!(step) {
            ExchangeStep::Reset => {
                if comptime!(self.program.input_offers == SupplySource::Exchange) {
                    wholesale::refresh_offers(self);
                }
                exchange::reset(self);
            }
            ExchangeStep::List => exchange::list(self),
            ExchangeStep::ListPlane => exchange::list_plane(self),
            ExchangeStep::Share(propagation) => exchange::share(self, propagation),
            ExchangeStep::SharePlane(propagation) => exchange::share_plane(self, propagation),
            ExchangeStep::LocateCustomers => exchange::locate_customers(&*self),
            ExchangeStep::Request => exchange::request(self),
            ExchangeStep::Enqueue => exchange::enqueue(self),
            ExchangeStep::QueueShortfalls => exchange::queue_shortfalls(&*self),
            ExchangeStep::RetryCapacity => exchange::retry_capacity(&*self),
            ExchangeStep::Discover => exchange::discover(self),
            ExchangeStep::Publish => exchange::publish(self),
            ExchangeStep::Reserve => exchange::reserve(self),
        }
    }

    fn filter_orders(&mut self, #[comptime] step: FilterStep) {
        match comptime!(step) {
            FilterStep::StockLimits => filter::stock_limits(
                &Ledger::new(&mut self.state, &self.config),
                &self.spatial,
                &self.scratch,
                &self.successes,
            ),
            FilterStep::Buyers => filter::buyers(
                &EconomyView::new(&mut self.state, &self.actors, &self.config),
                &self.proposals,
                &self.searches,
                &self.successes,
                &self.control,
                &self.parameters,
            ),
            FilterStep::Orders => filter::orders(
                &EconomyView::new(&mut self.state, &self.actors, &self.config),
                &self.proposals,
                &self.successes,
                &self.control,
                &self.parameters,
            ),
            FilterStep::Finish => filter::finish(
                &self.config,
                &self.spatial,
                &self.successes,
                &self.control,
                &self.parameters,
                comptime!(self.program.collection),
            ),
        }
    }

    fn compact_orders(&mut self) {
        let mut economy = EconomyView::new(&mut self.state, &self.actors, &self.config);
        if self.control[crate::simulation::storage::flags::FAULT_WORD].load() == 0 {
            compact(
                &self.proposals,
                &self.searches,
                &self.successes,
                &mut self.scratch,
                &self.control,
                &self.parameters,
                grid_position() as u32,
            );
            if comptime!(matches!(
                self.parameters.market,
                MarketFlag::Consumer(_) | MarketFlag::Household
            )) {
                let job = grid_position() as u32;
                if job < self.control[SEARCHES_WORD].load() {
                    let actor = Columns::<SearchColumn>::new(&self.searches, self.config.actors)
                        .get(SearchColumn::Jobs, job);
                    let peer = self.proposals
                        [actor as usize * ProposalLayout::WORDS + ProposalLayout::ACTOR];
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
                        if comptime!(
                            self.parameters.empty_orders
                                == crate::simulation::economy::parameters::EmptyOrderMode::FeedbackOnly
                        ) {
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
                            column_word::<OrderRegion>(
                                OrderRegion::EventStatus,
                                self.parameters.count,
                                actor,
                            ),
                        );
                    }
                }
            }
        }
    }
}

#[cube]
fn lane_slot_window<E: CubePrimitive>(
    buffer: &[E],
    lanes: &[u32],
    #[comptime] slot: LaneSlot,
) -> Box<[E]> {
    lane_window(buffer, lanes, comptime!(slot as u32))
}

#[cube]
fn code_var<E: WordCode>(#[comptime] code: E) -> u32 {
    u32::new(comptime!(i64::from(code.word())))
}

#[cube]
fn order_position(requests: &[u32], parameters: &EconomyParameters, actor: u32) -> u32 {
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
    requests: &[u32],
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
    let bitmap = SuccessBitmap::new(successes, count);
    let blocks = ceildiv(count, orders::COMPACTION_BLOCK);
    if job == 0 {
        control[CONSTRUCTED_EVENTS_WORD].store(bitmap.block_total(blocks - 1));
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
                let mut regions = ColumnsMut::<OrderRegion>::new(scratch, count);
                regions.set(OrderRegion::Peers, slot, peer);
                regions.set(OrderRegion::Buyers, slot, actor);
            }
        }
    }
}
