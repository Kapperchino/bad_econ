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
mod append;
mod bread;
mod candidates;
mod demand;
mod matching;
use matching::record_purchase;
mod prepare;
mod queue;
mod ranking;
mod spatial;
pub(in crate::simulation) mod wholesale;
use append::{ABSENT, AppendBlock, AppendList, open_purchases, stage_purchase};
pub(in crate::simulation) use append::{
    APPEND_RUN, AppendBoundary, AppendSet, BoundaryInputLaunch, BoundarySet,
};
use candidates::*;
pub(in crate::simulation::economy) use candidates::{
    OfferRequest, supplier_samples, supplier_start, supplier_stride, supply_score,
};
use demand::BuyerDemand;
pub(super) use spatial::SearchAxis;
mod empty;
pub(in crate::simulation) mod exchange;
mod layout;
mod scan;
mod success;
pub(in crate::simulation) use filter::{FilteredBoundary, FilteredBoundaryInputLaunch};
pub(in crate::simulation::economy) use scan::{CellScan, CursorWrap, SkipBound};
pub(in crate::simulation) use success::assemble_successes;
use success::{SettlementRotation, SuccessBitmap, keep_success};
mod stage;
use crate::simulation::storage::rows::{ColumnIndex, Columns, ColumnsMut};
pub(in crate::simulation) use layout::SearchColumn;
use layout::*;
use stage::*;
pub(in crate::simulation) use stage::{
    BrokerLanes, CheckoutStep, ExchangeSlots, ExchangeStep, FilterStep, Grid, JobQueue,
    LaunchContext, LocalCollection, MatchPlan, OrderCollection, Population, PreparationRound,
    ProgramOptions, SearchBuyers, SearchStage, ShopDirectory, StatusReset, SupplyStep, Workgroup,
};
mod filter;
mod fuel;
pub(in crate::simulation) mod grain;
mod index;
mod knowledge;
pub(in crate::simulation::economy) use knowledge::ShopKnowledge;
pub(super) mod local;
pub(in crate::simulation) use index::SupplySource;
pub(in crate::simulation) mod road;
pub(in crate::simulation) use pricing::{QUOTE_MASK_WORDS, QuoteSource};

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
    pub tables: MarketTables,
    pub spatial: Box<[u32]>,
    pub proposals: Box<[u32]>,
    pub searches: Box<[u32]>,
    pub successes: Box<[u32]>,
    pub scratch: Box<[u32]>,
    pub control: Box<[u32]>,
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
    pub tables: MarketTables,
    pub spatial: Words,
    pub proposals: Words,
    pub searches: Words,
    pub successes: Box<[u32]>,
    pub scratch: Words,
    pub control: Box<[u32]>,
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
            tables: input.tables,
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
        self.config.rebase_market_table(lane);
        self.tables.rebase(self.config.lane_table(), lane);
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
                if comptime!(input.program.stage == SearchStage::Checkout(CheckoutStep::Post)) {
                    input.fold_range_evidence(&members);
                }
                if input.control[LATCH_WORD] == 0 {
                    match comptime!(input.program.stage) {
                        SearchStage::Supply(step) => input.index_supply(step, &members),
                        SearchStage::Prepare(round) => input.prepare_buyers(round, &members),
                        SearchStage::Match(plan) => input.match_suppliers(plan, &members),
                        SearchStage::Fuel => input.match_fuel(&members),
                        SearchStage::BreadOffers => {
                            if bread::indexed(&input) {
                                bread::search(&mut input, &members);
                            } else {
                                input.match_fuel(&members);
                            }
                        }
                        SearchStage::Collect(collection) => {
                            input.collect_local(collection, &members)
                        }
                        SearchStage::Checkout(step) => input.checkout(step, &members),
                        SearchStage::Exchange(step) => input.exchange_step(step, &members),
                        SearchStage::Filter(step) => input.filter_orders(step, &members),
                        SearchStage::Compact => input.compact_orders(&members),
                        SearchStage::Append(set) => input.append_step(set, &members),
                    }
                }
            }
            match comptime!((input.program.stage, input.program.lanes)) {
                (
                    SearchStage::Match(_)
                    | SearchStage::Prepare(_)
                    | SearchStage::Collect(_)
                    | SearchStage::Exchange(ExchangeStep::Discover(_)),
                    _,
                )
                | (SearchStage::Exchange(ExchangeStep::Request), BrokerLanes::Plane) => sync_cube(),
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
        let searches = self.control[SEARCHES_WORD];
        match comptime!((
            self.program.stage,
            self.config.lane_mode,
            self.program.lanes
        )) {
            (SearchStage::Match(plan), LaneMode::Single, _) => {
                if comptime!(self.program.options.buyers == SearchBuyers::BrokerRetries) {
                    exchange::retries(&self.config, &self.tables)
                } else {
                    orders::job_count(&self.control, comptime!(plan.queue.count_word()))
                }
            }
            (
                SearchStage::Exchange(ExchangeStep::Request),
                LaneMode::Single,
                BrokerLanes::Plane,
            ) => searches,
            (
                SearchStage::Exchange(
                    ExchangeStep::Request | ExchangeStep::QueueShortfalls | ExchangeStep::Publish,
                ),
                LaneMode::Single,
                _,
            ) => ceildiv(searches, width),
            (
                SearchStage::Exchange(ExchangeStep::Discover(SearchBuyers::BrokerRetries)),
                LaneMode::Single,
                _,
            ) => exchange::retries(&self.config, &self.tables),
            (
                SearchStage::Exchange(ExchangeStep::Discover(SearchBuyers::Prepared)),
                LaneMode::Single,
                _,
            ) => exchange::discoveries(&self.config, &self.tables),
            (SearchStage::Prepare(round), LaneMode::Single, _) => match comptime!(round) {
                PreparationRound::Selected => {
                    let clear = ceildiv(self.config.actors, 32)
                        + ceildiv(self.config.actors, orders::COMPACTION_BLOCK);
                    ceildiv(
                        max(clear, self.control[orders::PREPARATION_ACTORS_WORD]),
                        width,
                    )
                }
                _ => u32::MAX.runtime(),
            },
            (SearchStage::Collect(_), LaneMode::Single, _) => ceildiv(searches, width),
            _ => u32::MAX.runtime(),
        }
    }

    fn fold_range_evidence(&mut self, members: &Members) {
        if members.group == 0 {
            let jobs = orders::job_count(&self.control, orders::RANGE_SLOTS_WORD);
            settlement::batch::fold_evidence(
                &mut self.scratch,
                &mut self.control,
                self.parameters.count,
                jobs,
                members,
            );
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
                comptime!(self.program.options.directory),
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
                &self.tables,
                &EconomyView::new(&self.state, &self.actors, &self.config),
                &self.spatial,
                &mut self.scratch,
                members,
            ),
            SupplyStep::GrainFirms => {
                let seller = grain::collect_firms(
                    &self.tables,
                    &EconomyView::new(&self.state, &self.actors, &self.config),
                    &self.spatial,
                    &mut self.scratch,
                    members,
                );
                let sellers = SpatialView::single_cell(&self.spatial, &self.config).seller_count();
                self.append_item(
                    comptime!(AppendList::GrainFirms),
                    comptime!(AppendBlock::Group),
                    members.item,
                    sellers,
                    seller.firm,
                    members,
                );
                self.append_quote(seller.quote, members);
            }
            SupplyStep::ListInputOffers => {
                wholesale::refresh_offers(self, members);
                self.list_input_offers(members);
            }
            SupplyStep::IndexLocalShops => local::index_pickups(self, members),
            SupplyStep::IndexStapleShops => {
                wholesale::refresh_offers(self, members);
                local::index_staple_shops(self, members);
            }
            SupplyStep::FoldQuotes => self.fold_quotes(members),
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

    fn prepare_buyers(&mut self, #[comptime] round: PreparationRound, members: &Members) {
        match comptime!(round) {
            PreparationRound::Selected => {
                let clear = ceildiv(self.config.actors, 32)
                    + ceildiv(self.config.actors, orders::COMPACTION_BLOCK);
                let groups = ceildiv(
                    max(clear, self.control[orders::PREPARATION_ACTORS_WORD]),
                    members.width,
                );
                if members.group < groups {
                    self.prepare_appended(round, groups * members.width, members);
                }
            }
            _ => self.prepare_appended(round, self.config.actors, members),
        }
    }

    fn prepare_appended(
        &mut self,
        #[comptime] round: PreparationRound,
        span: u32,
        members: &Members,
    ) {
        let prepared = self.prepare_buyer(members.item, span, round);
        let actors = self.config.actors;
        self.append_item(
            comptime!(AppendList::Jobs),
            comptime!(round.append_block()),
            members.item,
            actors,
            prepared.job,
            members,
        );
        if comptime!(round == PreparationRound::Capture) {
            self.append_item(
                comptime!(AppendList::Candidates),
                comptime!(AppendBlock::Group),
                members.item,
                actors,
                prepared.candidate,
                members,
            );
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
            CheckoutStep::SortTiles => {
                queue::sort(self, comptime!(queue::TileRanges::Deferred), members)
            }
            CheckoutStep::SortRanged => {
                queue::sort(self, comptime!(queue::TileRanges::InTile), members)
            }
            CheckoutStep::MergeTiles => queue::merge(self, members),
            CheckoutStep::Fill => bread::fill(self, members),
            CheckoutStep::Post => bread::post(self, members),
        }
    }

    fn exchange_step(&mut self, #[comptime] step: ExchangeStep, members: &Members) {
        match comptime!(step) {
            ExchangeStep::Reset => {
                if comptime!(self.program.options.input_offers == SupplySource::Exchange) {
                    wholesale::refresh_offers(self, members);
                }
                exchange::reset(self, members);
            }
            ExchangeStep::List => match comptime!(self.program.lanes) {
                BrokerLanes::Serial => exchange::list(self, members),
                BrokerLanes::Plane => exchange::list_plane(self, members),
            },
            ExchangeStep::Share(propagation) => match comptime!(self.program.lanes) {
                BrokerLanes::Serial => exchange::share(self, propagation, members),
                BrokerLanes::Plane => exchange::share_plane(self, propagation, members),
            },
            ExchangeStep::Request => exchange::request(self, members),
            ExchangeStep::Enqueue => exchange::enqueue(self, members),
            ExchangeStep::QueueShortfalls => exchange::queue_shortfalls(self, members),
            ExchangeStep::RetryCapacity => exchange::retry_capacity(self, members),
            ExchangeStep::Discover(buyers) => exchange::discover(self, buyers, members),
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
                &mut self.successes,
                members,
            ),
            FilterStep::Buyers => filter::buyers(
                &EconomyView::new(&self.state, &self.actors, &self.config),
                &self.proposals,
                &self.searches,
                &mut self.successes,
                &self.control,
                &self.parameters,
                members,
            ),
            FilterStep::Orders => filter::orders(
                &EconomyView::new(&self.state, &self.actors, &self.config),
                &self.proposals,
                &mut self.successes,
                &self.control,
                &self.parameters,
                members,
            ),
            FilterStep::Finish => filter::finish(
                &self.config,
                &self.spatial,
                &self.successes,
                &mut self.scratch,
                &self.control,
                &self.parameters,
                comptime!(self.program.options.collection),
                members,
            ),
            FilterStep::Fold => filter::fold_finished(
                &self.config,
                &self.spatial,
                &self.scratch,
                &mut self.control,
                &self.parameters,
                members,
            ),
        }
    }

    fn compact_orders(&mut self, members: &Members) {
        let mut economy = EconomyView::new(&self.state, &self.actors, &self.config);
        if KernelFaults::load(&self.control).is_empty() {
            compact(
                &self.proposals,
                &self.searches,
                &self.successes,
                &mut self.scratch,
                &mut self.control,
                &self.parameters,
                members.item,
            );
            if comptime!(matches!(
                self.parameters.market,
                MarketFlag::Consumer(_) | MarketFlag::Household
            )) {
                let job = members.item;
                if job < self.control[SEARCHES_WORD] {
                    let actor = Columns::<SearchColumn>::new(&self.searches, self.config.actors)
                        .get(SearchColumn::Jobs, job);
                    let peer = self.proposals.get(
                        actor * comptime!(ProposalLayout::WORDS as u32)
                            + comptime!(ProposalLayout::ACTOR as u32),
                    );
                    if peer != NO_ACTOR {
                        let mut status = clearing::buyer_settlement(
                            &mut self.tables,
                            &mut economy,
                            &mut self.proposals,
                            &mut self.control,
                            &self.parameters,
                            actor,
                            peer,
                            comptime!(Posting::CheckActor),
                        );
                        if comptime!(self.parameters.empty_orders == EmptyOrderMode::FeedbackOnly) {
                            let position = SettlementRotation::new(
                                self.parameters.settlement_rotation,
                                self.parameters.count,
                            )
                            .position(actor);
                            let kept = SuccessBitmap::new(
                                &self.successes,
                                self.parameters.count,
                                self.config.actors,
                            )
                            .flag(position);
                            if kept == 0 {
                                status.replace(clearing::empty_seller_settlement(
                                    &mut economy,
                                    &self.proposals,
                                    &mut self.control,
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
    actors: u32,
    requests: &Words,
    successes: &mut [u32],
    parameters: &EconomyParameters,
    actor: u32,
) {
    let position = order_position(requests, parameters, actor);
    keep_success(successes, actors, position, 1);
}

#[cube]
pub(in crate::simulation::economy) fn record_wide_order(
    control: &mut [u32],
    parameters: &EconomyParameters,
    quantity: Ticks,
) {
    if comptime!(parameters.empty_orders == EmptyOrderMode::FeedbackOnly) {
        if quantity.extract(HIGH_WORD) > 0 {
            control[orders::WIDE_ORDERS_WORD] = 1u32;
        }
        if equal(quantity, zero()) {
            control[orders::EMPTY_ORDERS_WORD] = 2u32;
        }
    }
}

#[cube]
pub(in crate::simulation::economy) fn compact(
    proposals: &Words,
    searches: &Words,
    successes: &[u32],
    scratch: &mut Words,
    control: &mut [u32],
    parameters: &EconomyParameters,
    job: u32,
) {
    let count = parameters.count;
    let bitmap = SuccessBitmap::new(successes, count, count);
    let blocks = ceildiv(count, orders::COMPACTION_BLOCK);
    if job == 0 {
        control[CONSTRUCTED_EVENTS_WORD] = bitmap.block_total(blocks - 1);
    }
    if job < control[SEARCHES_WORD] {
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
