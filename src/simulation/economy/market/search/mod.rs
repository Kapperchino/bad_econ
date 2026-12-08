pub(crate) use super::demand::ConsumerReserves;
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
use crate::simulation::economy::{
    flags,
    flags::{InputMarket, LATCH_WORD, SEARCHES_WORD},
};
use crate::simulation::system::{Kernel, Partitioning, active_walk};
mod append;
mod bread;
mod candidates;
mod matching;
use matching::record_purchase;
mod geometry;
mod prepare;
mod queue;
mod ranking;
pub(crate) mod wholesale;
pub(crate) use append::{APPEND_RUN, AppendBoundary, AppendSet, BoundaryInputLaunch, BoundarySet};
use append::{AppendBlock, AppendList, open_purchases, stage_purchase};
use candidates::*;
pub(crate) use candidates::{
    OfferRequest, supplier_samples, supplier_start, supplier_stride, supply_score,
};
pub(super) use geometry::SearchAxis;
use geometry::{Bounds, BuyerLocation};
pub(crate) mod empty;
pub(crate) mod exchange;
mod layout;
mod success;
pub(crate) use filter::{FilteredBoundary, FilteredBoundaryInputLaunch};
pub(crate) use geometry::{CellScan, CursorWrap, SkipBound};
pub(crate) use success::assemble_successes;
use success::{SettlementRotation, SuccessBitmap, keep_success};
mod stage;
use crate::simulation::storage::rows::{ColumnIndex, Columns, ColumnsMut};
use layout::*;
pub(crate) use layout::{BreadColumn, InputColumn, SearchColumn};
use stage::*;
pub(crate) use stage::{
    BrokerLanes, CheckoutStep, ExchangeSlots, ExchangeStep, FilterStep, Grid, JobQueue,
    LaunchContext, LocalCollection, MatchPlan, OrderCollection, Population, PreparationRound,
    ProgramOptions, SearchBuyers, SearchStage, ShopDirectory, StapleShops, StatusReset, SupplyStep,
    Workgroup,
};
mod filter;
mod fuel;
pub(crate) mod grain;
mod index;
mod knowledge;
pub(crate) use knowledge::ShopKnowledge;
pub(super) mod local;
pub(crate) use index::SupplySource;
pub(crate) mod quotes;
pub(crate) mod regions;
pub(crate) mod road;
use append::AppendLists;
use bread::BreadCheckout;
use exchange::{BrokerReservations, ExchangeRequests, QuoteExchange};
use filter::OrderFilter;
use fuel::FuelMatching;
use grain::GrainSupply;
use index::SupplyIndex;
use local::{LocalSearch, LocalShops};
use matching::SupplierMatching;
use prepare::BuyerPreparation;
use queue::CheckoutTiles;
use quotes::QuoteSource;
use road::RoadCandidates;
use wholesale::WholesaleOffers;

use crate::simulation::economy::flags::{
    BREAD_INDEX_WORD, GRAIN_FIRMS_WORD, INPUT_RAIL_WORD, MINIMUM_QUOTE_WORD, UNMATCHED_WORD,
};
pub(crate) const MAX_CHECKOUT_ORDERS: usize = 8 * sorting::CHECKOUT_TILE;

#[cfg(test)]
pub(crate) mod tests;

pub(crate) fn empty_bounds_invocations(members: usize, mode: parallel::ScanMode) -> usize {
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
pub(crate) struct SearchInput {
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

impl<'a> From<&'a mut SearchInputExpand> for &'a SearchInputExpand {
    fn from(input: &'a mut SearchInputExpand) -> Self {
        input
    }
}

pub(crate) struct MarketSearch;

#[cube]
impl Kernel for MarketSearch {
    type Input = SearchInput;

    fn execute(mut input: SearchInput, space: &Partitioning) {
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
                        SearchStage::Match(plan) => {
                            SupplierMatching::new(&input).match_suppliers(plan, &members)
                        }
                        SearchStage::Fuel => FuelMatching::new(&input).match_fuel(&members),
                        SearchStage::BreadOffers => {
                            if BreadCheckout::new(&input).indexed() {
                                BreadCheckout::new(&input).search(&members);
                            } else {
                                FuelMatching::new(&input).match_fuel(&members);
                            }
                        }
                        SearchStage::Collect(collection) => {
                            LocalSearch::new(&input).collect_local(collection, &members)
                        }
                        SearchStage::Checkout(step) => input.checkout(step, &members),
                        SearchStage::Exchange(step) => input.exchange_step(step, &members),
                        SearchStage::Filter(step) => input.filter_orders(step, &members),
                        SearchStage::Compact => input.compact_orders(&members),
                        SearchStage::Append(set) => {
                            AppendLists::of(&input).append_step(set, &members)
                        }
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
impl SearchInput {
    fn active_groups(&self, space: &Partitioning) -> u32 {
        let work = comptime!(space.levels()[0].dimensions()[0]);
        let width = comptime!(space.levels()[0].tile(work).unwrap_or(1) as u32);
        let searches = self.control[SEARCHES_WORD];
        match comptime!((self.program.stage, self.program.lanes)) {
            (SearchStage::Match(plan), _) => {
                if comptime!(self.program.options.buyers == SearchBuyers::BrokerRetries) {
                    exchange::retries(&self.config, &self.tables)
                } else {
                    orders::job_count(&self.control, comptime!(plan.queue.count_word()))
                }
            }
            (SearchStage::Exchange(ExchangeStep::Request), BrokerLanes::Plane) => searches,
            (
                SearchStage::Exchange(
                    ExchangeStep::Request | ExchangeStep::QueueShortfalls | ExchangeStep::Publish,
                ),
                _,
            ) => ceildiv(searches, width),
            (SearchStage::Exchange(ExchangeStep::Discover(SearchBuyers::BrokerRetries)), _) => {
                exchange::retries(&self.config, &self.tables)
            }
            (SearchStage::Exchange(ExchangeStep::Discover(SearchBuyers::Prepared)), _) => {
                exchange::discoveries(&self.config, &self.tables)
            }
            (SearchStage::Prepare(PreparationRound::Selected), _) => self.selected_groups(width),
            (SearchStage::Collect(_), _) => ceildiv(searches, width),
            _ => u32::MAX.runtime(),
        }
    }

    fn selected_groups(&self, width: u32) -> u32 {
        let cleared =
            ceildiv(self.config.actors, 32) + ceildiv(self.config.actors, orders::COMPACTION_BLOCK);
        ceildiv(
            max(cleared, self.control[flags::PREPARATION_ACTORS_WORD]),
            width,
        )
    }

    fn fold_range_evidence(&mut self, members: &Members) {
        if members.group == 0 {
            let jobs = orders::job_count(&self.control, flags::RANGE_SLOTS_WORD);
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
            SupplyStep::Index => SupplyIndex::new(self).build_supplier_index(members),
            SupplyStep::QuoteMasks => {
                let firms = SpatialView::single_cell(&self.spatial, &self.config).firm_count();
                quotes::index_quote_masks(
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
            SupplyStep::RefreshGrain => GrainSupply::new(self).refresh_supply(members),
            SupplyStep::GrainFirms => GrainSupply::new(self).collect_firms(members),
            SupplyStep::ListInputOffers => {
                WholesaleOffers::new(self).refresh_offers(members);
                SupplyIndex::new(self).list_input_offers(members);
            }
            SupplyStep::IndexLocalShops => LocalShops::new(self).index_pickups(members),
            SupplyStep::IndexStapleShops => {
                WholesaleOffers::new(self).refresh_offers(members);
                LocalShops::new(self).index_staple_shops(members);
            }
            SupplyStep::FoldQuotes => SupplyIndex::new(self).fold_quotes(members),
            SupplyStep::RoadCandidates => RoadCandidates::new(self).prepare(members),
        }
    }

    fn prepare_buyers(&mut self, #[comptime] round: PreparationRound, members: &Members) {
        match comptime!(round) {
            PreparationRound::Selected => {
                let groups = self.selected_groups(members.width);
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
        let prepared = BuyerPreparation::new(self).prepare_buyer(members.item, span, round);
        let actors = self.config.actors;
        AppendLists::of(self).append_item(
            comptime!(AppendList::Jobs),
            comptime!(round.append_block()),
            members.item,
            actors,
            prepared.job,
            members,
        );
        if comptime!(round == PreparationRound::Capture) {
            AppendLists::of(self).append_item(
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
            CheckoutStep::OrderShops => BreadCheckout::new(self).order_shops(members),
            CheckoutStep::RefreshOffers => BreadCheckout::new(self).refresh(members),
            CheckoutStep::ListOffers => {
                BreadCheckout::new(self).list_offers(comptime!(OfferListing::Indexed), members)
            }
            CheckoutStep::Place => BreadCheckout::new(self).place(members),
            CheckoutStep::SortTiles => {
                CheckoutTiles::new(self).sort(comptime!(queue::TileRanges::Deferred), members)
            }
            CheckoutStep::SortRanged => {
                CheckoutTiles::new(self).sort(comptime!(queue::TileRanges::InTile), members)
            }
            CheckoutStep::MergeTiles => CheckoutTiles::new(self).merge(members),
            CheckoutStep::Fill => BreadCheckout::new(self).fill(members),
            CheckoutStep::Post => BreadCheckout::new(self).post(members),
        }
    }

    fn exchange_step(&mut self, #[comptime] step: ExchangeStep, members: &Members) {
        match comptime!(step) {
            ExchangeStep::Reset => {
                if comptime!(self.program.options.input_offers == SupplySource::Exchange) {
                    WholesaleOffers::new(self).refresh_offers(members);
                }
                QuoteExchange::new(self).reset(members);
            }
            ExchangeStep::List => match comptime!(self.program.lanes) {
                BrokerLanes::Serial => QuoteExchange::new(self).list(members),
                BrokerLanes::Plane => QuoteExchange::new(self).list_plane(members),
            },
            ExchangeStep::Share(propagation) => match comptime!(self.program.lanes) {
                BrokerLanes::Serial => QuoteExchange::new(self).share(propagation, members),
                BrokerLanes::Plane => QuoteExchange::new(self).share_plane(propagation, members),
            },
            ExchangeStep::Request => ExchangeRequests::new(self).request(members),
            ExchangeStep::Enqueue => ExchangeRequests::new(self).enqueue(members),
            ExchangeStep::QueueShortfalls => {
                BrokerReservations::new(self).queue_shortfalls(members)
            }
            ExchangeStep::RetryCapacity => BrokerReservations::new(self).retry_capacity(members),
            ExchangeStep::Discover(buyers) => ExchangeRequests::new(self).discover(buyers, members),
            ExchangeStep::Publish => BrokerReservations::new(self).publish(members),
            ExchangeStep::Reserve => BrokerReservations::new(self).reserve(members),
        }
    }

    fn filter_orders(&mut self, #[comptime] step: FilterStep, members: &Members) {
        match comptime!(step) {
            FilterStep::StockLimits => OrderFilter::new(self).stock_limits(members),
            FilterStep::Buyers => OrderFilter::new(self).buyers(members),
            FilterStep::Orders => OrderFilter::new(self).orders(members),
            FilterStep::Finish => OrderFilter::new(self).finish(members),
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
                self.settle_compacted(members.item);
            }
        }
    }

    fn settle_compacted(&mut self, job: u32) {
        if job < self.control[SEARCHES_WORD] {
            let actor = Columns::<SearchColumn>::new(&self.searches, self.config.actors)
                .get(SearchColumn::Jobs, job);
            let peer = self.proposals.get(
                actor * comptime!(ProposalLayout::WORDS as u32)
                    + comptime!(ProposalLayout::ACTOR as u32),
            );
            if peer != NO_ACTOR {
                self.settle_buyer(actor, peer);
            }
        }
    }

    fn settle_buyer(&mut self, actor: u32, peer: u32) {
        let mut economy = EconomyView::new(&self.state, &self.actors, &self.config);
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
            let position =
                SettlementRotation::new(self.parameters.settlement_rotation, self.parameters.count)
                    .position(actor);
            let kept =
                SuccessBitmap::new(&self.successes, self.parameters.count, self.config.actors)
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
pub(crate) fn record_success(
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
pub(crate) fn record_wide_order(
    control: &mut [u32],
    parameters: &EconomyParameters,
    quantity: Ticks,
) {
    if comptime!(parameters.empty_orders == EmptyOrderMode::FeedbackOnly) {
        if quantity.extract(HIGH_WORD) > 0 {
            control[flags::WIDE_ORDERS_WORD] = 1u32;
        }
        if equal(quantity, zero()) {
            control[flags::EMPTY_ORDERS_WORD] = 2u32;
        }
    }
}

#[cube]
pub(crate) fn compact(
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
        control[CONSTRUCTED_EVENTS_WORD] = bitmap.total(blocks);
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
