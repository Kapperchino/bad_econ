#![allow(
    clippy::single_match,
    reason = "CubeCL expands match on comptime options but not if let"
)]
pub(crate) use super::demand::ConsumerReserves;
use super::demand::FoodSearchResult;
use crate::configuration::Configuration;
use crate::flags::{self, InputMarket, SEARCHES_WORD};
use crate::parameters::EmptyOrderMode;

use crate::*;
use bad_econ_compute::storage::flags::LATCH_WORD;
use bad_econ_compute::system::{Partitioning, active_walk};
use bad_econ_core::{system, system::Config};
use bad_econ_domain::{
    Economy,
    codes::word_codes,
    enterprise::{CommercialNetworks, EnterpriseModel},
    food::FoodIncome,
};
pub mod allotment;
pub mod append;
pub mod bread;
pub mod candidates;
pub mod matching;
use matching::record_purchase;
pub mod geometry;
pub mod prepare;
pub mod queue;
mod ranking;
pub mod wholesale;
pub use append::{
    APPEND_RUN, AppendSet, BoundaryInput, BoundaryInputLaunch, BoundarySet, gather_prepared_buyers,
};
use append::{AppendBlock, AppendList, open_purchases, stage_purchase};
use candidates::*;
pub(crate) use candidates::{
    OfferRequest, supplier_samples, supplier_start, supplier_stride, supply_score,
};
pub(super) use geometry::SearchAxis;
use geometry::{Bounds, BuyerLocation};
pub mod empty;
pub mod exchange;
pub mod layout;
pub mod success;
pub use filter::{FilteredBoundaryInput, FilteredBoundaryInputLaunch, fold_filtered_orders};
pub(crate) use geometry::{CellScan, CursorWrap, SkipBound};
pub use success::assemble_successes;
use success::{SettlementRotation, SuccessBitmap, keep_success};
pub mod stage;
use bad_econ_compute::storage::rows::{ColumnIndex, Columns, ColumnsMut};
use layout::*;
pub use layout::{BreadColumn, BuyerDemand, InputColumn, SearchColumn};
use stage::*;
pub use stage::{
    BrokerLanes, CheckoutStep, ExchangeSlots, ExchangeStep, FilterStep, FirmList, Grid, IndexStep,
    JobQueue, LaunchContext, LocalCollection, MatchPlan, OfferList, OrderCollection, Population,
    PreparationRound, SearchBuyers, ShopDirectory, StapleShops, SupplyRecords, Workgroup,
};
pub use stage::{ProgramOptions, SearchStage, StatusReset};
pub mod filter;
pub mod grain;
pub mod index;
pub mod knowledge;
pub(crate) use knowledge::ShopKnowledge;
pub mod local;
pub mod order;
pub use order::MemberOrder;
pub mod price_lists;
pub mod retail;
pub use index::SupplySource;
pub mod quotes;
pub use bad_econ_world::regions;
use bad_econ_world::{
    host::{Books, Control, EconomyHost},
    tables::{actor, firm},
};
pub mod road;
use append::AppendLists;
use quotes::QuoteSource;
use retail::RetailSearch;
use wholesale::WholesaleOffers;

use crate::flags::{GRAIN_FIRMS_WORD, MINIMUM_QUOTE_WORD, NETWORK_BOOKING_WORD, UNMATCHED_WORD};

pub fn empty_bounds_invocations(members: usize, mode: parallel::ScanMode) -> usize {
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
pub struct SearchInput {
    pub tables: MarketTables,
    pub spatial: Words,
    pub proposals: Words,
    pub searches: Words,
    pub successes: Box<[u32]>,
    pub scratch: Words,
    pub parameters: EconomyParameters,
    #[cube(comptime)]
    pub status_reset: StatusReset,
    #[cube(comptime)]
    pub program: SearchProgram,
}

impl SearchInputLaunch {
    pub fn launch(self, host: &EconomyHost<'_>, tiling: Tiling) {
        match self.program.stage {
            SearchStage::Index(step) => match step {
                IndexStep::Records(SupplyRecords::Indexed) => {
                    self.run(host, tiling, index::index_suppliers)
                }
                IndexStep::Records(SupplyRecords::Listed) => {
                    self.run(host, tiling, index::list_input_offers)
                }
                IndexStep::Records(SupplyRecords::Staple) => {
                    self.run(host, tiling, local::index_staple_shops)
                }
                IndexStep::Records(SupplyRecords::Grain(FirmList::Collect)) => {
                    self.run(host, tiling, grain::collect_grain_firms)
                }
                IndexStep::Records(SupplyRecords::Grain(FirmList::Retain)) => {
                    self.run(host, tiling, grain::refresh_grain_supply)
                }
                IndexStep::Order(MemberOrder::Price) => {
                    self.run(host, tiling, price_lists::order_shops_by_price)
                }
                IndexStep::Order(MemberOrder::Location) => {
                    self.run(host, tiling, empty::order_shops_by_location)
                }
                IndexStep::PriceLists => self.run(host, tiling, price_lists::list_shop_prices),
                IndexStep::EmptyBounds => self.run(host, tiling, empty::bound_empty_shops),
                IndexStep::MinimumQuotes => self.run(host, tiling, index::fold_minimum_quotes),
                IndexStep::QuoteMasks => self.run(host, tiling, index::mask_shop_quotes),
                IndexStep::LocalShops => self.run(host, tiling, local::index_local_shops),
                IndexStep::RoadTiles => self.run(host, tiling, road::prepare_road_tiles),
            },
            SearchStage::Prepare(_) => self.run(host, tiling, prepare::prepare_buyers),
            SearchStage::Match(_) => self.run(host, tiling, matching::match_suppliers),
            SearchStage::Retail(OfferList::Spatial) => {
                self.run(host, tiling, retail::match_nearby_shops)
            }
            SearchStage::Retail(OfferList::PriceRanked) => {
                self.run(host, tiling, price_lists::match_ranked_shops)
            }
            SearchStage::Collect(LocalCollection::Staple) => {
                self.run(host, tiling, local::collect_staple_orders)
            }
            SearchStage::Collect(LocalCollection::Local) => {
                self.run(host, tiling, local::collect_local_orders)
            }
            SearchStage::Checkout(step) => match step {
                CheckoutStep::Rank => self.run(host, tiling, allotment::rank_bread_buyers),
                CheckoutStep::Allot => self.run(host, tiling, allotment::allot_bread_shops),
                CheckoutStep::SortTiles => self.run(host, tiling, queue::sort_checkout_tiles),
                CheckoutStep::SortRanged => self.run(host, tiling, queue::sort_checkout_ranges),
                CheckoutStep::MergeTiles => self.run(host, tiling, queue::merge_checkout_tiles),
                CheckoutStep::Fill => self.run(host, tiling, bread::fill_bread_orders),
                CheckoutStep::Post => self.run(host, tiling, bread::post_bread_orders),
            },
            SearchStage::Exchange(step) => match step {
                ExchangeStep::Reset => self.run(host, tiling, exchange::quotes::reset_exchange),
                ExchangeStep::List => self.run(host, tiling, exchange::quotes::list_broker_quotes),
                ExchangeStep::Share(_) => {
                    self.run(host, tiling, exchange::quotes::share_broker_quotes)
                }
                ExchangeStep::Request => {
                    self.run(host, tiling, exchange::requests::request_listed_offers)
                }
                ExchangeStep::Enqueue => {
                    self.run(host, tiling, exchange::requests::enqueue_discoveries)
                }
                ExchangeStep::Discover(_) => {
                    self.run(host, tiling, exchange::requests::discover_brokers)
                }
                ExchangeStep::QueueShortfalls => {
                    self.run(host, tiling, exchange::reservation::queue_broker_shortfalls)
                }
                ExchangeStep::RetryCapacity => {
                    self.run(host, tiling, exchange::reservation::retry_broker_capacity)
                }
                ExchangeStep::Publish => {
                    self.run(host, tiling, exchange::reservation::publish_broker_orders)
                }
                ExchangeStep::Reserve => {
                    self.run(host, tiling, exchange::reservation::reserve_broker_labor)
                }
            },
            SearchStage::Filter(step) => match step {
                FilterStep::StockLimits => self.run(host, tiling, filter::limit_stocked_orders),
                FilterStep::Buyers => self.run(host, tiling, filter::filter_stocked_buyers),
                FilterStep::Orders => self.run(host, tiling, filter::filter_empty_orders),
                FilterStep::Finish => self.run(host, tiling, filter::count_filtered_orders),
                FilterStep::Fold => self.run(host, tiling, filter::fold_filtered_counts),
            },
            SearchStage::Compact => self.run(host, tiling, compact_matched_orders),
            SearchStage::Append(_) => self.run(host, tiling, append::gather_staged_items),
        }
    }

    fn run<S: bad_econ_core::system::System>(
        self,
        host: &EconomyHost<'_>,
        tiling: Tiling,
        system: S,
    ) {
        host.dispatch::<_, SearchInput>(system, tiling, |_| self);
    }
}

#[derive(CubeType)]
pub struct MarketSearch {
    state: Words,
    actors: ActorTable,
    config: EconomyConfig,
    tables: MarketTables,
    spatial: Words,
    proposals: Words,
    searches: Words,
    successes: Box<[u32]>,
    scratch: Words,
    control: Box<[u32]>,
    parameters: EconomyParameters,
    #[cube(comptime)]
    status_reset: StatusReset,
    #[cube(comptime)]
    program: SearchProgram,
}

#[cube]
impl MarketSearch {
    fn open(books: Books, control: Control, input: SearchInput) -> MarketSearch {
        let mut config = books.config;
        match comptime!(input.program.suppliers) {
            SupplierSearch::SingleCell { shipment_speed } => {
                config.spatial_side = 1;
                config.shipment_speed = shipment_speed;
            }
            SupplierSearch::Neighborhood { shipment_speed } => {
                config.shipment_speed = shipment_speed;
            }
            SupplierSearch::Inactive => (),
        }
        let mut parameters = input.parameters;
        parameters.refresh(&mut config);
        MarketSearch {
            state: books.words,
            actors: books.actors,
            config,
            tables: input.tables,
            spatial: input.spatial,
            proposals: input.proposals,
            searches: input.searches,
            successes: input.successes,
            scratch: input.scratch,
            control: control.words,
            parameters,
            status_reset: comptime!(input.status_reset),
            program: comptime!(input.program),
        }
    }

    fn running(&self) -> bool {
        self.control[LATCH_WORD] == 0
    }

    fn queued_groups(&self, space: &Partitioning) -> u32 {
        let work = comptime!(space.levels()[0].dimensions()[0]);
        let width = comptime!(space.levels()[0].tile(work).unwrap_or(1) as u32);
        ceildiv(self.control[SEARCHES_WORD], width)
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

#[system(threads)]
#[access(reads(
    Actor::basic_output_ticks,
    Firm::brokerage,
    Actor::cash,
    Actor::enterprise_model,
    Actor::enterprise_status,
    Actor::food_need,
    Actor::grain_quote,
    Actor::grain_reserve,
    Actor::grain_sales,
    Actor::inventory,
    Actor::labor_minutes,
    Actor::output_ticks,
    Actor::pipeline,
    Actor::price,
    Actor::purchased,
    Actor::replacement_cost,
    Firm::retail_cost,
    Firm::retail_demand,
    Actor::retail_open,
    Firm::retail_quote,
    Actor::sales,
    Actor::stock_coverage,
    Actor::wage
))]
fn compact_matched_orders(
    books: Books,
    control: Control,
    input: Config<SearchInput>,
    members: Members,
) {
    let mut search = MarketSearch::open(books, control, input.value);
    if search.running() {
        search.compact_orders(&members);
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
pub fn record_success(
    actors: u32,
    requests: &Words,
    successes: &mut [u32],
    parameters: &EconomyParameters,
    actor: u32,
) {
    mark_order(actors, requests, successes, parameters, actor, 1u32);
}

#[cube]
pub fn mark_order(
    actors: u32,
    requests: &Words,
    successes: &mut [u32],
    parameters: &EconomyParameters,
    actor: u32,
    kept: u32,
) {
    let position = order_position(requests, parameters, actor);
    keep_success(successes, actors, position, kept);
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
pub fn compact(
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
