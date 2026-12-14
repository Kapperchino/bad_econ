use super::demand::{ConsumerReserves, FoodSearchResult};
use crate::flags::{self, InputMarket, SEARCHES_WORD};
use crate::*;
use bad_econ_compute::{
    storage::{
        flags::LATCH_WORD,
        rows::{Columns, ColumnsMut},
    },
    system::{Partitioning, active_walk},
};
use bad_econ_core::{system, system::Config};
use bad_econ_domain::{codes::word_codes, food::FoodIncome};
use bad_econ_world::{
    host::{Books, Control, EconomyHost},
    tables::{actor, firm},
};

mod append;
mod layout;
mod prepare;
pub mod quotes;
mod success;

pub use append::{APPEND_RUN, BoundaryInput, BoundaryInputLaunch, gather_prepared_buyers};
pub use layout::{BuyerDemand, SearchColumn};
pub use prepare::PreparationRound;
use quotes::QuoteSource;
pub use success::{assemble_successes, mark_order};

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum StatusReset {
    Full,
    Active,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum SearchStage {
    Propose,
    IndexQuotes,
    MaskQuotes,
    Prepare(PreparationRound),
    Compact,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub struct SearchProgram {
    pub stage: SearchStage,
    pub quotes: QuoteSource,
    pub reserves: ConsumerReserves,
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
            SearchStage::Propose => self.run(host, tiling, propose_orders),
            SearchStage::IndexQuotes => self.run(host, tiling, quotes::index_shop_quotes),
            SearchStage::MaskQuotes => self.run(host, tiling, quotes::mask_shop_quotes),
            SearchStage::Prepare(_) => self.run(host, tiling, prepare::prepare_buyers),
            SearchStage::Compact => self.run(host, tiling, compact_matched_orders),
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
struct MarketSearch {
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

    fn settle_buyer(&mut self, actor: u32, peer: u32) {
        let mut economy = EconomyView::new(&self.state, &self.actors, &self.config);
        clearing::buyer_settlement(
            &mut self.tables,
            &mut economy,
            &mut self.proposals,
            &mut self.control,
            &self.parameters,
            actor,
            peer,
            comptime!(Posting::CheckActor),
        )
        .store(
            &mut self.scratch,
            scratch_slot(ScratchRegion::Statuses, self.parameters.count, actor),
        );
    }
}

#[system(threads)]
#[access(reads(
    Actor::baking_remainder,
    Actor::basic_output_ticks,
    Firm::brokerage,
    Actor::business_opening_cash,
    Actor::cartage_payable,
    Actor::cash,
    Actor::delivery_escrow,
    Actor::due,
    Actor::eligible_workers,
    Actor::employed,
    Actor::employer,
    Actor::enterprise_model,
    Actor::enterprise_status,
    Actor::equipment_condition,
    Actor::food_need,
    Actor::food_price,
    Actor::grain_quote,
    Actor::grain_reserve,
    Actor::grain_sales,
    Actor::gross_income,
    Actor::home_time,
    Actor::inventory,
    Actor::job,
    Actor::job_days_remaining,
    Actor::labor_minutes,
    Actor::land_plots,
    Actor::living_members,
    Actor::output_ticks,
    Actor::pipeline,
    Actor::plan,
    Actor::price,
    Actor::rent_arrears,
    Actor::replacement_cost,
    Firm::retail_cost,
    Firm::retail_demand,
    Actor::retail_open,
    Firm::retail_quote,
    Actor::safety_provision,
    Actor::sales,
    Actor::slots,
    Actor::stock_coverage,
    Actor::time,
    Actor::wage
))]
fn propose_orders(books: Books, control: Control, input: Config<SearchInput>, members: Members) {
    let mut search = MarketSearch::open(books, control, input.value);
    let actor = members.item;
    let actors = search.config.actors;
    if search.running() && actor < actors {
        if actor == 0 {
            search.control[SEARCHES_WORD] = actors;
        }
        let economy = EconomyView::new(&search.state, &search.actors, &search.config);
        let proposal = match comptime!(search.parameters.market) {
            MarketFlag::Labor => employment::retained_job(&economy, &mut search.control, actor),
            _ => MarketProposal::payroll(&economy, actor),
        };
        proposal.store(&mut search.proposals, actor);
        KernelEventStatus::new(comptime!(EventStatus::Inactive)).store(
            &mut search.scratch,
            scratch_slot(ScratchRegion::Statuses, actors, actor),
        );
        ColumnsMut::<SearchColumn>::new(&search.searches, actors).set(
            SearchColumn::Jobs,
            actor,
            actor,
        );
        mark_order(
            actors,
            &search.searches,
            &mut search.successes,
            &search.parameters,
            actor,
            u32::cast_from(proposal.peer != NO_ACTOR),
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
    let faults = KernelFaults::load(&search.control);
    if search.running() && faults.is_empty() {
        let order = success::compact(
            &search.proposals,
            &search.searches,
            &search.successes,
            &mut search.scratch,
            &mut search.control,
            &search.parameters,
            members.item,
        );
        if comptime!(matches!(
            search.parameters.market,
            MarketFlag::Consumer(_) | MarketFlag::Household
        )) && order.peer != NO_ACTOR
        {
            search.settle_buyer(order.actor, order.peer);
        }
    }
}
