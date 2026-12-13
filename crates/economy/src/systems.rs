use bad_econ_world::tables::Firm;
use super::*;
use crate::market::search::quotes::{SEARCH_PLANE, SearchLanes};
use bad_econ_compute::system::{AsBufferArg, Tiling};
use bad_econ_core::{system, system::Config};
use bad_econ_world::tables::Actor;
use bad_econ_world::{
    buffers::DeviceEconomy,
    host::{Books, Control, EconomyHost},
    tables::{actor, firm},
};
use burn_wgpu::CubeTensor;

#[derive(CubeType, CubeLaunch)]
pub struct MarketInput {
    pub tables: MarketTables,
    pub spatial: Words,
    pub proposals: Words,
    pub bundles: Words,
    pub parameters: EconomyParameters,
}

#[derive(CubeType, CubeLaunch)]
pub struct RangeInput {
    pub spatial: Words,
    pub bundles: Words,
    pub parameters: EconomyParameters,
    #[cube(comptime)]
    pub table: orders::RangeTable,
}

#[cube]
fn current(books: &mut Books, parameters: &mut EconomyParameters) {
    parameters.refresh(&mut books.config);
}

#[cube]
fn ranges_open(control: &[u32], #[comptime] table: orders::RangeTable) -> bool {
    market::is_open(control)
        && match comptime!(table) {
            orders::RangeTable::Orders => KernelFaults::load(control).is_empty(),
            orders::RangeTable::Suppliers | orders::RangeTable::Queue => true,
        }
}

#[system(threads)]
fn count_order_ranges(
    mut books: Books,
    control: Control,
    mut input: Config<RangeInput>,
    members: Members,
) {
    current(&mut books, &mut input.value.parameters);
    if ranges_open(&control.words, comptime!(input.value.table)) {
        orders::OrderRanges::new(&mut input.value.bundles, &input.value.parameters).count_ranges(
            &control.words,
            &input.value.spatial,
            &books.config,
            members.item,
            comptime!(input.value.table),
            &members,
        );
    }
}

#[system(threads)]
fn scan_order_ranges(
    mut books: Books,
    mut control: Control,
    mut input: Config<RangeInput>,
    members: Members,
) {
    current(&mut books, &mut input.value.parameters);
    if ranges_open(&control.words, comptime!(input.value.table)) {
        orders::OrderRanges::new(&mut input.value.bundles, &input.value.parameters).scan_ranges(
            &mut control.words,
            &input.value.spatial,
            &books.config,
            comptime!(input.value.table),
            &members,
        );
    }
}

#[system(threads)]
fn fill_order_ranges(
    mut books: Books,
    control: Control,
    mut input: Config<RangeInput>,
    members: Members,
) {
    current(&mut books, &mut input.value.parameters);
    if ranges_open(&control.words, comptime!(input.value.table)) {
        orders::OrderRanges::new(&mut input.value.bundles, &input.value.parameters).fill_ranges(
            &control.words,
            &input.value.spatial,
            &books.config,
            members.item,
            comptime!(input.value.table),
            &members,
        );
    }
}

#[system(threads)]
fn join_order_ranges(
    mut books: Books,
    mut control: Control,
    mut input: Config<RangeInput>,
    members: Members,
) {
    current(&mut books, &mut input.value.parameters);
    if ranges_open(&control.words, comptime!(input.value.table)) {
        orders::OrderRanges::new(&mut input.value.bundles, &input.value.parameters).join_ranges(
            &mut control.words,
            &input.value.spatial,
            &books.config,
            members.item,
            comptime!(input.value.table),
            &members,
        );
    }
}

#[system(threads)]
#[access(
    reads(
        Actor::enterprise_model,
        Actor::grain_quote,
        Actor::grain_sales,
        Actor::inventory,
        Actor::pipeline,
        Actor::price,
        Actor::replacement_cost,
        Firm::retail_cost,
        Firm::retail_quote,
        Actor::sales
    ),
    writes(
        Actor::business_revenue,
        Actor::primary_retail_unfilled,
        Firm::prior_sales,
        Firm::prior_unfilled,
        Firm::replacement_expense,
        Firm::retail_orders,
        Firm::retail_sold
    )
)]
fn record_retail_orders(
    mut books: Books,
    mut control: Control,
    mut input: Config<MarketInput>,
    members: Members,
) {
    current(&mut books, &mut input.value.parameters);
    let mut economy = EconomyView::of(&books);
    market::distribution::record(
        &mut economy,
        &mut control.words,
        input.value.parameters.traded_good(),
        members.item + books.config.first_firm,
    );
}

#[derive(CubeType, Clone, Copy)]
struct QuoteSlot {
    buyer: u32,
    input: u32,
}

#[cube]
impl QuoteSlot {
    fn new(config: &EconomyConfig, quote: u32) -> QuoteSlot {
        QuoteSlot {
            buyer: config.first_firm + quote / comptime!(pricing::REPLACEMENT_QUOTES as u32),
            input: quote % comptime!(pricing::REPLACEMENT_QUOTES as u32),
        }
    }
}

#[system(threads)]
#[access(reads(
    Actor::basic_labor_minutes,
    Actor::basic_output_ticks,
    Firm::brokerage,
    Actor::cartage_payable,
    Actor::delivery_escrow,
    Actor::enterprise_model,
    Actor::enterprise_status,
    Actor::farm_hectares,
    Actor::first_input,
    Actor::first_input_cost,
    Actor::food_need,
    Actor::goods_transit,
    Actor::grain_quote,
    Actor::grain_reserve,
    Actor::grain_sales,
    Actor::input_ticks,
    Actor::inventory,
    Actor::labor_minutes,
    Actor::living_members,
    Actor::occupied_plots,
    Actor::output_ticks,
    Actor::pipeline,
    Actor::price,
    Actor::replacement_cost,
    Firm::retail_cost,
    Firm::retail_demand,
    Actor::retail_open,
    Firm::retail_quote,
    Actor::sales,
    Actor::second_input,
    Actor::second_input_cost,
    Actor::stock_coverage,
    Actor::unfilled,
    Actor::wage
))]
fn quote_inputs_by_plane(
    mut books: Books,
    mut control: Control,
    mut input: Config<MarketInput>,
    members: Members,
) {
    current(&mut books, &mut input.value.parameters);
    let quote = members.item / comptime!(SEARCH_PLANE);
    let slot = QuoteSlot::new(&books.config, quote);
    if slot.buyer < books.config.actors {
        let economy = EconomyView::of(&books);
        let price = pricing::ReplacementMarket::new(
            &input.value.spatial,
            input.value.parameters.day,
            comptime!(SearchLanes::Plane),
        )
        .replacement(
            &input.value.tables,
            &mut control.words,
            &economy,
            slot.buyer,
            slot.input,
        );
        if UNIT_POS_PLANE == 0 {
            input.value.proposals.set(quote, price);
        }
    }
}

#[system(threads)]
#[access(reads(
    Actor::basic_labor_minutes,
    Actor::basic_output_ticks,
    Actor::cartage_payable,
    Actor::delivery_escrow,
    Actor::enterprise_model,
    Actor::enterprise_status,
    Actor::farm_hectares,
    Actor::first_input,
    Actor::first_input_cost,
    Actor::food_need,
    Actor::goods_transit,
    Actor::grain_quote,
    Actor::grain_reserve,
    Actor::grain_sales,
    Actor::input_ticks,
    Actor::inventory,
    Actor::labor_minutes,
    Actor::living_members,
    Actor::occupied_plots,
    Actor::output_ticks,
    Actor::pipeline,
    Actor::price,
    Actor::replacement_cost,
    Firm::retail_cost,
    Firm::retail_demand,
    Actor::retail_open,
    Firm::retail_quote,
    Actor::sales,
    Actor::second_input,
    Actor::second_input_cost,
    Actor::stock_coverage,
    Actor::unfilled,
    Actor::wage
))]
fn quote_inputs(
    mut books: Books,
    mut control: Control,
    mut input: Config<MarketInput>,
    members: Members,
) {
    current(&mut books, &mut input.value.parameters);
    let slot = QuoteSlot::new(&books.config, members.item);
    if slot.buyer < books.config.actors {
        let economy = EconomyView::of(&books);
        let price = pricing::ReplacementMarket::new(
            &input.value.spatial,
            input.value.parameters.day,
            comptime!(SearchLanes::Single),
        )
        .replacement(
            &input.value.tables,
            &mut control.words,
            &economy,
            slot.buyer,
            slot.input,
        );
        input.value.proposals.set(members.item, price);
    }
}

#[system(threads)]
#[access(writes(
    Actor::first_input_cost,
    Actor::replacement_cost,
    Actor::second_input_cost
))]
fn apply_input_quotes(mut books: Books, mut input: Config<MarketInput>, members: Members) {
    current(&mut books, &mut input.value.parameters);
    let slot = QuoteSlot::new(&books.config, members.item);
    if slot.buyer < books.config.actors {
        let quote = input.value.proposals.get(members.item);
        if quote > 0 {
            let mut economy = EconomyView::of(&books);
            economy
                .ledger
                .set_number_at(pricing::replacement_field(&books.config, slot.input), slot.buyer, quote);
        }
    }
}

#[cube]
fn propose_orders(
    books: &mut Books,
    control: &mut Control,
    input: &mut MarketInput,
    members: &Members,
    #[comptime] round: employment::LaborRound,
) {
    current(books, &mut input.parameters);
    if market::is_open(&control.words) {
        let id = members.item;
        let count = input.parameters.count;
        let actor = (id + input.parameters.settlement_rotation) % max(count, 1);
        let mut economy = EconomyView::of(&*books);
        let peer = proposals::propose(
            &mut input.tables,
            &mut economy,
            &input.spatial,
            &mut input.proposals,
            &mut control.words,
            &input.parameters,
            select(id < count, actor, books.config.actors),
            round,
        );
        orders::compact_proposal(peer, &mut input.bundles, &input.parameters, id, members);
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
fn propose_market_orders(
    mut books: Books,
    mut control: Control,
    mut input: Config<MarketInput>,
    members: Members,
) {
    propose_orders(
        &mut books,
        &mut control,
        &mut input.value,
        &members,
        comptime!(employment::LaborRound::Vacancies),
    );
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
    Actor::eligible_workers,
    Actor::employed,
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
fn propose_retained_jobs(
    mut books: Books,
    mut control: Control,
    mut input: Config<MarketInput>,
    members: Members,
) {
    propose_orders(
        &mut books,
        &mut control,
        &mut input.value,
        &members,
        comptime!(employment::LaborRound::Retained),
    );
}

#[system(threads)]
fn compact_orders(
    mut books: Books,
    mut control: Control,
    mut input: Config<MarketInput>,
    members: Members,
) {
    current(&mut books, &mut input.value.parameters);
    if market::is_open(&control.words) && KernelFaults::load(&control.words).is_empty() {
        orders::compact_fill(
            &mut input.value.proposals,
            &mut input.value.bundles,
            &mut control.words,
            &input.value.parameters,
            members.item,
            &members,
        );
    }
}

#[system(threads)]
fn clear_feedback(mut control: Control, members: Members) {
    if members.item < control.words.len() as u32 {
        control.words[members.item as usize] = 0;
    }
}

#[system(threads)]
#[access(writes(Actor::unfilled))]
fn apply_feedback(books: Books, control: Control, members: Members) {
    let mut economy = EconomyView::of(&books);
    feedback::apply_feedback(&mut economy.ledger, &control.words, members.item);
}

#[system(threads)]
#[access(reads(
    Actor::basic_output_ticks,
    Firm::brokerage,
    Actor::enterprise_model,
    Actor::enterprise_status,
    Actor::food_need,
    Actor::grain_quote,
    Actor::grain_reserve,
    Actor::inventory,
    Actor::labor_minutes,
    Actor::living_members,
    Actor::output_ticks,
    Actor::pipeline,
    Actor::replacement_cost,
    Firm::retail_cost,
    Firm::retail_demand,
    Actor::retail_open,
    Firm::retail_quote,
    Actor::sales,
    Actor::slots,
    Actor::stock_coverage,
    Actor::wage
))]
fn count_market_sellers(
    mut books: Books,
    control: Control,
    mut input: Config<MarketInput>,
    members: Members,
) {
    current(&mut books, &mut input.value.parameters);
    if market::is_open(&control.words) {
        let economy = EconomyView::of(&books);
        indexing::index_count(
            &mut input.value.tables,
            &economy,
            &mut input.value.spatial,
            &mut input.value.bundles,
            &input.value.parameters,
            members.item,
            &members,
        );
    }
}

#[cube]
fn settle_grouped(
    books: &mut Books,
    control: &mut Control,
    input: &mut MarketInput,
    members: &Members,
    #[comptime] stage: EconomyStage,
) {
    current(books, &mut input.parameters);
    let mut economy = EconomyView::of(&*books);
    let mut orders =
        groups::GroupedOrders::new(&mut input.proposals, &mut input.bundles, &input.parameters);
    orders.dispatch(
        &mut control.words,
        &mut input.tables,
        &mut economy,
        stage,
        members.item,
        members,
    );
}

#[system(threads)]
#[access(
    reads(
        Actor::basic_output_ticks,
        Firm::brokerage,
        Actor::enterprise_model,
        Actor::enterprise_status,
        Actor::first_input,
        Actor::food_need,
        Actor::grain_quote,
        Actor::grain_reserve,
        Actor::labor_minutes,
        Actor::output_ticks,
        Actor::price,
        Firm::retail_demand,
        Actor::retail_open,
        Firm::retail_quote,
        Actor::second_input,
        Actor::stock_coverage,
        Actor::wage
    ),
    writes(
        Actor::awaiting_cartage,
        Actor::cartage_payable,
        Actor::cash,
        Actor::delivery_escrow,
        Actor::first_input_cost,
        Actor::food_price,
        Actor::goods_transit,
        Actor::grain_sales,
        Actor::inventory,
        Actor::pipeline,
        Actor::purchased,
        Actor::replacement_cost,
        Firm::retail_cost,
        Actor::retail_sold_final,
        Actor::road_freight,
        Actor::sales,
        Actor::second_input_cost,
        Actor::shipments,
        Actor::transit
    )
)]
fn settle_input_tile(
    mut books: Books,
    mut control: Control,
    mut input: Config<MarketInput>,
    members: Members,
) {
    settle_grouped(
        &mut books,
        &mut control,
        &mut input.value,
        &members,
        comptime!(EconomyStage::SettleInputTile),
    );
}

#[system(threads)]
#[access(
    reads(
        Actor::basic_output_ticks,
        Firm::brokerage,
        Actor::enterprise_model,
        Actor::enterprise_status,
        Actor::first_input,
        Actor::food_need,
        Actor::grain_quote,
        Actor::grain_reserve,
        Actor::input_ticks,
        Actor::labor_minutes,
        Actor::output_ticks,
        Actor::price,
        Actor::replacement_cost,
        Firm::retail_cost,
        Firm::retail_demand,
        Actor::retail_open,
        Firm::retail_quote,
        Actor::second_input,
        Actor::stock_coverage,
        Actor::wage
    ),
    writes(
        Actor::cash,
        Actor::charge_treasury,
        Actor::due,
        Actor::employer,
        Actor::escrow,
        Actor::goods_used,
        Actor::grain_sales,
        Actor::gross_income,
        Actor::inventory,
        Actor::payroll_reserve,
        Actor::pipeline,
        Actor::retail_sold_final,
        Actor::sales,
        Actor::slots,
        Actor::tax_treasury,
        Actor::used
    )
)]
fn settle_order_groups(
    mut books: Books,
    mut control: Control,
    mut input: Config<MarketInput>,
    members: Members,
) {
    if market::is_open(&control.words) {
        settle_grouped(
            &mut books,
            &mut control,
            &mut input.value,
            &members,
            comptime!(EconomyStage::GroupExecute),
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
    Actor::replacement_cost,
    Firm::retail_cost,
    Firm::retail_demand,
    Actor::retail_open,
    Firm::retail_quote,
    Actor::retail_sold_final,
    Actor::sales,
    Actor::stock_coverage,
    Actor::wage
))]
fn fill_order_remainders(
    mut books: Books,
    mut control: Control,
    mut input: Config<MarketInput>,
    members: Members,
) {
    if market::is_open(&control.words) {
        settle_grouped(
            &mut books,
            &mut control,
            &mut input.value,
            &members,
            comptime!(EconomyStage::GroupRemainder),
        );
    }
}

#[cube]
fn post_actor(
    books: &Books,
    control: &mut Control,
    input: &mut MarketInput,
    members: &Members,
    #[comptime] posting: Posting,
) {
    let mut economy = EconomyView::of(books);
    actor_settlement(
        &mut input.tables,
        &mut economy,
        &mut input.proposals,
        &mut input.bundles,
        &mut control.words,
        &input.parameters,
        members.item,
        posting,
    );
}

#[cube]
fn reject_unfilled(control: &Control, input: &mut MarketInput, id: u32) {
    if id < orders::active(&control.words) {
        let count = input.parameters.count;
        let sorted = input.parameters.sort_source;
        let peer = WordWindow::at(&input.bundles, sorted).get(id);
        if id
            >= input
                .bundles
                .get(scratch_slot(ScratchRegion::FillCursors, count, peer))
        {
            let actor = WordWindow::at(&input.bundles, sorted).get(count + id);
            let slot = scratch_slot(ScratchRegion::Statuses, count, actor);
            let prior = KernelEventStatus::load(&input.bundles, slot);
            let mut status = KernelEventStatus::new(comptime!(EventStatus::Rejected));
            if prior.contains(comptime!(EventStatus::Faulted)) {
                status.set(comptime!(EventStatus::Faulted));
            }
            status.store(&mut input.bundles, slot);
            input.proposals.set(
                actor * comptime!(ProposalLayout::WORDS as u32)
                    + comptime!(ProposalLayout::QUANTITY_HIGH as u32),
                0,
            );
        }
    }
}

#[system(threads)]
#[access(
    reads(
        Actor::awaiting_cartage,
        Actor::basic_output_ticks,
        Firm::brokerage,
        Actor::cartage_payable,
        Actor::delivery_escrow,
        Actor::enterprise_model,
        Actor::enterprise_status,
        Actor::first_input,
        Actor::food_need,
        Actor::goods_transit,
        Actor::grain_quote,
        Actor::grain_reserve,
        Actor::grain_sales,
        Actor::input_ticks,
        Actor::labor_minutes,
        Actor::output_ticks,
        Actor::price,
        Actor::replacement_cost,
        Firm::retail_cost,
        Firm::retail_demand,
        Actor::retail_open,
        Firm::retail_quote,
        Actor::road_freight,
        Actor::second_input,
        Actor::second_input_cost,
        Actor::shipments,
        Actor::stock_coverage,
        Actor::transit
    ),
    writes(
        Actor::cash,
        Actor::due,
        Actor::employed,
        Actor::employer,
        Actor::escrow,
        Actor::first_input_cost,
        Actor::goods_used,
        Actor::hours,
        Actor::inventory,
        Actor::pipeline,
        Actor::purchased,
        Actor::sales,
        Actor::slots,
        Actor::time,
        Actor::used,
        Actor::wage
    )
)]
fn check_actor_orders(
    mut books: Books,
    mut control: Control,
    mut input: Config<MarketInput>,
    members: Members,
) {
    current(&mut books, &mut input.value.parameters);
    if market::is_open(&control.words) {
        post_actor(
            &books,
            &mut control,
            &mut input.value,
            &members,
            comptime!(Posting::CheckActor),
        );
    }
}

#[system(threads)]
#[access(
    reads(
        Actor::basic_output_ticks,
        Firm::brokerage,
        Actor::enterprise_model,
        Actor::enterprise_status,
        Actor::first_input,
        Actor::food_need,
        Actor::grain_quote,
        Actor::grain_reserve,
        Actor::grain_sales,
        Actor::input_ticks,
        Actor::labor_minutes,
        Actor::output_ticks,
        Actor::price,
        Firm::retail_demand,
        Actor::retail_open,
        Firm::retail_quote,
        Actor::second_input,
        Actor::stock_coverage
    ),
    writes(
        Actor::awaiting_cartage,
        Actor::cartage_payable,
        Actor::cash,
        Actor::delivery_escrow,
        Actor::due,
        Actor::employed,
        Actor::employer,
        Actor::escrow,
        Actor::first_input_cost,
        Actor::food_price,
        Actor::goods_transit,
        Actor::goods_used,
        Actor::hours,
        Actor::inventory,
        Actor::pipeline,
        Actor::purchased,
        Actor::replacement_cost,
        Firm::retail_cost,
        Actor::road_freight,
        Actor::sales,
        Actor::second_input_cost,
        Actor::shipments,
        Actor::slots,
        Actor::time,
        Actor::transit,
        Actor::used,
        Actor::wage
    )
)]
fn post_actor_orders(
    mut books: Books,
    mut control: Control,
    mut input: Config<MarketInput>,
    members: Members,
) {
    current(&mut books, &mut input.value.parameters);
    if market::is_open(&control.words) {
        post_actor(
            &books,
            &mut control,
            &mut input.value,
            &members,
            comptime!(Posting::ApplyActor),
        );
    }
}

#[system(threads)]
#[access(
    reads(
        Actor::basic_output_ticks,
        Actor::cartage_payable,
        Actor::enterprise_model,
        Actor::enterprise_status,
        Actor::first_input,
        Actor::food_need,
        Actor::grain_quote,
        Actor::grain_reserve,
        Actor::grain_sales,
        Actor::input_ticks,
        Actor::labor_minutes,
        Actor::output_ticks,
        Actor::price,
        Firm::retail_demand,
        Actor::retail_open,
        Firm::retail_quote,
        Actor::sales,
        Actor::second_input,
        Actor::stock_coverage
    ),
    writes(
        Actor::awaiting_cartage,
        Actor::cash,
        Actor::delivery_escrow,
        Actor::due,
        Actor::employed,
        Actor::employer,
        Actor::escrow,
        Actor::first_input_cost,
        Actor::food_price,
        Actor::goods_transit,
        Actor::goods_used,
        Actor::hours,
        Actor::inventory,
        Actor::pipeline,
        Actor::purchased,
        Actor::replacement_cost,
        Firm::retail_cost,
        Actor::road_freight,
        Actor::second_input_cost,
        Actor::shipments,
        Actor::slots,
        Actor::time,
        Actor::transit,
        Actor::used,
        Actor::wage
    )
)]
fn post_fixed_wages(
    mut books: Books,
    mut control: Control,
    mut input: Config<MarketInput>,
    members: Members,
) {
    current(&mut books, &mut input.value.parameters);
    if market::is_open(&control.words) {
        reject_unfilled(&control, &mut input.value, members.item);
        post_actor(
            &books,
            &mut control,
            &mut input.value,
            &members,
            comptime!(Posting::ApplyActor),
        );
    }
}

#[system(threads)]
#[access(every(Actor, Firm))]
fn inspect_actor(books: Books, mut input: Config<MarketInput>, members: Members) {
    let economy = EconomyView::of(&books);
    economy.ledger.inspect(
        &mut input.value.proposals,
        &input.value.parameters,
        members.item,
    );
}

pub struct EconomyBuffers<'a> {
    pub economy: DeviceEconomy<'a>,
    pub spatial: &'a CubeTensor,
    pub proposals: &'a CubeTensor,
    pub events: &'a CubeTensor,
    pub control: &'a CubeTensor,
}

impl<'a> EconomyBuffers<'a> {
    pub fn hosted(&self, parameters: &EconomyParameters) -> EconomyHost<'a> {
        self.economy.hosted(self.control, parameters.day)
    }

    pub fn start(&self, start: crate::market::MarketStart, parameters: &EconomyParameters) {
        start.launch(&self.hosted(parameters), self.events, parameters);
    }

    fn input(&self, parameters: &EconomyParameters) -> MarketInputLaunch {
        MarketInputLaunch {
            tables: self.economy.config.tables(),
            spatial: self.spatial.buffer_arg(),
            proposals: self.proposals.buffer_arg(),
            bundles: self.events.buffer_arg(),
            parameters: parameters.launch(),
        }
    }

    fn ranges(
        &self,
        host: &EconomyHost<'_>,
        stage: EconomyStage,
        tiling: Tiling,
        parameters: &EconomyParameters,
        table: orders::RangeTable,
    ) {
        use EconomyStage::*;
        let input = RangeInputLaunch {
            spatial: self.spatial.buffer_arg(),
            bundles: self.events.buffer_arg(),
            parameters: parameters.launch(),
            table,
        };
        match stage {
            ScanSupplierRanges | ScanOrderRanges | ScanQueueRanges => {
                host.supply::<_, RangeInput>(scan_order_ranges, tiling, input)
            }
            SupplierRangesFill | GroupRangesFill | QueueRangesFill => {
                host.supply::<_, RangeInput>(fill_order_ranges, tiling, input)
            }
            SupplierRangesJoin | GroupRangesJoin | QueueRangesJoin => {
                host.supply::<_, RangeInput>(join_order_ranges, tiling, input)
            }
            _ => host.supply::<_, RangeInput>(count_order_ranges, tiling, input),
        }
    }

    pub fn launch(&self, stage: EconomyStage, tiling: Tiling, parameters: &EconomyParameters) {
        use EconomyStage::*;
        let host = self.hosted(parameters);
        let input = || self.input(parameters);
        match stage {
            SupplierRanges | ScanSupplierRanges | SupplierRangesFill | SupplierRangesJoin => self
                .ranges(
                    &host,
                    stage,
                    tiling,
                    parameters,
                    orders::RangeTable::Suppliers,
                ),
            GroupRanges | ScanOrderRanges | GroupRangesFill | GroupRangesJoin => {
                self.ranges(&host, stage, tiling, parameters, orders::RangeTable::Orders)
            }
            QueueRanges | ScanQueueRanges | QueueRangesFill | QueueRangesJoin => {
                self.ranges(&host, stage, tiling, parameters, orders::RangeTable::Queue)
            }
            RetailOrders => host.supply::<_, MarketInput>(record_retail_orders, tiling, input()),
            InputQuotePlanes => {
                host.supply::<_, MarketInput>(quote_inputs_by_plane, tiling, input())
            }
            InputQuotes => host.supply::<_, MarketInput>(quote_inputs, tiling, input()),
            ApplyInputQuotes => host.supply::<_, MarketInput>(apply_input_quotes, tiling, input()),
            ProposeCompact => host.supply::<_, MarketInput>(propose_market_orders, tiling, input()),
            ProposeRetainedCompact => {
                host.supply::<_, MarketInput>(propose_retained_jobs, tiling, input())
            }
            GroupCompactFill => host.supply::<_, MarketInput>(compact_orders, tiling, input()),
            ClearFeedback => host.run_tiled(clear_feedback, tiling),
            ApplyFeedback => host.run_tiled(apply_feedback, tiling),
            IndexCount => host.supply::<_, MarketInput>(count_market_sellers, tiling, input()),
            SettleInputTile => host.supply::<_, MarketInput>(settle_input_tile, tiling, input()),
            GroupExecute => host.supply::<_, MarketInput>(settle_order_groups, tiling, input()),
            GroupRemainder => host.supply::<_, MarketInput>(fill_order_remainders, tiling, input()),
            GroupPrepare => host.supply::<_, MarketInput>(check_actor_orders, tiling, input()),
            GroupFinalize => host.supply::<_, MarketInput>(post_actor_orders, tiling, input()),
            FinalizeFixedWages => host.supply::<_, MarketInput>(post_fixed_wages, tiling, input()),
            Inspect => host.supply::<_, MarketInput>(inspect_actor, tiling, input()),
        }
    }

    pub(crate) fn run(&self, stage: EconomyStage, count: usize, parameters: &EconomyParameters) {
        self.launch(
            stage,
            Tiling::whole(ITEMS, count, self.economy.device.workgroup()),
            parameters,
        );
    }
}
