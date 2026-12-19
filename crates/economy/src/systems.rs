use super::*;
use bad_econ_compute::system::{AsBufferArg, Tiling};
use bad_econ_core::{
    system,
    system::{Config, Group, RowId},
};
use bad_econ_world::{
    buffers::DeviceEconomy,
    host::{Books, Control, EconomyHost},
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
    pub bundles: Words,
    pub parameters: EconomyParameters,
}

#[cube]
fn ranges_open(control: &[u32]) -> bool {
    market::is_open(control) && KernelFaults::load(control).is_empty()
}

#[system(threads)]
fn count_order_ranges(
    books: Books,
    control: Control,
    mut input: Config<RangeInput>,
    members: Members,
) {
    let books = books.timed_by(&mut input.value.parameters);
    if ranges_open(&control.words) {
        orders::OrderRanges::new(&mut input.value.bundles, &input.value.parameters).count_ranges(
            &control.words,
            &books.config,
            members.item,
            &members,
        );
    }
}

#[system(threads)]
fn scan_order_ranges(
    books: Books,
    mut control: Control,
    mut input: Config<RangeInput>,
    members: Members,
) {
    books.timed_by(&mut input.value.parameters);
    if ranges_open(&control.words) {
        orders::OrderRanges::new(&mut input.value.bundles, &input.value.parameters)
            .scan_ranges(&mut control.words, &members);
    }
}

#[system(threads)]
fn fill_order_ranges(
    books: Books,
    control: Control,
    mut input: Config<RangeInput>,
    members: Members,
) {
    let books = books.timed_by(&mut input.value.parameters);
    if ranges_open(&control.words) {
        orders::OrderRanges::new(&mut input.value.bundles, &input.value.parameters).fill_ranges(
            &control.words,
            &books.config,
            members.item,
            &members,
        );
    }
}

#[system(threads)]
fn join_order_ranges(
    books: Books,
    mut control: Control,
    mut input: Config<RangeInput>,
    members: Members,
) {
    let books = books.timed_by(&mut input.value.parameters);
    if ranges_open(&control.words) {
        orders::OrderRanges::new(&mut input.value.bundles, &input.value.parameters).join_ranges(
            &mut control.words,
            &books.config,
            members.item,
            &members,
        );
    }
}

#[system(threads)]
fn record_retail_orders(
    mut books: Books,
    mut control: Control,
    mut input: Config<MarketInput>,
    members: Members,
) {
    let books = books.timed_by(&mut input.value.parameters);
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

#[system(threads, lanes = Search)]
pub(crate) fn quote_inputs(
    books: Books,
    mut control: Control,
    mut input: Config<MarketInput>,
    id: RowId,
    group: Group,
) {
    let books = books.timed_by(&mut input.value.parameters);
    let slot = QuoteSlot::new(&books.config, id.row);
    if slot.buyer < books.config.actors {
        let economy = EconomyView::of(&books);
        let speaks = group.leader();
        let price = pricing::ReplacementMarket::new(
            &input.value.spatial,
            input.value.parameters.day,
            group,
        )
        .replacement(
            &input.value.tables,
            &mut control.words,
            &economy,
            slot.buyer,
            slot.input,
        );
        if speaks {
            input.value.proposals.set(id.row, price);
        }
    }
}

#[system(threads)]
pub(crate) fn apply_input_quotes(
    mut books: Books,
    mut input: Config<MarketInput>,
    members: Members,
) {
    let books = books.timed_by(&mut input.value.parameters);
    let slot = QuoteSlot::new(&books.config, members.item);
    if slot.buyer < books.config.actors {
        let quote = input.value.proposals.get(members.item);
        if quote > 0 {
            let mut economy = EconomyView::of(&books);
            let field = pricing::replacement_field(&books.config, slot.input);
            economy.ledger.set_number_at(field, slot.buyer, quote);
        }
    }
}

#[system(threads)]
pub(crate) fn clear_feedback(mut control: Control, members: Members) {
    if members.item < control.words.len() as u32 {
        control.words[members.item as usize] = 0;
    }
}

#[system(threads)]
fn apply_feedback(mut books: Books, control: Control, members: Members) {
    let mut economy = EconomyView::of(&books);
    feedback::apply_feedback(&mut economy.ledger, &control.words, members.item);
}

#[system(threads)]
fn settle_order_groups(
    mut books: Books,
    mut control: Control,
    mut input: Config<MarketInput>,
    members: Members,
) {
    if market::is_open(&control.words) {
        let input = &mut input.value;
        let books = books.timed_by(&mut input.parameters);
        groups::GroupedOrders::new(&mut input.proposals, &mut input.bundles, &input.parameters)
            .execute_range(
                &mut control.words,
                &mut EconomyView::of(&books),
                members.item,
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
        &mut economy,
        &mut input.proposals,
        &mut input.bundles,
        &mut control.words,
        &input.parameters,
        members.item,
        posting,
    );
}

#[system(threads)]
fn check_actor_orders(
    mut books: Books,
    mut control: Control,
    mut input: Config<MarketInput>,
    members: Members,
) {
    let books = books.timed_by(&mut input.value.parameters);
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
fn post_actor_orders(
    mut books: Books,
    mut control: Control,
    mut input: Config<MarketInput>,
    members: Members,
) {
    let books = books.timed_by(&mut input.value.parameters);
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
pub(crate) fn inspect_actor(books: Books, mut input: Config<MarketInput>, members: Members) {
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

    pub fn launch(&self, stage: EconomyStage, tiling: Tiling, parameters: &EconomyParameters) {
        use EconomyStage::*;
        let host = self.hosted(parameters);
        let input = || self.input(parameters);
        let ranges = || RangeInputLaunch {
            bundles: self.events.buffer_arg(),
            parameters: parameters.launch(),
        };
        match stage {
            GroupRanges => host.dispatch(count_order_ranges, tiling, ranges()),
            ScanOrderRanges => host.dispatch(scan_order_ranges, tiling, ranges()),
            GroupRangesFill => host.dispatch(fill_order_ranges, tiling, ranges()),
            GroupRangesJoin => host.dispatch(join_order_ranges, tiling, ranges()),
            RetailOrders => host.dispatch(record_retail_orders, tiling, input()),
            InputQuotes => host.dispatch(quote_inputs, tiling, input()),
            ApplyInputQuotes => host.dispatch(apply_input_quotes, tiling, input()),
            ClearFeedback => host.run_tiled(clear_feedback, tiling),
            ApplyFeedback => host.run_tiled(apply_feedback, tiling),
            GroupExecute => host.dispatch(settle_order_groups, tiling, input()),
            GroupPrepare => host.dispatch(check_actor_orders, tiling, input()),
            GroupFinalize => host.dispatch(post_actor_orders, tiling, input()),
            Inspect => host.dispatch(inspect_actor, tiling, input()),
        }
    }

    pub(crate) fn run(&self, stage: EconomyStage, count: usize, parameters: &EconomyParameters) {
        self.launch(stage, Tiling::items(count), parameters);
    }
}
