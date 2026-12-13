use super::*;
use crate::flags;

#[derive(CubeType)]
pub struct BreadCheckout<'a> {
    state: Words,
    actors: ActorTable,
    config: &'a EconomyConfig,
    tables: MarketTables,
    proposals: Words,
    scratch: Words,
    control: Box<[u32]>,
    parameters: &'a EconomyParameters,
}

#[cube]
impl<'a> BreadCheckout<'a> {
    pub(crate) fn new(input: &'a MarketSearch) -> Self {
        BreadCheckout::<'a> {
            state: input.state.clone(),
            actors: input.actors.clone(),
            config: &input.config,
            tables: input.tables.clone(),
            proposals: input.proposals.clone(),
            scratch: input.scratch.clone(),
            control: input.control.clone(),
            parameters: &input.parameters,
        }
    }

    pub(super) fn fill(&mut self, members: &Members) {
        let group = members.group;
        let groups = self.control[flags::RANGE_SLOTS_WORD];
        let count = self.config.actors;
        if group < groups {
            let start = Columns::<ScratchRegion>::new(&self.scratch, count)
                .get(ScratchRegion::RangeStarts, group);
            let mut completed = 0u32;
            if start < count {
                completed = self.fill_range(group, start, members);
            }
            if members.unit == 0 {
                settlement::batch::record_evidence(&mut self.scratch, count, group, completed);
            }
        }
    }

    fn fill_range(&mut self, group: u32, start: u32, members: &Members) -> u32 {
        let count = self.config.actors;
        let length = Columns::<ScratchRegion>::new(&self.scratch, count)
            .get(ScratchRegion::RangeLengths, group);
        let seller = self
            .scratch
            .get(SortedOrders::new(self.parameters.sort_source, count).peer(start));
        let mut shop = PeerBalances::new(
            &self.tables,
            &mut EconomyView::new(&self.state, &self.actors, self.config),
            self.parameters,
            seller,
        );
        let mut completed = 0u32;
        if shop.checkout_batch_fits() {
            let opening = shop.available_stock().extract(LOW_WORD);
            let fill = self.dispense(start, start + length, opening, members);
            if members.unit == 0 {
                self.close_fill(&mut shop, seller, opening, &fill);
                completed = length;
            }
        } else if members.unit == 0 {
            completed =
                groups::GroupedOrders::new(&mut self.proposals, &mut self.scratch, self.parameters)
                    .execute_job(
                        &mut self.tables,
                        &mut self.control,
                        &mut EconomyView::new(&self.state, &self.actors, self.config),
                        group,
                    );
        }
        completed
    }

    fn dispense(&mut self, start: u32, end: u32, opening: u32, members: &Members) -> CheckoutFill {
        let count = self.config.actors;
        let source = self.parameters.sort_source;
        let mut fill = CheckoutFill {
            remaining: opening,
            cursor: start,
        };
        while fill.cursor < end && fill.remaining > 0 {
            let slot = fill.cursor + members.unit;
            let mut buyer = 0u32;
            let mut requested = 0u32;
            let mut allowed = 0u32;
            if slot < end {
                buyer = self
                    .scratch
                    .get(SortedOrders::new(source, count).buyer(slot));
                let quantity = proposal_quantity(&self.proposals, buyer);
                requested = min(fill.remaining, quantity.extract(LOW_WORD));
                if quantity.extract(HIGH_WORD) != 0 {
                    requested = fill.remaining;
                }
                let status = KernelEventStatus::load(
                    &self.scratch,
                    scratch_slot(ScratchRegion::Statuses, count, buyer),
                );
                allowed = select(
                    status.contains(comptime!(EventStatus::Accepted)),
                    requested,
                    0,
                );
            }
            let prefix = plane_inclusive_sum(allowed);
            let before = prefix - allowed;
            let visited = before < fill.remaining && slot < end;
            if visited {
                set_proposal_quantity(
                    &mut self.proposals,
                    buyer,
                    ticks(min(requested, fill.remaining - before), 0u32),
                );
            }
            let processed = plane_ballot(visited).extract(0usize).count_ones();
            fill.remaining -= min(fill.remaining, plane_max(prefix));
            fill.cursor += processed;
        }
        fill
    }

    fn close_fill(
        &mut self,
        shop: &mut PeerBalances,
        seller: u32,
        opening: u32,
        fill: &CheckoutFill,
    ) {
        let sold = opening - fill.remaining;
        if sold > 0 {
            shop.sell_bread(sold);
            shop.store(
                &mut EconomyView::new(&self.state, &self.actors, self.config),
                self.parameters,
                seller,
            );
            self.control[flags::BREAD_FILLED_WORD] = 1;
        }
        ColumnsMut::<ScratchRegion>::new(&self.scratch, self.config.actors).set(
            ScratchRegion::FillCursors,
            seller,
            fill.cursor,
        );
    }

    pub(super) fn post(&mut self, members: &Members) {
        let slot = members.item;
        if slot < self.control[CONSTRUCTED_EVENTS_WORD] {
            let mut economy = EconomyView::new(&self.state, &self.actors, self.config);
            groups::GroupedOrders::new(&mut self.proposals, &mut self.scratch, self.parameters)
                .dispatch(
                    &mut self.control,
                    &mut self.tables,
                    &mut economy,
                    comptime!(EconomyStage::GroupRemainder),
                    slot,
                    members,
                );
            clearing::actor_settlement(
                &mut self.tables,
                &mut economy,
                &mut self.proposals,
                &mut self.scratch,
                &mut self.control,
                self.parameters,
                slot,
                comptime!(Posting::ApplyActor),
            );
        }
    }
}

#[derive(CubeType)]
struct CheckoutFill {
    remaining: u32,
    cursor: u32,
}

#[system(raw)]
#[access(
    reads(
        Actor::basic_output_ticks,
        Firm::brokerage,
        Actor::enterprise_model,
        Actor::enterprise_status,
        Actor::food_need,
        Actor::grain_quote,
        Actor::grain_reserve,
        Actor::labor_minutes,
        Actor::output_ticks,
        Actor::price,
        Actor::replacement_cost,
        Firm::retail_cost,
        Firm::retail_demand,
        Actor::retail_open,
        Firm::retail_quote,
        Actor::stock_coverage,
        Actor::wage
    ),
    writes(
        Actor::cash,
        Actor::grain_sales,
        Actor::inventory,
        Actor::pipeline,
        Actor::retail_sold_final,
        Actor::sales
    )
)]
pub(super) fn fill_bread_orders(
    books: Books,
    control: Control,
    input: Config<SearchInput>,
    space: &Partitioning,
) {
    let search = MarketSearch::open(books, control, input.value);
    let active = search.control[flags::RANGE_SLOTS_WORD];
    for group in active_walk(space, active) {
        for unit in &group {
            let members = Members::of(space, &unit);
            if search.running() {
                BreadCheckout::new(&search).fill(&members);
            }
        }
    }
}

#[system(threads)]
#[access(
    reads(
        Actor::basic_output_ticks,
        Firm::brokerage,
        Actor::enterprise_model,
        Actor::enterprise_status,
        Actor::food_need,
        Actor::grain_quote,
        Actor::grain_reserve,
        Actor::grain_sales,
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
    ),
    writes(Actor::cash, Actor::food_price, Actor::inventory, Actor::purchased)
)]
pub(super) fn post_bread_orders(
    books: Books,
    control: Control,
    input: Config<SearchInput>,
    members: Members,
) {
    let mut search = MarketSearch::open(books, control, input.value);
    fold_range_evidence(&mut search, &members);
    if search.running() {
        BreadCheckout::new(&search).post(&members);
    }
}

#[cube]
fn fold_range_evidence(search: &mut MarketSearch, members: &Members) {
    if members.group == 0 {
        let jobs = orders::job_count(&search.control, flags::RANGE_SLOTS_WORD);
        settlement::batch::fold_evidence(
            &mut search.scratch,
            &mut search.control,
            search.parameters.count,
            jobs,
            members,
        );
    }
}
