use super::*;
use bad_econ_world::tables::firm;
use bad_econ_compute::storage::codes::code_word;
use bad_econ_compute::system::{Partitioning, active_walk};
use bad_econ_domain::codes::word_codes;
use workgroup::{TreeStorage, TreeStorageExpand};

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QuantityMode { Aggregate = 0 => AGGREGATE, Unavailable = 1 => UNAVAILABLE, Ordered = 2 }
}

#[derive(CubeType)]
struct QuantitySummary {
    total: Ticks,
    minimum: Ticks,
    ordered: u32,
}

#[derive(CubeType)]
struct QuantityTree {
    sums: workgroup::WideSumTree,
    minima: Shared<[u64]>,
}

#[cube]
impl TreeStorage for QuantityTree {
    fn merge(&mut self, destination: usize, source: usize) {
        self.sums.merge(destination, source);
        self.minima[destination] = min(self.minima[destination], self.minima[source]);
    }
}

#[cube]
fn summarize(quantity: Ticks, prior: &KernelEventStatus, members: &Members) -> QuantitySummary {
    let amount = native(quantity);
    let accepted = prior.contains(comptime!(EventStatus::Accepted));
    let flags = u32::cast_from(!accepted || prior.contains(comptime!(EventStatus::Faulted)));
    let minimum = select(accepted && amount > 0, amount, u64::MAX);
    let mut tree = QuantityTree {
        sums: workgroup::WideSumTree::new(amount, flags, members),
        minima: WorkgroupTree::lanes::<u64>(minimum, members),
    };
    WorkgroupTree::reduce::<QuantityTree>(&mut tree, members);
    let total = tree.sums.values[0usize];
    let minimum = tree.minima[0usize];
    let result = QuantitySummary {
        total: ticks(total as u32, (total >> 32) as u32),
        minimum: ticks(minimum as u32, (minimum >> 32) as u32),
        ordered: tree.sums.flags[0usize],
    };
    sync_cube();
    result
}

#[derive(CubeType)]
struct QuantityBalances {
    cash: Ticks,
    stock: Ticks,
    sales: Ticks,
    sales_field: LedgerField,
    final_sales: Ticks,
    final_field: LedgerField,
    reserve: Ticks,
    quote: u32,
}

#[cube]
impl QuantityBalances {
    fn new(tables: &MarketTables, economy: &mut EconomyView<'_>, peer: u32, good: u32) -> Self {
        let terms =
            eligibility::TradeFields::new(&economy.actors, economy.ledger.config, peer, good);
        let final_field = LedgerField::retail(
            economy.ledger.config,
            good,
            comptime!(bad_econ_domain::RetailAccount::SoldFinal),
        );
        QuantityBalances {
            cash: economy.ledger.value(Field::Cash, peer),
            stock: economy
                .ledger
                .good_value(GoodAccount::Inventory, good, peer),
            sales: economy.ledger.value_at(terms.sales, peer),
            sales_field: terms.sales,
            final_sales: economy.ledger.value_at(final_field, peer),
            final_field,
            reserve: eligibility::reserve(tables, &*economy, peer, good),
            quote: economy.ledger.number_at(terms.price, peer),
        }
    }

    fn mode(&self, summary: &QuantitySummary) -> u32 {
        let cost = times(summary.total, self.quote);
        let cash = plus(self.cash, cost.value);
        let sales = plus(self.sales, summary.total);
        let available = positive(self.stock, self.reserve);
        let funded = summary.ordered == 0
            && !lt(available, summary.total)
            && cost.faults.is_empty()
            && cash.faults.is_empty()
            && sales.faults.is_empty();
        select(
            funded,
            code_word::<QuantityMode>(QuantityMode::Aggregate),
            select(
                lt(available, summary.minimum),
                code_word::<QuantityMode>(QuantityMode::Unavailable),
                code_word::<QuantityMode>(QuantityMode::Ordered),
            ),
        )
    }

    fn aggregate(&mut self, quantity: Ticks) {
        self.cash = plus(self.cash, times(quantity, self.quote).value).value;
        self.stock = minus(self.stock, quantity);
        self.sales = plus(self.sales, quantity).value;
        self.final_sales = plus(self.final_sales, quantity).value;
    }

    fn offer(
        &mut self,
        quantity: Ticks,
        prior: KernelEventStatus,
        control: &mut [u32],
    ) -> KernelEventStatus {
        let cost = times(quantity, self.quote).record(control);
        let cash = plus(self.cash, cost);
        let sales = plus(self.sales, quantity);
        let final_sales = plus(self.final_sales, quantity);
        let faults = cash.faults.union(sales.faults).union(final_sales.faults);
        let valid = prior.contains(comptime!(EventStatus::Accepted))
            && !lt(positive(self.stock, self.reserve), quantity);
        let status = KernelEventStatus::decide_after(&prior, valid, faults, control);
        if status.contains(comptime!(EventStatus::Accepted)) {
            self.cash = cash.value;
            self.stock = minus(self.stock, quantity);
            self.sales = sales.value;
            self.final_sales = final_sales.value;
        }
        status
    }

    fn store(&self, ledger: &mut Ledger<'_>, peer: u32, good: u32) {
        ledger.set(Field::Cash, peer, self.cash);
        ledger.set_good(GoodAccount::Inventory, good, peer, self.stock);
        ledger.set_at(self.sales_field, peer, self.sales);
        ledger.set_at(self.final_field, peer, self.final_sales);
    }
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
        Actor::pipeline,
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
        Actor::retail_sold_final,
        Actor::sales
    )
)]
pub fn settle_consumer_quantities(
    mut books: Books,
    mut control: Control,
    input: Config<SettlementInput>,
    space: &Partitioning,
) {
    let mut input = input.value;
    let tables = &input.tables;
    input.parameters.refresh(&mut books.config);
    let active = orders::job_count(&control.words, RANGE_SLOTS_WORD);
    for group in active_walk(space, active) {
        for unit in &group {
            let members = Members::of(space, &unit);
            let mut economy = EconomyView::of(&books);
            let jobs = orders::job_count(&control.words, RANGE_SLOTS_WORD);
            let job = members.group;
            if job < jobs {
                let count = input.parameters.count;
                let source = input.parameters.sort_source;
                let range = JobRange::load(&input.scratch, count, source, job);
                let start = range.start;
                let end = range.end();
                let peer = range.peer;
                let good = input.parameters.traded_good();
                let mut balances = QuantityBalances::new(tables, &mut economy, peer, good);
                let mut shared = Shared::<[Ticks]>::new_slice(4usize);
                let mut cursor = start;
                while cursor < end && lt(balances.reserve, balances.stock) {
                    let index = cursor + members.unit;
                    let mut actor = 0u32;
                    let mut quantity = zero();
                    let mut prior = KernelEventStatus::new(comptime!(EventStatus::Accepted));
                    if index < end {
                        actor = input
                            .scratch
                            .get(SortedOrders::new(source, count).buyer(index));
                        quantity = proposal_quantity(&input.proposals, actor);

                        prior.replace(KernelEventStatus::load(
                            &input.scratch,
                            scratch_slot(ScratchRegion::Statuses, count, actor),
                        ));
                    }
                    let mut total = zero();
                    let mut mode = code_word::<QuantityMode>(QuantityMode::Unavailable);
                    if !equal(positive(balances.stock, balances.reserve), zero()) {
                        let summary = summarize(quantity, &prior, &members);
                        total = summary.total;
                        mode = balances.mode(&summary);
                    }
                    match mode {
                        QuantityMode::AGGREGATE => {
                            balances.aggregate(total);
                            if index < end {
                                KernelEventStatus::new(comptime!(EventStatus::Accepted)).store(
                                    &mut input.scratch,
                                    scratch_slot(ScratchRegion::Statuses, count, actor),
                                );
                            }
                        }
                        QuantityMode::UNAVAILABLE => {
                            if index < end {
                                balances.offer(quantity, prior, &mut control.words).store(
                                    &mut input.scratch,
                                    scratch_slot(ScratchRegion::Statuses, count, actor),
                                );
                            }
                        }
                        _ => {
                            if members.unit == 0 {
                                for offset in 0..min(members.width, end - cursor) {
                                    let actor = input.scratch.get(
                                        SortedOrders::new(source, count).buyer(cursor + offset),
                                    );
                                    let quantity = proposal_quantity(&input.proposals, actor);

                                    let prior = KernelEventStatus::load(
                                        &input.scratch,
                                        scratch_slot(ScratchRegion::Statuses, count, actor),
                                    );
                                    balances.offer(quantity, prior, &mut control.words).store(
                                        &mut input.scratch,
                                        scratch_slot(ScratchRegion::Statuses, count, actor),
                                    );
                                }
                                shared[0usize] = balances.cash;
                                shared[1usize] = balances.stock;
                                shared[2usize] = balances.sales;
                                shared[3usize] = balances.final_sales;
                            }
                            sync_cube();
                            balances.cash = shared[0usize];
                            balances.stock = shared[1usize];
                            balances.sales = shared[2usize];
                            balances.final_sales = shared[3usize];
                        }
                    }
                    sync_cube();
                    cursor += members.width;
                }
                if members.unit == 0 {
                    input.scratch.set(
                        scratch_slot(ScratchRegion::FillCursors, count, peer),
                        min(cursor, end),
                    );
                    balances.store(&mut economy.ledger, peer, good);
                    range.complete(&mut input.scratch, count, job);
                }
                sync_cube();
            }
        }
        sync_cube();
    }
}
