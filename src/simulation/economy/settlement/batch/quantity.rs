use super::*;
use crate::domain::codes::word_codes;
use crate::simulation::storage::codes::code_word;
use crate::simulation::system::{Kernel, Partitioning, active_walk};
use workgroup::{TreeStorage, TreeStorageExpand};

#[cfg(test)]
mod tests;

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QuantityMode { Aggregate = 0, Unavailable = 1, Ordered = 2 }
}

impl QuantityMode {
    const AGGREGATE: u32 = Self::Aggregate as u32;
    const UNAVAILABLE: u32 = Self::Unavailable as u32;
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
    sales_field: u32,
    reserve: Ticks,
    quote: u32,
}

#[cube]
impl QuantityBalances {
    fn new(tables: &MarketTables, economy: &mut EconomyView<'_>, peer: u32, good: u32) -> Self {
        let terms = household_production::TradeFields::new(
            &economy.actors,
            economy.ledger.config,
            peer,
            good,
        );
        QuantityBalances {
            cash: economy.ledger.value(Field::Cash, peer),
            stock: economy.ledger.value_at(good, peer),
            sales: economy.ledger.value_at(terms.sales, peer),
            sales_field: terms.sales,
            reserve: household_production::reserve(tables, &*economy, peer, good),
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
        let faults = cash.faults.union(sales.faults);
        let valid = prior.contains(comptime!(EventStatus::Accepted))
            && !lt(positive(self.stock, self.reserve), quantity);
        let status = KernelEventStatus::decide_after(&prior, valid, faults, control);
        if status.contains(comptime!(EventStatus::Accepted)) {
            self.cash = cash.value;
            self.stock = minus(self.stock, quantity);
            self.sales = sales.value;
        }
        status
    }

    fn store(&self, ledger: &mut Ledger<'_>, peer: u32, good: u32) {
        ledger.set(Field::Cash, peer, self.cash);
        ledger.set_at(good, peer, self.stock);
        ledger.set_at(self.sales_field, peer, self.sales);
    }
}

pub(in crate::simulation) struct QuantitySettlement;

#[cube]
impl Kernel for QuantitySettlement {
    type Input = SettlementInput;

    fn execute(input: SettlementInput, space: &Partitioning) {
        let mut input = SettlementTiles::of(input);
        let tables = &input.tables;
        input.parameters.refresh(&mut input.config);
        let active = orders::job_count(&input.control, RANGE_SLOTS_WORD);
        for group in active_walk(space, active) {
            for unit in &group {
                let members = Members::of(space, &unit);
                let mut economy = EconomyView::new(&input.state, &input.actors, &input.config);
                let jobs = orders::job_count(&input.control, RANGE_SLOTS_WORD);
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
                    let mut shared = Shared::<[Ticks]>::new_slice(3usize);
                    let mut cursor = start;
                    let deferred = comptime!(input.parameters.discovery == Discovery::Indexed);
                    while cursor < end && (!deferred || lt(balances.reserve, balances.stock)) {
                        let index = cursor + members.unit;
                        let mut actor = 0u32;
                        let mut quantity = zero();
                        let mut prior = KernelEventStatus::new(comptime!(EventStatus::Accepted));
                        if index < end {
                            actor = input
                                .scratch
                                .get(SortedOrders::new(source, count).buyer(index));
                            let base = proposal_word(actor + input.parameters.offset, 0usize);
                            quantity = ticks(
                                input
                                    .proposals
                                    .get(base + comptime!(ProposalLayout::QUANTITY_LOW as u32)),
                                input
                                    .proposals
                                    .get(base + comptime!(ProposalLayout::QUANTITY_HIGH as u32)),
                            );

                            prior.replace(KernelEventStatus::load(
                                &mut input.scratch,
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
                                    balances.offer(quantity, prior, &mut input.control).store(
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
                                        let base =
                                            proposal_word(actor + input.parameters.offset, 0usize);
                                        let quantity = ticks(
                                            input.proposals.get(
                                                base + comptime!(
                                                    ProposalLayout::QUANTITY_LOW as u32
                                                ),
                                            ),
                                            input.proposals.get(
                                                base + comptime!(
                                                    ProposalLayout::QUANTITY_HIGH as u32
                                                ),
                                            ),
                                        );

                                        let prior = KernelEventStatus::load(
                                            &mut input.scratch,
                                            scratch_slot(ScratchRegion::Statuses, count, actor),
                                        );
                                        balances.offer(quantity, prior, &mut input.control).store(
                                            &mut input.scratch,
                                            scratch_slot(ScratchRegion::Statuses, count, actor),
                                        );
                                    }
                                    shared[0usize] = balances.cash;
                                    shared[1usize] = balances.stock;
                                    shared[2usize] = balances.sales;
                                }
                                sync_cube();
                                balances.cash = shared[0usize];
                                balances.stock = shared[1usize];
                                balances.sales = shared[2usize];
                            }
                        }
                        sync_cube();
                        cursor += members.width;
                    }
                    if members.unit == 0 {
                        if deferred {
                            input.scratch.set(
                                scratch_slot(ScratchRegion::FILL_CURSORS, count, peer),
                                min(cursor, end),
                            );
                        }
                        balances.store(&mut economy.ledger, peer, good);
                        range.complete(&mut input.scratch, count, job);
                    }
                    sync_cube();
                }
            }
            sync_cube();
        }
    }
}
