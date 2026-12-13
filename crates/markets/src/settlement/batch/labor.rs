use super::*;
use bad_econ_compute::system::{Partitioning, active_walk};

#[derive(CubeType)]
struct UniformBalance {
    initial: Ticks,
    amount: Ticks,
}

#[cube]
impl UniformBalance {
    fn new(ledger: &Ledger<'_>, field: LedgerField, peer: u32, amount: Ticks) -> Self {
        UniformBalance {
            initial: ledger.value_at(field, peer),
            amount,
        }
    }

    fn debit_capacity(&self, length: u32) -> u32 {
        bounded_capacity(self.initial, self.amount, length)
    }

    fn credit_capacity(&self, length: u32) -> u32 {
        bounded_capacity(
            ticks(
                !self.initial.extract(LOW_WORD),
                !self.initial.extract(HIGH_WORD),
            ),
            self.amount,
            length,
        )
    }

    fn debited(&self, accepted: u32) -> Ticks {
        minus(self.initial, times(self.amount, accepted).value)
    }

    fn credited(&self, accepted: u32) -> Ticks {
        plus(self.initial, times(self.amount, accepted).value).value
    }
}

#[derive(CubeType)]
struct LaborBalances {
    cash: UniformBalance,
    escrow: UniformBalance,
    slots: UniformBalance,
    pipeline: UniformBalance,
    stock: UniformBalance,
    second_stock: UniformBalance,
    first_used: UniformBalance,
    second_used: UniformBalance,
    used: UniformBalance,
    first: u32,
    second: u32,
    faults: KernelFaults,
}

#[cube]
impl LaborBalances {
    fn new(ledger: &Ledger<'_>, peer: u32) -> Self {
        let wage = times32(
            ledger.number(Field::Wage, peer),
            ledger.number(Field::LaborMinutes, peer),
        );
        let output = ticks(ledger.number(Field::OutputTicks, peer), 0);
        let goods = InputGoods::load(ledger, peer);
        let first = goods.first;
        let second = goods.second;
        let input = ledger.value(Field::InputTicks, peer);
        let first_input = select(first > 0, input, zero());
        let second_input = select(second > 0, input, zero());
        let total_input = plus(first_input, second_input);
        LaborBalances {
            cash: UniformBalance::new(ledger, LedgerField::of(ledger.config, Field::Cash), peer, wage),
            escrow: UniformBalance::new(ledger, LedgerField::of(ledger.config, Field::Escrow), peer, wage),
            slots: UniformBalance::new(ledger, LedgerField::of(ledger.config, Field::Slots), peer, ticks(1, 0)),
            pipeline: UniformBalance::new(ledger, LedgerField::of(ledger.config, Field::Pipeline), peer, output),
            stock: UniformBalance::new(
                ledger,
                LedgerField::good(ledger.config, GoodAccount::Inventory, first),
                peer,
                first_input,
            ),
            second_stock: UniformBalance::new(
                ledger,
                LedgerField::good(ledger.config, GoodAccount::Inventory, second),
                peer,
                second_input,
            ),
            first_used: UniformBalance::new(
                ledger,
                LedgerField::good(ledger.config, GoodAccount::Used, max(first, 1)),
                peer,
                first_input,
            ),
            second_used: UniformBalance::new(
                ledger,
                LedgerField::good(ledger.config, GoodAccount::Used, max(second, 1)),
                peer,
                second_input,
            ),
            used: UniformBalance::new(
                ledger,
                LedgerField::of(ledger.config, Field::Used),
                peer,
                total_input.value,
            ),
            first,
            second,
            faults: total_input.faults,
        }
    }

    fn capacity(&self, length: u32) -> UniformCapacity {
        UniformCapacity {
            available: min(
                min(
                    self.cash.debit_capacity(length),
                    self.slots.debit_capacity(length),
                ),
                min(
                    self.stock.debit_capacity(length),
                    self.second_stock.debit_capacity(length),
                ),
            ),
            overflow: min(
                min(
                    self.escrow.credit_capacity(length),
                    self.pipeline.credit_capacity(length),
                ),
                min(
                    self.used.credit_capacity(length),
                    min(
                        self.first_used.credit_capacity(length),
                        self.second_used.credit_capacity(length),
                    ),
                ),
            ),
        }
    }

    fn store(&self, ledger: &mut Ledger<'_>, peer: u32, accepted: u32) {
        ledger.set(Field::Cash, peer, self.cash.debited(accepted));
        ledger.set(Field::Escrow, peer, self.escrow.credited(accepted));
        ledger.set(Field::Slots, peer, self.slots.debited(accepted));
        ledger.set(Field::Pipeline, peer, self.pipeline.credited(accepted));
        ledger.set(Field::Used, peer, self.used.credited(accepted));
        if self.first > 0 {
            ledger.set_good(
                GoodAccount::Inventory,
                self.first,
                peer,
                self.stock.debited(accepted),
            );
            ledger.set_good(
                GoodAccount::Used,
                self.first,
                peer,
                self.first_used.credited(accepted),
            );
        }
        if self.second > 0 {
            ledger.set_good(
                GoodAccount::Inventory,
                self.second,
                peer,
                self.second_stock.debited(accepted),
            );
            ledger.set_good(
                GoodAccount::Used,
                self.second,
                peer,
                self.second_used.credited(accepted),
            );
        }
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum LaborExecution {
    Complete,
    Deferred,
}

#[cube]
fn settle_labor_jobs(
    mut books: Books,
    mut control: Control,
    mut input: SettlementInput,
    space: &Partitioning,
    #[comptime] execution: LaborExecution,
) {
    input.parameters.refresh(&mut books.config);
    let active = orders::job_count(&control.words, RANGE_SLOTS_WORD);
    for group in active_walk(space, active) {
        for unit in &group {
            let members = Members::of(space, &unit);
            settle_labor(
                &mut EconomyView::of(&books).ledger,
                &mut input.proposals,
                &mut input.scratch,
                &mut control.words,
                &input.parameters,
                execution,
                &members,
            );
        }
        sync_cube();
    }
}

#[system(raw)]
#[access(
    reads(
        Actor::first_input,
        Actor::input_ticks,
        Actor::labor_minutes,
        Actor::output_ticks,
        Actor::second_input,
        Actor::wage
    ),
    writes(
        Actor::cash,
        Actor::escrow,
        Actor::goods_used,
        Actor::inventory,
        Actor::pipeline,
        Actor::slots,
        Actor::used
    )
)]
pub fn settle_labor_orders(
    books: Books,
    control: Control,
    input: Config<SettlementInput>,
    space: &Partitioning,
) {
    settle_labor_jobs(books, control, input.value, space, LaborExecution::Complete);
}

#[system(raw)]
#[access(
    reads(
        Actor::first_input,
        Actor::input_ticks,
        Actor::labor_minutes,
        Actor::output_ticks,
        Actor::second_input,
        Actor::wage
    ),
    writes(
        Actor::cash,
        Actor::escrow,
        Actor::goods_used,
        Actor::inventory,
        Actor::pipeline,
        Actor::slots,
        Actor::used
    )
)]
pub fn settle_labor_to_capacity(
    books: Books,
    control: Control,
    input: Config<SettlementInput>,
    space: &Partitioning,
) {
    settle_labor_jobs(books, control, input.value, space, LaborExecution::Deferred);
}

#[cube]
fn settle_labor(
    ledger: &mut Ledger<'_>,
    proposals: &mut Words,
    scratch: &mut Words,
    control: &mut [u32],
    parameters: &EconomyParameters,
    #[comptime] execution: LaborExecution,
    members: &Members,
) {
    let config = ledger.config;
    let jobs = orders::job_count(&*control, RANGE_SLOTS_WORD);
    let job = members.group;
    if job < jobs {
        let count = parameters.count;
        let range = JobRange::load(&*scratch, count, parameters.sort_source, job);
        let start = range.start;
        let length = range.length;
        let end = range.end();
        let peer = range.peer;
        let balances = LaborBalances::new(&*ledger, peer);
        let limit = match comptime!(config.household_members) {
            HouseholdMembers::Single => length,
            HouseholdMembers::Multiple => ledger.number(Field::Slots, peer) + 1,
        };
        let capacity = balances.capacity(limit);
        let mut accepted = 0u32;
        let mut cursor = start;
        let mut faulted = 0u32;
        while cursor < end
            && (comptime!(execution == LaborExecution::Complete)
                || capacity.overflow <= capacity.available
                || accepted < capacity.available)
        {
            let index = cursor + members.unit;
            let mut actor = 0u32;
            let mut prior = KernelEventStatus::new(comptime!(EventStatus::Inactive));
            if index < end {
                actor = scratch.get(SortedOrders::of(parameters).buyer(index));
                prior.replace(KernelEventStatus::load(
                    scratch,
                    scratch_slot(ScratchRegion::Statuses, count, actor),
                ));
            }
            let word = actor as usize * ProposalLayout::WORDS + ProposalLayout::QUANTITY_HIGH;
            let mut shifts = 1u32;
            if comptime!(config.household_members == HouseholdMembers::Multiple) && index < end {
                shifts = max(proposals.get(word as u32), 1);
            }
            let eligible = select(prior.contains(comptime!(EventStatus::Accepted)), shifts, 0);
            let prefix = parallel::scan_prefix(eligible, comptime!(parameters.scan), members);
            if index < end {
                let before = accepted + prefix.inclusive - eligible;
                let decision = capacity.decision(prior, before);
                if comptime!(config.household_members == HouseholdMembers::Multiple) {
                    proposals.set(
                        word as u32,
                        min(eligible, max(capacity.limit(), before) - before),
                    );
                }
                faulted |= u32::cast_from(decision.overflow);
                decision
                    .status
                    .store(scratch, scratch_slot(ScratchRegion::Statuses, count, actor));
            }
            accepted = min(accepted + prefix.total, capacity.limit());
            sync_cube();
            cursor += members.width;
        }
        let faults = parallel::scan_prefix(faulted, comptime!(parameters.scan), members);
        if members.unit == 0 && faults.total > 0 {
            KernelFaults::new(comptime!(FaultFlags::ARITHMETIC_OVERFLOW)).record(control);
        }
        if members.unit == 0 {
            if comptime!(execution == LaborExecution::Deferred) {
                scratch.set(
                    scratch_slot(ScratchRegion::FillCursors, count, peer),
                    min(cursor, end),
                );
            }
            balances.faults.record(control);
            balances.store(ledger, peer, accepted);
            range.complete(scratch, count, job);
        }
        sync_cube();
    }
}
