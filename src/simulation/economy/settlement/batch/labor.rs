use super::*;
use crate::simulation::storage::codes::field_word;
use crate::simulation::storage::state::good_column;
use crate::simulation::system::{Kernel, Partitioning, active_walk};

#[derive(CubeType)]
struct UniformBalance {
    initial: Ticks,
    amount: Ticks,
}

#[cube]
impl UniformBalance {
    fn new(ledger: &Ledger<'_>, field: u32, peer: u32, amount: Ticks) -> Self {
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
            cash: UniformBalance::new(ledger, field_word(Field::Cash), peer, wage),
            escrow: UniformBalance::new(ledger, field_word(Field::Escrow), peer, wage),
            slots: UniformBalance::new(ledger, field_word(Field::Slots), peer, ticks(1, 0)),
            pipeline: UniformBalance::new(ledger, field_word(Field::Pipeline), peer, output),
            stock: UniformBalance::new(ledger, first, peer, first_input),
            second_stock: UniformBalance::new(ledger, second, peer, second_input),
            first_used: UniformBalance::new(
                ledger,
                good_column(GoodAccount::Used, max(first, 1)),
                peer,
                first_input,
            ),
            second_used: UniformBalance::new(
                ledger,
                good_column(GoodAccount::Used, max(second, 1)),
                peer,
                second_input,
            ),
            used: UniformBalance::new(ledger, field_word(Field::Used), peer, total_input.value),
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
            ledger.set_at(self.first, peer, self.stock.debited(accepted));
            ledger.set_good(
                GoodAccount::Used,
                self.first,
                peer,
                self.first_used.credited(accepted),
            );
        }
        if self.second > 0 {
            ledger.set_at(self.second, peer, self.second_stock.debited(accepted));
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
pub(in crate::simulation) enum LaborExecution {
    Complete,
    Deferred,
}

#[derive(CubeType, CubeLaunch)]
pub(in crate::simulation) struct LaborInput {
    pub state: Box<[u32]>,
    pub config: EconomySettings,
    pub proposals: Box<[u32]>,
    pub scratch: Box<[u32]>,
    pub control: Box<[u32]>,
    pub parameters: EconomyParameters,
    #[cube(comptime)]
    pub execution: LaborExecution,
}

#[derive(CubeType)]
pub(in crate::simulation) struct LaborTiles {
    pub state: Words,
    pub config: EconomyConfig,
    pub proposals: Words,
    pub scratch: Words,
    pub control: Box<[u32]>,
    pub parameters: EconomyParameters,
    #[cube(comptime)]
    pub execution: LaborExecution,
}

#[cube]
impl LaborTiles {
    pub(in crate::simulation) fn of(input: LaborInput) -> LaborTiles {
        LaborTiles {
            state: Words::buffer(&input.state),
            config: EconomyConfig::of(input.config),
            proposals: Words::buffer(&input.proposals),
            scratch: Words::buffer(&input.scratch),
            control: input.control,
            parameters: input.parameters,
            execution: comptime!(input.execution),
        }
    }
}

pub(in crate::simulation) struct LaborSettlement;

#[cube]
impl Kernel for LaborSettlement {
    type Input = LaborInput;

    fn execute(input: LaborInput, space: &Partitioning) {
        let mut input = LaborTiles::of(input);
        input.parameters.refresh(&mut input.config);
        let active = orders::job_count(&input.control, RANGE_SLOTS_WORD);
        for group in active_walk(space, active) {
            for unit in &group {
                let members = Members::of(space, &unit);
                let mut ledger = Ledger::new(&input.state, &input.config);
                settle_labor(
                    &mut ledger,
                    &mut input.proposals,
                    &mut input.scratch,
                    &mut input.control,
                    &input.parameters,
                    comptime!(input.execution),
                    &members,
                );
            }
            sync_cube();
        }
    }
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
        let limit = match comptime!(config.cohorts) {
            Feature::Disabled => length,
            Feature::Enabled => ledger.number(Field::Slots, peer) + 1,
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
                actor = scratch.get(SortedOrders::of(parameters).buyer(index) as u32);
                prior.replace(KernelEventStatus::load(
                    scratch,
                    scratch_slot(ScratchRegion::Statuses, count, actor),
                ));
            }
            let word = (actor + parameters.offset) as usize * ProposalLayout::WORDS
                + ProposalLayout::QUANTITY_HIGH;
            let mut shifts = 1u32;
            if comptime!(config.cohorts == Feature::Enabled) && index < end {
                shifts = max(proposals.get(word as u32), 1);
            }
            let eligible = select(prior.contains(comptime!(EventStatus::Accepted)), shifts, 0);
            let prefix = parallel::scan_prefix(eligible, comptime!(parameters.scan), members);
            if index < end {
                let before = accepted + prefix.inclusive - eligible;
                let decision = capacity.decision(prior, before);
                if comptime!(config.cohorts == Feature::Enabled) {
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
                    scratch_slot(ScratchRegion::FILL_CURSORS, count, peer),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::{Experiment, Market, Scenario};
    use crate::simulation::system::Tiling;
    use crate::simulation::{MarketExecution, Simulation, encode};
    use anyhow::Result;

    struct LaborCase {
        field: Field,
        value: u64,
        length: usize,
        prior: EventStatus,
        first_used: u64,
        second_used: u64,
    }

    impl LaborCase {
        fn balance(field: Field, value: u64) -> Self {
            Self {
                field,
                value,
                length: 257,
                prior: EventStatus::Accepted,
                first_used: 0,
                second_used: 0,
            }
        }
    }

    #[test]
    fn fixed_wage_batches_match_sequential_settlement_on_gpu() -> Result<()> {
        let scenario = Scenario::industrial(513, 42, Experiment::Concentrated)?;
        let initial = scenario.initial()?;
        let peer = 513;
        let count = initial.actors.len();
        let cases = [
            LaborCase::balance(Field::Cash, 1_000_000),
            LaborCase::balance(Field::Cash, 30 * 63),
            LaborCase::balance(Field::Cash, 0),
            LaborCase::balance(Field::Slots, 0),
            LaborCase::balance(Field::Slots, 64),
            LaborCase::balance(Field::Grain, 129),
            LaborCase::balance(Field::Flour, 1),
            LaborCase::balance(Field::Escrow, u64::MAX - 30 * 64),
            LaborCase::balance(Field::Pipeline, u64::MAX - 5 * 64),
            LaborCase::balance(Field::Used, u64::MAX - 4 * 64),
            LaborCase::balance(Field::Wage, u32::MAX.into()),
            LaborCase::balance(Field::LaborMinutes, u32::MAX.into()),
            LaborCase::balance(Field::InputTicks, u64::MAX),
            LaborCase::balance(Field::InputTicks, 1 << 63),
            LaborCase::balance(Field::InputTicks, 0),
            LaborCase::balance(Field::FirstInput, 0),
            LaborCase::balance(Field::SecondInput, 0),
            LaborCase::balance(Field::Wage, 0),
            LaborCase::balance(Field::Pipeline, u32::MAX.into()),
            LaborCase {
                first_used: u64::MAX - 128,
                ..LaborCase::balance(Field::Cash, 1_000_000)
            },
            LaborCase {
                second_used: u64::MAX - 128,
                ..LaborCase::balance(Field::Cash, 1_000_000)
            },
            LaborCase {
                length: 65,
                prior: EventStatus::Rejected,
                ..LaborCase::balance(Field::Escrow, u64::MAX)
            },
            LaborCase {
                length: 63,
                prior: EventStatus::Faulted,
                ..LaborCase::balance(Field::Escrow, 0)
            },
            LaborCase {
                length: 64,
                ..LaborCase::balance(Field::Escrow, u64::MAX - 30 * 64)
            },
            LaborCase {
                length: 65,
                ..LaborCase::balance(Field::Escrow, u64::MAX - 30 * 64)
            },
        ];
        let workgroup = 64;
        let device = crate::simulation::tests::device(workgroup)?;
        let actual = Simulation::new(scenario.clone(), device.clone())?;
        let mut expected = Simulation::new(scenario.clone(), device.clone())?;
        expected.modes.market_execution = MarketExecution::Original;
        for mode in [parallel::ScanMode::Shared, parallel::ScanMode::new(&device)] {
            for (case_index, case) in cases.iter().enumerate() {
                let mut state = initial.clone();
                state.set(Field::Cash, peer, 1_000_000);
                state.set(Field::Escrow, peer, 0);
                state.set(Field::Slots, peer, 200);
                state.set(Field::Pipeline, peer, 0);
                state.set(Field::Used, peer, 0);
                state.set(Field::Wage, peer, 3);
                state.set(Field::LaborMinutes, peer, 10);
                state.set(Field::OutputTicks, peer, 5);
                state.set(Field::FirstInput, peer, Good::Grain as u64);
                state.set(Field::SecondInput, peer, Good::Flour as u64);
                state.set(Field::InputTicks, peer, 2);
                state.set(Field::Grain, peer, 1000);
                state.set(Field::Flour, peer, 1000);
                match case.field {
                    Field::Wage | Field::LaborMinutes => state.set(Field::Cash, peer, u64::MAX),
                    Field::InputTicks => {
                        state.set(Field::Grain, peer, u64::MAX);
                        state.set(Field::Flour, peer, u64::MAX);
                    }
                    _ => (),
                }
                state.set(case.field, peer, case.value);
                let mut words = encode(&state.values);
                let first_used = (USED_FIELDS + Good::Grain as usize - 1) * count + peer;
                let second_used = (USED_FIELDS + Good::Flour as usize - 1) * count + peer;
                words[first_used] = case.first_used.into();
                words[second_used] = case.second_used.into();
                let mut proposals = vec![0; count * ProposalLayout::WORDS];
                let mut scratch = vec![0; actual.market.work.scratch.meta.num_elements()];
                let first_length = match case_index {
                    0 => case.length / 2,
                    _ => case.length,
                };
                for slot in 0..case.length {
                    let actor = (slot + 17) % 513;
                    let peer = peer + usize::from(slot >= first_length);
                    proposals[actor * ProposalLayout::WORDS + ProposalLayout::ACTOR] = peer as u32;
                    scratch[slot] = peer as u32;
                    scratch[count + slot] = actor as u32;
                    let status = match (case_index % 2, slot % 7, case.length) {
                        (0, 0, 257) => EventStatus::Rejected,
                        _ => case.prior,
                    };
                    scratch[4 * count + actor] = enumflags2::BitFlags::from_flag(status).bits();
                }
                scratch[5 * count] = 0;
                scratch[6 * count] = first_length as u32;
                let mut control = vec![0; actual.economy.control.meta.num_elements()];
                control[CONSTRUCTED_EVENTS_WORD] = case.length as u32;
                control[RANGE_SLOTS_WORD] = 1;
                if first_length < case.length {
                    scratch[5 * count + 1] = first_length as u32;
                    scratch[6 * count + 1] = (case.length - first_length) as u32;
                    control[RANGE_SLOTS_WORD] = 2;
                }
                for simulation in [&actual, &expected] {
                    device.write(&simulation.economy.state, bytemuck::cast_slice(&words));
                    device.write(
                        &simulation.market.work.proposals,
                        bytemuck::cast_slice(&proposals),
                    );
                    device.write(
                        &simulation.market.work.scratch,
                        bytemuck::cast_slice(&scratch),
                    );
                    device.write(&simulation.economy.control, bytemuck::cast_slice(&control));
                }
                let mut original =
                    expected.parameters(Phase::Commitment, Market::Labor, 0, count)?;
                original.sort_count = case.length as u32;
                EconomySystem::launch_tiled(
                    &device,
                    Tiling::whole(ITEMS, case.length, workgroup),
                    |_| EconomyInputLaunch {
                        state: expected.economy.state.buffer_arg(),
                        actors: expected.economy.actors.buffer_arg(),
                        config: expected.economy.config.launch(),
                        tables: expected.economy.config.tables(),
                        spatial: expected.economy.spatial.buffer_arg(),
                        proposals: expected.market.work.proposals.buffer_arg(),
                        bundles: expected.market.work.scratch.buffer_arg(),
                        control: expected.economy.control.buffer_arg(),
                        parameters: original.launch(),
                        stage: EconomyStage::GroupExecute,
                    },
                );
                EconomySystem::launch_tiled(
                    &device,
                    Tiling::whole(ITEMS, workgroup as usize, workgroup),
                    |_| EconomyInputLaunch {
                        state: expected.economy.state.buffer_arg(),
                        actors: expected.economy.actors.buffer_arg(),
                        config: expected.economy.config.launch(),
                        tables: expected.economy.config.tables(),
                        spatial: expected.economy.spatial.buffer_arg(),
                        proposals: expected.market.work.proposals.buffer_arg(),
                        bundles: expected.market.work.scratch.buffer_arg(),
                        control: expected.economy.control.buffer_arg(),
                        parameters: original.launch(),
                        stage: EconomyStage::FoldOrderEvidence,
                    },
                );
                let mut parameters =
                    actual.parameters(Phase::Commitment, Market::Labor, 0, count)?;
                parameters.scan = mode;
                LaborSettlement::launch_tiled(
                    &device,
                    Tiling::whole(
                        ITEMS,
                        control[RANGE_SLOTS_WORD] as usize * workgroup as usize,
                        workgroup,
                    ),
                    |_| LaborInputLaunch {
                        proposals: actual.market.work.proposals.buffer_arg(),
                        state: actual.economy.state.buffer_arg(),
                        config: actual.economy.config.launch(),
                        scratch: actual.market.work.scratch.buffer_arg(),
                        control: actual.economy.control.buffer_arg(),
                        parameters: parameters.launch(),
                        execution: LaborExecution::Complete,
                    },
                );
                EconomySystem::launch_tiled(
                    &device,
                    Tiling::whole(ITEMS, workgroup as usize, workgroup),
                    |_| EconomyInputLaunch {
                        state: actual.economy.state.buffer_arg(),
                        actors: actual.economy.actors.buffer_arg(),
                        config: actual.economy.config.launch(),
                        tables: actual.economy.config.tables(),
                        spatial: actual.economy.spatial.buffer_arg(),
                        proposals: actual.market.work.proposals.buffer_arg(),
                        bundles: actual.market.work.scratch.buffer_arg(),
                        control: actual.economy.control.buffer_arg(),
                        parameters: parameters.launch(),
                        stage: EconomyStage::FoldRangeEvidence,
                    },
                );
                for (name, actual, expected) in [
                    ("state", &actual.economy.state, &expected.economy.state),
                    (
                        "statuses",
                        &actual.market.work.scratch,
                        &expected.market.work.scratch,
                    ),
                    ("faults", &actual.economy.control, &expected.economy.control),
                ] {
                    let actual = device.read(actual)?;
                    let expected = device.read(expected)?;
                    assert_eq!(actual.len(), expected.len());
                    for (word, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
                        assert_eq!(
                            actual, expected,
                            "{name} word {word}: {workgroup} {mode:?} case {case_index}"
                        );
                    }
                }
            }
        }
        Ok(())
    }
}
