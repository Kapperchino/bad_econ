use super::*;
use crate::ledger::TickLayout;
use crate::simulation::{
    gpu::batch::GpuBatch,
    storage::{
        flags::KernelFaults,
        rows::{RecordView, RecordViewMut, word_layout},
        segments::Segmented,
    },
    system::Kernel,
};

#[derive(Clone, Debug)]
pub struct LendingInput {
    pub requested: u64,
    pub term: u32,
    pub rate: u32,
    pub surplus: u64,
    pub debt_service: u64,
    pub service_fraction: u32,
    pub advance: u32,
    pub collateral: u64,
    pub secured: u64,
    pub equity: u64,
    pub minimum_capital: u32,
    pub risk_assets: u64,
    pub risk_weight: u32,
    pub liquidity: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LendingResult {
    pub amount: u64,
}

#[derive(Clone, Debug)]
pub struct CashFlow {
    pub day: u32,
    pub outflow: u64,
    pub receipt: u64,
    pub cushion: u64,
}

#[derive(Clone, Debug)]
pub struct FundingPlan {
    pub opening_cash: u64,
    pub opening_cushion: u64,
    pub flows: Vec<CashFlow>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FundingResult {
    pub opening_need: u64,
    pub gap: u64,
}

#[derive(Clone, Debug)]
pub struct DivisiblePool {
    pub capacity: u64,
    pub demands: Vec<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PoolResult {
    pub fills: Vec<u64>,
    pub remaining: u64,
}

pub struct FinancePolicies;

word_layout!(pub(super) struct LendingRecord {
    requested: TickLayout => REQUESTED,
    term: u32 => TERM,
    rate: u32 => RATE,
    surplus: TickLayout => SURPLUS,
    debt_service: TickLayout => DEBT_SERVICE,
    service_fraction: u32 => SERVICE_FRACTION,
    advance: u32 => ADVANCE,
    collateral: TickLayout => COLLATERAL,
    secured: TickLayout => SECURED,
    equity: TickLayout => EQUITY,
    minimum_capital: u32 => MINIMUM_CAPITAL,
    risk_assets: TickLayout => RISK_ASSETS,
    risk_weight: u32 => RISK_WEIGHT,
    liquidity: TickLayout => LIQUIDITY,
});

impl TryFrom<&LendingInput> for LendingRecord {
    type Error = anyhow::Error;

    fn try_from(input: &LendingInput) -> Result<Self> {
        let admitted = (1..=36_500).contains(&input.term)
            && input.rate <= FINANCE_SCALE
            && input.service_fraction <= FINANCE_SCALE
            && input.advance <= FINANCE_SCALE
            && (1..=FINANCE_SCALE).contains(&input.minimum_capital)
            && (1..=10_000).contains(&input.risk_weight);
        match admitted {
            true => Ok(Self {
                requested: input.requested.into(),
                term: input.term,
                rate: input.rate,
                surplus: input.surplus.into(),
                debt_service: input.debt_service.into(),
                service_fraction: input.service_fraction,
                advance: input.advance,
                collateral: input.collateral.into(),
                secured: input.secured.into(),
                equity: input.equity.into(),
                minimum_capital: input.minimum_capital,
                risk_assets: input.risk_assets.into(),
                risk_weight: input.risk_weight,
                liquidity: input.liquidity.into(),
            }),
            false => Err(anyhow!("invalid lending coefficient or denominator")),
        }
    }
}

word_layout!(pub(super) struct LendingOutcome {
    amount: TickLayout => AMOUNT,
});

word_layout!(pub(super) struct PlanRecord {
    first: u32 => FIRST,
    count: u32 => COUNT,
    cash: TickLayout => CASH,
    cushion: TickLayout => CUSHION,
});

word_layout!(pub(super) struct FlowRecord {
    outflow: TickLayout => OUTFLOW,
    receipt: TickLayout => RECEIPT,
    cushion: TickLayout => CUSHION,
});

impl From<&CashFlow> for FlowRecord {
    fn from(flow: &CashFlow) -> Self {
        Self {
            outflow: flow.outflow.into(),
            receipt: flow.receipt.into(),
            cushion: flow.cushion.into(),
        }
    }
}

word_layout!(pub(super) struct FundingOutcome {
    opening_need: TickLayout => OPENING_NEED,
    gap: TickLayout => GAP,
});

word_layout!(pub(super) struct PoolRecord {
    first: u32 => FIRST,
    count: u32 => COUNT,
    capacity: TickLayout => CAPACITY,
});

impl FinancePolicies {
    pub fn lending(device: &Device, inputs: &[LendingInput]) -> Result<Vec<LendingResult>> {
        let records = inputs
            .iter()
            .map(LendingRecord::try_from)
            .collect::<Result<Vec<_>>>()?;
        let input = device.record_tensor(&records);
        let batch = GpuBatch::<LendingOutcome>::new(device, inputs.len());
        LendingEvaluation::launch_elements(
            device,
            inputs.len(),
            PolicyInputLaunch {
                input: input.buffer_arg(),
                output: batch.output().buffer_arg(),
                control: batch.control().buffer_arg(),
                count: batch.count(),
            },
        );
        Ok(batch
            .results(device)?
            .into_iter()
            .map(|outcome| LendingResult {
                amount: outcome.amount.into(),
            })
            .collect())
    }

    pub fn funding(device: &Device, inputs: &[FundingPlan]) -> Result<Vec<FundingResult>> {
        match inputs
            .iter()
            .all(|plan| plan.flows.windows(2).all(|pair| pair[0].day <= pair[1].day))
        {
            true => Ok(()),
            false => Err(anyhow!("funding flows must be dated in execution order")),
        }?;
        let segmented = Segmented::new(inputs, |plan| plan.flows.iter().map(FlowRecord::from));
        let records = inputs
            .iter()
            .zip(&segmented.segments)
            .map(|(plan, segment)| PlanRecord {
                first: segment.first,
                count: segment.count,
                cash: plan.opening_cash.into(),
                cushion: plan.opening_cushion.into(),
            })
            .collect::<Vec<_>>();
        let records = device.record_tensor(&records);
        let flows = device.record_tensor(&segmented.entries);
        let batch = GpuBatch::<FundingOutcome>::new(device, inputs.len());
        FundingEvaluation::launch_elements(
            device,
            inputs.len(),
            FlowInputLaunch {
                plans: records.buffer_arg(),
                flows: flows.buffer_arg(),
                output: batch.output().buffer_arg(),
                control: batch.control().buffer_arg(),
                count: batch.count(),
            },
        );
        Ok(batch
            .results(device)?
            .into_iter()
            .map(|outcome| FundingResult {
                opening_need: outcome.opening_need.into(),
                gap: outcome.gap.into(),
            })
            .collect())
    }

    pub fn pools(device: &Device, inputs: &[DivisiblePool]) -> Result<Vec<PoolResult>> {
        let segmented = Segmented::new(inputs, |pool| {
            pool.demands.iter().copied().map(TickLayout::from)
        });
        let records = inputs
            .iter()
            .zip(&segmented.segments)
            .map(|(pool, segment)| PoolRecord {
                first: segment.first,
                count: segment.count,
                capacity: pool.capacity.into(),
            })
            .collect::<Vec<_>>();
        let metadata = device.record_tensor(&records);
        let input = device.record_tensor(&segmented.entries);
        let output = device.empty(segmented.entries.len().max(1) * TICK_WORDS);
        let remaining = device.empty(inputs.len().max(1) * TICK_WORDS);
        PoolAllocation::launch_elements(
            device,
            inputs.len(),
            PoolInputLaunch {
                plans: metadata.buffer_arg(),
                demands: input.buffer_arg(),
                output: output.buffer_arg(),
                remaining: remaining.buffer_arg(),
                count: inputs.len() as u32,
            },
        );
        let filled = read_ticks(device, &output, segmented.entries.len())?;
        let remainder = read_ticks(device, &remaining, inputs.len())?;
        Ok(segmented
            .segments
            .iter()
            .zip(remainder)
            .map(|(segment, remaining)| PoolResult {
                fills: filled[segment.range()].to_vec(),
                remaining,
            })
            .collect())
    }
}

fn read_ticks(device: &Device, tensor: &CubeTensor, length: usize) -> Result<Vec<u64>> {
    Ok(decode(&device.read_range(
        tensor,
        0,
        length * TICK_WORDS,
    )?))
}

#[derive(Clone, Debug)]
pub struct BudgetPolicy {
    pub replacement_target: u64,
    pub earmarked: u64,
    pub free_cash: u64,
    pub rent_fraction: u32,
    pub before_rent: u64,
    pub retained: u64,
    pub rent_budget: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BudgetResult {
    pub earmark: u64,
    pub rent: u64,
}

#[derive(Clone, Debug)]
pub struct DiscountFlow {
    pub receipt: u64,
    pub outflow: u64,
}

#[derive(Clone, Debug)]
pub struct DiscountPlan {
    pub daily_rate: u32,
    pub flows: Vec<DiscountFlow>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SignedAmount {
    Negative(u64),
    Zero,
    Positive(u64),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscountedValue {
    pub lower: SignedAmount,
    pub upper: SignedAmount,
}

word_layout!(pub(super) struct BudgetRecord {
    target: TickLayout => TARGET,
    earmarked: TickLayout => EARMARKED,
    free_cash: TickLayout => FREE_CASH,
    fraction: u32 => FRACTION,
    before_rent: TickLayout => BEFORE_RENT,
    retained: TickLayout => RETAINED,
    budget: TickLayout => BUDGET,
});

impl From<&BudgetPolicy> for BudgetRecord {
    fn from(policy: &BudgetPolicy) -> Self {
        Self {
            target: policy.replacement_target.into(),
            earmarked: policy.earmarked.into(),
            free_cash: policy.free_cash.into(),
            fraction: policy.rent_fraction,
            before_rent: policy.before_rent.into(),
            retained: policy.retained.into(),
            budget: policy.rent_budget.into(),
        }
    }
}

word_layout!(pub(super) struct BudgetOutcome {
    earmark: TickLayout => EARMARK,
    rent: TickLayout => RENT,
});

word_layout!(pub(super) struct DiscountRecord {
    first: u32 => FIRST,
    count: u32 => COUNT,
    rate: u32 => RATE,
});

word_layout!(pub(super) struct DiscountFlowRecord {
    receipt: TickLayout => RECEIPT,
    outflow: TickLayout => OUTFLOW,
});

impl From<&DiscountFlow> for DiscountFlowRecord {
    fn from(flow: &DiscountFlow) -> Self {
        Self {
            receipt: flow.receipt.into(),
            outflow: flow.outflow.into(),
        }
    }
}

impl SignedAmount {
    fn decode(sign: TickLayout, magnitude: TickLayout) -> Self {
        match (u64::from(sign), u64::from(magnitude)) {
            (_, 0) => Self::Zero,
            (0, amount) => Self::Positive(amount),
            (_, amount) => Self::Negative(amount),
        }
    }
}

word_layout!(pub(super) struct DiscountOutcome {
    lower_sign: TickLayout => LOWER_SIGN,
    lower_magnitude: TickLayout => LOWER_MAGNITUDE,
    upper_sign: TickLayout => UPPER_SIGN,
    upper_magnitude: TickLayout => UPPER_MAGNITUDE,
});

const DISCOUNT_SCALE: u32 = 1_000_000;

#[cube]
fn discount_ceil(
    amount: Ticks,
    numerator: u32,
    denominator: u32,
    control: &[Atomic<u32>],
) -> Ticks {
    let quotient = ratio(amount, numerator, denominator);
    let remaining = minus(
        amount,
        times(divide(amount, denominator), denominator).value,
    );
    let product = times32(remaining.extract(0usize), numerator);
    let fractional = minus(
        product,
        times(divide(product, denominator), denominator).value,
    );
    let result = plus(
        quotient.value,
        ticks(u32::cast_from(!equal(fractional, zero())), 0),
    );
    quotient.faults.union(result.faults).record(control);
    result.value
}

#[cube]
fn signed_difference<'a>(
    output: &mut RecordViewMut<'a>,
    #[comptime] sign: usize,
    #[comptime] magnitude: usize,
    credit: Ticks,
    debit: Ticks,
) {
    let negative = lt(credit, debit);
    let amount = select(negative, minus(debit, credit), minus(credit, debit));
    output.set_amount(sign, ticks(u32::cast_from(negative), 0));
    output.set_amount(magnitude, amount);
}

impl FinancePolicies {
    pub fn budgets(device: &Device, inputs: &[BudgetPolicy]) -> Result<Vec<BudgetResult>> {
        match inputs
            .iter()
            .all(|policy| policy.rent_fraction <= FINANCE_SCALE)
        {
            true => Ok(()),
            false => Err(anyhow!("rent fraction exceeds one")),
        }?;
        let records = inputs.iter().map(BudgetRecord::from).collect::<Vec<_>>();
        let input = device.record_tensor(&records);
        let batch = GpuBatch::<BudgetOutcome>::new(device, inputs.len());
        BudgetEvaluation::launch_elements(
            device,
            inputs.len(),
            PolicyInputLaunch {
                input: input.buffer_arg(),
                output: batch.output().buffer_arg(),
                control: batch.control().buffer_arg(),
                count: batch.count(),
            },
        );
        Ok(batch
            .results(device)?
            .into_iter()
            .map(|outcome| BudgetResult {
                earmark: outcome.earmark.into(),
                rent: outcome.rent.into(),
            })
            .collect())
    }

    pub fn discounted_flows(
        device: &Device,
        inputs: &[DiscountPlan],
    ) -> Result<Vec<DiscountedValue>> {
        match inputs.iter().all(|plan| plan.daily_rate <= FINANCE_SCALE) {
            true => Ok(()),
            false => Err(anyhow!("discount rate exceeds fixed-point domain")),
        }?;
        let segmented = Segmented::new(inputs, |plan| {
            plan.flows.iter().map(DiscountFlowRecord::from)
        });
        let records = inputs
            .iter()
            .zip(&segmented.segments)
            .map(|(plan, segment)| DiscountRecord {
                first: segment.first,
                count: segment.count,
                rate: plan.daily_rate,
            })
            .collect::<Vec<_>>();
        let records = device.record_tensor(&records);
        let flows = device.record_tensor(&segmented.entries);
        let batch = GpuBatch::<DiscountOutcome>::new(device, inputs.len());
        DiscountEvaluation::launch_elements(
            device,
            inputs.len(),
            FlowInputLaunch {
                plans: records.buffer_arg(),
                flows: flows.buffer_arg(),
                output: batch.output().buffer_arg(),
                control: batch.control().buffer_arg(),
                count: batch.count(),
            },
        );
        Ok(batch
            .results(device)?
            .into_iter()
            .map(|outcome| DiscountedValue {
                lower: SignedAmount::decode(outcome.lower_sign, outcome.lower_magnitude),
                upper: SignedAmount::decode(outcome.upper_sign, outcome.upper_magnitude),
            })
            .collect())
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct PolicyInput {
    pub input: Box<[u32]>,
    pub output: Box<[u32]>,
    pub control: Box<[Atomic<u32>]>,
    pub count: u32,
}

pub(super) struct LendingEvaluation;

pub(super) struct BudgetEvaluation;

#[cube]
impl Kernel for LendingEvaluation {
    type Input = PolicyInput;

    fn execute(mut input: PolicyInput) {
        let id = ABSOLUTE_POS as u32;
        if id < input.count {
            let record = RecordView::at(&input.input, id as usize * LendingRecord::WORDS);
            let mut faults = KernelFaults::none();
            let value = super::credit::CreditTerms {
                requested: record.amount(LendingRecord::REQUESTED),
                term: record.number(LendingRecord::TERM),
                rate: record.number(LendingRecord::RATE),
                surplus: record.amount(LendingRecord::SURPLUS),
                debt_service: record.amount(LendingRecord::DEBT_SERVICE),
                service_fraction: record.number(LendingRecord::SERVICE_FRACTION),
                advance: record.number(LendingRecord::ADVANCE),
                collateral: record.amount(LendingRecord::COLLATERAL),
                secured: record.amount(LendingRecord::SECURED),
            }
            .limit(
                &super::credit::CreditCapacity {
                    equity: record.amount(LendingRecord::EQUITY),
                    minimum_capital: record.number(LendingRecord::MINIMUM_CAPITAL),
                    risk_assets: record.amount(LendingRecord::RISK_ASSETS),
                    risk_weight: record.number(LendingRecord::RISK_WEIGHT),
                    liquidity: record.amount(LendingRecord::LIQUIDITY),
                },
                &mut faults,
            );
            faults.record(&input.control);
            RecordViewMut::at(&mut input.output, id as usize * LendingOutcome::WORDS)
                .set_amount(LendingOutcome::AMOUNT, value);
        }
    }
}

#[cube]
impl Kernel for BudgetEvaluation {
    type Input = PolicyInput;

    fn execute(mut input: PolicyInput) {
        let id = ABSOLUTE_POS as u32;
        if id < input.count {
            let record = RecordView::at(&input.input, id as usize * BudgetRecord::WORDS);
            let earmark = minimum(
                positive(
                    record.amount(BudgetRecord::TARGET),
                    record.amount(BudgetRecord::EARMARKED),
                ),
                record.amount(BudgetRecord::FREE_CASH),
            );
            let rent_base = minimum(
                positive(
                    record.amount(BudgetRecord::BEFORE_RENT),
                    record.amount(BudgetRecord::RETAINED),
                ),
                record.amount(BudgetRecord::BUDGET),
            );
            let rent = ratio(
                rent_base,
                record.number(BudgetRecord::FRACTION),
                FINANCE_SCALE,
            );
            rent.faults.record(&input.control);
            let mut outcome =
                RecordViewMut::at(&mut input.output, id as usize * BudgetOutcome::WORDS);
            outcome.set_amount(BudgetOutcome::EARMARK, earmark);
            outcome.set_amount(BudgetOutcome::RENT, rent.value);
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct FlowInput {
    pub plans: Box<[u32]>,
    pub flows: Box<[u32]>,
    pub output: Box<[u32]>,
    pub control: Box<[Atomic<u32>]>,
    pub count: u32,
}

pub(super) struct FundingEvaluation;

pub(super) struct DiscountEvaluation;

#[cube]
impl Kernel for FundingEvaluation {
    type Input = FlowInput;

    fn execute(mut input: FlowInput) {
        let id = ABSOLUTE_POS as u32;
        if id < input.count {
            let plan = RecordView::at(&input.plans, id as usize * PlanRecord::WORDS);
            let first = plan.number(PlanRecord::FIRST);
            let end = first + plan.number(PlanRecord::COUNT);
            let mut outflows = zero();
            let mut receipts = zero();
            let mut need = plan.amount(PlanRecord::CUSHION);
            for index in first..end {
                let flow = RecordView::at(&input.flows, index as usize * FlowRecord::WORDS);
                let outgoing = plus(outflows, flow.amount(FlowRecord::OUTFLOW));
                let incoming = plus(receipts, flow.amount(FlowRecord::RECEIPT));
                outgoing
                    .faults
                    .union(incoming.faults)
                    .record(&input.control);
                outflows = outgoing.value;
                receipts = incoming.value;
                let required = plus(outflows, flow.amount(FlowRecord::CUSHION));
                required.faults.record(&input.control);
                need = maximum(need, positive(required.value, receipts));
            }
            let mut outcome =
                RecordViewMut::at(&mut input.output, id as usize * FundingOutcome::WORDS);
            outcome.set_amount(FundingOutcome::OPENING_NEED, need);
            outcome.set_amount(
                FundingOutcome::GAP,
                positive(need, plan.amount(PlanRecord::CASH)),
            );
        }
    }
}

#[cube]
impl Kernel for DiscountEvaluation {
    type Input = FlowInput;

    fn execute(mut input: FlowInput) {
        let id = ABSOLUTE_POS as u32;
        if id < input.count {
            let plan = RecordView::at(&input.plans, id as usize * DiscountRecord::WORDS);
            let first = plan.number(DiscountRecord::FIRST);
            let end = first + plan.number(DiscountRecord::COUNT);
            let denominator = FINANCE_SCALE + plan.number(DiscountRecord::RATE);
            let mut lower_weight = u32::new(comptime!(i64::from(DISCOUNT_SCALE)));
            let mut upper_weight = u32::new(comptime!(i64::from(DISCOUNT_SCALE)));
            let mut receipt_lower = zero();
            let mut receipt_upper = zero();
            let mut outflow_lower = zero();
            let mut outflow_upper = zero();
            for index in first..end {
                if index > first {
                    lower_weight =
                        divide(times32(lower_weight, FINANCE_SCALE), denominator).extract(0usize);
                    upper_weight = discount_ceil(
                        ticks(upper_weight, 0),
                        FINANCE_SCALE,
                        denominator,
                        &input.control,
                    )
                    .extract(0usize);
                }
                let flow = RecordView::at(&input.flows, index as usize * DiscountFlowRecord::WORDS);
                let receipt = flow.amount(DiscountFlowRecord::RECEIPT);
                let outflow = flow.amount(DiscountFlowRecord::OUTFLOW);
                let r_lower = ratio(receipt, lower_weight, DISCOUNT_SCALE);
                let o_lower = ratio(outflow, lower_weight, DISCOUNT_SCALE);
                let r_upper = discount_ceil(receipt, upper_weight, DISCOUNT_SCALE, &input.control);
                let o_upper = discount_ceil(outflow, upper_weight, DISCOUNT_SCALE, &input.control);
                let next_r_lower = plus(receipt_lower, r_lower.value);
                let next_r_upper = plus(receipt_upper, r_upper);
                let next_o_lower = plus(outflow_lower, o_lower.value);
                let next_o_upper = plus(outflow_upper, o_upper);
                r_lower
                    .faults
                    .union(o_lower.faults)
                    .union(next_r_lower.faults)
                    .union(next_r_upper.faults)
                    .union(next_o_lower.faults)
                    .union(next_o_upper.faults)
                    .record(&input.control);
                receipt_lower = next_r_lower.value;
                receipt_upper = next_r_upper.value;
                outflow_lower = next_o_lower.value;
                outflow_upper = next_o_upper.value;
            }
            let mut outcome =
                RecordViewMut::at(&mut input.output, id as usize * DiscountOutcome::WORDS);
            signed_difference(
                &mut outcome,
                DiscountOutcome::LOWER_SIGN,
                DiscountOutcome::LOWER_MAGNITUDE,
                receipt_lower,
                outflow_upper,
            );
            signed_difference(
                &mut outcome,
                DiscountOutcome::UPPER_SIGN,
                DiscountOutcome::UPPER_MAGNITUDE,
                receipt_upper,
                outflow_lower,
            );
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct PoolInput {
    pub plans: Box<[u32]>,
    pub demands: Box<[u32]>,
    pub output: Box<[u32]>,
    pub remaining: Box<[u32]>,
    pub count: u32,
}

pub(super) struct PoolAllocation;

#[cube]
impl Kernel for PoolAllocation {
    type Input = PoolInput;

    fn execute(mut input: PoolInput) {
        let id = ABSOLUTE_POS as u32;
        if id < input.count {
            let pool = RecordView::at(&input.plans, id as usize * PoolRecord::WORDS);
            let first = pool.number(PoolRecord::FIRST);
            let end = first + pool.number(PoolRecord::COUNT);
            let mut capacity = pool.amount(PoolRecord::CAPACITY);
            for index in first..end {
                let fill = minimum(capacity, load(&mut input.demands, index));
                store(&mut input.output, index, fill);
                capacity = minus(capacity, fill);
            }
            store(&mut input.remaining, id, capacity);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    struct Draws(u64);

    impl Draws {
        fn next(&mut self, bound: u64) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 17) % bound
        }

        fn word(&mut self, bound: u64) -> u32 {
            self.next(bound) as u32
        }
    }

    fn signed(amount: SignedAmount) -> i128 {
        match amount {
            SignedAmount::Negative(amount) => -i128::from(amount),
            SignedAmount::Zero => 0,
            SignedAmount::Positive(amount) => i128::from(amount),
        }
    }

    fn lending_input(draws: &mut Draws) -> LendingInput {
        LendingInput {
            requested: draws.next(1 << 40),
            term: 1 + draws.word(36_500),
            rate: draws.word(1001),
            surplus: draws.next(1 << 32),
            debt_service: draws.next(1 << 30),
            service_fraction: draws.word(1001),
            advance: draws.word(1001),
            collateral: draws.next(1 << 36),
            secured: draws.next(1 << 30),
            equity: draws.next(1 << 36),
            minimum_capital: 1 + draws.word(1000),
            risk_assets: draws.next(1 << 36),
            risk_weight: 1 + draws.word(10_000),
            liquidity: draws.next(1 << 40),
        }
    }

    fn funding_plan(draws: &mut Draws) -> FundingPlan {
        let count = draws.next(12);
        let flows = (0..count)
            .scan(0u32, |day, _| {
                *day += draws.word(3);
                Some(*day)
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|day| CashFlow {
                day,
                outflow: draws.next(1 << 34),
                receipt: draws.next(1 << 34),
                cushion: draws.next(1 << 30),
            })
            .collect();
        FundingPlan {
            opening_cash: draws.next(1 << 36),
            opening_cushion: draws.next(1 << 30),
            flows,
        }
    }

    fn divisible_pool(draws: &mut Draws) -> DivisiblePool {
        let count = draws.next(10);
        DivisiblePool {
            capacity: draws.next(1 << 36),
            demands: (0..count).map(|_| draws.next(1 << 34)).collect(),
        }
    }

    fn budget_policy(draws: &mut Draws) -> BudgetPolicy {
        BudgetPolicy {
            replacement_target: draws.next(1 << 36),
            earmarked: draws.next(1 << 36),
            free_cash: draws.next(1 << 36),
            rent_fraction: draws.word(1001),
            before_rent: draws.next(1 << 36),
            retained: draws.next(1 << 36),
            rent_budget: draws.next(1 << 36),
        }
    }

    fn discount_plan(draws: &mut Draws) -> DiscountPlan {
        let count = draws.next(20);
        DiscountPlan {
            daily_rate: draws.word(1001),
            flows: (0..count)
                .map(|_| DiscountFlow {
                    receipt: draws.next(1 << 34),
                    outflow: draws.next(1 << 34),
                })
                .collect(),
        }
    }

    #[test]
    fn batch_policies_reproduce_recorded_results_on_gpu() -> Result<()> {
        let device = crate::simulation::tests::device(64)?;
        let mut draws = Draws(7);
        let lending = (0..97)
            .map(|_| lending_input(&mut draws))
            .collect::<Vec<_>>();
        let funding = (0..23)
            .map(|_| funding_plan(&mut draws))
            .collect::<Vec<_>>();
        let pools = (0..19)
            .map(|_| divisible_pool(&mut draws))
            .collect::<Vec<_>>();
        let budgets = (0..31)
            .map(|_| budget_policy(&mut draws))
            .collect::<Vec<_>>();
        let discounts = (0..17)
            .map(|_| discount_plan(&mut draws))
            .collect::<Vec<_>>();
        let numbers = FinancePolicies::lending(&device, &lending)?
            .into_iter()
            .map(|result| i128::from(result.amount))
            .chain(
                FinancePolicies::funding(&device, &funding)?
                    .into_iter()
                    .flat_map(|result| [result.opening_need, result.gap].map(i128::from)),
            )
            .chain(
                FinancePolicies::pools(&device, &pools)?
                    .into_iter()
                    .flat_map(|result| {
                        result
                            .fills
                            .into_iter()
                            .chain([result.remaining])
                            .map(i128::from)
                            .collect::<Vec<_>>()
                    }),
            )
            .chain(
                FinancePolicies::budgets(&device, &budgets)?
                    .into_iter()
                    .flat_map(|result| [result.earmark, result.rent].map(i128::from)),
            )
            .chain(
                FinancePolicies::discounted_flows(&device, &discounts)?
                    .into_iter()
                    .flat_map(|result| [signed(result.lower), signed(result.upper)]),
            )
            .collect::<Vec<_>>();
        let digest = crate::arithmetic::hex(&Sha256::digest(format!("{numbers:?}")));
        assert_eq!(
            (numbers.len(), digest.as_str()),
            (
                345,
                "49af1679265666739ce6f0367e1bcd438c8b1c5e7b41b303060368732b001fb5"
            )
        );
        let empty = (
            FinancePolicies::lending(&device, &[])?.len(),
            FinancePolicies::funding(&device, &[])?.len(),
            FinancePolicies::pools(&device, &[])?.len(),
            FinancePolicies::budgets(&device, &[])?.len(),
            FinancePolicies::discounted_flows(&device, &[])?.len(),
        );
        assert_eq!(empty, (0, 0, 0, 0, 0));
        let mut invalid = lending_input(&mut draws);
        invalid.term = 0;
        assert!(FinancePolicies::lending(&device, &[invalid]).is_err());
        let mut unordered = funding_plan(&mut draws);
        unordered.flows = vec![
            CashFlow {
                day: 2,
                outflow: 1,
                receipt: 0,
                cushion: 0,
            },
            CashFlow {
                day: 1,
                outflow: 1,
                receipt: 0,
                cushion: 0,
            },
        ];
        assert!(FinancePolicies::funding(&device, &[unordered]).is_err());
        let mut excessive = budget_policy(&mut draws);
        excessive.rent_fraction = FINANCE_SCALE + 1;
        assert!(FinancePolicies::budgets(&device, &[excessive]).is_err());
        let mut steep = discount_plan(&mut draws);
        steep.daily_rate = FINANCE_SCALE + 1;
        assert!(FinancePolicies::discounted_flows(&device, &[steep]).is_err());
        let overflow = DivisiblePool {
            capacity: u64::MAX,
            demands: vec![u64::MAX, 1],
        };
        assert_eq!(
            FinancePolicies::pools(&device, &[overflow])?,
            [PoolResult {
                fills: vec![u64::MAX, 0],
                remaining: 0
            }]
        );
        Ok(())
    }
}
