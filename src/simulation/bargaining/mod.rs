use super::{
    Device,
    gpu::batch::GpuBatch,
    storage::rows::word_layout,
    system::{AsBufferArg, System},
};
use crate::ledger::TickLayout;
use anyhow::{Result, anyhow};

mod kernels;
pub mod negotiation;
pub use kernels::{
    HouseholdQuote, KernelBargainingFactors, KernelHousehold, KernelWageBounds, employer_ceiling,
    inverse_bracket, refusal_rate,
};

pub const BARGAINING_SCALE: u32 = 1000;
pub const REFUSAL_SCALE: u32 = 35_000;
pub const UNFUNDED_REFUSAL: u32 = 42_000;
pub const BASE_REFUSAL: u32 = 21_000;
pub const MAXIMUM_COVER_MILLIDAYS: u32 = 10_500;

#[derive(Clone, Debug)]
pub struct NetIncomeBracket {
    pub gross_threshold: u64,
    pub net_at_threshold: u64,
    pub net_slope: u32,
    pub target_net: u64,
    pub prior_gross: u64,
}

#[derive(Clone, Debug)]
pub struct WageTerms {
    pub legal: u64,
    pub funded: u64,
    pub payable_hours: u32,
    pub employer_charge: u32,
    pub quantum: u32,
}

#[derive(Clone, Debug)]
pub struct EmployerBudget {
    pub receipts: u64,
    pub nonlabor: u64,
    pub contingency: u64,
    pub budget: u64,
}

#[derive(Clone, Debug)]
pub struct HouseholdPosition {
    pub cash_cost: u64,
    pub funded_other: u64,
    pub participating_adults: u32,
    pub normal_day: u32,
    pub cover_millidays: u32,
    pub work_cost: u64,
}

#[derive(Clone, Debug)]
pub struct BargainingFactors {
    pub mandate: u32,
    pub withdrawal: u32,
    pub alternatives: u32,
    pub concentration: u32,
    pub replacements: u32,
}

#[derive(Clone, Debug)]
pub struct BargainingRequest {
    pub income: NetIncomeBracket,
    pub wage: WageTerms,
    pub employer: EmployerBudget,
    pub household: HouseholdPosition,
    pub factors: BargainingFactors,
    pub first_offer: u64,
    pub desired_offer: u64,
}

word_layout!(pub(super) struct RequestLayout {
    threshold: TickLayout => THRESHOLD,
    net_at_threshold: TickLayout => NET_THRESHOLD,
    target: TickLayout => TARGET,
    prior: TickLayout => PRIOR,
    legal: TickLayout => LEGAL,
    funded: TickLayout => FUNDED,
    receipts: TickLayout => RECEIPTS,
    nonlabor: TickLayout => NONLABOR,
    contingency: TickLayout => CONTINGENCY,
    budget: TickLayout => BUDGET,
    cash_cost: TickLayout => CASH_COST,
    funded_other: TickLayout => FUNDED_OTHER,
    work_cost: TickLayout => WORK_COST,
    first: TickLayout => FIRST,
    desired: TickLayout => DESIRED,
    slope: u32 => SLOPE,
    hours: u32 => HOURS,
    employer_charge: u32 => EMPLOYER_CHARGE,
    quantum: u32 => QUANTUM,
    adults: u32 => ADULTS,
    normal_day: u32 => NORMAL_DAY,
    cover_millidays: u32 => COVER,
    mandate: u32 => MANDATE,
    withdrawal: u32 => WITHDRAWAL,
    alternatives: u32 => ALTERNATIVES,
    concentration: u32 => CONCENTRATION,
    replacements: u32 => REPLACEMENTS,
});

impl BargainingFactors {
    fn within_scale(&self) -> bool {
        [
            self.mandate,
            self.withdrawal,
            self.alternatives,
            self.concentration,
            self.replacements,
        ]
        .into_iter()
        .all(|factor| factor <= BARGAINING_SCALE)
    }
}

impl NetIncomeBracket {
    fn invertible(&self) -> bool {
        (1..=BARGAINING_SCALE).contains(&self.net_slope) && self.target_net >= self.net_at_threshold
    }
}

impl WageTerms {
    fn payable(&self) -> Option<u32> {
        BARGAINING_SCALE
            .checked_add(self.employer_charge)
            .and_then(|charge| charge.checked_mul(self.payable_hours))
            .filter(|&payable| payable > 0)
    }
}

impl HouseholdPosition {
    fn refusal_denominator(&self) -> Option<u32> {
        self.participating_adults
            .checked_mul(self.normal_day)
            .and_then(|hours| hours.checked_mul(REFUSAL_SCALE))
            .filter(|&hours| hours > 0)
    }
}

impl TryFrom<&BargainingRequest> for RequestLayout {
    type Error = anyhow::Error;

    fn try_from(request: &BargainingRequest) -> Result<Self> {
        let admitted = request.income.invertible()
            && request.wage.quantum > 0
            && request.household.refusal_denominator().is_some()
            && request.wage.payable().is_some()
            && request.factors.within_scale();
        match admitted {
            false => Err(anyhow!(
                "invalid bargaining domain, selected income bracket, or fixed-width denominator"
            )),
            true => Ok(Self {
                threshold: request.income.gross_threshold.into(),
                net_at_threshold: request.income.net_at_threshold.into(),
                target: request.income.target_net.into(),
                prior: request.income.prior_gross.into(),
                legal: request.wage.legal.into(),
                funded: request.wage.funded.into(),
                receipts: request.employer.receipts.into(),
                nonlabor: request.employer.nonlabor.into(),
                contingency: request.employer.contingency.into(),
                budget: request.employer.budget.into(),
                cash_cost: request.household.cash_cost.into(),
                funded_other: request.household.funded_other.into(),
                work_cost: request.household.work_cost.into(),
                first: request.first_offer.into(),
                desired: request.desired_offer.into(),
                slope: request.income.net_slope,
                hours: request.wage.payable_hours,
                employer_charge: request.wage.employer_charge,
                quantum: request.wage.quantum,
                adults: request.household.participating_adults,
                normal_day: request.household.normal_day,
                cover_millidays: request.household.cover_millidays,
                mandate: request.factors.mandate,
                withdrawal: request.factors.withdrawal,
                alternatives: request.factors.alternatives,
                concentration: request.factors.concentration,
                replacements: request.factors.replacements,
            }),
        }
    }
}

word_layout!(pub(super) struct ResultLayout {
    gross: TickLayout => GROSS,
    required_gross: TickLayout => REQUIRED_GROSS,
    minimum_wage: TickLayout => MINIMUM_WAGE,
    maximum_wage: TickLayout => MAXIMUM_WAGE,
    payroll_ceiling: TickLayout => PAYROLL_CEILING,
    anchor: TickLayout => ANCHOR,
    required_net: TickLayout => REQUIRED_NET,
    second: TickLayout => SECOND,
    weight: u32 => WEIGHT,
    quote_available: u32 => AVAILABLE,
});

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BargainingResult {
    pub gross: u64,
    pub required_gross: u64,
    pub minimum_wage: u64,
    pub maximum_wage: u64,
    pub payroll_ceiling: u64,
    pub anchor: u64,
    pub required_net_rate: u64,
    pub weight: u32,
    pub second_offer: Option<u64>,
}

impl From<ResultLayout> for BargainingResult {
    fn from(result: ResultLayout) -> Self {
        Self {
            gross: result.gross.into(),
            required_gross: result.required_gross.into(),
            minimum_wage: result.minimum_wage.into(),
            maximum_wage: result.maximum_wage.into(),
            payroll_ceiling: result.payroll_ceiling.into(),
            anchor: result.anchor.into(),
            required_net_rate: result.required_net.into(),
            weight: result.weight,
            second_offer: (result.quote_available != 0).then(|| result.second.into()),
        }
    }
}

pub fn evaluate(device: &Device, requests: &[BargainingRequest]) -> Result<Vec<BargainingResult>> {
    let encoded = requests
        .iter()
        .map(RequestLayout::try_from)
        .collect::<Result<Vec<_>>>()?;
    let input = device.record_tensor(&encoded);
    let batch = GpuBatch::<ResultLayout>::new(device, requests.len());
    kernels::BargainingEvaluation::launch_elements(
        device,
        requests.len(),
        kernels::BargainingInputLaunch {
            requests: input.buffer_arg(),
            output: batch.output().buffer_arg(),
            control: batch.control().buffer_arg(),
            count: batch.count(),
        },
    );
    Ok(batch
        .results(device)?
        .into_iter()
        .map(BargainingResult::from)
        .collect())
}
