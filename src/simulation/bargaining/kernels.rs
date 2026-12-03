use super::{
    BARGAINING_SCALE, BASE_REFUSAL, MAXIMUM_COVER_MILLIDAYS, REFUSAL_SCALE, RequestLayout,
    ResultLayout, UNFUNDED_REFUSAL,
};
use crate::simulation::{
    storage::{
        flags::KernelFaults,
        rows::{RecordView, RecordViewMut},
        words::*,
    },
    system::Kernel,
};
use cubecl::prelude::*;

#[derive(CubeType)]
struct WageArithmetic<'a> {
    control: &'a [Atomic<u32>],
}

#[cube]
impl<'a> WageArithmetic<'a> {
    fn new(control: &'a [Atomic<u32>]) -> Self {
        WageArithmetic::<'a> { control }
    }

    fn add(&self, left: Ticks, right: Ticks) -> Ticks {
        plus(left, right).record(self.control)
    }

    fn ceil_ratio(&self, value: Ticks, numerator: u32, denominator: u32) -> Ticks {
        CheckedTicks::ceiling_ratio(value, numerator, denominator).record(self.control)
    }

    fn grid_floor(&self, value: Ticks, quantum: u32) -> Ticks {
        times(divide(value, quantum), quantum).record(self.control)
    }

    fn grid_ceil(&self, value: Ticks, quantum: u32) -> Ticks {
        times(self.ceil_ratio(value, 1, quantum), quantum).record(self.control)
    }
}

#[cube]
pub fn inverse_bracket(
    threshold: Ticks,
    net_at_threshold: Ticks,
    slope: u32,
    target: Ticks,
    control: &[Atomic<u32>],
) -> Ticks {
    let arithmetic = WageArithmetic::new(control);
    arithmetic.add(
        threshold,
        arithmetic.ceil_ratio(positive(target, net_at_threshold), BARGAINING_SCALE, slope),
    )
}

#[derive(CubeType, Clone, Copy)]
pub struct KernelWageBounds {
    pub legal: Ticks,
    pub gross_needed: Ticks,
    pub funded: Ticks,
    pub payable_hours: u32,
    pub employer_charge: u32,
    pub quantum: u32,
}

#[derive(CubeType, Clone, Copy)]
pub struct WageQuote {
    pub minimum: Ticks,
    pub maximum: Ticks,
}

#[cube]
impl KernelWageBounds {
    pub fn quote(&self, control: &[Atomic<u32>]) -> WageQuote {
        let arithmetic = WageArithmetic::new(control);
        let floor = arithmetic.grid_ceil(
            maximum(
                self.legal,
                arithmetic.ceil_ratio(self.gross_needed, 1, self.payable_hours),
            ),
            self.quantum,
        );
        let cap = ratio(
            self.funded,
            BARGAINING_SCALE,
            (BARGAINING_SCALE + self.employer_charge) * self.payable_hours,
        );
        cap.faults.record(control);
        WageQuote {
            minimum: floor,
            maximum: arithmetic.grid_floor(cap.value, self.quantum),
        }
    }
}

#[cube]
pub fn employer_ceiling(
    receipts: Ticks,
    nonlabor: Ticks,
    contingency: Ticks,
    budget: Ticks,
    control: &[Atomic<u32>],
) -> Ticks {
    let arithmetic = WageArithmetic::new(control);
    minimum(
        positive(receipts, arithmetic.add(nonlabor, contingency)),
        budget,
    )
}

#[cube]
pub fn refusal_rate(unfunded: bool, cover_millidays: u32) -> u32 {
    select(
        unfunded,
        UNFUNDED_REFUSAL,
        BASE_REFUSAL + 2 * cover_millidays,
    )
}

#[derive(CubeType, Clone, Copy)]
pub struct KernelHousehold {
    pub cash_cost: Ticks,
    pub funded_other: Ticks,
    pub participating_adults: u32,
    pub normal_day: u32,
    pub cover_millidays: u32,
    pub work_cost: Ticks,
}

#[derive(CubeType, Clone, Copy)]
pub struct HouseholdQuote {
    pub anchor: Ticks,
    pub required_net: Ticks,
}

#[cube]
impl KernelHousehold {
    pub fn quote(&self, control: &[Atomic<u32>]) -> HouseholdQuote {
        let arithmetic = WageArithmetic::new(control);
        let base = positive(self.cash_cost, self.funded_other);
        let hours = self.participating_adults * self.normal_day;
        let anchor = arithmetic.ceil_ratio(base, 1, hours);
        let refusal = refusal_rate(
            equal(self.cash_cost, zero()),
            min(self.cover_millidays, MAXIMUM_COVER_MILLIDAYS),
        );
        let required = arithmetic.ceil_ratio(base, refusal, REFUSAL_SCALE * hours);
        HouseholdQuote {
            anchor,
            required_net: arithmetic.add(required, self.work_cost),
        }
    }
}

#[derive(CubeType, Clone, Copy)]
pub struct KernelBargainingFactors {
    pub mandate: u32,
    pub withdrawal: u32,
    pub alternatives: u32,
    pub concentration: u32,
    pub replacements: u32,
}

#[cube]
impl KernelBargainingFactors {
    pub fn weight(&self) -> u32 {
        let positive_score =
            7 * BARGAINING_SCALE + 5 * self.mandate + 4 * self.withdrawal + 3 * self.alternatives;
        let negative_score = 4 * self.concentration + 3 * self.replacements;
        max(
            BARGAINING_SCALE,
            positive_score - min(positive_score, negative_score),
        ) / 20
    }
}

#[cube]
impl WageQuote {
    pub fn second_offer(
        &self,
        first: Ticks,
        desired: Ticks,
        weight: u32,
        quantum: u32,
        control: &[Atomic<u32>],
    ) -> Ticks {
        let arithmetic = WageArithmetic::new(control);
        let difference = minus(maximum(first, desired), minimum(first, desired));
        let upward = ratio(difference, weight, BARGAINING_SCALE);
        upward.faults.record(control);
        let downward = arithmetic.ceil_ratio(difference, weight, BARGAINING_SCALE);
        let rising = plus(first, upward.value);
        let mut faults = KernelFaults::none();
        if !lt(desired, first) {
            faults.insert(rising.faults);
        }
        faults.record(control);
        let blended = select(lt(desired, first), minus(first, downward), rising.value);
        minimum(
            maximum(arithmetic.grid_floor(blended, quantum), self.minimum),
            self.maximum,
        )
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct BargainingInput {
    pub requests: Box<[u32]>,
    pub output: Box<[u32]>,
    pub control: Box<[Atomic<u32>]>,
    pub count: u32,
}

pub(super) struct BargainingEvaluation;

#[cube]
impl Kernel for BargainingEvaluation {
    type Input = BargainingInput;

    fn execute(mut input: BargainingInput) {
        let index = ABSOLUTE_POS;
        if index < input.count as usize {
            let request = RecordView::at(&input.requests, index * RequestLayout::WORDS);
            let gross = inverse_bracket(
                request.amount(RequestLayout::THRESHOLD),
                request.amount(RequestLayout::NET_THRESHOLD),
                request.number(RequestLayout::SLOPE),
                request.amount(RequestLayout::TARGET),
                &input.control,
            );
            let required_gross = positive(gross, request.amount(RequestLayout::PRIOR));
            let wages = KernelWageBounds {
                legal: request.amount(RequestLayout::LEGAL),
                gross_needed: required_gross,
                funded: request.amount(RequestLayout::FUNDED),
                payable_hours: request.number(RequestLayout::HOURS),
                employer_charge: request.number(RequestLayout::EMPLOYER_CHARGE),
                quantum: request.number(RequestLayout::QUANTUM),
            }
            .quote(&input.control);
            let ceiling = employer_ceiling(
                request.amount(RequestLayout::RECEIPTS),
                request.amount(RequestLayout::NONLABOR),
                request.amount(RequestLayout::CONTINGENCY),
                request.amount(RequestLayout::BUDGET),
                &input.control,
            );
            let household = KernelHousehold {
                cash_cost: request.amount(RequestLayout::CASH_COST),
                funded_other: request.amount(RequestLayout::FUNDED_OTHER),
                participating_adults: request.number(RequestLayout::ADULTS),
                normal_day: request.number(RequestLayout::NORMAL_DAY),
                cover_millidays: request.number(RequestLayout::COVER),
                work_cost: request.amount(RequestLayout::WORK_COST),
            }
            .quote(&input.control);
            let weight = KernelBargainingFactors {
                mandate: request.number(RequestLayout::MANDATE),
                withdrawal: request.number(RequestLayout::WITHDRAWAL),
                alternatives: request.number(RequestLayout::ALTERNATIVES),
                concentration: request.number(RequestLayout::CONCENTRATION),
                replacements: request.number(RequestLayout::REPLACEMENTS),
            }
            .weight();
            let available = !lt(wages.maximum, wages.minimum);
            let second = if available {
                wages.second_offer(
                    request.amount(RequestLayout::FIRST),
                    request.amount(RequestLayout::DESIRED),
                    weight,
                    request.number(RequestLayout::QUANTUM),
                    &input.control,
                )
            } else {
                zero()
            };
            let mut result = RecordViewMut::at(&mut input.output, index * ResultLayout::WORDS);
            result.set_amount(ResultLayout::GROSS, gross);
            result.set_amount(ResultLayout::REQUIRED_GROSS, required_gross);
            result.set_amount(ResultLayout::MINIMUM_WAGE, wages.minimum);
            result.set_amount(ResultLayout::MAXIMUM_WAGE, wages.maximum);
            result.set_amount(ResultLayout::PAYROLL_CEILING, ceiling);
            result.set_amount(ResultLayout::ANCHOR, household.anchor);
            result.set_amount(ResultLayout::REQUIRED_NET, household.required_net);
            result.set_amount(ResultLayout::SECOND, second);
            result.set_number(ResultLayout::WEIGHT, weight);
            result.set_number(ResultLayout::AVAILABLE, u32::cast_from(available));
        }
    }
}
