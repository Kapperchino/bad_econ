use super::{
    BARGAINING_SCALE, BASE_REFUSAL, MAXIMUM_COVER_MILLIDAYS, REFUSAL_SCALE, RequestLayout,
    ResultLayout, UNFUNDED_REFUSAL,
};
use crate::simulation::{
    gpu::batch::{RECORD, RECORD_WORD, RecordTiles},
    storage::{
        flags::KernelFaults,
        tiles::{CellMut, Row, RowMut},
        words::*,
    },
    system::{Kernel, Partitioning},
};
use cubecl::prelude::*;

#[cube]
fn kept(checked: CheckedTicks, faults: &mut KernelFaults) -> Ticks {
    faults.insert(checked.faults);
    checked.value
}

#[cube]
fn add(left: Ticks, right: Ticks, faults: &mut KernelFaults) -> Ticks {
    kept(plus(left, right), faults)
}

#[cube]
fn ceil_ratio(value: Ticks, numerator: u32, denominator: u32, faults: &mut KernelFaults) -> Ticks {
    kept(
        CheckedTicks::ceiling_ratio(value, numerator, denominator),
        faults,
    )
}

#[cube]
fn grid_floor(value: Ticks, quantum: u32, faults: &mut KernelFaults) -> Ticks {
    kept(times(divide(value, quantum), quantum), faults)
}

#[cube]
fn grid_ceil(value: Ticks, quantum: u32, faults: &mut KernelFaults) -> Ticks {
    let ceiling = ceil_ratio(value, 1, quantum, faults);
    kept(times(ceiling, quantum), faults)
}

#[cube]
pub fn inverse_bracket(
    threshold: Ticks,
    net_at_threshold: Ticks,
    slope: u32,
    target: Ticks,
    faults: &mut KernelFaults,
) -> Ticks {
    let lifted = ceil_ratio(
        positive(target, net_at_threshold),
        BARGAINING_SCALE,
        slope,
        faults,
    );
    add(threshold, lifted, faults)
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
    pub fn quote(&self, faults: &mut KernelFaults) -> WageQuote {
        let hourly = ceil_ratio(self.gross_needed, 1, self.payable_hours, faults);
        let floor = grid_ceil(maximum(self.legal, hourly), self.quantum, faults);
        let cap = kept(
            ratio(
                self.funded,
                BARGAINING_SCALE,
                (BARGAINING_SCALE + self.employer_charge) * self.payable_hours,
            ),
            faults,
        );
        WageQuote {
            minimum: floor,
            maximum: grid_floor(cap, self.quantum, faults),
        }
    }
}

#[cube]
pub fn employer_ceiling(
    receipts: Ticks,
    nonlabor: Ticks,
    contingency: Ticks,
    budget: Ticks,
    faults: &mut KernelFaults,
) -> Ticks {
    minimum(
        positive(receipts, add(nonlabor, contingency, faults)),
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
    pub fn quote(&self, faults: &mut KernelFaults) -> HouseholdQuote {
        let base = positive(self.cash_cost, self.funded_other);
        let hours = self.participating_adults * self.normal_day;
        let anchor = ceil_ratio(base, 1, hours, faults);
        let refusal = refusal_rate(
            equal(self.cash_cost, zero()),
            min(self.cover_millidays, MAXIMUM_COVER_MILLIDAYS),
        );
        let required = ceil_ratio(base, refusal, REFUSAL_SCALE * hours, faults);
        HouseholdQuote {
            anchor,
            required_net: add(required, self.work_cost, faults),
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
        faults: &mut KernelFaults,
    ) -> Ticks {
        let difference = minus(maximum(first, desired), minimum(first, desired));
        let upward = kept(ratio(difference, weight, BARGAINING_SCALE), faults);
        let downward = ceil_ratio(difference, weight, BARGAINING_SCALE, faults);
        let rising = plus(first, upward);
        faults.insert(KernelFaults::when(!lt(desired, first), rising.faults));
        let blended = select(lt(desired, first), minus(first, downward), rising.value);
        minimum(
            maximum(grid_floor(blended, quantum, faults), self.minimum),
            self.maximum,
        )
    }
}

pub(super) struct BargainingEvaluation;

#[cube]
impl Kernel for BargainingEvaluation {
    type Input = RecordTiles;

    fn execute(mut input: RecordTiles, space: &Partitioning) {
        let records = input.records.tile(space);
        let output = input.output.tile_mut(space);
        let fault_cells = input.faults.tile_mut(space);
        for group in space {
            for unit in &group {
                if (unit.origin(RECORD) as u32) < input.count {
                    let request = Row::of(&records.at(&unit), RECORD_WORD);
                    let mut faults = KernelFaults::none();
                    let gross = inverse_bracket(
                        request.amount(RequestLayout::THRESHOLD),
                        request.amount(RequestLayout::NET_THRESHOLD),
                        request.number(RequestLayout::SLOPE),
                        request.amount(RequestLayout::TARGET),
                        &mut faults,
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
                    .quote(&mut faults);
                    let ceiling = employer_ceiling(
                        request.amount(RequestLayout::RECEIPTS),
                        request.amount(RequestLayout::NONLABOR),
                        request.amount(RequestLayout::CONTINGENCY),
                        request.amount(RequestLayout::BUDGET),
                        &mut faults,
                    );
                    let household = KernelHousehold {
                        cash_cost: request.amount(RequestLayout::CASH_COST),
                        funded_other: request.amount(RequestLayout::FUNDED_OTHER),
                        participating_adults: request.number(RequestLayout::ADULTS),
                        normal_day: request.number(RequestLayout::NORMAL_DAY),
                        cover_millidays: request.number(RequestLayout::COVER),
                        work_cost: request.amount(RequestLayout::WORK_COST),
                    }
                    .quote(&mut faults);
                    let weight = KernelBargainingFactors {
                        mandate: request.number(RequestLayout::MANDATE),
                        withdrawal: request.number(RequestLayout::WITHDRAWAL),
                        alternatives: request.number(RequestLayout::ALTERNATIVES),
                        concentration: request.number(RequestLayout::CONCENTRATION),
                        replacements: request.number(RequestLayout::REPLACEMENTS),
                    }
                    .weight();
                    let available = !lt(wages.maximum, wages.minimum);
                    let mut offer_faults = KernelFaults::none();
                    let offer = wages.second_offer(
                        request.amount(RequestLayout::FIRST),
                        request.amount(RequestLayout::DESIRED),
                        weight,
                        request.number(RequestLayout::QUANTUM),
                        &mut offer_faults,
                    );
                    faults.insert(KernelFaults::when(available, offer_faults));
                    let second = select(available, offer, zero());
                    let mut result = RowMut::of(output.at(&unit));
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
                    CellMut::of(fault_cells.at(&unit)).set(faults.bits());
                }
            }
        }
    }
}
