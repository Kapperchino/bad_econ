use super::model::{Contraction, Scale, SolveBudget};
use super::tables::*;
use bad_econ_core::model::prelude::*;
use bad_econ_core::{
    fault::{ArithmeticOverflow, FaultId, Faults},
    model,
    overall::Overall,
    parameters,
    table::Ref,
};

#[parameters]
pub(super) struct Scaling {
    scale: f32,
}

#[parameters]
pub(super) struct Pivot {
    reference: u32,
    scale: f32,
}

impl Pivot {
    pub(super) fn new(reference: usize, scale: Scale) -> Self {
        Self {
            reference: reference as u32,
            scale: scale.units(),
        }
    }
}

#[parameters]
pub(super) struct Contracting {
    numerator: u32,
    denominator: u32,
    tolerance: f32,
}

impl Contracting {
    pub(super) fn new(certificate: &Contraction, budget: SolveBudget) -> Self {
        Self {
            numerator: certificate.numerator,
            denominator: certificate.denominator,
            tolerance: budget.weighted_tolerance as f32,
        }
    }
}

#[parameters]
pub(super) struct Comparing {
    living: f32,
    scale: f32,
}

#[calculation]
fn in_range(value: f32, faults: &mut Faults) -> f32 {
    faults.raise(
        const { FaultId::of::<ArithmeticOverflow>() },
        !(value >= 0.0 && value < 18446744073709551616.0),
    );
    value
}

#[calculation]
fn sum(held: f32, added: f32, faults: &mut Faults) -> f32 {
    let held = in_range(held, faults);
    in_range(held + added, faults)
}

#[calculation]
fn signed_in_range(difference: f32, faults: &mut Faults) -> f32 {
    in_range(f32::abs(difference), faults);
    difference
}

#[model]
pub(super) fn rescale(image: &mut Image, scaling: Scaling, mut faults: Faults) {
    let lower = in_range(image.lower / scaling.scale, &mut faults);
    let upper = in_range(image.upper / scaling.scale, &mut faults);
    image.lower = lower;
    image.upper = upper;
}

#[model]
pub(super) fn add_operand(image: &mut Image, operands: Operands, mut faults: Faults) {
    let operand = operands.at(Ref::<Operand>::beside::<Image>(image.id()));
    let lower = sum(image.lower, operand.lower(), &mut faults);
    let upper = sum(image.upper, operand.upper(), &mut faults);
    image.lower = lower;
    image.upper = upper;
}

#[model]
pub(super) fn iterate(
    unknown: &mut Unknown,
    images: Images,
    operands: Operands,
    mut faults: Faults,
) {
    let image = images.at(Ref::<Image>::beside::<Unknown>(unknown.id()));
    let operand = operands.at(Ref::<Operand>::beside::<Unknown>(unknown.id()));
    let lower = sum(image.lower(), operand.lower(), &mut faults);
    let upper = sum(image.upper(), operand.upper(), &mut faults);
    unknown.lower = lower;
    unknown.upper = upper;
}

#[model]
pub(super) fn certify(
    equation: &mut Equation,
    images: Images,
    contraction: Contracting,
    mut faults: Faults,
) {
    let image = images.at(Ref::<Image>::beside::<Equation>(equation.id()));
    let lower = in_range(image.lower(), &mut faults);
    let upper = in_range(image.upper(), &mut faults);
    let weight = equation.weight;
    let numerator = contraction.numerator as f32;
    let denominator = contraction.denominator as f32;
    equation.contracting = numerator < denominator && upper <= weight * numerator / denominator;
    equation.expanding = lower >= weight;
}

#[model]
pub(super) fn measure_residual(equation: &mut Equation, images: Images, unknowns: Unknowns) {
    let image = images.at(Ref::<Image>::beside::<Equation>(equation.id()));
    let unknown = unknowns.at(Ref::<Unknown>::beside::<Equation>(equation.id()));
    let farthest = max(
        f32::abs(image.lower() - unknown.lower()),
        f32::abs(image.upper() - unknown.upper()),
    );
    let weight = equation.weight;
    equation.residual = farthest / weight;
}

#[model]
pub(super) fn judge_solution(
    verdict: &mut Verdict,
    contracting: Overall<equation::contracting>,
    expanding: Overall<equation::expanding>,
    residual: Overall<equation::residual>,
    contraction: Contracting,
    mut faults: Faults,
) {
    let slack = (contraction.denominator - contraction.numerator) as f32;
    let error = in_range(
        max(residual.most, 0.0) * contraction.denominator as f32 / slack,
        &mut faults,
    );
    verdict.error = error;
    if !contracting.least || error > contraction.tolerance {
        verdict.status = AnalyticStatus::Unresolved;
    }
    if !contracting.least && expanding.least {
        verdict.status = AnalyticStatus::Inadmissible;
    }
}

#[model]
pub(super) fn widen(
    unknown: &mut Unknown,
    equations: Equations,
    verdicts: Verdicts,
    mut faults: Faults,
) {
    let verdict = verdicts.at(Ref::<Verdict>::new(0u32));
    if verdict.status() == AnalyticStatus::Available {
        let equation = equations.at(Ref::<Equation>::beside::<Unknown>(unknown.id()));
        let margin = in_range(verdict.error() * equation.weight(), &mut faults);
        let lower = max(unknown.lower - margin, 0.0);
        let upper = in_range(unknown.upper + margin, &mut faults);
        unknown.lower = lower;
        unknown.upper = upper;
    }
}

#[model]
pub(super) fn judge_divisor(verdict: &mut Verdict, operands: Operands, pivot: Pivot) {
    let divisor = operands.at(Ref::<Operand>::new(pivot.reference));
    if divisor.lower() == 0.0 {
        verdict.status = AnalyticStatus::Unresolved;
    }
    if divisor.upper() == 0.0 {
        verdict.status = AnalyticStatus::Inapplicable;
    }
}

#[model]
pub(super) fn normalize(image: &mut Image, operands: Operands, pivot: Pivot, mut faults: Faults) {
    let divisor = operands.at(Ref::<Operand>::new(pivot.reference));
    if divisor.lower() > 0.0 {
        let value = operands.at(Ref::<Operand>::beside::<Image>(image.id()));
        let lower = in_range(value.lower() * pivot.scale / divisor.upper(), &mut faults);
        let upper = in_range(value.upper() * pivot.scale / divisor.lower(), &mut faults);
        let reference = image.id().row() == pivot.reference;
        image.lower = select(reference, pivot.scale, lower);
        image.upper = select(reference, pivot.scale, upper);
    }
}

#[model]
pub(super) fn invert(image: &mut Image, operands: Operands, pivot: Pivot, mut faults: Faults) {
    let divisor = operands.at(Ref::<Operand>::new(pivot.reference));
    if divisor.lower() > 0.0 {
        let lower = in_range(pivot.scale * pivot.scale / divisor.upper(), &mut faults);
        let upper = in_range(pivot.scale * pivot.scale / divisor.lower(), &mut faults);
        image.lower = lower;
        image.upper = upper;
    }
}

#[model]
pub(super) fn compare(
    comparison: &mut Comparison,
    operands: Operands,
    comparing: Comparing,
    mut faults: Faults,
) {
    let requirement = operands.at(Ref::<Operand>::new(0u32));
    let lower = requirement.lower();
    let upper = requirement.upper();
    let living = comparing.living;
    let scale = comparing.scale;
    comparison.surplus_low = signed_in_range(f32::floor(living - upper), &mut faults);
    comparison.surplus_high = signed_in_range(f32::ceil(living - lower), &mut faults);
    if lower > 0.0 {
        let low = f32::floor(living * scale / upper - scale);
        let high = f32::ceil(living * scale / lower - scale);
        comparison.rate_low = signed_in_range(low, &mut faults);
        comparison.rate_high = signed_in_range(high, &mut faults);
    }
}
