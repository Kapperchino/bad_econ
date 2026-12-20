use super::model::{Contraction, Scale, SolveBudget};
use super::tables::*;
use bad_econ_core::{
    fault::{ArithmeticOverflow, FaultId, Faults},
    overall::Overall,
    parameters, system,
    table::Ref,
};
use cubecl::prelude::*;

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

#[cube]
fn in_range(value: f32, faults: &mut Faults) -> f32 {
    faults.raise(
        comptime!(FaultId::of::<ArithmeticOverflow>()),
        !(value >= 0.0 && value < 18446744073709551616.0),
    );
    value
}

#[cube]
fn sum(held: f32, added: f32, faults: &mut Faults) -> f32 {
    let held = in_range(held, faults);
    in_range(held + added, faults)
}

#[cube]
fn rounded_down(difference: f32, faults: &mut Faults) -> f32 {
    let rounded = f32::floor(difference);
    in_range(f32::abs(rounded), faults);
    rounded
}

#[cube]
fn rounded_up(difference: f32, faults: &mut Faults) -> f32 {
    let rounded = f32::ceil(difference);
    in_range(f32::abs(rounded), faults);
    rounded
}

#[system(over = Image)]
pub(super) fn rescale(mut image: ImageRow, scaling: Scaling, mut faults: Faults) {
    let lower = in_range(image.lower() / scaling.scale, &mut faults);
    let upper = in_range(image.upper() / scaling.scale, &mut faults);
    image.set_lower(lower);
    image.set_upper(upper);
}

#[system(over = Image)]
pub(super) fn add_operand(mut image: ImageRow, operands: Operands, mut faults: Faults) {
    let operand = operands.at(Ref::<Operand>::beside::<Image>(image.id()));
    let lower = sum(image.lower(), operand.lower(), &mut faults);
    let upper = sum(image.upper(), operand.upper(), &mut faults);
    image.set_lower(lower);
    image.set_upper(upper);
}

#[system(over = Unknown)]
pub(super) fn iterate(
    mut unknown: UnknownRow,
    images: Images,
    operands: Operands,
    mut faults: Faults,
) {
    let image = images.at(Ref::<Image>::beside::<Unknown>(unknown.id()));
    let operand = operands.at(Ref::<Operand>::beside::<Unknown>(unknown.id()));
    let lower = sum(image.lower(), operand.lower(), &mut faults);
    let upper = sum(image.upper(), operand.upper(), &mut faults);
    unknown.set_lower(lower);
    unknown.set_upper(upper);
}

#[system(over = Equation)]
pub(super) fn certify(
    mut equation: EquationRow,
    images: Images,
    contraction: Contracting,
    mut faults: Faults,
) {
    let image = images.at(Ref::<Image>::beside::<Equation>(equation.id()));
    let lower = in_range(image.lower(), &mut faults);
    let upper = in_range(image.upper(), &mut faults);
    let weight = equation.weight();
    let numerator = contraction.numerator as f32;
    let denominator = contraction.denominator as f32;
    equation.set_contracting(numerator < denominator && upper <= weight * numerator / denominator);
    equation.set_expanding(lower >= weight);
}

#[system(over = Equation)]
pub(super) fn measure_residual(mut equation: EquationRow, images: Images, unknowns: Unknowns) {
    let image = images.at(Ref::<Image>::beside::<Equation>(equation.id()));
    let unknown = unknowns.at(Ref::<Unknown>::beside::<Equation>(equation.id()));
    let farthest = max(
        f32::abs(image.lower() - unknown.lower()),
        f32::abs(image.upper() - unknown.upper()),
    );
    let weight = equation.weight();
    equation.set_residual(farthest / weight);
}

#[system(over = Verdict)]
pub(super) fn judge_solution(
    mut verdict: VerdictRow,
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
    verdict.set_error(error);
    if !contracting.least || error > contraction.tolerance {
        verdict.set_status(AnalyticStatus::Unresolved);
    }
    if !contracting.least && expanding.least {
        verdict.set_status(AnalyticStatus::Inadmissible);
    }
}

#[system(over = Unknown)]
pub(super) fn widen(
    mut unknown: UnknownRow,
    equations: Equations,
    verdicts: Verdicts,
    mut faults: Faults,
) {
    let verdict = verdicts.at(Ref::<Verdict>::new(0u32));
    if verdict.status() == AnalyticStatus::Available {
        let equation = equations.at(Ref::<Equation>::beside::<Unknown>(unknown.id()));
        let margin = in_range(verdict.error() * equation.weight(), &mut faults);
        let lower = max(unknown.lower() - margin, 0.0);
        let upper = in_range(unknown.upper() + margin, &mut faults);
        unknown.set_lower(lower);
        unknown.set_upper(upper);
    }
}

#[system(over = Verdict)]
pub(super) fn judge_divisor(mut verdict: VerdictRow, operands: Operands, pivot: Pivot) {
    let divisor = operands.at(Ref::<Operand>::new(pivot.reference));
    if divisor.lower() == 0.0 {
        verdict.set_status(AnalyticStatus::Unresolved);
    }
    if divisor.upper() == 0.0 {
        verdict.set_status(AnalyticStatus::Inapplicable);
    }
}

#[system(over = Image)]
pub(super) fn normalize(mut image: ImageRow, operands: Operands, pivot: Pivot, mut faults: Faults) {
    let divisor = operands.at(Ref::<Operand>::new(pivot.reference));
    if divisor.lower() > 0.0 {
        let value = operands.at(Ref::<Operand>::beside::<Image>(image.id()));
        let lower = in_range(value.lower() * pivot.scale / divisor.upper(), &mut faults);
        let upper = in_range(value.upper() * pivot.scale / divisor.lower(), &mut faults);
        let reference = image.id().row() == pivot.reference;
        image.set_lower(select(reference, pivot.scale, lower));
        image.set_upper(select(reference, pivot.scale, upper));
    }
}

#[system(over = Image)]
pub(super) fn invert(mut image: ImageRow, operands: Operands, pivot: Pivot, mut faults: Faults) {
    let divisor = operands.at(Ref::<Operand>::new(pivot.reference));
    if divisor.lower() > 0.0 {
        let lower = in_range(pivot.scale * pivot.scale / divisor.upper(), &mut faults);
        let upper = in_range(pivot.scale * pivot.scale / divisor.lower(), &mut faults);
        image.set_lower(lower);
        image.set_upper(upper);
    }
}

#[system(over = Comparison)]
pub(super) fn compare(
    mut comparison: ComparisonRow,
    operands: Operands,
    comparing: Comparing,
    mut faults: Faults,
) {
    let requirement = operands.at(Ref::<Operand>::new(0u32));
    let lower = requirement.lower();
    let upper = requirement.upper();
    let living = comparing.living;
    let scale = comparing.scale;
    comparison.set_surplus_low(rounded_down(living - upper, &mut faults));
    comparison.set_surplus_high(rounded_up(living - lower, &mut faults));
    if lower > 0.0 {
        comparison.set_rate_low(rounded_down(living * scale / upper - scale, &mut faults));
        comparison.set_rate_high(rounded_up(living * scale / lower - scale, &mut faults));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Result;
    use bad_econ_compute::gpu::{floats, profiling::DeviceTimer};
    use bad_econ_core::{
        play::Play,
        world::{TableStore, World},
    };

    #[test]
    #[ignore = "GPU addition benchmark"]
    fn benchmark_f32_addition_on_gpu() -> Result<()> {
        let repeats = 64u32;
        for workgroup in [32, 64, 256] {
            let device = bad_econ_compute::testing::device(workgroup)?;
            for length in [524_288, 524_289] {
                let values = (0..length * 2)
                    .map(|i| (i % 251) as f32)
                    .collect::<Vec<_>>();
                let total = floats::upload(&device, [2, length], &values);
                let ones = floats::upload(&device, [2, length], &vec![1.0; length * 2]);
                let world = World::holding(
                    &device,
                    [
                        TableStore::laid_over::<Image>(&total, length),
                        TableStore::laid_over::<Operand>(&ones, length),
                    ],
                );
                let play = Play::new(&world);
                play.run(add_operand);
                device.sync()?;
                let timer = DeviceTimer::device(&device)?;
                (0..repeats).for_each(|_| {
                    play.run(add_operand);
                });
                let span = timer.stop(&device)?.expect("running GPU timer");
                let method = span.method();
                let elapsed = span.elapsed().expect("timed GPU additions");
                eprintln!(
                    "ADD length={length} workgroup={workgroup} timing={method} ms={:.4}",
                    elapsed.as_secs_f64() * 1000.0 / f64::from(repeats)
                );
                world.check()?;
                let expected = values
                    .iter()
                    .map(|opening| (opening + (repeats + 1) as f32).to_bits())
                    .collect::<Vec<_>>();
                assert_eq!(device.read(&total)?, expected);
            }
        }
        Ok(())
    }
}
