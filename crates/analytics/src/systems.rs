use super::control::{AnalyticControl, items};
use super::kernels::{
    AnalyticStatus, BOUNDS, Bounds, CertificateWords, ComparisonWords, Intervals, IntervalsLaunch,
    RangeCheck, SignedIntervalWords, StatusWord, divide_product, number, set_number,
    signed_difference, status_code, sum,
};
pub use bad_econ_compute::{
    Device,
    storage::{tiles::Words, words::Rounding},
    system::Members,
};
use bad_econ_core::{
    system,
    system::{Config, dispatch},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

#[derive(CubeType, CubeLaunch)]
pub(super) struct RescaleInput {
    values: Intervals,
    overflow: Words,
    scale: f32,
    count: u32,
}

pub(super) fn launch_rescaling(
    device: &Device,
    values: &CubeTensor,
    control: &AnalyticControl,
    scale: f32,
) {
    let count = values.meta.num_elements() / BOUNDS;
    if count > 0 {
        dispatch::<_, RescaleInput>(device, rescale_vector, items(device, count), || {
            RescaleInputLaunch {
                values: IntervalsLaunch::of(values, count),
                overflow: control.overflow(count),
                scale,
                count: count as u32,
            }
        });
    }
}

#[system(threads)]
pub(super) fn rescale_vector(input: Config<RescaleInput>, members: Members) {
    let mut input = input.value;
    if members.item < input.count {
        rescale(
            &mut input.values,
            &input.overflow,
            input.scale,
            members.item,
        );
    }
}

#[cube]
pub(super) fn rescale(values: &mut Intervals, overflow: &Words, scale: f32, index: u32) {
    let range = RangeCheck::of(overflow, index);
    let value = values.read(index).divided(scale, &range);
    values.store(index, value);
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct AdditionInput {
    left: Intervals,
    right: Intervals,
    output: Intervals,
    overflow: Words,
    count: u32,
}

pub(super) fn launch_addition(
    device: &Device,
    left: &CubeTensor,
    right: &CubeTensor,
    output: &CubeTensor,
    control: &AnalyticControl,
) {
    let count = output.meta.num_elements() / BOUNDS;
    if count > 0 {
        dispatch::<_, AdditionInput>(device, add_vectors, items(device, count), || {
            AdditionInputLaunch {
                left: IntervalsLaunch::of(left, count),
                right: IntervalsLaunch::of(right, count),
                output: IntervalsLaunch::of(output, count),
                overflow: control.overflow(count),
                count: count as u32,
            }
        });
    }
}

#[system(threads)]
pub(super) fn add_vectors(input: Config<AdditionInput>, members: Members) {
    let mut input = input.value;
    let left = input.left;
    let right = input.right;
    let mut output = input.output;
    let mut overflow = input.overflow;
    if members.item < input.count {
        let range = RangeCheck::of(&overflow, members.item);
        let augend = left.read(members.item);
        let addend = right.read(members.item);
        output.store(members.item, augend.plus(&addend, &range));
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct NormalizationInput {
    pub(super) values: Intervals,
    pub(super) output: Intervals,
    pub(super) status: Words,
    pub(super) overflow: Words,
    pub(super) length: u32,
    pub(super) reference: u32,
    pub(super) scale: u32,
}

#[system(threads)]
pub(super) fn normalize_vector(input: Config<NormalizationInput>, members: Members) {
    let mut input = input.value;
    let values = input.values;
    let mut output = input.output;
    let mut status = input.status;
    let mut overflow = input.overflow;
    let index = members.item;
    if index < input.length {
        let divisor = values.read(input.reference);
        let reference = index == input.reference;
        if reference {
            let mut word = StatusWord::of(&status);
            word.set(select(
                divisor.lower == 0.0,
                status_code(AnalyticStatus::Unresolved),
                status_code(AnalyticStatus::Available),
            ));
        }
        if divisor.lower > 0.0 {
            let range = RangeCheck::of(&overflow, members.item);
            let value = values.read(members.item);
            let scale = input.scale as f32;
            output.store(
                members.item,
                Bounds {
                    lower: select(
                        reference,
                        scale,
                        divide_product(value.lower, scale, divisor.upper, &range).lower,
                    ),
                    upper: select(
                        reference,
                        scale,
                        divide_product(value.upper, scale, divisor.lower, &range).upper,
                    ),
                },
            );
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct CertificateRowInput {
    pub(super) product: Intervals,
    pub(super) weights: Intervals,
    pub(super) flags: Words,
    pub(super) rows: u32,
    pub(super) numerator: u32,
    pub(super) denominator: u32,
}

#[system(threads)]
pub(super) fn certify_rows(input: Config<CertificateRowInput>, members: Members) {
    let mut input = input.value;
    let product = input.product;
    let weights = input.weights;
    let mut flags = input.flags;
    if members.item < input.rows {
        let value = product.read(members.item);
        let weight = weights.read(members.item).lower;
        let mut row = flags.window(members.item * comptime!(CertificateWords::WORDS as u32));
        row.set(
            comptime!(CertificateWords::CONTRACTING as u32),
            u32::cast_from(
                (input.numerator as f32) < input.denominator as f32
                    && value.upper <= weight * input.numerator as f32 / input.denominator as f32,
            ),
        );
        row.set(
            comptime!(CertificateWords::EXPANDING as u32),
            u32::cast_from(value.lower >= weight),
        );
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct CertificateStatusInput {
    pub(super) flags: Words,
    pub(super) status: Words,
}

#[system(threads)]
pub(super) fn certify_status(input: Config<CertificateStatusInput>, members: Members) {
    let mut input = input.value;
    let flags = input.flags;
    let mut status = input.status;
    if members.item == 0 {
        let mut word = StatusWord::of(&status);
        word.set(select(
            flags.get(CertificateWords::CONTRACTING as u32) != 0,
            status_code(AnalyticStatus::Available),
            select(
                flags.get(CertificateWords::EXPANDING as u32) != 0,
                status_code(AnalyticStatus::Inadmissible),
                status_code(AnalyticStatus::Unresolved),
            ),
        ));
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct ResidualInput {
    pub(super) product: Intervals,
    pub(super) estimate: Intervals,
    pub(super) weights: Words,
    pub(super) residuals: Words,
    pub(super) rows: u32,
}

#[system(threads)]
pub(super) fn measure_residual(input: Config<ResidualInput>, members: Members) {
    let mut input = input.value;
    let product = input.product;
    let estimate = input.estimate;
    let weights = input.weights;
    let mut residuals = input.residuals;
    let row = members.item;
    if row < input.rows {
        let product = product.read(members.item);
        let approximate = estimate.read(members.item);
        set_number(
            &mut residuals,
            row,
            max(
                f32::abs(product.lower - approximate.lower),
                f32::abs(product.upper - approximate.upper),
            ) / weights.get(row) as f32,
        );
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct SolutionErrorInput {
    pub(super) norm: Words,
    pub(super) error: Words,
    pub(super) status: Words,
    pub(super) overflow: Words,
    pub(super) numerator: u32,
    pub(super) denominator: u32,
    pub(super) tolerance: f32,
}

#[system(threads)]
pub(super) fn measure_error(input: Config<SolutionErrorInput>, members: Members) {
    let mut input = input.value;
    let norm = input.norm;
    let mut error = input.error;
    let mut status = input.status;
    let mut overflow = input.overflow;
    if members.item == 0 {
        let range = RangeCheck::of(&overflow, members.item);
        let bound = range.checked(
            max(number(&norm, 0u32), 0.0) * input.denominator as f32
                / (input.denominator - input.numerator) as f32,
        );
        set_number(&mut error, 0u32, bound);
        let mut word = StatusWord::of(&status);
        let reported = word.analytic();
        word.set(select(
            reported.is(AnalyticStatus::Available) && bound > input.tolerance,
            status_code(AnalyticStatus::Unresolved),
            reported.bits(),
        ));
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct SolutionBoundsInput {
    pub(super) estimate: Intervals,
    pub(super) weights: Words,
    pub(super) error: Words,
    pub(super) output: Intervals,
    pub(super) status: Words,
    pub(super) overflow: Words,
    pub(super) rows: u32,
}

#[system(threads)]
pub(super) fn bound_solution(input: Config<SolutionBoundsInput>, members: Members) {
    let mut input = input.value;
    let estimate = input.estimate;
    let weights = input.weights;
    let error = input.error;
    let mut output = input.output;
    let status = StatusWord::of(&input.status);
    let mut overflow = input.overflow;
    let row = members.item;
    if row < input.rows && status.analytic().is(AnalyticStatus::Available) {
        let range = RangeCheck::of(&overflow, members.item);
        let bound = range.checked(number(&error, 0u32) * weights.get(row) as f32);
        let value = estimate.read(members.item);
        output.store(
            members.item,
            Bounds {
                lower: max(value.lower - bound, 0.0),
                upper: sum(value.upper, bound, &range),
            },
        );
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct ComparisonInput {
    pub(super) requirement: Intervals,
    pub(super) output: Words,
    pub(super) status: Words,
    pub(super) overflow: Words,
    pub(super) living_low: u32,
    pub(super) living_high: u32,
    pub(super) scale: u32,
}

#[system(threads)]
pub(super) fn compare_values(input: Config<ComparisonInput>, members: Members) {
    let mut input = input.value;
    let requirement = input.requirement;
    let mut output = input.output;
    let mut status = input.status;
    let mut overflow = input.overflow;
    if members.item == 0 {
        let living =
            (u64::cast_from(input.living_low) | (u64::cast_from(input.living_high) << 32)) as f32;
        let value = requirement.read(members.item);
        let range = RangeCheck::of(&overflow, members.item);
        let mut row = output.clone();
        signed_difference(
            &mut row,
            comptime!(ComparisonWords::SURPLUS + SignedIntervalWords::LOWER),
            living,
            value.upper,
            Rounding::Floor,
            &range,
        );
        signed_difference(
            &mut row,
            comptime!(ComparisonWords::SURPLUS + SignedIntervalWords::UPPER),
            living,
            value.lower,
            Rounding::Ceiling,
            &range,
        );
        let mut word = StatusWord::of(&status);
        word.set(select(
            value.lower == 0.0,
            select(
                value.upper == 0.0,
                status_code(AnalyticStatus::Inapplicable),
                status_code(AnalyticStatus::Unresolved),
            ),
            status_code(AnalyticStatus::Available),
        ));
        if value.lower > 0.0 {
            signed_difference(
                &mut row,
                comptime!(ComparisonWords::RATE + SignedIntervalWords::LOWER),
                living * input.scale as f32 / value.upper,
                input.scale as f32,
                Rounding::Floor,
                &range,
            );
            signed_difference(
                &mut row,
                comptime!(ComparisonWords::RATE + SignedIntervalWords::UPPER),
                living * input.scale as f32 / value.lower,
                input.scale as f32,
                Rounding::Ceiling,
                &range,
            );
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct ReciprocalInput {
    pub(super) values: Intervals,
    pub(super) output: Intervals,
    pub(super) status: Words,
    pub(super) overflow: Words,
    pub(super) reference: u32,
    pub(super) scale: u32,
}

#[system(threads)]
pub(super) fn invert_reference(input: Config<ReciprocalInput>, members: Members) {
    let mut input = input.value;
    let values = input.values;
    let mut output = input.output;
    let mut status = input.status;
    let mut overflow = input.overflow;
    if members.item == 0 {
        let divisor = values.read(input.reference);
        let mut word = StatusWord::of(&status);
        word.set(select(
            divisor.upper == 0.0,
            status_code(AnalyticStatus::Inapplicable),
            select(
                divisor.lower == 0.0,
                status_code(AnalyticStatus::Unresolved),
                status_code(AnalyticStatus::Available),
            ),
        ));
        if !(divisor.lower == 0.0) {
            let range = RangeCheck::of(&overflow, members.item);
            let units = input.scale as f32;
            output.store(
                members.item,
                Bounds {
                    lower: divide_product(units, units, divisor.upper, &range).lower,
                    upper: divide_product(units, units, divisor.lower, &range).upper,
                },
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Result;
    pub use bad_econ_compute::gpu::{floats, profiling::DeviceTimer};

    #[test]
    #[ignore = "GPU addition benchmark"]
    fn benchmark_f32_addition_on_gpu() -> Result<()> {
        let repeats = 64;
        for workgroup in [32, 64, 256] {
            let device = bad_econ_compute::testing::device(workgroup)?;
            for length in [524_288, 524_289] {
                let values = (0..length * BOUNDS)
                    .map(|i| (i % 251) as f32)
                    .collect::<Vec<_>>();
                let left = floats::upload(&device, [BOUNDS, length], &values);
                let right = floats::upload(&device, [BOUNDS, length], &vec![1.0; length * BOUNDS]);
                let output = floats::empty(&device, [BOUNDS, length]);
                let control = AnalyticControl::new(&device, length);
                let addition = || launch_addition(&device, &left, &right, &output, &control);
                device.write(&output, &vec![f32::NAN.to_bits(); length * BOUNDS]);
                addition();
                device.sync()?;
                let timer = DeviceTimer::device(&device)?;
                for _ in 0..repeats {
                    addition();
                }
                let span = timer.stop(&device)?.expect("running GPU timer");
                let method = span.method();
                let elapsed = span.elapsed().expect("timed GPU additions");
                eprintln!(
                    "ADD length={length} workgroup={workgroup} timing={method} ms={:.4}",
                    elapsed.as_secs_f64() * 1000.0 / f64::from(repeats)
                );
                let actual = device.client.read_one(output.handle.clone())?;
                assert!(
                    bytemuck::cast_slice::<_, f32>(&actual)[..length * BOUNDS]
                        .iter()
                        .zip(&values)
                        .all(|(&actual, &left)| actual == left + 1.0)
                );
                control.check(&device)?;
            }
        }
        Ok(())
    }
}
