use super::kernels::{
    AnalyticStatus, Bounds, ComparisonWords, Rounding, STATUS_WORD, SignedBoundsWriter,
    SignedIntervalWords, checked, checked_vector, divide_product, report_status, reported_status,
    status_code, sum,
};
use crate::simulation::{
    Device,
    gpu::tensor,
    system::{AsBufferArg, Kernel, System},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use std::marker::PhantomData;

pub(super) trait WidthLaunch {
    fn launch_width<N: Size>(&self, device: &Device);
}

pub(super) fn launch_widest(device: &Device, elements: usize, launch: &impl WidthLaunch) {
    match tensor::vector_width(device, elements) {
        4 => launch.launch_width::<Const<4>>(device),
        3 => launch.launch_width::<Const<3>>(device),
        2 => launch.launch_width::<Const<2>>(device),
        _ => launch.launch_width::<Const<1>>(device),
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct RescaleInput<N: Size> {
    pub(super) values: Box<[Vector<f32, N>]>,
    pub(super) control: Box<[Atomic<u32>]>,
    pub(super) scale: f32,
}

pub(super) struct VectorRescaling<N: Size = Const<1>>(PhantomData<N>);

struct Rescaling<'a> {
    values: &'a CubeTensor,
    control: &'a CubeTensor,
    scale: f32,
}

impl WidthLaunch for Rescaling<'_> {
    fn launch_width<N: Size>(&self, device: &Device) {
        VectorRescaling::<N>::launch_elements(
            device,
            self.values.meta.num_elements() / N::value(),
            RescaleInputLaunch {
                values: self.values.buffer_arg(),
                control: self.control.buffer_arg(),
                scale: self.scale,
            },
        );
    }
}

impl VectorRescaling {
    pub(super) fn launch_vectorized(
        device: &Device,
        values: &CubeTensor,
        control: &CubeTensor,
        scale: f32,
    ) {
        let elements = values.meta.num_elements();
        if elements > 0 {
            launch_widest(
                device,
                elements,
                &Rescaling {
                    values,
                    control,
                    scale,
                },
            );
        }
    }
}

#[cube]
impl<N: Size> Kernel for VectorRescaling<N> {
    type Input = RescaleInput<N>;

    fn execute(mut input: RescaleInput<N>) {
        let index = ABSOLUTE_POS;
        if index < input.values.len() {
            input.values[index] = checked_vector(
                input.values[index] / Vector::new(input.scale),
                &input.control,
            );
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct AdditionInput<N: Size> {
    left: Box<[Vector<f32, N>]>,
    right: Box<[Vector<f32, N>]>,
    output: Box<[Vector<f32, N>]>,
    control: Box<[Atomic<u32>]>,
    start: u32,
    count: u32,
}

pub(super) struct VectorAddition<N: Size = Const<1>>(PhantomData<N>);

pub(super) struct Addition<'a> {
    pub left: &'a CubeTensor,
    pub right: &'a CubeTensor,
    pub output: &'a CubeTensor,
    pub control: &'a CubeTensor,
}

impl WidthLaunch for Addition<'_> {
    fn launch_width<N: Size>(&self, device: &Device) {
        let elements = self.output.meta.num_elements();
        let vectors = elements / N::value();
        self.launch_range::<N>(device, 0..vectors);
        self.launch_range::<Const<1>>(device, vectors * N::value()..elements);
    }
}

impl Addition<'_> {
    pub(super) fn launch(&self, device: &Device) {
        launch_widest(device, self.output.meta.num_elements(), self);
    }

    fn launch_range<N: Size>(&self, device: &Device, range: std::ops::Range<usize>) {
        if !range.is_empty() {
            VectorAddition::<N>::launch_elements(
                device,
                range.len(),
                AdditionInputLaunch {
                    left: self.left.buffer_arg(),
                    right: self.right.buffer_arg(),
                    output: self.output.buffer_arg(),
                    control: self.control.buffer_arg(),
                    start: range.start as u32,
                    count: range.len() as u32,
                },
            );
        }
    }
}

#[cube]
impl<N: Size> Kernel for VectorAddition<N> {
    type Input = AdditionInput<N>;

    fn execute(mut input: AdditionInput<N>) {
        if ABSOLUTE_POS < input.count as usize {
            let index = input.start as usize + ABSOLUTE_POS;
            input.output[index] =
                checked_vector(input.left[index] + input.right[index], &input.control);
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct VectorNormalizationInput {
    pub(super) input: Box<[f32]>,
    pub(super) output: Box<[f32]>,
    pub(super) control: Box<[Atomic<u32>]>,
    pub(super) length: u32,
    pub(super) reference: u32,
    pub(super) scale: u32,
}

pub(super) struct VectorNormalization;

#[cube]
impl Kernel for VectorNormalization {
    type Input = VectorNormalizationInput;

    fn execute(mut input: VectorNormalizationInput) {
        let index = ABSOLUTE_POS;
        if index < input.length as usize {
            let divisor = Bounds::read(&input.input, input.reference as usize);
            if divisor.lower == 0.0 {
                report_status(&input.control, AnalyticStatus::Unresolved);
            }
            if divisor.lower > 0.0 {
                let value = Bounds::read(&input.input, index);
                Bounds {
                    lower: select(
                        index == input.reference as usize,
                        input.scale as f32,
                        divide_product(
                            value.lower,
                            input.scale as f32,
                            divisor.upper,
                            &input.control,
                        )
                        .lower,
                    ),
                    upper: select(
                        index == input.reference as usize,
                        input.scale as f32,
                        divide_product(
                            value.upper,
                            input.scale as f32,
                            divisor.lower,
                            &input.control,
                        )
                        .upper,
                    ),
                }
                .store(&mut input.output, index);
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct CertificateRowsInput {
    pub(super) product: Box<[f32]>,
    pub(super) weights: Box<[f32]>,
    pub(super) output: Box<[u32]>,
    pub(super) rows: u32,
    pub(super) numerator: u32,
    pub(super) denominator: u32,
}

pub(super) struct CertificateRows;

#[cube]
impl Kernel for CertificateRows {
    type Input = CertificateRowsInput;

    fn execute(mut input: CertificateRowsInput) {
        let row = ABSOLUTE_POS;
        if row < input.rows as usize {
            let value = Bounds::read(&input.product, row);
            let weight = Bounds::read(&input.weights, row).lower;
            input.output[row * 2] = u32::cast_from(
                (input.numerator as f32) < input.denominator as f32
                    && value.upper <= weight * input.numerator as f32 / input.denominator as f32,
            );
            input.output[row * 2 + 1] = u32::cast_from(value.lower >= weight);
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct CertificateStatusInput {
    pub(super) flags: Box<[u32]>,
    pub(super) control: Box<[Atomic<u32>]>,
}

pub(super) struct CertificateStatus;

#[cube]
impl Kernel for CertificateStatus {
    type Input = CertificateStatusInput;

    fn execute(input: CertificateStatusInput) {
        if ABSOLUTE_POS == 0 {
            input.control[STATUS_WORD].store(select(
                input.flags[0] != 0,
                status_code(AnalyticStatus::Available),
                select(
                    input.flags[1] != 0,
                    status_code(AnalyticStatus::Inadmissible),
                    status_code(AnalyticStatus::Unresolved),
                ),
            ));
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct SolutionResidualInput {
    pub(super) product: Box<[f32]>,
    pub(super) estimate: Box<[f32]>,
    pub(super) weights: Box<[u32]>,
    pub(super) output: Box<[f32]>,
    pub(super) rows: u32,
}

pub(super) struct SolutionResidual;

#[cube]
impl Kernel for SolutionResidual {
    type Input = SolutionResidualInput;

    fn execute(mut input: SolutionResidualInput) {
        let row = ABSOLUTE_POS;
        if row < input.rows as usize {
            let product = Bounds::read(&input.product, row);
            let approximate = Bounds::read(&input.estimate, row);
            input.output[row] = max(
                f32::abs(product.lower - approximate.lower),
                f32::abs(product.upper - approximate.upper),
            ) / input.weights[row] as f32;
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct SolutionErrorInput {
    pub(super) norm: Box<[f32]>,
    pub(super) error: Box<[f32]>,
    pub(super) control: Box<[Atomic<u32>]>,
    pub(super) numerator: u32,
    pub(super) denominator: u32,
    pub(super) tolerance: f32,
}

pub(super) struct SolutionError;

#[cube]
impl Kernel for SolutionError {
    type Input = SolutionErrorInput;

    fn execute(mut input: SolutionErrorInput) {
        if ABSOLUTE_POS == 0 {
            let bound = checked(
                max(input.norm[0], 0.0) * input.denominator as f32
                    / (input.denominator - input.numerator) as f32,
                &input.control,
            );
            input.error[0] = bound;
            if reported_status(&input.control).is(AnalyticStatus::Available)
                && bound > input.tolerance
            {
                report_status(&input.control, AnalyticStatus::Unresolved);
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct SolutionBoundsInput {
    pub(super) estimate: Box<[f32]>,
    pub(super) weights: Box<[u32]>,
    pub(super) error: Box<[f32]>,
    pub(super) output: Box<[f32]>,
    pub(super) control: Box<[Atomic<u32>]>,
    pub(super) rows: u32,
}

pub(super) struct SolutionBounds;

#[cube]
impl Kernel for SolutionBounds {
    type Input = SolutionBoundsInput;

    fn execute(mut input: SolutionBoundsInput) {
        let row = ABSOLUTE_POS;
        if row < input.rows as usize
            && reported_status(&input.control).is(AnalyticStatus::Available)
        {
            let bound = checked(input.error[0] * input.weights[row] as f32, &input.control);
            let value = Bounds::read(&input.estimate, row);
            Bounds {
                lower: max(value.lower - bound, 0.0),
                upper: sum(value.upper, bound, &input.control),
            }
            .store(&mut input.output, row);
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct ValueComparisonInput {
    pub(super) requirement: Box<[f32]>,
    pub(super) output: Box<[u32]>,
    pub(super) control: Box<[Atomic<u32>]>,
    pub(super) living_low: u32,
    pub(super) living_high: u32,
    pub(super) scale: u32,
}

pub(super) struct ValueComparison;

#[cube]
impl Kernel for ValueComparison {
    type Input = ValueComparisonInput;

    fn execute(mut input: ValueComparisonInput) {
        if ABSOLUTE_POS == 0 {
            let living = (u64::cast_from(input.living_low)
                | (u64::cast_from(input.living_high) << 32)) as f32;
            let value = Bounds::read(&input.requirement, 0);
            let mut output = SignedBoundsWriter::new(&mut input.output, &input.control);
            output.difference(
                comptime!(ComparisonWords::SURPLUS + SignedIntervalWords::LOWER),
                living,
                value.upper,
                Rounding::Lower,
            );
            output.difference(
                comptime!(ComparisonWords::SURPLUS + SignedIntervalWords::UPPER),
                living,
                value.lower,
                Rounding::Upper,
            );
            if value.lower == 0.0 {
                input.control[STATUS_WORD].store(select(
                    value.upper == 0.0,
                    status_code(AnalyticStatus::Inapplicable),
                    status_code(AnalyticStatus::Unresolved),
                ));
            }
            if value.lower > 0.0 {
                output.difference(
                    comptime!(ComparisonWords::RATE + SignedIntervalWords::LOWER),
                    living * input.scale as f32 / value.upper,
                    input.scale as f32,
                    Rounding::Lower,
                );
                output.difference(
                    comptime!(ComparisonWords::RATE + SignedIntervalWords::UPPER),
                    living * input.scale as f32 / value.lower,
                    input.scale as f32,
                    Rounding::Upper,
                );
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct MatrixUnitsInput {
    pub(super) input: Box<[f32]>,
    pub(super) row_factors: Box<[u32]>,
    pub(super) column_factors: Box<[u32]>,
    pub(super) output: Box<[f32]>,
    pub(super) control: Box<[Atomic<u32>]>,
    pub(super) rows: u32,
    pub(super) columns: u32,
}

pub(super) struct MatrixUnits;

#[cube]
impl Kernel for MatrixUnits {
    type Input = MatrixUnitsInput;

    fn execute(mut input: MatrixUnitsInput) {
        let index = ABSOLUTE_POS;
        if index < input.rows as usize * input.columns as usize {
            let row = index / input.columns as usize;
            let column = index % input.columns as usize;
            let factor = input.row_factors[row * 2] as f32 / input.row_factors[row * 2 + 1] as f32
                * input.column_factors[column * 2] as f32
                / input.column_factors[column * 2 + 1] as f32;
            let value = Bounds::read(&input.input, index);
            Bounds {
                lower: checked(value.lower * factor, &input.control),
                upper: checked(value.upper * factor, &input.control),
            }
            .store(&mut input.output, index);
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct MatrixColumnInput {
    pub(super) input: Box<[f32]>,
    pub(super) output: Box<[f32]>,
    pub(super) rows: u32,
    pub(super) columns: u32,
    pub(super) column: u32,
}

pub(super) struct MatrixColumn;

#[cube]
impl Kernel for MatrixColumn {
    type Input = MatrixColumnInput;

    fn execute(mut input: MatrixColumnInput) {
        let row = ABSOLUTE_POS;
        if row < input.rows as usize {
            Bounds::read(&input.input, row).store(
                &mut input.output,
                row * input.columns as usize + input.column as usize,
            );
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct SignedVectorReadInput {
    pub(super) positive: Box<[f32]>,
    pub(super) negative: Box<[f32]>,
    pub(super) output: Box<[u32]>,
    pub(super) control: Box<[Atomic<u32>]>,
    pub(super) length: u32,
}

pub(super) struct SignedVectorRead;

#[cube]
impl Kernel for SignedVectorRead {
    type Input = SignedVectorReadInput;

    fn execute(mut input: SignedVectorReadInput) {
        let index = ABSOLUTE_POS;
        if index < input.length as usize {
            let a = Bounds::read(&input.positive, index);
            let b = Bounds::read(&input.negative, index);
            let mut output = SignedBoundsWriter::new(&mut input.output, &input.control);
            let base = index * SignedIntervalWords::WORDS;
            output.difference(base, a.lower, b.upper, Rounding::Lower);
            output.difference(
                base + SignedIntervalWords::UPPER,
                a.upper,
                b.lower,
                Rounding::Upper,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulation::gpu::control::ControlBuffer;
    use anyhow::Result;

    #[test]
    #[ignore = "GPU vector width benchmark"]
    fn benchmark_f32_addition_widths_on_gpu() -> Result<()> {
        let repeats = 64;
        for workgroup in [32, 64, 256] {
            let device = crate::simulation::tests::device(workgroup)?;
            for length in [1_048_576, 1_048_577] {
                let values = (0..length).map(|i| (i % 251) as f32).collect::<Vec<_>>();
                let left = tensor::floats(&device, [length], &values);
                let right = tensor::floats(&device, [length], &vec![1.0; length]);
                let output = tensor::empty(&device, [length]);
                let control = ControlBuffer::new(&device);
                let addition = Addition {
                    left: &left,
                    right: &right,
                    output: &output,
                    control: control.tensor(),
                };
                for width in [1, 2, 4] {
                    let launch = || match width {
                        4 => addition.launch_width::<Const<4>>(&device),
                        2 => addition.launch_width::<Const<2>>(&device),
                        _ => addition.launch_width::<Const<1>>(&device),
                    };
                    device.write(&output, &vec![f32::NAN.to_bits(); length]);
                    launch();
                    device.sync()?;
                    let window = device.client.profile_start()?;
                    for _ in 0..repeats {
                        launch();
                    }
                    let duration = device.client.profile_end(window)?;
                    let method = duration.timing_method();
                    let elapsed =
                        pollster::block_on(duration.resolve()).expect("timed GPU additions");
                    eprintln!(
                        "ADD length={length} workgroup={workgroup} width={width} timing={method} ms={:.4}",
                        elapsed.duration().as_secs_f64() * 1000.0 / f64::from(repeats)
                    );
                    let actual = device.client.read_one(output.handle.clone())?;
                    assert!(
                        bytemuck::cast_slice::<_, f32>(&actual)[..length]
                            .iter()
                            .zip(&values)
                            .all(|(&actual, &left)| actual == left + 1.0)
                    );
                    control.check(&device)?;
                }
            }
        }
        Ok(())
    }
}
