use crate::simulation::capabilities::PlaneOps;
use crate::simulation::system::{ELEMENT, LANE, METRIC, OUT_WORD, ROW, SUM_WORD, TICK_WORD};
use crate::simulation::{
    Device,
    parallel::workgroup::{self, Reduction, WorkgroupTree},
    storage::{
        codes::Code,
        flags::{FaultFlags, KernelFaults},
        tiles::{Row, RowMut, coordinate, coordinates, coordinates3, put},
        words::ceildiv,
    },
    system::{AsBufferArg, Kernel, Members, Partitioning, System, Tiling},
};
use anyhow::{Context, Result};
use burn_wgpu::CubeTensor;
use cubecl::tile::{Level, TileTensor};
use cubecl::{
    ir::{FloatKind, UIntKind},
    prelude::*,
    std::tensor::TensorHandle,
};
use cubek::reduce::{
    ReduceOperation,
    kernels::{Reduce, ReduceElements, ReduceKernel, ReduceKernelHeuristic, ReduceOpStrategy},
};

enum ReductionPlanes {
    Available,
    Unavailable,
}

impl ReductionPlanes {
    fn new(device: &Device, elements: ReduceElements) -> Self {
        let supported_types = [elements.input, elements.accumulator, elements.out]
            .iter()
            .all(|dtype| {
                matches!(
                    dtype,
                    ElemType::Float(FloatKind::F32) | ElemType::UInt(UIntKind::U32)
                )
            });
        match supported_types && device.capabilities.plane_ops == PlaneOps::Supported {
            true => Self::Available,
            false => Self::Unavailable,
        }
    }

    fn strategy(self) -> ReduceOpStrategy {
        match self {
            Self::Available => ReduceOpStrategy::Heuristic(ReduceKernelHeuristic::Tile),
            Self::Unavailable => ReduceOpStrategy::Specific(ReduceKernel::Unit),
        }
    }
}

struct ReductionShape {
    output: Vec<usize>,
    length: usize,
    elements: usize,
}

impl ReductionShape {
    fn new(input: &TensorHandle, axis: usize) -> Result<Self> {
        let mut output = input.shape().to_vec();
        let length = *output
            .get(axis)
            .context("reduction axis exceeds tensor rank")?;
        output[axis] = 1;
        let elements = output.iter().product();
        Ok(Self {
            output,
            length,
            elements,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reduced {
    U32,
    U64,
    F32,
}

impl Reduced {
    pub(crate) fn elem_type(self) -> ElemType {
        match self {
            Self::U32 => u32::elem_type_native(),
            Self::U64 => u64::elem_type_native(),
            Self::F32 => f32::elem_type_native(),
        }
    }

    fn identity(self, operation: ReduceOperation) -> u64 {
        match (self, operation) {
            (Self::F32, ReduceOperation::Min) => u64::from(f32::INFINITY.to_bits()),
            (Self::F32, ReduceOperation::Max) => u64::from(f32::NEG_INFINITY.to_bits()),
            (Self::F32, ReduceOperation::All | ReduceOperation::Prod) => {
                u64::from(1.0f32.to_bits())
            }
            (Self::U32 | Self::U64, ReduceOperation::Min) => u64::MAX,
            (Self::U32 | Self::U64, ReduceOperation::All | ReduceOperation::Prod) => 1,
            _ => 0,
        }
    }
}

pub(crate) fn reduce(
    device: &Device,
    input: &TensorHandle,
    axis: usize,
    operation: ReduceOperation,
    reduced: Reduced,
) -> Result<TensorHandle> {
    let shape = ReductionShape::new(input, axis)?;
    let dtype = reduced.elem_type();
    let elements = ReduceElements {
        input: input.dtype,
        accumulator: dtype,
        out: dtype,
    };
    let output = match (shape.length, shape.elements) {
        (0, _) | (_, 0) => {
            let bytes = reduced.identity(operation).to_le_bytes();
            let values = bytes[..dtype.size()].repeat(shape.elements.max(1));
            TensorHandle::new_contiguous(
                shape.output,
                device.client.create_from_slice(&values),
                dtype,
            )
        }
        _ => {
            let output = TensorHandle::new_contiguous(
                shape.output,
                device.client.empty(shape.elements * dtype.size()),
                dtype,
            );
            Reduce::new(ReductionPlanes::new(device, elements).strategy()).execute(
                &device.client,
                input.clone().binding(),
                output.clone().binding(),
                axis,
                operation,
                elements,
            )?;
            output
        }
    };
    Ok(output)
}

pub(crate) fn sum_ticks(
    device: &Device,
    input: &TensorHandle,
    axis: usize,
    control: &CubeTensor,
) -> Result<TensorHandle> {
    let mut shape = input.shape().to_vec();
    let mut strides = input
        .strides()
        .iter()
        .map(|stride| stride * 2)
        .collect::<Vec<_>>();
    shape.push(2);
    strides.push(1);
    let words = TensorHandle::new(
        input.handle.clone(),
        shape,
        strides,
        u32::elem_type_native(),
    );
    let sums = reduce(device, &words, axis, ReduceOperation::Sum, Reduced::U64)?;
    let mut shape = input.shape().to_vec();
    shape[axis] = 1;
    let elements = shape.iter().product::<usize>();
    let output = TensorHandle::new_contiguous(
        shape,
        device.client.empty(elements.max(1) * size_of::<u64>()),
        u64::elem_type_native(),
    );
    if elements > 0 {
        WideSum::launch_tiled(
            device,
            Tiling::over(ELEMENT, elements, device.workgroup())
                .axis(SUM_WORD, 4)
                .axis(OUT_WORD, 2),
            |binder| SumInputLaunch {
                sums: binder.bind_handle(&sums.handle, &[ELEMENT, SUM_WORD], &[elements, 4]),
                output: binder.bind_handle(&output.handle, &[ELEMENT, OUT_WORD], &[elements, 2]),
                control: control.buffer_arg(),
                count: elements as u32,
            },
        );
    }
    Ok(output)
}

pub(crate) fn summary(
    device: &Device,
    input: &CubeTensor,
    output: &CubeTensor,
    control: &CubeTensor,
    groups: &CubeTensor,
) -> Result<()> {
    use crate::simulation::economy::layout::SummaryLayout as S;
    let rows = input.meta.num_elements() / (S::METRICS * 2);
    SummaryReduction::launch_tiled(
        device,
        Tiling::over(
            LANE,
            S::METRICS * device.workgroup() as usize,
            device.workgroup(),
        )
        .axis(ROW, rows)
        .axis(METRIC, S::METRICS)
        .axis(TICK_WORD, 2),
        |binder| SummaryInputLaunch {
            values: binder.bind(input, &[ROW, METRIC, TICK_WORD], &[rows, S::METRICS, 2]),
            output: binder.bind(output, &[METRIC, TICK_WORD], &[S::METRICS, 2]),
            control: control.buffer_arg(),
            groups: binder.bind(groups, &[METRIC], &[S::METRICS]),
        },
    );
    Ok(())
}

#[derive(CubeType, CubeLaunch)]
struct SummaryInput {
    values: TileTensor<'static>,
    output: TileTensor<'static>,
    control: Box<[u32]>,
    groups: TileTensor<'static>,
}

struct SummaryReduction;

#[cube]
impl Kernel for SummaryReduction {
    type Input = SummaryInput;

    fn execute(mut input: SummaryInput, space: &Partitioning) {
        use crate::simulation::economy::layout::SummaryLayout as S;
        let values = input.values.tile(space);
        let counts = input.groups.tile(space);
        let mut output = input.output.tile_mut(space);
        let chunk = comptime!({
            let level = &space.levels()[0];
            Level::every(&[(ROW, level.tile(level.dimensions()[0]).unwrap_or(1))])
        });
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let metric = group.coord(LANE) as u32;
                if metric < S::METRICS as u32 {
                    let summary = MetricSummary::of(metric);
                    let rows = counts
                        .values()
                        .read::<u32>(comptime!(vec![METRIC]), &coordinate(metric));
                    let mut total = summary.identity();
                    for block in values
                        .over(&chunk)
                        .range(0usize, ceildiv(rows, members.width) as usize)
                    {
                        let row = block.origin(ROW) as u32 + members.unit;
                        if row < rows {
                            let low = values.values().read::<u32>(
                                comptime!(vec![ROW, METRIC, TICK_WORD]),
                                &coordinates3(row, metric, 0u32),
                            );
                            let high = values.values().read::<u32>(
                                comptime!(vec![ROW, METRIC, TICK_WORD]),
                                &coordinates3(row, metric, 1u32),
                            );
                            total = combine_metrics(
                                total,
                                u64::cast_from(low) | (u64::cast_from(high) << 32),
                                summary.operation,
                                &mut input.control,
                            );
                        }
                    }
                    let total =
                        reduce_metric(total, summary.operation, &mut input.control, &members);
                    if members.unit == 0 {
                        let value = summary.settled(total);
                        put(
                            &mut output,
                            coordinates(metric, 0u32),
                            u32::cast_from(value),
                        );
                        put(
                            &mut output,
                            coordinates(metric, 1u32),
                            u32::cast_from(value >> 32),
                        );
                    }
                }
            }
        }
    }
}

#[derive(CubeType)]
struct MetricSummary {
    operation: Code<Reduction>,
    minimum: bool,
}

#[cube]
impl MetricSummary {
    fn of(metric: u32) -> MetricSummary {
        use crate::simulation::economy::layout::SummaryLayout as S;
        let minimum = metric == S::MINIMUM_WAGE
            || metric == S::MINIMUM_PRICE
            || (metric >= S::WAGE_MINIMA
                && metric < S::WAGE_MINIMA + crate::domain::Good::COUNT as u32)
            || (metric >= S::PRICE_MINIMA
                && metric < S::PRICE_MINIMA + crate::domain::Good::COUNT as u32);
        let maximum = metric == S::MAXIMUM_WAGE
            || metric == S::MAXIMUM_PRICE
            || (metric >= S::WAGE_MAXIMA
                && metric < S::WAGE_MAXIMA + crate::domain::Good::COUNT as u32)
            || (metric >= S::PRICE_MAXIMA
                && metric < S::PRICE_MAXIMA + crate::domain::Good::COUNT as u32);
        MetricSummary {
            operation: Code::<Reduction>::load(select(
                minimum,
                Reduction::MINIMUM_WORD,
                select(maximum, Reduction::MAXIMUM_WORD, 0u32),
            )),
            minimum,
        }
    }

    fn identity(&self) -> u64 {
        select(self.minimum, u64::MAX, 0u64)
    }

    fn settled(&self, total: u64) -> u64 {
        select(self.minimum && total == u64::MAX, 0u64, total)
    }
}

#[derive(CubeType)]
struct MetricTree {
    values: Shared<[u64]>,
    operation: Code<Reduction>,
    faults: KernelFaults,
}

#[cube]
impl workgroup::TreeStorage for MetricTree {
    fn merge(&mut self, destination: usize, source: usize) {
        self.values[destination] = combine_metric(
            self.values[destination],
            self.values[source],
            self.operation,
            &mut self.faults,
        );
    }
}

#[cube]
fn combine_metric(a: u64, b: u64, operation: Code<Reduction>, faults: &mut KernelFaults) -> u64 {
    match operation.bits() {
        Reduction::MINIMUM_WORD => min(a, b),
        Reduction::MAXIMUM_WORD => max(a, b),
        _ => {
            let sum = a + b;
            faults.insert(KernelFaults::when(
                sum < a,
                KernelFaults::new(comptime!(FaultFlags::ARITHMETIC_OVERFLOW)),
            ));
            sum
        }
    }
}

#[cube]
pub(crate) fn checked_sum(a: u64, b: u64, control: &mut [u32]) -> u64 {
    let sum = a + b;
    if sum < a {
        KernelFaults::new(comptime!(FaultFlags::ARITHMETIC_OVERFLOW)).record(control);
    }
    sum
}

#[cube]
pub(crate) fn combine_metrics(
    a: u64,
    b: u64,
    operation: Code<Reduction>,
    control: &mut [u32],
) -> u64 {
    let mut faults = KernelFaults::none();
    let total = combine_metric(a, b, operation, &mut faults);
    faults.record(control);
    total
}

#[cube]
pub(crate) fn reduce_metric(
    total: u64,
    operation: Code<Reduction>,
    control: &mut [u32],
    members: &Members,
) -> u64 {
    let mut tree = MetricTree {
        values: WorkgroupTree::lanes::<u64>(total, members),
        operation,
        faults: KernelFaults::none(),
    };
    WorkgroupTree::reduce::<MetricTree>(&mut tree, members);
    tree.faults.record(control);
    tree.values[0usize]
}

#[cfg(test)]
fn summary_operation(metric: u32) -> ReduceOperation {
    use crate::domain::Good;
    use crate::simulation::economy::layout::SummaryLayout as S;
    match metric {
        S::MINIMUM_WAGE | S::MINIMUM_PRICE => ReduceOperation::Min,
        S::MAXIMUM_WAGE | S::MAXIMUM_PRICE => ReduceOperation::Max,
        value
            if (S::WAGE_MINIMA..S::WAGE_MINIMA + Good::COUNT as u32).contains(&value)
                || (S::PRICE_MINIMA..S::PRICE_MINIMA + Good::COUNT as u32).contains(&value) =>
        {
            ReduceOperation::Min
        }
        value
            if (S::WAGE_MAXIMA..S::WAGE_MAXIMA + Good::COUNT as u32).contains(&value)
                || (S::PRICE_MAXIMA..S::PRICE_MAXIMA + Good::COUNT as u32).contains(&value) =>
        {
            ReduceOperation::Max
        }
        _ => ReduceOperation::Sum,
    }
}

#[derive(CubeType, CubeLaunch)]
struct SumInput {
    sums: TileTensor<'static>,
    output: TileTensor<'static>,
    control: Box<[u32]>,
    count: u32,
}

struct WideSum;

#[cube]
impl Kernel for WideSum {
    type Input = SumInput;

    fn execute(mut input: SumInput, space: &Partitioning) {
        let sums = input.sums.tile(space);
        let output = input.output.tile_mut(space);
        for group in space {
            for unit in &group {
                if (unit.origin(ELEMENT) as u32) < input.count {
                    let halves = Row::of(&sums.at(&unit), SUM_WORD);
                    let low = u64::cast_from(halves.number(0usize))
                        | (u64::cast_from(halves.number(1usize)) << 32);
                    let carried = u64::cast_from(halves.number(2usize))
                        | (u64::cast_from(halves.number(3usize)) << 32);
                    let high = carried + (low >> 32);
                    let mut total = RowMut::of(output.at(&unit));
                    total.set_number(0usize, u32::cast_from(low));
                    total.set_number(1usize, u32::cast_from(high));
                    KernelFaults::when(
                        high > 0xffff_ffffu64,
                        KernelFaults::new(comptime!(FaultFlags::ARITHMETIC_OVERFLOW)),
                    )
                    .record(&mut input.control);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy)]
    enum InputLayout {
        Contiguous,
        Strided,
    }

    struct FloatReductionCase {
        outputs: usize,
        length: usize,
        layout: InputLayout,
    }

    #[test]
    fn float_reductions_match_reference_across_layouts_and_tails_on_gpu() -> Result<()> {
        let device = crate::tests::support::device(64)?;
        let cases = [
            FloatReductionCase {
                outputs: 1,
                length: 17,
                layout: InputLayout::Contiguous,
            },
            FloatReductionCase {
                outputs: 1,
                length: 4097,
                layout: InputLayout::Contiguous,
            },
            FloatReductionCase {
                outputs: 257,
                length: 127,
                layout: InputLayout::Contiguous,
            },
            FloatReductionCase {
                outputs: 64,
                length: 513,
                layout: InputLayout::Contiguous,
            },
            FloatReductionCase {
                outputs: 3,
                length: 129,
                layout: InputLayout::Strided,
            },
            FloatReductionCase {
                outputs: 257,
                length: 33,
                layout: InputLayout::Strided,
            },
        ];
        for case in cases {
            let strides = match case.layout {
                InputLayout::Contiguous => [case.length, 1],
                InputLayout::Strided => [1, case.outputs],
            };
            let values = (0..case.outputs * case.length)
                .map(|index| (index % 97) as f32 / 101.0 - 0.25)
                .collect::<Vec<_>>();
            let input = TensorHandle::new(
                device
                    .client
                    .create_from_slice(bytemuck::cast_slice(&values)),
                [case.outputs, case.length],
                strides,
                f32::elem_type_native(),
            );
            for operation in [ReduceOperation::Sum, ReduceOperation::Max] {
                let output = reduce(&device, &input, 1, operation, Reduced::F32)?;
                let bytes = device.client.read_one(output.handle)?;
                let actual = bytemuck::cast_slice::<u8, f32>(&bytes);
                for (row, &actual) in actual.iter().enumerate().take(case.outputs) {
                    let column = (0..case.length)
                        .map(|index| values[row * strides[0] + index * strides[1]] as f64);
                    let expected = match operation {
                        ReduceOperation::Max => column.fold(f64::NEG_INFINITY, f64::max),
                        _ => column.sum::<f64>(),
                    };
                    let tolerance = match operation {
                        ReduceOperation::Max => 0.0,
                        _ => expected.abs().max(1.0) * 2e-5,
                    };
                    assert!(
                        (f64::from(actual) - expected).abs() <= tolerance,
                        "{operation:?}, {} outputs, length {}, row {row}: {actual} versus {expected}",
                        case.outputs,
                        case.length
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn strided_all_reductions_observe_tail_flags_on_gpu() -> Result<()> {
        let device = crate::tests::support::device(64)?;
        for length in [17, 129, 4097] {
            let mut values = vec![1u32; length * 2];
            values[(length - 1) * 2] = 0;
            let input = TensorHandle::new_contiguous(
                [length, 2],
                device
                    .client
                    .create_from_slice(bytemuck::cast_slice(&values)),
                u32::elem_type_native(),
            );
            let output = reduce(&device, &input, 0, ReduceOperation::All, Reduced::U32)?;
            let bytes = device.client.read_one(output.handle)?;
            assert_eq!(bytemuck::cast_slice::<u8, u32>(&bytes), [0, 1]);
        }
        Ok(())
    }

    #[test]
    fn reductions_preserve_empty_identities_and_zero_output_shapes_on_gpu() -> Result<()> {
        let device = crate::tests::support::device(64)?;
        let input =
            TensorHandle::new_contiguous([0, 3], device.client.empty(4), f32::elem_type_native());
        for operation in [
            ReduceOperation::Sum,
            ReduceOperation::Prod,
            ReduceOperation::All,
            ReduceOperation::Min,
            ReduceOperation::Max,
        ] {
            let output = reduce(&device, &input, 0, operation, Reduced::F32)?;
            assert_eq!(output.shape().to_vec(), [1, 3]);
            let bytes = device.client.read_one(output.handle)?;
            let expected = match operation {
                ReduceOperation::Min => f32::INFINITY,
                ReduceOperation::Max => f32::NEG_INFINITY,
                ReduceOperation::All | ReduceOperation::Prod => 1.0,
                _ => 0.0,
            };
            assert_eq!(bytemuck::cast_slice::<u8, f32>(&bytes), [expected; 3]);
        }
        let input =
            TensorHandle::new_contiguous([3, 0], device.client.empty(4), u32::elem_type_native());
        let output = reduce(&device, &input, 0, ReduceOperation::Sum, Reduced::U64)?;
        assert_eq!(output.shape().to_vec(), [1, 0]);
        let input =
            TensorHandle::new_contiguous([0, 2], device.client.empty(4), u32::elem_type_native());
        for operation in [
            ReduceOperation::Sum,
            ReduceOperation::Prod,
            ReduceOperation::All,
            ReduceOperation::Min,
            ReduceOperation::Max,
        ] {
            let expected = match operation {
                ReduceOperation::Min => u64::MAX,
                ReduceOperation::All | ReduceOperation::Prod => 1,
                _ => 0,
            };
            let words = device
                .client
                .read_one(reduce(&device, &input, 0, operation, Reduced::U32)?.handle)?;
            assert_eq!(
                bytemuck::cast_slice::<u8, u32>(&words),
                [expected as u32; 2]
            );
            let ticks = device
                .client
                .read_one(reduce(&device, &input, 0, operation, Reduced::U64)?.handle)?;
            assert_eq!(bytemuck::cast_slice::<u8, u64>(&ticks), [expected; 2]);
        }
        Ok(())
    }

    #[test]
    fn summary_reductions_preserve_wide_totals_extrema_and_overflow_on_gpu() -> Result<()> {
        use crate::simulation::economy::layout::SummaryLayout as S;
        use crate::simulation::gpu::control::ControlBuffer;
        let device = crate::tests::support::device(64)?;
        let groups = 257;
        let values = (0..groups * S::METRICS)
            .map(|index| (1u64 << 40) + index as u64)
            .collect::<Vec<_>>();
        let input = device.tensor(bytemuck::cast_slice(&values));
        let output = device.empty(S::WORDS);
        let control = ControlBuffer::new(&device);
        let group_counts = device.tensor(&vec![groups as u32; S::METRICS]);
        summary(&device, &input, &output, control.tensor(), &group_counts)?;
        let actual = device.read(&output)?;
        for metric in 0..S::METRICS {
            let column = (0..groups).map(|group| values[group * S::METRICS + metric]);
            let expected = match summary_operation(metric as u32) {
                ReduceOperation::Min => column.min().unwrap(),
                ReduceOperation::Max => column.max().unwrap(),
                _ => column.sum(),
            };
            assert_eq!(
                u64::from(actual[metric * 2]) | (u64::from(actual[metric * 2 + 1]) << 32),
                expected
            );
        }
        control.check(&device)?;
        let values = [u64::from(u32::MAX), u64::MAX, 1, 1];
        let input = TensorHandle::new_contiguous(
            [2, 2],
            device
                .client
                .create_from_slice(bytemuck::cast_slice(&values)),
            u64::elem_type_native(),
        );
        let output = sum_ticks(&device, &input, 0, control.tensor())?;
        let bytes = device.client.read_one(output.handle)?;
        assert_eq!(bytemuck::cast_slice::<u8, u64>(&bytes), [1 << 32, 0]);
        assert_eq!(
            control.read(&device)?.fault_flags()?,
            FaultFlags::ARITHMETIC_OVERFLOW
        );
        Ok(())
    }
}
