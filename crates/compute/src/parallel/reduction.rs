use crate::capabilities::PlaneOps;
use crate::{
    Device,
    parallel::{
        crew::{CREW, Chunk, Tally},
        workgroup::{self, Reduction, WorkgroupTree},
    },
    storage::{
        codes::Code,
        flags::{FaultFlags, KernelFaults},
        layout::{HIGH_WORD, LOW_WORD, TICK_WORDS},
        tiles::Words,
        words::{Ticks, ticks},
    },
    system,
    system::{AsBufferArg, Binding, Config, Members, Program},
};
use anyhow::{Context, Result};
use burn_wgpu::CubeTensor;
use cubecl::{
    ir::{FloatKind, UIntKind},
    prelude::*,
    std::tensor::TensorHandle,
};
use cubek::reduce::{
    ReduceOperation,
    kernels::{Reduce, ReduceElements, ReduceKernel, ReduceKernelHeuristic, ReduceOpStrategy},
};

fn reduction_strategy(device: &Device, elements: ReduceElements) -> ReduceOpStrategy {
    let supported_types = [elements.input, elements.accumulator, elements.out]
        .iter()
        .all(|dtype| {
            matches!(
                dtype,
                ElemType::Float(FloatKind::F32) | ElemType::UInt(UIntKind::U32)
            )
        });
    match supported_types && device.capabilities.plane_ops == PlaneOps::Supported {
        true => ReduceOpStrategy::Heuristic(ReduceKernelHeuristic::Tile),
        false => ReduceOpStrategy::Specific(ReduceKernel::Unit),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reduced {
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

pub fn reduce(
    device: &Device,
    input: &TensorHandle,
    axis: usize,
    operation: ReduceOperation,
    reduced: Reduced,
) -> Result<TensorHandle> {
    let mut shape = input.shape().to_vec();
    let length = *shape
        .get(axis)
        .context("reduction axis exceeds tensor rank")?;
    shape[axis] = 1;
    let count = shape.iter().product::<usize>();
    let dtype = reduced.elem_type();
    let elements = ReduceElements {
        input: input.dtype,
        accumulator: dtype,
        out: dtype,
    };
    let output = match (length, count) {
        (0, _) | (_, 0) => {
            let bytes = reduced.identity(operation).to_le_bytes();
            let values = bytes[..dtype.size()].repeat(count.max(1));
            TensorHandle::new_contiguous(shape, device.client.create_from_slice(&values), dtype)
        }
        _ => {
            let output = TensorHandle::new_contiguous(
                shape,
                device.client.empty(count * dtype.size()),
                dtype,
            );
            let mut outcome = Ok(());
            device.meter.measure(
                device,
                || format!("reduce {operation:?} over {length}"),
                count,
                || {
                    outcome = Reduce::new(reduction_strategy(device, elements)).execute(
                        &device.client,
                        input.clone().binding(),
                        output.clone().binding(),
                        axis,
                        operation,
                        elements,
                    );
                },
            );
            outcome?;
            output
        }
    };
    Ok(output)
}

const ROWS_EACH: u32 = 16;
const CREW_ROWS: u32 = CREW * ROWS_EACH;
const PARTIAL_WORDS: usize = 2 * TICK_WORDS;

pub fn sum_tick_columns(
    device: &Device,
    rows: &CubeTensor,
    shape: [usize; 2],
    control: &CubeTensor,
) -> CubeTensor {
    let [count, columns] = shape;
    let crews = count.div_ceil(CREW_ROWS as usize).max(1);
    let partials = device.empty(crews * columns * PARTIAL_WORDS);
    let totals = device.empty(columns * TICK_WORDS);
    Program::over(device, 1)
        .crews(add_rows, |_| crews)
        .crew(total_columns)
        .build()
        .run(
            device,
            &[Binding::of::<ColumnInput>(|| ColumnInputLaunch {
                rows: rows.buffer_arg(),
                partials: partials.buffer_arg(),
                totals: totals.buffer_arg(),
                control: control.buffer_arg(),
                count: count as u32,
                crews: crews as u32,
                columns: columns as u32,
            })],
        );
    totals
}

#[derive(CubeType, CubeLaunch)]
struct ColumnInput {
    rows: Words,
    partials: Words,
    totals: Words,
    control: Box<[u32]>,
    count: u32,
    crews: u32,
    #[cube(comptime)]
    columns: u32,
}

#[derive(CubeType)]
struct ColumnHalves {
    low: Array<u64>,
    high: Array<u64>,
}

#[cube]
impl ColumnHalves {
    fn none(#[comptime] columns: u32) -> ColumnHalves {
        let mut halves = ColumnHalves {
            low: Array::<u64>::new(columns as usize),
            high: Array::<u64>::new(columns as usize),
        };
        #[unroll]
        for column in 0..columns {
            halves.low[column as usize] = 0u64;
            halves.high[column as usize] = 0u64;
        }
        halves
    }

    fn add(&mut self, column: u32, low: u64, high: u64) {
        self.low[column as usize] += low;
        self.high[column as usize] += high;
    }
}

#[cube]
fn split(value: u64) -> Ticks {
    ticks(u32::cast_from(value), u32::cast_from(value >> 32))
}

#[system(threads)]
fn add_rows(input: Config<ColumnInput>, members: Members) {
    let mut input = input.value;
    let columns = comptime!(input.columns);
    let mut halves = ColumnHalves::none(columns);
    for step in 0..ROWS_EACH {
        let row = members.group * CREW_ROWS + step * members.width + members.unit;
        if row < input.count {
            #[unroll]
            for column in 0..columns {
                let amount = input
                    .rows
                    .amount((row * columns + column) * comptime!(TICK_WORDS as u32));
                halves.add(
                    column,
                    u64::cast_from(amount.extract(LOW_WORD)),
                    u64::cast_from(amount.extract(HIGH_WORD)),
                );
            }
        }
    }
    let mut tally = Tally::<u64>::idle();
    #[unroll]
    for column in 0..columns {
        let low = tally.prefix(halves.low[column as usize], &members).total;
        let high = tally.prefix(halves.high[column as usize], &members).total;
        if members.unit == 0 {
            let at = (members.group * columns + column) * comptime!(PARTIAL_WORDS as u32);
            input.partials.set_amount(at, split(low));
            input
                .partials
                .set_amount(at + comptime!(TICK_WORDS as u32), split(high));
        }
    }
}

#[system(threads)]
fn total_columns(input: Config<ColumnInput>, members: Members) {
    let mut input = input.value;
    let columns = comptime!(input.columns);
    let mut halves = ColumnHalves::none(columns);
    let chunk = Chunk::of(input.crews, &members);
    for crew in chunk.start..chunk.end {
        #[unroll]
        for column in 0..columns {
            let at = (crew * columns + column) * comptime!(PARTIAL_WORDS as u32);
            halves.add(
                column,
                input.partials.wide(at),
                input.partials.wide(at + comptime!(TICK_WORDS as u32)),
            );
        }
    }
    let mut tally = Tally::<u64>::idle();
    let mut faults = KernelFaults::none();
    #[unroll]
    for column in 0..columns {
        let low = tally.prefix(halves.low[column as usize], &members).total;
        let high = tally.prefix(halves.high[column as usize], &members).total + (low >> 32);
        faults.insert(KernelFaults::when(
            high > 0xffff_ffffu64,
            KernelFaults::new(comptime!(FaultFlags::ARITHMETIC_OVERFLOW)),
        ));
        if members.unit == 0 {
            input.totals.set_amount(
                column * comptime!(TICK_WORDS as u32),
                ticks(u32::cast_from(low), u32::cast_from(high)),
            );
        }
    }
    if members.unit == 0 {
        faults.record(&mut input.control);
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
pub fn checked_sum(a: u64, b: u64, control: &mut [u32]) -> u64 {
    let sum = a + b;
    if sum < a {
        KernelFaults::new(comptime!(FaultFlags::ARITHMETIC_OVERFLOW)).record(control);
    }
    sum
}

#[cube]
pub fn combine_metrics(a: u64, b: u64, operation: Code<Reduction>, control: &mut [u32]) -> u64 {
    let mut faults = KernelFaults::none();
    let total = combine_metric(a, b, operation, &mut faults);
    faults.record(control);
    total
}

#[cube]
pub fn reduce_metric(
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
        let device = crate::testing::device(64)?;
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
        let device = crate::testing::device(64)?;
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
        let device = crate::testing::device(64)?;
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

    fn split_words(values: &[u64]) -> Vec<u32> {
        values
            .iter()
            .flat_map(|&value| [value as u32, (value >> 32) as u32])
            .collect()
    }

    #[test]
    fn tick_columns_sum_every_row_on_gpu() -> Result<()> {
        use crate::gpu::control::ControlBuffer;
        let device = crate::testing::device(64)?;
        let control = ControlBuffer::new(&device);
        [[1, 1], [255, 3], [4096, 8], [4097, 8], [70_000, 5]]
            .into_iter()
            .try_for_each(|[rows, columns]| {
                let values = (0..(rows * columns) as u64)
                    .map(|at| at.wrapping_mul(2_654_435_761) % (1 << 40))
                    .collect::<Vec<_>>();
                let expected = (0..columns)
                    .map(|column| values.iter().skip(column).step_by(columns).sum())
                    .collect::<Vec<u64>>();
                let table = device.tensor(&split_words(&values));
                let sums = sum_tick_columns(&device, &table, [rows, columns], control.tensor());
                assert_eq!(
                    device.read(&sums)?,
                    split_words(&expected),
                    "{rows} rows of {columns}"
                );
                Ok::<_, anyhow::Error>(())
            })?;
        assert!(control.read(&device)?.fault_flags()?.is_empty());
        Ok(())
    }

    #[test]
    fn tick_columns_report_overflow_on_gpu() -> Result<()> {
        use crate::gpu::control::ControlBuffer;
        let device = crate::testing::device(64)?;
        let control = ControlBuffer::new(&device);
        let table = device.tensor(&split_words(&[u64::from(u32::MAX), u64::MAX, 1, 1]));
        let sums = sum_tick_columns(&device, &table, [2, 2], control.tensor());
        assert_eq!(device.read(&sums)?, split_words(&[1 << 32, 0]));
        assert_eq!(
            control.read(&device)?.fault_flags()?,
            FaultFlags::ARITHMETIC_OVERFLOW
        );
        Ok(())
    }
}
