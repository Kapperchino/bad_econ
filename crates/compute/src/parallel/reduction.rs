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
        strip::Strip,
        tiles::Words,
        words::{CheckedTicks, Ticks, narrowed, ticks},
    },
    system,
    system::{
        AsBufferArg, BoundArgument, Chain, Config, ConfigId, FrameArg, Instance, Members,
        ProgramHost,
    },
};
use anyhow::{Context, Result};
use burn_wgpu::CubeTensor;
use cubecl::{
    ir::{FloatKind, UIntKind},
    prelude::*,
    std::tensor::TensorHandle,
};
use cubek::reduce::{Reduce, ReduceElements, ReduceKernel, ReduceOperation, ReduceStrategy};

fn reduction_strategy(device: &Device, elements: ReduceElements) -> ReduceStrategy {
    let supported_types = [elements.input, elements.accumulator, elements.out]
        .iter()
        .all(|dtype| {
            matches!(
                dtype,
                ElemType::Float(FloatKind::F32) | ElemType::UInt(UIntKind::U32)
            )
        });
    match supported_types && device.capabilities.plane_ops == PlaneOps::Supported {
        true => ReduceStrategy::Heuristic,
        false => ReduceStrategy::Specific(ReduceKernel::Unit),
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

#[derive(Clone, Copy)]
pub struct TickRows<'a> {
    pub words: &'a CubeTensor,
    pub rows: usize,
    pub columns: usize,
}

struct Audited<'a> {
    device: &'a Device,
    control: &'a CubeTensor,
}

impl ProgramHost for Audited<'_> {
    fn device(&self) -> &Device {
        self.device
    }

    fn host(&self, _casts: &[system::Cast], launch: impl FnOnce(Vec<BoundArgument>)) {
        launch(vec![ConfigId::argument::<FaultWords>(FaultWordsLaunch {
            words: self.control.buffer_arg(),
        })]);
    }
}

impl TickRows<'_> {
    fn crews(&self) -> usize {
        self.rows.div_ceil(CREW_ROWS as usize).max(1)
    }

    pub fn sums(self, device: &Device, control: &CubeTensor) -> CubeTensor {
        Self::summed(device, &[self], control).part(0)
    }

    pub fn summed(device: &Device, tables: &[Self], control: &CubeTensor) -> Strip {
        let partials = tables
            .iter()
            .map(|table| table.crews() * table.columns * PARTIAL_WORDS);
        let partials = Strip::new(device, partials).parts();
        let totals = Strip::new(
            device,
            tables.iter().map(|table| table.columns * TICK_WORDS),
        );
        Chain::on(&Audited { device, control })
            .crews(add_rows)
            .crews(total_columns)
            .launch(
                tables
                    .iter()
                    .zip(partials.iter().zip(totals.parts()))
                    .map(|(table, (partials, totals))| table.summing(partials, &totals)),
            );
        totals
    }

    fn summing(&self, partials: &CubeTensor, totals: &CubeTensor) -> Instance {
        Instance::counting([self.crews(), 1]).with::<ColumnInput>(ColumnInputLaunch {
            rows: self.words.buffer_arg(),
            partials: partials.buffer_arg(),
            totals: totals.buffer_arg(),
            count: self.rows as u32,
            crews: self.crews() as u32,
            columns: self.columns as u32,
        })
    }
}

#[derive(CubeType, CubeLaunch, FrameArg)]
struct ColumnInput {
    rows: Words,
    partials: Words,
    totals: Words,
    count: u32,
    crews: u32,
    #[cube(comptime)]
    columns: u32,
}

#[derive(CubeType, CubeLaunch)]
struct FaultWords {
    words: Box<[u32]>,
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
fn total_columns(input: Config<ColumnInput>, mut control: Config<FaultWords>, members: Members) {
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
        faults.record(&mut control.value.words);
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

#[derive(CubeType, Clone, Copy)]
pub struct Folded {
    total: u64,
    operation: Code<Reduction>,
    faults: KernelFaults,
}

#[cube]
impl Folded {
    pub fn none(operation: Code<Reduction>) -> Folded {
        Folded {
            total: select(operation.is(Reduction::Minimum), u64::MAX, 0u64),
            operation,
            faults: KernelFaults::none(),
        }
    }

    pub fn add(&mut self, amount: u64) {
        self.total = combine_metric(self.total, amount, self.operation, &mut self.faults);
    }

    pub fn checked(&self) -> CheckedTicks {
        CheckedTicks {
            value: narrowed(self.total),
            faults: self.faults,
        }
    }

    pub fn across(&self, members: &Members) -> CheckedTicks {
        let mut tree = MetricTree {
            values: WorkgroupTree::lanes::<u64>(self.total, members),
            operation: self.operation,
            faults: self.faults,
        };
        WorkgroupTree::reduce::<MetricTree>(&mut tree, members);
        CheckedTicks {
            value: narrowed(tree.values[0usize]),
            faults: tree.faults,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split_words(values: &[u64]) -> Vec<u32> {
        values
            .iter()
            .flat_map(|&value| [value as u32, (value >> 32) as u32])
            .collect()
    }

    fn amounts(rows: usize, columns: usize) -> Vec<u64> {
        (0..(rows * columns) as u64)
            .map(|at| at.wrapping_mul(2_654_435_761) % (1 << 40))
            .collect()
    }

    fn column_sums(amounts: &[u64], columns: usize) -> Vec<u32> {
        let sums = (0..columns)
            .map(|column| amounts.iter().skip(column).step_by(columns).sum())
            .collect::<Vec<u64>>();
        split_words(&sums)
    }

    #[test]
    fn tick_columns_sum_every_row_on_gpu() -> Result<()> {
        use crate::{gpu::control::ControlWords, storage::flags::CONTROL_WORDS};
        let device = crate::testing::device(64)?;
        let control = device.tensor(&[0; CONTROL_WORDS]);
        [[1, 1], [255, 3], [4096, 8], [4097, 8], [70_000, 5]]
            .into_iter()
            .try_for_each(|[rows, columns]| {
                let amounts = amounts(rows, columns);
                let words = &device.tensor(&split_words(&amounts));
                let sums = TickRows {
                    words,
                    rows,
                    columns,
                }
                .sums(&device, &control);
                assert_eq!(
                    device.read(&sums)?,
                    column_sums(&amounts, columns),
                    "{rows} rows of {columns}"
                );
                Ok::<_, anyhow::Error>(())
            })?;
        assert!(
            ControlWords::record(&device, &control)?
                .fault_flags()?
                .is_empty()
        );
        Ok(())
    }

    #[test]
    fn several_tables_are_summed_in_one_go_on_gpu() -> Result<()> {
        use crate::{
            gpu::{control::ControlWords, profiling::Metering},
            storage::flags::CONTROL_WORDS,
        };
        let device = crate::testing::device(64)?;
        let control = device.tensor(&[0; CONTROL_WORDS]);
        [([3, 250, 1], 1), ([3, 70_000, 4097], 2)]
            .into_iter()
            .try_for_each(|(rows, launches)| {
                const COLUMNS: usize = 2;
                let amounts = rows.map(|rows| amounts(rows, COLUMNS));
                let strip = Strip::new(&device, amounts.iter().map(|amounts| amounts.len() * 2));
                device.write(&strip.words, &split_words(&amounts.concat()));
                let parts = strip.parts();
                let tables = parts
                    .iter()
                    .zip(rows)
                    .map(|(words, rows)| TickRows {
                        words,
                        rows,
                        columns: COLUMNS,
                    })
                    .collect::<Vec<_>>();
                device.meter.start(Metering::Launches);
                let sums = TickRows::summed(&device, &tables, &control).parts();
                let costs = device.meter.costs();
                let launched = costs.values().map(|cost| cost.launches).sum::<u64>();
                assert_eq!(launched, launches, "{rows:?}");
                sums.iter().zip(&amounts).try_for_each(|(sums, amounts)| {
                    assert_eq!(
                        device.read(sums)?,
                        column_sums(amounts, COLUMNS),
                        "{rows:?}"
                    );
                    Ok::<_, anyhow::Error>(())
                })
            })?;
        assert!(
            ControlWords::record(&device, &control)?
                .fault_flags()?
                .is_empty()
        );
        Ok(())
    }

    #[test]
    fn tick_columns_report_overflow_on_gpu() -> Result<()> {
        use crate::{gpu::control::ControlWords, storage::flags::CONTROL_WORDS};
        let device = crate::testing::device(64)?;
        let control = device.tensor(&[0; CONTROL_WORDS]);
        let words = &device.tensor(&split_words(&[u64::from(u32::MAX), u64::MAX, 1, 1]));
        let sums = TickRows {
            words,
            rows: 2,
            columns: 2,
        }
        .sums(&device, &control);
        assert_eq!(device.read(&sums)?, split_words(&[1 << 32, 0]));
        assert_eq!(
            ControlWords::record(&device, &control)?.fault_flags()?,
            FaultFlags::ARITHMETIC_OVERFLOW
        );
        Ok(())
    }
}
