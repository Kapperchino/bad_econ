use crate::{
    Device,
    parallel::{
        crew::{CREW, Chunk, Tally},
        workgroup::{Reduction, TreeStorage, TreeStorageExpand, WorkgroupTree},
    },
    storage::{
        codes::Code,
        flags::{FaultFlags, KernelFaults},
        layout::{HIGH_WORD, LOW_WORD, TICK_WORDS},
        strip::Strip,
        tiles::Words,
        words::{CheckedTicks, narrowed, native, ticks},
    },
    system,
    system::{
        AsBufferArg, BoundArgument, Chain, Config, ConfigId, FrameArg, Group, Instance, Members,
        ProgramHost, Rows,
    },
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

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

    fn host(
        &self,
        _casts: &[system::Cast],
        _writers: system::Writers,
        launch: impl FnOnce(Vec<BoundArgument>),
    ) {
        launch(vec![ConfigId::argument::<FaultWords>(FaultWordsLaunch {
            words: self.control.buffer_arg(),
        })]);
    }
}

impl TickRows<'_> {
    fn crews(&self) -> usize {
        self.rows.div_ceil(CREW_ROWS as usize).max(1)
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
        Instance::counting([
            Rows::shared_by(self.crews(), self.rows),
            Rows::shared_by(1, self.crews()),
        ])
        .with::<ColumnInput>(ColumnInputLaunch {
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
            input.partials.set_amount(at, narrowed(low));
            input
                .partials
                .set_amount(at + comptime!(TICK_WORDS as u32), narrowed(high));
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
impl TreeStorage for MetricTree {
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

    pub fn in_plane(&self, group: &Group) -> CheckedTicks {
        let mut overflow = group.maximum(u32::cast_from(!self.faults.is_empty())) != 0;
        let value = match self.operation.bits() {
            Reduction::MINIMUM_WORD => group.least(narrowed(self.total)),
            Reduction::MAXIMUM_WORD => {
                let reversed = group.least(narrowed(u64::MAX - self.total));
                narrowed(u64::MAX - native(reversed))
            }
            _ => {
                let low = group.sum64(self.total & 0xffff_ffffu64);
                let high = group.sum64(self.total >> 32u64) + (low >> 32u64);
                overflow = overflow || high > 0xffff_ffffu64;
                ticks(u32::cast_from(low), u32::cast_from(high))
            }
        };
        CheckedTicks {
            value,
            faults: KernelFaults::when(
                overflow,
                KernelFaults::new(comptime!(FaultFlags::ARITHMETIC_OVERFLOW)),
            ),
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
    use crate::{gpu::profiling::Metering, storage::flags::CONTROL_WORDS};
    use anyhow::Result;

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
        let device = crate::testing::device(64)?;
        let control = device.tensor(&[0; CONTROL_WORDS]);
        [[1, 1], [255, 3], [4096, 8], [4097, 8], [70_000, 5]]
            .into_iter()
            .try_for_each(|[rows, columns]| {
                let amounts = amounts(rows, columns);
                let table = TickRows {
                    words: &device.tensor(&split_words(&amounts)),
                    rows,
                    columns,
                };
                let sums = TickRows::summed(&device, &[table], &control);
                assert_eq!(
                    device.read(&sums.words)?,
                    column_sums(&amounts, columns),
                    "{rows} rows of {columns}"
                );
                Ok::<_, anyhow::Error>(())
            })?;
        assert!(FaultFlags::read(&device.read(&control)?)?.is_empty());
        Ok(())
    }

    #[test]
    fn several_tables_are_summed_in_one_go_on_gpu() -> Result<()> {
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
        assert!(FaultFlags::read(&device.read(&control)?)?.is_empty());
        Ok(())
    }

    #[test]
    fn tick_columns_report_overflow_on_gpu() -> Result<()> {
        let device = crate::testing::device(64)?;
        let control = device.tensor(&[0; CONTROL_WORDS]);
        let table = TickRows {
            words: &device.tensor(&split_words(&[u64::from(u32::MAX), u64::MAX, 1, 1])),
            rows: 2,
            columns: 2,
        };
        let sums = TickRows::summed(&device, &[table], &control);
        assert_eq!(device.read(&sums.words)?, split_words(&[1 << 32, 0]));
        assert_eq!(
            FaultFlags::read(&device.read(&control)?)?,
            FaultFlags::ARITHMETIC_OVERFLOW
        );
        Ok(())
    }
}
