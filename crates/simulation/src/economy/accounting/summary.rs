use anyhow::Result;
use bad_econ_compute::Device;
use bad_econ_compute::parallel::reduction::{combine_metrics, reduce_metric};
use bad_econ_compute::parallel::workgroup::Reduction;
use bad_econ_compute::storage::{
    codes::Code,
    tiles::{coordinate, coordinates, coordinates3, put},
    words::ceildiv,
};
use bad_econ_compute::system::{
    AsBufferArg, Kernel, LANE, METRIC, Members, Partitioning, ROW, System, TICK_WORD, Tiling,
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use cubecl::tile::{Level, TileTensor};

pub(crate) fn summary(
    device: &Device,
    input: &CubeTensor,
    output: &CubeTensor,
    control: &CubeTensor,
    groups: &CubeTensor,
) -> Result<()> {
    use crate::economy::layout::SummaryLayout as S;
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
        use crate::economy::layout::SummaryLayout as S;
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
        use crate::economy::layout::SummaryLayout as S;
        let minimum = metric == S::MINIMUM_WAGE
            || metric == S::MINIMUM_PRICE
            || (metric >= S::WAGE_MINIMA
                && metric < S::WAGE_MINIMA + bad_econ_domain::Good::COUNT as u32)
            || (metric >= S::PRICE_MINIMA
                && metric < S::PRICE_MINIMA + bad_econ_domain::Good::COUNT as u32);
        let maximum = metric == S::MAXIMUM_WAGE
            || metric == S::MAXIMUM_PRICE
            || (metric >= S::WAGE_MAXIMA
                && metric < S::WAGE_MAXIMA + bad_econ_domain::Good::COUNT as u32)
            || (metric >= S::PRICE_MAXIMA
                && metric < S::PRICE_MAXIMA + bad_econ_domain::Good::COUNT as u32);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::economy::layout::SummaryLayout as S;
    use cubek::reduce::ReduceOperation;

    fn summary_operation(metric: u32) -> ReduceOperation {
        use bad_econ_domain::Good;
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

    #[test]
    fn summary_reductions_preserve_wide_totals_and_extrema_on_gpu() -> Result<()> {
        use bad_econ_compute::gpu::control::ControlBuffer;
        let device = bad_econ_compute::testing::device(64)?;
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
        Ok(())
    }
}
