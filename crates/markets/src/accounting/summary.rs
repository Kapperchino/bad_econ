use anyhow::Result;
use bad_econ_compute::Device;
use bad_econ_compute::parallel::reduction::{combine_metrics, reduce_metric};
use bad_econ_compute::parallel::workgroup::Reduction;
use bad_econ_compute::storage::tiles::Words;
use bad_econ_compute::storage::{
    codes::Code,
    layout::TICK_WORDS,
    words::{ceildiv, ticks},
};
use bad_econ_compute::system::AsBufferArg;
use bad_econ_compute::system::{Members, Tiling};
use bad_econ_core::{system, system::Config};
use bad_econ_world::host::{Control, ControlHost};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

pub(crate) fn summary(
    device: &Device,
    input: &CubeTensor,
    output: &CubeTensor,
    control: &CubeTensor,
    groups: &CubeTensor,
) -> Result<()> {
    use crate::layout::SummaryLayout as S;
    let _rows = input.meta.num_elements() / (S::METRICS * 2);
    ControlHost::new(device, control).dispatch::<_, SummaryInput>(
        reduce_metric_rows,
        Tiling::over(S::METRICS * device.workgroup() as usize, device.workgroup()),
        || SummaryInputLaunch {
            values: input.buffer_arg(),
            output: output.buffer_arg(),
            groups: groups.buffer_arg(),
        },
    );
    Ok(())
}

#[derive(CubeType, CubeLaunch)]
struct SummaryInput {
    values: Words,
    output: Words,
    groups: Words,
}

#[system(threads)]
fn reduce_metric_rows(mut control: Control, mut input: Config<SummaryInput>, members: Members) {
    use crate::layout::SummaryLayout as S;
    let metric = members.group;
    if metric < S::METRICS as u32 {
        let summary = MetricSummary::of(metric);
        let rows = input.value.groups.get(metric);
        let mut total = summary.identity();
        for block in 0..ceildiv(rows, members.width) {
            let row = block * members.width + members.unit;
            if row < rows {
                let at = (row * S::METRICS as u32 + metric) * comptime!(TICK_WORDS as u32);
                total = combine_metrics(
                    total,
                    input.value.values.wide(at),
                    summary.operation,
                    &mut control.words,
                );
            }
        }
        let total = reduce_metric(total, summary.operation, &mut control.words, &members);
        if members.unit == 0 {
            let value = summary.settled(total);
            input.value.output.set_amount(
                metric * comptime!(TICK_WORDS as u32),
                ticks(u32::cast_from(value), u32::cast_from(value >> 32)),
            );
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
        use crate::layout::SummaryLayout as S;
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
    use crate::layout::SummaryLayout as S;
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
