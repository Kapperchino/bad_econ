use cubecl::prelude::*;

#[cube]
pub(in crate::simulation) trait SortedProbe: CubeType {
    fn precedes(&self, index: u32) -> bool;
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(in crate::simulation) enum Midpoint {
    Sum,
    Offset,
}

#[cube]
pub(in crate::simulation) fn partition_point<P: SortedProbe>(
    probe: &P,
    start: u32,
    end: u32,
    #[comptime] midpoint: Midpoint,
) -> u32 {
    let mut low = start;
    let mut high = end;
    while low < high {
        let middle = match midpoint {
            Midpoint::Sum => (low + high) / 2,
            Midpoint::Offset => low + (high - low) / 2,
        };
        let before = probe.precedes(middle);
        low = select(before, middle + 1, low);
        high = select(before, high, middle);
    }
    low
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulation::storage::tiles::{Row, RowMut, Words};
    use crate::simulation::system::{Kernel, Partitioning, System, Tiling};
    use cubecl::tile::{Dimension, Tile, TileTensor};

    const TARGET: Dimension = Dimension(2);
    const TARGET_WORD: Dimension = Dimension(3);
    const VALUE: Dimension = Dimension(4);
    const RESULT_WORD: Dimension = Dimension(5);

    #[derive(CubeType)]
    struct BelowTarget {
        values: Words,
        target: u32,
    }

    #[cube]
    impl SortedProbe for BelowTarget {
        fn precedes(&self, index: u32) -> bool {
            self.values.get(index) < self.target
        }
    }

    #[cube]
    fn below(
        values: &Tile,
        count: u32,
        target: u32,
        start: u32,
        #[comptime] midpoint: Midpoint,
    ) -> u32 {
        let probe = BelowTarget {
            values: Words::of(values, VALUE),
            target,
        };
        partition_point::<BelowTarget>(&probe, start, count, midpoint)
    }

    #[derive(CubeType, CubeLaunch)]
    struct PartitionTiles {
        values: TileTensor<'static>,
        targets: TileTensor<'static>,
        output: TileTensor<'static>,
        value_count: u32,
        count: u32,
    }

    struct PartitionProbe;

    #[cube]
    impl Kernel for PartitionProbe {
        type Input = PartitionTiles;

        fn execute(mut input: PartitionTiles, space: &Partitioning) {
            let values = input.values.tile(space);
            let targets = input.targets.tile(space);
            let output = input.output.tile_mut(space);
            for group in space {
                for unit in &group {
                    if (unit.origin(TARGET) as u32) < input.count {
                        let target = Row::of(&targets.at(&unit), TARGET_WORD).number(0usize);
                        let mut result = RowMut::of(output.at(&unit));
                        result.set_number(
                            0usize,
                            below(
                                &values,
                                input.value_count,
                                target,
                                0u32,
                                comptime!(Midpoint::Sum),
                            ),
                        );
                        result.set_number(
                            1usize,
                            below(
                                &values,
                                input.value_count,
                                target,
                                1u32,
                                comptime!(Midpoint::Offset),
                            ),
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn partition_points_match_host_binary_search_on_gpu() -> anyhow::Result<()> {
        let device = crate::simulation::tests::device(64)?;
        let values = [1u32, 3, 3, 3, 7, 9, 12, 12, 40];
        let targets = [0u32, 1, 2, 3, 4, 12, 13, 41];
        let output = device.empty(targets.len() * 2);
        let sorted = device.tensor(&values);
        let probes = device.tensor(&targets);
        PartitionProbe::launch_tiled(
            &device,
            Tiling::over(TARGET, targets.len(), device.workgroup)
                .axis(TARGET_WORD, 1)
                .axis(VALUE, values.len())
                .axis(RESULT_WORD, 2),
            |binder| PartitionTilesLaunch {
                values: binder.bind(&sorted, &[VALUE], &[values.len()]),
                targets: binder.bind(&probes, &[TARGET, TARGET_WORD], &[targets.len(), 1]),
                output: binder.bind(&output, &[TARGET, RESULT_WORD], &[targets.len(), 2]),
                value_count: values.len() as u32,
                count: targets.len() as u32,
            },
        );
        let expected = targets
            .iter()
            .flat_map(|&target| {
                let point = values.partition_point(|&value| value < target) as u32;
                [point, point.max(1)]
            })
            .collect::<Vec<_>>();
        assert_eq!(device.read(&output)?, expected);
        Ok(())
    }
}
