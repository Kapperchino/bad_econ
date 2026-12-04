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
    use crate::simulation::system::{AsBufferArg, Kernel, LaunchShape, System};

    #[derive(CubeType)]
    struct BelowTarget<'a> {
        values: &'a [u32],
        target: u32,
    }

    #[cube]
    impl<'a> SortedProbe for BelowTarget<'a> {
        fn precedes(&self, index: u32) -> bool {
            self.values[index as usize] < self.target
        }
    }

    #[cube]
    fn below<'a>(
        values: &'a [u32],
        target: u32,
        start: u32,
        #[comptime] midpoint: Midpoint,
    ) -> u32 {
        let probe = BelowTarget::<'a> { values, target };
        partition_point::<BelowTarget<'a>>(&probe, start, values.len() as u32, midpoint)
    }

    #[derive(CubeType, CubeLaunch)]
    struct PartitionInput {
        values: Box<[u32]>,
        targets: Box<[u32]>,
        output: Box<[u32]>,
    }

    struct PartitionProbe;

    #[cube]
    impl Kernel for PartitionProbe {
        type Input = PartitionInput;

        fn execute(mut input: PartitionInput) {
            let values: &[u32] = &input.values;
            let targets: &[u32] = &input.targets;
            let output: &mut [u32] = &mut input.output;
            let index = ABSOLUTE_POS;
            if index < targets.len() {
                let target = targets[index];
                output[index * 2] = below(values, target, 0u32, comptime!(Midpoint::Sum));
                output[index * 2 + 1] = below(values, target, 1u32, comptime!(Midpoint::Offset));
            }
        }
    }

    #[test]
    fn partition_points_match_host_binary_search_on_gpu() -> anyhow::Result<()> {
        let device = crate::simulation::tests::device(64)?;
        let values = [1u32, 3, 3, 3, 7, 9, 12, 12, 40];
        let targets = [0u32, 1, 2, 3, 4, 12, 13, 41];
        let output = device.empty(targets.len() * 2);
        PartitionProbe::launch(
            &device,
            LaunchShape::new(
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(targets.len() as u32),
            ),
            PartitionInputLaunch {
                values: device.tensor(&values).into_buffer_arg(),
                targets: device.tensor(&targets).into_buffer_arg(),
                output: output.buffer_arg(),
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
