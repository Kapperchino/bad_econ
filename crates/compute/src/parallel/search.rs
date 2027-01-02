use bad_econ_compute::kernel::prelude::*;

#[device_fn]
pub trait Candidates: KernelType {
    fn next(&self, start: u32) -> u32;
}

#[device_fn]
pub trait SortedProbe: KernelType {
    fn precedes(&self, index: u32) -> bool;
}

#[device_fn]
pub fn partition_point<P: SortedProbe>(probe: &P, start: u32, end: u32) -> u32 {
    let mut low = start;
    let mut high = end;
    while low < high {
        let middle = low + (high - low) / 2;
        let before = probe.precedes(middle);
        low = select(before, middle + 1, low);
        high = select(before, high, middle);
    }
    low
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::tiles::{Row, Words};
    use crate::system::AsBufferArg;
    use crate::{
        system,
        system::{Config, Members, Tiling, dispatch},
    };

    #[derive(KernelType)]
    struct BelowTarget {
        values: Words,
        target: u32,
    }

    #[device_fn]
    impl SortedProbe for BelowTarget {
        fn precedes(&self, index: u32) -> bool {
            self.values.get(index) < self.target
        }
    }

    #[device_fn]
    fn below(values: &Words, count: u32, target: u32, start: u32) -> u32 {
        let probe = BelowTarget {
            values: values.clone(),
            target,
        };
        partition_point::<BelowTarget>(&probe, start, count)
    }

    #[derive(KernelType, KernelArgs)]
    struct PartitionInput {
        values: Words,
        targets: Words,
        output: Words,
        value_count: u32,
        count: u32,
    }

    #[system(threads)]
    fn partition_probe(input: Config<PartitionInput>, members: Members) {
        let mut input = input.value;
        let values = input.values;
        let targets = input.targets;
        let output = input.output;
        if members.item < input.count {
            let target = targets.get(members.item);
            let mut result = Row::of(&output, members.item, 2u32);
            result.set_number(0usize, below(&values, input.value_count, target, 0u32));
            result.set_number(1usize, below(&values, input.value_count, target, 1u32));
        }
    }

    #[test]
    fn partition_points_match_host_binary_search_on_gpu() -> anyhow::Result<()> {
        let device = crate::testing::device(64)?;
        let values = [1u32, 3, 3, 3, 7, 9, 12, 12, 40];
        let targets = [0u32, 1, 2, 3, 4, 12, 13, 41];
        let output = device.empty(targets.len() * 2);
        let sorted = device.tensor(&values);
        let probes = device.tensor(&targets);
        dispatch(
            &device,
            partition_probe,
            Tiling::over(targets.len(), device.workgroup()),
            PartitionInputLaunch {
                values: sorted.buffer_arg(),
                targets: probes.buffer_arg(),
                output: output.buffer_arg(),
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
