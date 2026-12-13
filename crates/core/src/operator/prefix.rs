use bad_econ_compute::{
    Device,
    parallel::{
        ScanHierarchy,
        workgroup::{TickTree, WorkgroupTree},
    },
    storage::{
        layout::TICK_WORDS,
        tiles::Words,
        words::{plus, zero},
    },
    system::{AsBufferArg, ITEMS, Kernel, Members, Partitioning, System, Tiling},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum PrefixPass {
    Blocks,
    Carries,
}

#[derive(CubeType, CubeLaunch)]
struct PrefixInput {
    words: Words,
    offset: u32,
    count: u32,
    totals: u32,
    #[cube(comptime)]
    pass: PrefixPass,
}

struct PrefixKernel;

#[cube]
impl Kernel for PrefixKernel {
    type Input = PrefixInput;

    fn execute(input: PrefixInput, space: &Partitioning) {
        let mut words = input.words;
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let at = input.offset + members.item * comptime!(TICK_WORDS as u32);
                let present = members.item < input.count;
                match comptime!(input.pass) {
                    PrefixPass::Blocks => {
                        let mut value = zero();
                        if present {
                            value = words.amount(at);
                        }
                        let mut tree = TickTree::new(value, &members);
                        WorkgroupTree::inclusive_scan::<TickTree>(&mut tree, &members);
                        if present {
                            words.set_amount(at, tree.values[members.unit as usize]);
                        }
                        if members.unit == 0 && present {
                            words.set_amount(
                                input.totals + members.group * comptime!(TICK_WORDS as u32),
                                tree.values[(members.width - 1) as usize],
                            );
                        }
                    }
                    PrefixPass::Carries => {
                        if present && members.group > 0 {
                            let carried = words.amount(
                                input.totals + (members.group - 1) * comptime!(TICK_WORDS as u32),
                            );
                            let value = plus(words.amount(at), carried).value;
                            words.set_amount(at, value);
                        }
                    }
                }
            }
        }
    }
}

pub fn prefix_words(device: &Device, count: usize) -> usize {
    ScanHierarchy::new(0, count, device.workgroup(), TICK_WORDS)
        .end
        .max(TICK_WORDS)
        + TICK_WORDS
}

pub fn tick_prefix(device: &Device, words: &CubeTensor, count: usize) {
    let hierarchy = ScanHierarchy::new(0, count, device.workgroup(), TICK_WORDS);
    let launch = |level: &bad_econ_compute::parallel::ScanLevel, pass| {
        PrefixKernel::launch_tiled(
            device,
            Tiling::whole(ITEMS, level.count, device.workgroup()),
            |_| PrefixInputLaunch {
                words: words.buffer_arg(),
                offset: level.offset as u32,
                count: level.count as u32,
                totals: (level.offset + level.count * TICK_WORDS) as u32,
                pass,
            },
        );
    };
    hierarchy
        .levels
        .iter()
        .for_each(|level| launch(level, PrefixPass::Blocks));
    hierarchy
        .offset_levels()
        .iter()
        .rev()
        .for_each(|level| launch(level, PrefixPass::Carries));
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Result;
    use bad_econ_compute::{
        storage::layout::{decode, encode},
        testing::device,
    };

    #[test]
    fn tick_prefixes_carry_across_every_level_on_gpu() -> Result<()> {
        let device = device(64)?;
        for count in [1usize, 2, 63, 64, 65, 4096, 4097, 300_000] {
            let values = (0..count)
                .map(|at| (at as u64 * 7919) % 1000 + (1 << 31))
                .collect::<Vec<_>>();
            let mut words = bytemuck_words(&values);
            words.resize(prefix_words(&device, count), 0);
            let buffer = device.tensor(&words);
            tick_prefix(&device, &buffer, count);
            let expected = values
                .iter()
                .scan(0u64, |total, value| {
                    *total += value;
                    Some(*total)
                })
                .collect::<Vec<_>>();
            assert_eq!(
                decode(&device.read_range(&buffer, 0, count * TICK_WORDS)?),
                expected,
                "{count} values"
            );
        }
        Ok(())
    }

    fn bytemuck_words(values: &[u64]) -> Vec<u32> {
        encode(values)
            .into_iter()
            .map(u64::from)
            .flat_map(|value| [value as u32, (value >> 32) as u32])
            .collect()
    }
}
