use crate::model::prelude::*;
use crate::system;
use bad_econ_compute::GpuBuffer;
use bad_econ_compute::{
    Device,
    parallel::ScanHierarchy,
    storage::{layout::TICK_WORDS, tiles::Words},
    system::{AsBufferArg, Config, Members, Tiling, dispatch},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum PrefixPass {
    Blocks,
    Carries,
}

#[value(settings)]
#[derive(bad_econ_compute::system::shader::ShaderInput)]
struct PrefixInput {
    words: Words,
    offset: u32,
    count: u32,
    totals: u32,
    #[fixed]
    pass: PrefixPass,
}

#[system(threads)]
#[shader]
fn accumulate_ticks(input: Config<PrefixInput>, members: Members) {
    let input = input.value;
    let mut words = input.words;
    let at = input.offset + members.item * const { TICK_WORDS as u32 };
    let present = members.item < input.count;
    match const { input.pass } {
        PrefixPass::Blocks => {
            let sums = members.tick_prefix(&words, at, input.count);
            if present {
                words.set_amount(at, sums.value);
            }
            if members.unit == 0 && present {
                words.set_amount(
                    input.totals + members.group * const { TICK_WORDS as u32 },
                    sums.total,
                );
            }
        }
        PrefixPass::Carries => {
            if present && members.group > 0 {
                let carried =
                    words.amount(input.totals + (members.group - 1) * const { TICK_WORDS as u32 });
                words.add_amount(at, carried);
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

pub fn tick_prefix(device: &Device, words: &GpuBuffer, count: usize) {
    tick_prefix_at(device, words, 0, count);
}

pub fn tick_prefix_at(device: &Device, words: &GpuBuffer, start: usize, count: usize) {
    let hierarchy = ScanHierarchy::new(start, count, device.workgroup(), TICK_WORDS);
    let launch = |level: &bad_econ_compute::parallel::ScanLevel, pass| {
        dispatch(device, accumulate_ticks, Tiling::items(level.count), {
            PrefixInputLaunch {
                words: words.buffer_arg(),
                offset: level.offset as u32,
                count: level.count as u32,
                totals: (level.offset + level.count * TICK_WORDS) as u32,
                pass,
            }
        });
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
    use bad_econ_compute::{storage::layout::decode, testing::device};

    #[test]
    fn naga_scans_match_general_shaders_across_workgroups_and_overflow_on_gpu() -> Result<()> {
        use bad_econ_compute::{capabilities::PlaneOps, testing::compare_shaders};
        for width in [32, 64, 128, 256] {
            let native = device(width)?;
            let mut shared = native.clone();
            shared.capabilities.plane_ops = PlaneOps::Unsupported;
            for device in [native, shared] {
                let count = width as usize * 2 + 1;
                let mut data = vec![99; 3];
                data.extend((0..count).flat_map(|i| [u32::MAX - i as u32, u32::MAX - i as u32]));
                let totals = data.len();
                data.extend([7; 9]);
                let candidate = device.tensor(&data);
                let reference = device.tensor(&data);
                for pass in [PrefixPass::Blocks, PrefixPass::Carries] {
                    let input = |words: &GpuBuffer| PrefixInputLaunch {
                        words: words.buffer_arg(),
                        offset: 3,
                        count: count as u32,
                        totals: totals as u32,
                        pass,
                    };
                    compare_shaders(
                        &device,
                        accumulate_ticks,
                        count,
                        input(&candidate),
                        input(&reference),
                    );
                    let actual = device.read(&candidate)?;
                    assert_eq!(actual, device.read(&reference)?, "width {width}, {pass:?}");
                    assert_eq!(&actual[..3], &[99; 3]);
                    assert_eq!(&actual[totals + 6..], &[7; 3]);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn tick_prefixes_carry_across_every_level_on_gpu() -> Result<()> {
        let device = device(64)?;
        for count in [1usize, 2, 63, 64, 65, 4096, 4097, 300_000] {
            let values = (0..count)
                .map(|at| (at as u64 * 7919) % 1000 + (1 << 31))
                .collect::<Vec<_>>();
            let mut words = values
                .iter()
                .flat_map(|&value| [value as u32, (value >> 32) as u32])
                .collect::<Vec<_>>();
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
}
