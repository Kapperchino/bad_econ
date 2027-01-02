use crate::GpuBuffer;
use crate::storage::tiles::Words;
use crate::system::AsBufferArg;
use crate::system::Members;
use crate::{
    Device, system,
    system::{Config, Tiling, dispatch},
};
use bad_econ_compute::kernel::prelude::*;
use std::ops::Range;

pub(super) fn fill_words(device: &Device, tensor: &GpuBuffer, scope: ClearScope, value: u32) {
    let words = tensor.meta.num_elements();
    let (spared, clearing) = match scope {
        ClearScope::Everything => (0..0, Clearing::Everything),
        ClearScope::Outside(spared) => (spared, Clearing::Outside),
    };
    dispatch(
        device,
        overwrite_words,
        Tiling::over(words, device.workgroup()),
        ClearInputLaunch {
            words: tensor.buffer_arg(),
            count: words as u32,
            value,
            spared_start: spared.start as u32,
            spared_end: spared.end as u32,
            clearing,
        },
    );
}

pub(super) enum ClearScope {
    Everything,
    Outside(Range<usize>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Clearing {
    Everything,
    Outside,
}

#[derive(KernelType, KernelArgs, crate::system::shader::ShaderInput)]
struct ClearInput {
    words: Words,
    count: u32,
    value: u32,
    spared_start: u32,
    spared_end: u32,
    #[fixed]
    clearing: Clearing,
}

#[system(threads)]
#[shader]
fn overwrite_words(input: Config<ClearInput>, members: Members) {
    let mut input = input.value;
    let index = members.item;
    let clear = match comptime!(input.clearing) {
        Clearing::Everything => true,
        Clearing::Outside => index < input.spared_start || index >= input.spared_end,
    };
    if index < input.count && clear {
        input.words.set(index, input.value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        gpu::tensor::word_slice,
        testing::{compare_shaders, device},
    };

    #[test]
    fn naga_clears_match_general_shaders_with_spared_ranges_on_gpu() -> anyhow::Result<()> {
        for width in [32, 64, 128, 256] {
            let device = device(width)?;
            let original = (0..141).collect::<Vec<u32>>();
            let native = device.tensor(&original);
            let fallback = device.tensor(&original);
            for clearing in [Clearing::Outside, Clearing::Everything, Clearing::Outside] {
                let target = |tensor| ClearInputLaunch {
                    words: word_slice(tensor, 3, 133).buffer_arg(),
                    count: 133,
                    value: match clearing {
                        Clearing::Everything => u32::MAX,
                        Clearing::Outside => 600 + width,
                    },
                    spared_start: 9,
                    spared_end: 111,
                    clearing,
                };
                compare_shaders(
                    &device,
                    overwrite_words,
                    133,
                    target(&native),
                    target(&fallback),
                );
                let actual = device.read(&native)?;
                assert_eq!(actual, device.read(&fallback)?);
                assert_eq!(&actual[..3], &original[..3]);
                assert_eq!(&actual[136..], &original[136..]);
                assert_eq!(actual[3], target(&native).value);
            }
        }
        Ok(())
    }
}
