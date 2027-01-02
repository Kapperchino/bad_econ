use super::buffer::{DType, Shape};
use crate::GpuBuffer;
use crate::system::AsBufferArg;
use crate::system::Members;
use crate::{
    Device,
    storage::tiles::Words,
    system,
    system::{Config, Tiling, dispatch},
};
use cubecl::prelude::*;

pub fn same_buffer(recorded: &GpuBuffer, current: &GpuBuffer) -> bool {
    (
        recorded.handle.memory.descriptor(),
        recorded.handle.service,
        recorded.handle.offset_start,
        recorded.handle.offset_end,
        recorded.handle.size(),
        &recorded.meta,
        recorded.dtype,
    ) == (
        current.handle.memory.descriptor(),
        current.handle.service,
        current.handle.offset_start,
        current.handle.offset_end,
        current.handle.size(),
        &current.meta,
        current.dtype,
    )
}

pub fn copy(device: &Device, source: &GpuBuffer, target: &GpuBuffer) {
    copy_contiguous(device, source, target);
}

pub fn copy_contiguous(device: &Device, source: &GpuBuffer, target: &GpuBuffer) {
    let words = source.meta.num_elements();
    dispatch(
        device,
        copy_words,
        Tiling::over(words, device.workgroup()),
        CopyInputLaunch {
            source: source.buffer_arg(),
            target: target.buffer_arg(),
            count: words as u32,
        },
    );
}

pub fn word_slice(tensor: &GpuBuffer, offset: usize, words: usize) -> GpuBuffer {
    let length = tensor.meta.num_elements();
    let handle = tensor
        .handle
        .clone()
        .offset_start((offset * size_of::<u32>()) as u64)
        .offset_end(((length - offset - words) * size_of::<u32>()) as u64);
    GpuBuffer::new_contiguous(
        tensor.client.clone(),
        Shape::new([words]),
        handle,
        DType::U32,
    )
}

#[derive(CubeType, CubeLaunch)]
struct CopyInput {
    source: Words,
    target: Words,
    count: u32,
}

#[system(threads)]
fn copy_words(input: Config<CopyInput>, members: Members) {
    let mut input = input.value;
    let index = members.item;
    if index < input.count {
        input.target.set(index, input.source.get(index));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{compare_shaders, device};

    #[test]
    fn naga_fallback_keeps_declared_limits_on_gpu() -> anyhow::Result<()> {
        use crate::system::{Compiler, launch};
        let device = device(64)?;
        let source = device.tensor(&[5, 6, 7, 8]);
        let target = device.tensor(&[1, 2, 3, 4]);
        let input = CopyInputLaunch {
            source: unsafe { BufferArg::from_raw_parts(source.handle.clone(), 2) },
            target: target.buffer_arg(),
            count: 4,
        };
        assert_eq!(
            launch(&device, copy_words, Tiling::items(4), input),
            Compiler::CubeCl
        );
        assert_eq!(device.read(&target)?, [5, 6, 0, 0]);
        Ok(())
    }

    #[test]
    fn naga_copies_keep_buffer_bounds_and_offsets_on_gpu() -> anyhow::Result<()> {
        let device = device(64)?;
        let data = (1..201).collect::<Vec<u32>>();
        let source = device.tensor(&data);
        for count in [0, 1, 63, 64, 65, 129, 137] {
            let target = |out| CopyInputLaunch {
                source: word_slice(&source, 7, 125).buffer_arg(),
                target: word_slice(out, 3, 130).buffer_arg(),
                count,
            };
            let candidate = device.tensor(&[u32::MAX; 151]);
            let reference = device.tensor(&[u32::MAX; 151]);
            compare_shaders(
                &device,
                copy_words,
                count as usize,
                target(&candidate),
                target(&reference),
            );
            let actual = device.read(&candidate)?;
            assert_eq!(actual, device.read(&reference)?);
            let mut expected = vec![u32::MAX; 151];
            for i in 0..(count as usize).min(130) {
                expected[i + 3] = data[7..132].get(i).copied().unwrap_or_default();
            }
            assert_eq!(actual, expected);
        }
        Ok(())
    }
}
