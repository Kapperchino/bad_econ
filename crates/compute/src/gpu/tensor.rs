use crate::system::AsBufferArg;
use crate::system::Members;
use crate::{
    Device,
    storage::tiles::Words,
    system,
    system::{Config, Tiling, dispatch},
};
use burn::tensor::{DType, Shape};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

pub fn same_buffer(recorded: &CubeTensor, current: &CubeTensor) -> bool {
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

pub fn copy(device: &Device, source: &CubeTensor, target: &CubeTensor) {
    cubecl::std::tensor::copy_into(
        &device.client,
        source.clone().binding(),
        target.clone().binding(),
        u32::elem_type_native(),
    );
}

pub fn copy_contiguous(device: &Device, source: &CubeTensor, target: &CubeTensor) {
    let words = source.meta.num_elements();
    dispatch::<_, CopyInput>(
        device,
        copy_words,
        Tiling::over(words, device.workgroup()),
        || CopyInputLaunch {
            source: source.buffer_arg(),
            target: target.buffer_arg(),
            count: words as u32,
        },
    );
}

pub fn word_slice(tensor: &CubeTensor, offset: usize, words: usize) -> CubeTensor {
    let length = tensor.meta.num_elements();
    let handle = tensor
        .handle
        .clone()
        .offset_start((offset * size_of::<u32>()) as u64)
        .offset_end(((length - offset - words) * size_of::<u32>()) as u64);
    CubeTensor::new_contiguous(
        tensor.client.clone(),
        tensor.device.clone(),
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
    let source = input.source;
    let mut target = input.target;
    let index = members.item;
    if index < input.count {
        target.set(index, source.get(index));
    }
}
