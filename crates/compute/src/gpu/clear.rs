use crate::storage::tiles::Words;
use crate::system::AsBufferArg;
use crate::system::Members;
use crate::{
    Device, system,
    system::{Config, Tiling, dispatch},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use std::ops::Range;

pub(super) fn fill_words(device: &Device, tensor: &CubeTensor, scope: ClearScope, value: u32) {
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Clearing {
    Everything,
    Outside,
}

#[derive(CubeType, CubeLaunch)]
struct ClearInput {
    words: Words,
    count: u32,
    value: u32,
    spared_start: u32,
    spared_end: u32,
    #[cube(comptime)]
    clearing: Clearing,
}

#[cube]
impl ClearInput {
    fn clears(&self, index: u32) -> bool {
        match comptime!(self.clearing) {
            Clearing::Everything => true,
            Clearing::Outside => index < self.spared_start || index >= self.spared_end,
        }
    }
}

#[system(threads)]
fn overwrite_words(input: Config<ClearInput>, members: Members) {
    let mut input = input.value;
    let index = members.item;
    if index < input.count && input.clears(index) {
        input.words.set(index, input.value);
    }
}
