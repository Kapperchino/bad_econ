use crate::storage::tiles::Words;
use crate::system::AsBufferArg;
use crate::system::Members;
use crate::{
    Device,
    storage::flags::{FAULT_KINDS, FAULT_WORD},
    system,
    system::{Config, Tiling, dispatch},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

pub(super) fn fill_words(device: &Device, tensor: &CubeTensor, scope: ClearScope, value: u32) {
    let words = tensor.meta.num_elements();
    dispatch::<_, ClearInput>(
        device,
        overwrite_words,
        Tiling::over(words, device.workgroup()),
        || ClearInputLaunch {
            words: tensor.buffer_arg(),
            count: words as u32,
            value,
            scope,
        },
    );
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum ClearScope {
    Everything,
    ExceptFault,
}

#[derive(CubeType, CubeLaunch)]
struct ClearInput {
    words: Words,
    count: u32,
    value: u32,
    #[cube(comptime)]
    scope: ClearScope,
}

#[system(threads)]
fn overwrite_words(input: Config<ClearInput>, members: Members) {
    let mut input = input.value;
    let index = members.item;
    if index < input.count && cleared(index, comptime!(input.scope)) {
        input.words.set(index, input.value);
    }
}

#[cube]
fn cleared(index: u32, #[comptime] clearing: ClearScope) -> bool {
    match clearing {
        ClearScope::Everything => true,
        ClearScope::ExceptFault => {
            index < FAULT_WORD as u32 || index >= (FAULT_WORD + FAULT_KINDS) as u32
        }
    }
}
