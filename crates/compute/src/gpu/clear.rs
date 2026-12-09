use crate::system::WORD;
use crate::{
    Device,
    storage::{
        flags::{FAULT_KINDS, FAULT_WORD},
        tiles::CellMut,
    },
    system::{Kernel, Partitioning, System, Tiling},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use cubecl::tile::TileTensor;

pub(super) fn clear_words(device: &Device, tensor: &CubeTensor, scope: ClearScope) {
    fill_words(device, tensor, scope, 0);
}

pub(super) fn fill_words(device: &Device, tensor: &CubeTensor, scope: ClearScope, value: u32) {
    let words = tensor.meta.num_elements();
    ClearWords::launch_tiled(
        device,
        Tiling::over(WORD, words, device.workgroup()),
        |binder| ClearTilesLaunch {
            words: binder.bind(tensor, &[WORD], &[words]),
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
struct ClearTiles {
    words: TileTensor<'static>,
    count: u32,
    value: u32,
    #[cube(comptime)]
    scope: ClearScope,
}

struct ClearWords;

#[cube]
impl Kernel for ClearWords {
    type Input = ClearTiles;

    fn execute(mut input: ClearTiles, space: &Partitioning) {
        let words = input.words.tile_mut(space);
        for group in space {
            for unit in &group {
                let index = unit.origin(WORD) as u32;
                if index < input.count && cleared(index, comptime!(input.scope)) {
                    CellMut::of(words.at(&unit)).set(input.value);
                }
            }
        }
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
