use crate::simulation::{
    Device,
    storage::{
        flags::{FAULT_KINDS, FAULT_WORD},
        tiles::CellMut,
    },
    system::{Kernel, Partitioning, System, Tiling},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use cubecl::tile::{Dimension, TileTensor};

const WORD: Dimension = Dimension(2);

impl Device {
    pub(in crate::simulation) fn clear_except_fault(&self, tensor: &CubeTensor) {
        self.clear_scope(tensor, ClearScope::ExceptFault);
    }

    pub(in crate::simulation) fn clear(&self, tensor: &CubeTensor) {
        self.clear_scope(tensor, ClearScope::Everything);
    }

    fn clear_scope(&self, tensor: &CubeTensor, scope: ClearScope) {
        let words = tensor.meta.num_elements();
        ClearWords::launch_tiled(self, Tiling::over(WORD, words, self.workgroup), |binder| {
            ClearTilesLaunch {
                words: binder.bind(tensor, &[WORD], &[words]),
                count: words as u32,
                scope,
            }
        });
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum ClearScope {
    Everything,
    ExceptFault,
}

#[derive(CubeType, CubeLaunch)]
struct ClearTiles {
    words: TileTensor<'static>,
    count: u32,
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
                    CellMut::of(words.at(&unit)).set(0u32);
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
