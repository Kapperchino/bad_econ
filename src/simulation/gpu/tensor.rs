use crate::simulation::{
    Device,
    storage::tiles::{CellMut, Words},
    system::{Kernel, Partitioning, System, Tiling},
};
use burn::tensor::{DType, Shape};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use cubecl::tile::{Dimension, TileTensor};

const WORD: Dimension = Dimension(2);

pub(in crate::simulation) fn state_values(
    values: &[u64],
    actors: usize,
    stride: usize,
) -> std::borrow::Cow<'_, [u64]> {
    if stride == actors {
        std::borrow::Cow::Borrowed(values)
    } else {
        std::borrow::Cow::Owned(
            values
                .chunks_exact(actors)
                .flat_map(|field| {
                    field
                        .iter()
                        .copied()
                        .chain(std::iter::repeat_n(0, stride - actors))
                })
                .collect(),
        )
    }
}

pub(in crate::simulation) fn same_buffer(recorded: &CubeTensor, current: &CubeTensor) -> bool {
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

pub(in crate::simulation) fn copy(device: &Device, source: &CubeTensor, target: &CubeTensor) {
    cubecl::std::tensor::copy_into(
        &device.client,
        source.clone().binding(),
        target.clone().binding(),
        u32::elem_type_native(),
    );
}

pub(in crate::simulation) fn copy_contiguous(
    device: &Device,
    source: &CubeTensor,
    target: &CubeTensor,
) {
    let words = source.meta.num_elements();
    ContiguousCopy::launch_tiled(
        device,
        Tiling::over(WORD, words, device.workgroup),
        |binder| CopyTilesLaunch {
            source: binder.bind(source, &[WORD], &[words]),
            target: binder.bind(target, &[WORD], &[words]),
            count: words as u32,
        },
    );
}

pub(in crate::simulation) fn word_slice(
    tensor: &CubeTensor,
    offset: usize,
    words: usize,
) -> CubeTensor {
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
struct CopyTiles {
    source: TileTensor<'static>,
    target: TileTensor<'static>,
    count: u32,
}

struct ContiguousCopy;

#[cube]
impl Kernel for ContiguousCopy {
    type Input = CopyTiles;

    fn execute(mut input: CopyTiles, space: &Partitioning) {
        let source = Words::of(&input.source.tile(space), WORD);
        let target = input.target.tile_mut(space);
        for group in space {
            for unit in &group {
                let index = unit.origin(WORD) as u32;
                if index < input.count {
                    CellMut::of(target.at(&unit)).set(source.get(index));
                }
            }
        }
    }
}
