use crate::domain::{ActorRows, Scenario};
use crate::simulation::system::{ITEM, ITEM_WORD, WORD};
use crate::simulation::{
    Device,
    economy::layout::ActorLayout,
    gpu::tensor,
    storage::{rows::word_layout, tiles::Words},
    system::{Kernel, Partitioning, System, Tiling},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use cubecl::tile::TileTensor;

word_layout!(
    struct ActorPatch {
        index: u32 => INDEX,
        metadata: ActorLayout => METADATA,
    }
);

pub(in crate::simulation) fn patch_actors(
    device: &Device,
    scenario: &Scenario,
    source: &CubeTensor,
    actors: &ActorRows,
    indices: impl Iterator<Item = usize>,
) -> CubeTensor {
    let patches = indices
        .map(|index| ActorPatch {
            index: index as u32,
            metadata: ActorLayout::new(&actors.at(index), scenario),
        })
        .collect::<Vec<_>>();
    let words = source.meta.num_elements();
    let output = device.empty(words);
    tensor::copy(device, source, &output);
    let records = device.tensor(bytemuck::cast_slice(&patches));
    MetadataPatching::launch_tiled(
        device,
        Tiling::over(ITEM, patches.len(), device.workgroup)
            .axis(ITEM_WORD, ActorPatch::WORDS)
            .axis(WORD, words),
        |binder| PatchInputLaunch {
            patches: binder.bind(
                &records,
                &[ITEM, ITEM_WORD],
                &[patches.len(), ActorPatch::WORDS],
            ),
            actors: binder.bind(&output, &[WORD], &[words]),
            count: patches.len() as u32,
            stride: (words / ActorLayout::WORDS) as u32,
        },
    );
    output
}

#[derive(CubeType, CubeLaunch)]
struct PatchInput {
    patches: TileTensor<'static>,
    actors: TileTensor<'static>,
    count: u32,
    stride: u32,
}

struct MetadataPatching;

#[cube]
impl Kernel for MetadataPatching {
    type Input = PatchInput;

    fn execute(mut input: PatchInput, space: &Partitioning) {
        let patches = input.patches.tile(space);
        let mut actors = Words::of(&input.actors.tile_mut(space), WORD);
        for group in space {
            for unit in &group {
                if (unit.origin(ITEM) as u32) < input.count {
                    let record = Words::of(&patches.at(&unit), ITEM_WORD);
                    let actor = record.get(comptime!(ActorPatch::INDEX as u32));
                    #[unroll]
                    for field in 0..ActorLayout::WORDS {
                        actors.set(
                            field as u32 * input.stride + actor,
                            record.get(comptime!(ActorPatch::METADATA as u32) + field as u32),
                        );
                    }
                }
            }
        }
    }
}
