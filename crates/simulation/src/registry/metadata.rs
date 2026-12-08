use bad_econ_compute::system::{ITEM, ITEM_WORD, WORD};
use bad_econ_compute::{
    Device,
    gpu::tensor,
    storage::{rows::word_layout, tiles::Words},
    system::{Kernel, Partitioning, System, Tiling},
};
use bad_econ_domain::{ActorRows, Scenario};
use bad_econ_economy::layout::ActorLayout;
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use cubecl::tile::TileTensor;

word_layout!(
    struct ActorPatch {
        index: u32 => INDEX,
        metadata: ActorLayout => METADATA,
    }
);

pub(crate) fn patch_actors(
    device: &Device,
    scenario: &Scenario,
    source: &CubeTensor,
    actors: &ActorRows,
    indices: impl Iterator<Item = usize>,
) -> CubeTensor {
    let patches = indices
        .map(|index| ActorPatch {
            index: index as u32,
            metadata: ActorLayout::new(scenario, actors, index),
        })
        .collect::<Vec<_>>();
    let words = source.meta.num_elements();
    let output = device.empty(words);
    tensor::copy(device, source, &output);
    let records = device.tensor(bytemuck::cast_slice(&patches));
    MetadataPatching::launch_tiled(
        device,
        Tiling::over(ITEM, patches.len(), device.workgroup())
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
