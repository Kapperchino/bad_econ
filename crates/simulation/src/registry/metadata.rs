use bad_econ_compute::system::AsBufferArg;
use bad_econ_compute::system::Members;
use bad_econ_compute::{
    Device,
    gpu::tensor,
    storage::{rows::word_layout, tiles::Words},
    system::Tiling,
};
use bad_econ_core::{
    system,
    system::{Config, dispatch},
};
use bad_econ_domain::{ActorRows, Scenario};
use bad_econ_economy::layout::ActorLayout;
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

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
    dispatch::<_, PatchInput>(
        device,
        patch_metadata,
        Tiling::over(patches.len(), device.workgroup()),
        || PatchInputLaunch {
            patches: records.buffer_arg(),
            actors: output.buffer_arg(),
            count: patches.len() as u32,
            stride: (words / ActorLayout::WORDS) as u32,
        },
    );
    output
}

#[derive(CubeType, CubeLaunch)]
struct PatchInput {
    patches: Words,
    actors: Words,
    count: u32,
    stride: u32,
}

#[system(threads)]
fn patch_metadata(input: Config<PatchInput>, members: Members) {
    let mut input = input.value;
    let patches = input.patches;
    let mut actors = input.actors;
    if members.item < input.count {
        let record = patches.window(members.item * comptime!(ActorPatch::WORDS as u32));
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
