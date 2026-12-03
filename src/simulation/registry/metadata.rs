use super::{records::PendingRecord, request::RequestKind};
use crate::domain::{ActorRows, Scenario};
use crate::simulation::{
    Device,
    gpu::tensor,
    pass::GpuPass,
    storage::{
        layout::ActorLayout,
        rows::{RecordView, word_layout},
    },
    system::{AsBufferArg, System, gpu_passes},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

word_layout!(
    struct ActorPatch {
        index: u32 => INDEX,
        metadata: ActorLayout => METADATA,
    }
);

pub(in crate::simulation) fn patch(
    device: &Device,
    scenario: &Scenario,
    source: &CubeTensor,
    actors: &ActorRows,
    requests: &[PendingRecord],
) -> CubeTensor {
    patch_actors(
        device,
        scenario,
        source,
        actors,
        requests
            .iter()
            .filter(|record| {
                matches!(
                    record.request.kind(),
                    Some(RequestKind::Arrive | RequestKind::Expand)
                )
            })
            .map(|record| record.actor as usize),
    )
}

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
    let output = device.empty(source.meta.num_elements());
    tensor::copy(device, source, &output);
    let records = device.tensor(bytemuck::cast_slice(&patches));
    MetadataPatching::launch_elements(
        device,
        patches.len(),
        PatchInputLaunch {
            patches: records.into_buffer_arg(),
            actors: output.buffer_arg(),
        },
    );
    output
}

#[derive(CubeType, CubeLaunch)]
struct PatchInput {
    patches: Box<[u32]>,
    actors: Box<[u32]>,
}

struct MetadataPatching;
struct ApplyPatches;

impl System for MetadataPatching {
    type Input = PatchInput;
    type Passes = gpu_passes![ApplyPatches];
}

#[cube]
impl GpuPass<PatchInput> for ApplyPatches {
    type Output = ();

    fn execute(mut input: PatchInput) {
        let patch = ABSOLUTE_POS;
        if patch < input.patches.len() / ActorPatch::WORDS {
            let record = RecordView::at(&input.patches, patch * ActorPatch::WORDS);
            let actor = record.number(ActorPatch::INDEX) as usize;
            let count = input.actors.len() / ActorLayout::WORDS;
            #[unroll]
            for field in 0..ActorLayout::WORDS {
                input.actors[field * count + actor] = record.word(ActorPatch::METADATA + field);
            }
        }
    }
}
