use super::{control::ControlBuffer, device::Device};
use crate::simulation::{
    storage::layout::WORD_BYTES,
    system::{AsBufferArg, Kernel, System},
};
use anyhow::Result;
use bytemuck::Pod;
use cubecl::prelude::*;

#[derive(CubeType, CubeLaunch)]
pub(in crate::simulation) struct RecordInput {
    pub records: Box<[u32]>,
    pub output: Box<[u32]>,
    pub control: Box<[Atomic<u32>]>,
    pub count: u32,
}

#[derive(CubeType, CubeLaunch)]
pub(in crate::simulation) struct SegmentedInput {
    pub records: Box<[u32]>,
    pub entries: Box<[u32]>,
    pub output: Box<[u32]>,
    pub control: Box<[Atomic<u32>]>,
    pub count: u32,
}

pub(in crate::simulation) fn records<K: Kernel<Input = RecordInput>, R: Pod>(
    device: &Device,
    records: &[impl Pod],
) -> Result<Vec<R>> {
    let input = device.record_tensor(records);
    evaluate(device, records.len(), |output, control| {
        K::launch_elements(
            device,
            records.len(),
            RecordInputLaunch {
                records: input.buffer_arg(),
                output,
                control,
                count: records.len() as u32,
            },
        );
    })
}

pub(in crate::simulation) fn segmented<K: Kernel<Input = SegmentedInput>, R: Pod>(
    device: &Device,
    records: &[impl Pod],
    entries: &[impl Pod],
) -> Result<Vec<R>> {
    let input = device.record_tensor(records);
    let entries = device.record_tensor(entries);
    evaluate(device, records.len(), |output, control| {
        K::launch_elements(
            device,
            records.len(),
            SegmentedInputLaunch {
                records: input.buffer_arg(),
                entries: entries.buffer_arg(),
                output,
                control,
                count: records.len() as u32,
            },
        );
    })
}

fn evaluate<R: Pod>(
    device: &Device,
    count: usize,
    launch: impl FnOnce(BufferArg, BufferArg),
) -> Result<Vec<R>> {
    let words = size_of::<R>() / WORD_BYTES;
    let output = device.empty(count.max(1) * words);
    let control = ControlBuffer::new(device);
    launch(output.buffer_arg(), control.tensor().buffer_arg());
    control.check(device)?;
    Ok(device
        .read_range(&output, 0, count * words)?
        .chunks_exact(words)
        .map(|words| bytemuck::pod_read_unaligned(bytemuck::cast_slice(words)))
        .collect())
}
