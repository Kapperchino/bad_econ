use super::device::Device;
use crate::system::AsBufferArg;
use crate::{
    storage::{
        layout::WORD_BYTES,
        tiles::{Row, Words},
    },
    system::{Launched, Tiling, dispatch},
};
use anyhow::Result;
use bad_econ_compute::kernel::prelude::*;
use bytemuck::Pod;

#[derive(KernelType, KernelArgs)]
pub struct RecordInput {
    records: Words,
    output: Words,
    pub count: u32,
    record_words: u32,
    result_words: u32,
}

#[device_fn]
impl RecordInput {
    pub fn record(&self, item: u32) -> Row {
        Row::of(&self.records, item, self.record_words)
    }

    pub fn result(&self, item: u32) -> Row {
        Row::of(&self.output, item, self.result_words)
    }
}

pub fn records<S: Launched<Input = RecordInput>, R: Pod, I: Pod>(
    device: &Device,
    system: S,
    records: &[I],
) -> Result<Vec<R>> {
    let count = records.len();
    let record_words = size_of::<I>() / WORD_BYTES;
    let result_words = size_of::<R>() / WORD_BYTES;
    let input = device.record_tensor(records);
    let output = device.empty(count.max(1) * result_words);
    dispatch(
        device,
        system,
        Tiling::over(count, device.workgroup()),
        RecordInputLaunch {
            records: input.buffer_arg(),
            output: output.buffer_arg(),
            count: count as u32,
            record_words: record_words as u32,
            result_words: result_words as u32,
        },
    );
    Ok(device
        .read_range(&output, 0, count * result_words)?
        .chunks_exact(result_words)
        .map(|words| bytemuck::pod_read_unaligned(bytemuck::cast_slice(words)))
        .collect())
}
