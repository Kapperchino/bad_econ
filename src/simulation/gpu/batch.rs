use super::device::Device;
use crate::simulation::{
    storage::layout::WORD_BYTES,
    system::{Kernel, System, Tiling},
};
use anyhow::Result;
use bytemuck::Pod;
use cubecl::prelude::*;
use cubecl::tile::{Dimension, TileTensor};

pub(in crate::simulation) const RECORD: Dimension = Dimension(2);
pub(in crate::simulation) const RECORD_WORD: Dimension = Dimension(3);
const RESULT_WORD: Dimension = Dimension(6);

#[derive(CubeType, CubeLaunch)]
pub(in crate::simulation) struct RecordTiles {
    pub records: TileTensor<'static>,
    pub output: TileTensor<'static>,
    pub count: u32,
}

pub(in crate::simulation) fn records<K: Kernel<Input = RecordTiles>, R: Pod, I: Pod>(
    device: &Device,
    records: &[I],
) -> Result<Vec<R>> {
    let count = records.len();
    let record_words = size_of::<I>() / WORD_BYTES;
    let result_words = size_of::<R>() / WORD_BYTES;
    let input = device.record_tensor(records);
    let output = device.empty(count.max(1) * result_words);
    K::launch_tiled(
        device,
        Tiling::over(RECORD, count, device.workgroup)
            .axis(RECORD_WORD, record_words)
            .axis(RESULT_WORD, result_words),
        |binder| RecordTilesLaunch {
            records: binder.bind(&input, &[RECORD, RECORD_WORD], &[count, record_words]),
            output: binder.bind(&output, &[RECORD, RESULT_WORD], &[count, result_words]),
            count: count as u32,
        },
    );
    Ok(device
        .read_range(&output, 0, count * result_words)?
        .chunks_exact(result_words)
        .map(|words| bytemuck::pod_read_unaligned(bytemuck::cast_slice(words)))
        .collect())
}
