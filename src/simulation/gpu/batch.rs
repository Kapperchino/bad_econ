use super::device::Device;
use crate::simulation::{
    storage::{flags::FaultFlags, layout::WORD_BYTES},
    system::{Kernel, System, Tiling},
};
use anyhow::Result;
use bytemuck::Pod;
use cubecl::prelude::*;
use cubecl::tile::{Dimension, TileTensor};

pub(in crate::simulation) const RECORD: Dimension = Dimension(2);
pub(in crate::simulation) const RECORD_WORD: Dimension = Dimension(3);
pub(in crate::simulation) const ENTRY: Dimension = Dimension(4);
pub(in crate::simulation) const ENTRY_WORD: Dimension = Dimension(5);
pub(in crate::simulation) const RESULT_WORD: Dimension = Dimension(6);

#[derive(CubeType, CubeLaunch)]
pub(in crate::simulation) struct RecordTiles {
    pub records: TileTensor<'static>,
    pub output: TileTensor<'static>,
    pub faults: TileTensor<'static>,
    pub count: u32,
}

#[derive(CubeType, CubeLaunch)]
pub(in crate::simulation) struct SegmentedTiles {
    pub records: TileTensor<'static>,
    pub entries: TileTensor<'static>,
    pub output: TileTensor<'static>,
    pub faults: TileTensor<'static>,
    pub count: u32,
}

struct Shape {
    count: usize,
    record_words: usize,
    result_words: usize,
}

impl Shape {
    fn new<I: Pod, R: Pod>(count: usize) -> Self {
        Self {
            count,
            record_words: size_of::<I>() / WORD_BYTES,
            result_words: size_of::<R>() / WORD_BYTES,
        }
    }

    fn tiling(&self, device: &Device) -> Tiling {
        Tiling::over(RECORD, self.count, device.workgroup)
            .axis(RECORD_WORD, self.record_words)
            .axis(RESULT_WORD, self.result_words)
    }
}

pub(in crate::simulation) fn records<K: Kernel<Input = RecordTiles>, R: Pod, I: Pod>(
    device: &Device,
    records: &[I],
) -> Result<Vec<R>> {
    let shape = Shape::new::<I, R>(records.len());
    let input = device.record_tensor(records);
    evaluate(device, &shape, |output, faults| {
        K::launch_tiled(device, shape.tiling(device), |binder| RecordTilesLaunch {
            records: binder.bind(
                &input,
                &[RECORD, RECORD_WORD],
                &[shape.count, shape.record_words],
            ),
            output: binder.bind(
                output,
                &[RECORD, RESULT_WORD],
                &[shape.count, shape.result_words],
            ),
            faults: binder.bind(faults, &[RECORD], &[shape.count]),
            count: shape.count as u32,
        });
    })
}

pub(in crate::simulation) fn segmented<
    K: Kernel<Input = SegmentedTiles>,
    R: Pod,
    I: Pod,
    E: Pod,
>(
    device: &Device,
    records: &[I],
    entries: &[E],
) -> Result<Vec<R>> {
    let shape = Shape::new::<I, R>(records.len());
    let entry_words = size_of::<E>() / WORD_BYTES;
    let input = device.record_tensor(records);
    let entry_tensor = device.record_tensor(entries);
    evaluate(device, &shape, |output, faults| {
        K::launch_tiled(
            device,
            shape
                .tiling(device)
                .axis(ENTRY, entries.len())
                .axis(ENTRY_WORD, entry_words),
            |binder| SegmentedTilesLaunch {
                records: binder.bind(
                    &input,
                    &[RECORD, RECORD_WORD],
                    &[shape.count, shape.record_words],
                ),
                entries: binder.bind(
                    &entry_tensor,
                    &[ENTRY, ENTRY_WORD],
                    &[entries.len(), entry_words],
                ),
                output: binder.bind(
                    output,
                    &[RECORD, RESULT_WORD],
                    &[shape.count, shape.result_words],
                ),
                faults: binder.bind(faults, &[RECORD], &[shape.count]),
                count: shape.count as u32,
            },
        );
    })
}

fn evaluate<R: Pod>(
    device: &Device,
    shape: &Shape,
    launch: impl FnOnce(&burn_wgpu::CubeTensor, &burn_wgpu::CubeTensor),
) -> Result<Vec<R>> {
    let output = device.empty(shape.count.max(1) * shape.result_words);
    let faults = device.tensor(&vec![0u32; shape.count.max(1)]);
    launch(&output, &faults);
    FaultFlags::new(
        device
            .read_range(&faults, 0, shape.count)?
            .into_iter()
            .fold(0, |bits, word| bits | word),
    )?
    .into_result()?;
    Ok(device
        .read_range(&output, 0, shape.count * shape.result_words)?
        .chunks_exact(shape.result_words)
        .map(|words| bytemuck::pod_read_unaligned(bytemuck::cast_slice(words)))
        .collect())
}
