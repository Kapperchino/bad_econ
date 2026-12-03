use super::{control::ControlBuffer, device::Device};
use crate::simulation::storage::layout::WORD_BYTES;
use anyhow::Result;
use burn_wgpu::CubeTensor;
use bytemuck::Pod;
use std::marker::PhantomData;

pub(in crate::simulation) struct GpuBatch<R> {
    count: usize,
    output: CubeTensor,
    control: ControlBuffer,
    records: PhantomData<R>,
}

impl<R: Pod> GpuBatch<R> {
    pub const WORDS: usize = size_of::<R>() / WORD_BYTES;

    pub fn new(device: &Device, count: usize) -> Self {
        Self {
            count,
            output: device.empty(count.max(1) * Self::WORDS),
            control: ControlBuffer::new(device),
            records: PhantomData,
        }
    }

    pub fn count(&self) -> u32 {
        self.count as u32
    }

    pub fn output(&self) -> &CubeTensor {
        &self.output
    }

    pub fn control(&self) -> &CubeTensor {
        self.control.tensor()
    }

    pub fn results(&self, device: &Device) -> Result<Vec<R>> {
        self.control.check(device)?;
        Ok(device
            .read_range(&self.output, 0, self.count * Self::WORDS)?
            .chunks_exact(Self::WORDS)
            .map(|words| bytemuck::pod_read_unaligned(bytemuck::cast_slice(words)))
            .collect())
    }
}
