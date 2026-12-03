use super::device::Device;
use crate::simulation::storage::{
    flags::{CONTROL_WORDS, ControlLayout, FaultFlags},
    layout::WORD_BYTES,
};
use anyhow::Result;
use burn_wgpu::CubeTensor;
use bytemuck::Pod;
use std::marker::PhantomData;

#[derive(Clone)]
pub(in crate::simulation) struct ControlBuffer {
    tensor: CubeTensor,
}

impl ControlBuffer {
    pub fn new(device: &Device) -> Self {
        Self {
            tensor: device.tensor(&[0; CONTROL_WORDS]),
        }
    }

    pub fn tensor(&self) -> &CubeTensor {
        &self.tensor
    }

    pub fn clear(&self, device: &Device) {
        device.clear(&self.tensor);
    }

    pub fn read(&self, device: &Device) -> Result<ControlReading> {
        Ok(ControlReading {
            words: device.read(&self.tensor)?,
        })
    }

    pub fn check(&self, device: &Device) -> Result<()> {
        self.read(device)?.faults()
    }
}

pub(in crate::simulation) struct ControlReading {
    words: Vec<u32>,
}

impl From<Vec<u32>> for ControlReading {
    fn from(words: Vec<u32>) -> Self {
        Self { words }
    }
}

impl ControlReading {
    pub fn faults(&self) -> Result<()> {
        FaultFlags::read(&self.words)?.into_result()
    }

    pub fn checked(self) -> Result<Self> {
        self.faults()?;
        Ok(self)
    }

    pub fn progress(&self) -> Result<u32> {
        Ok(ControlLayout::new(&self.words)?.progress)
    }

    pub fn phase_data(&self) -> Result<u32> {
        Ok(ControlLayout::new(&self.words)?.phase_data)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::simulation) struct Segment {
    pub first: u32,
    pub count: u32,
}

impl Segment {
    pub fn range(self) -> std::ops::Range<usize> {
        self.first as usize..(self.first + self.count) as usize
    }
}

pub(in crate::simulation) struct Segmented<E> {
    pub segments: Vec<Segment>,
    pub entries: Vec<E>,
}

impl<E> Segmented<E> {
    pub fn new<'g, G, I: IntoIterator<Item = E>>(
        groups: &'g [G],
        entries: impl Fn(&'g G) -> I,
    ) -> Self {
        let empty = Self {
            segments: Vec::with_capacity(groups.len()),
            entries: Vec::new(),
        };
        groups.iter().fold(empty, |mut segmented, group| {
            let first = segmented.entries.len() as u32;
            segmented.entries.extend(entries(group));
            segmented.segments.push(Segment {
                first,
                count: segmented.entries.len() as u32 - first,
            });
            segmented
        })
    }
}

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
