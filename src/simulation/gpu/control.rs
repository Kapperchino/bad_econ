use super::device::Device;
use crate::simulation::storage::flags::{
    COMPLETED_WORD, CONTROL_WORDS, ControlLayout, DEPENDENCY_FLAGS_WORD, DEPENDENCY_KINDS,
    FAULT_KINDS, FAULT_WORD, FaultFlags, PHASE_DATA_WORD, PROGRESS_WORD, SchedulerControl,
};
use anyhow::{Context, Result};
use burn_wgpu::CubeTensor;
use std::ops::RangeInclusive;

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

    pub fn read(&self, device: &Device) -> Result<ControlWords> {
        ControlWords::record(device, &self.tensor)
    }

    pub fn check(&self, device: &Device) -> Result<()> {
        self.read(device)?.faults()
    }
}

pub(in crate::simulation) struct ControlWords {
    first: usize,
    words: Vec<u32>,
}

impl From<Vec<u32>> for ControlWords {
    fn from(words: Vec<u32>) -> Self {
        Self { first: 0, words }
    }
}

impl ControlWords {
    pub fn read(
        device: &Device,
        control: &CubeTensor,
        span: RangeInclusive<usize>,
    ) -> Result<Self> {
        let first = *span.start();
        Ok(Self {
            first,
            words: device.read_range(control, first, span.end() + 1 - first)?,
        })
    }

    pub fn record(device: &Device, control: &CubeTensor) -> Result<Self> {
        Self::read(device, control, 0..=CONTROL_WORDS - 1)
    }

    pub fn single(device: &Device, control: &CubeTensor, word: usize) -> Result<u32> {
        Self::read(device, control, word..=word)?.word(word)
    }

    pub fn word(&self, word: usize) -> Result<u32> {
        word.checked_sub(self.first)
            .and_then(|offset| self.words.get(offset))
            .copied()
            .with_context(|| format!("control word {word} was not read"))
    }

    pub fn layout(&self) -> Result<ControlLayout> {
        Ok(ControlLayout {
            progress: self.word(PROGRESS_WORD)?,
            faults: self.words::<FAULT_KINDS>(FAULT_WORD)?,
            completed: self.word(COMPLETED_WORD)?,
            phase_data: self.word(PHASE_DATA_WORD)?,
            dependencies: self.words::<DEPENDENCY_KINDS>(DEPENDENCY_FLAGS_WORD)?,
        })
    }

    pub fn scheduler(&self) -> Result<SchedulerControl> {
        SchedulerControl::try_from(self.layout()?)
    }

    fn words<const N: usize>(&self, first: usize) -> Result<[u32; N]> {
        (0..N).try_fold([0; N], |mut words, offset| {
            words[offset] = self.word(first + offset)?;
            Ok(words)
        })
    }

    pub fn fault_flags(&self) -> Result<FaultFlags> {
        FaultFlags::gather(&self.words::<FAULT_KINDS>(FAULT_WORD)?)
    }

    pub fn faults(&self) -> Result<()> {
        self.fault_flags()?.into_result()
    }
}
