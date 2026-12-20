use crate::{
    Device,
    gpu::tensor::{copy_contiguous, word_slice},
};
use burn_wgpu::CubeTensor;
use std::ops::Range;

#[derive(Clone)]
pub struct Strip {
    pub words: CubeTensor,
    starts: Vec<usize>,
}

pub fn starts(words: impl Iterator<Item = usize>) -> Vec<usize> {
    std::iter::once(0)
        .chain(words.scan(0, |past, words| {
            *past += words;
            Some(*past)
        }))
        .collect()
}

impl Strip {
    pub fn new(device: &Device, parts: impl Iterator<Item = usize>) -> Self {
        let starts = starts(parts);
        Self {
            words: device.empty(starts.last().copied().unwrap_or(0).max(1)),
            starts,
        }
    }

    pub fn holding(device: &Device, words: &[u32], width: usize) -> Self {
        let starts = (0..=words.len()).step_by(width).collect::<Vec<_>>();
        Self {
            words: match words {
                [] => device.empty(1),
                words => device.tensor(words),
            },
            starts,
        }
    }

    pub fn whole(words: CubeTensor) -> Self {
        Self {
            starts: vec![0, words.meta.num_elements()],
            words,
        }
    }

    pub fn joining(device: &Device, parts: &[CubeTensor]) -> Self {
        let strip = Self::new(device, parts.iter().map(|part| part.meta.num_elements()));
        parts
            .iter()
            .zip(strip.parts())
            .for_each(|(part, target)| copy_contiguous(device, part, &target));
        strip
    }

    pub fn start(&self, part: usize) -> usize {
        self.starts[part]
    }

    pub fn parts(&self) -> Vec<CubeTensor> {
        (0..self.starts.len() - 1)
            .map(|part| self.part(part))
            .collect()
    }

    pub fn part(&self, part: usize) -> CubeTensor {
        self.span(part..part + 1).words
    }

    pub fn span(&self, parts: Range<usize>) -> Self {
        let first = self.starts[parts.start];
        Self {
            words: word_slice(&self.words, first, self.starts[parts.end] - first),
            starts: self.starts[parts.start..=parts.end]
                .iter()
                .map(|start| start - first)
                .collect(),
        }
    }
}
