use crate::layout::*;
use crate::{market::feedback, market::orders, scratch};
use anyhow::Result;
use bad_econ_compute::Device;
use bad_econ_compute::storage::{flags::CONTROL_WORDS, layout::*};
use bad_econ_domain::{ActorRows, StoreNetwork};
use burn_wgpu::CubeTensor;

pub struct PhaseBuffers {
    pub proposals: CubeTensor,
    pub events: CubeTensor,
    pub scratch: CubeTensor,
    pub feedback: CubeTensor,
    pub journal: CubeTensor,
}

struct BufferSizes {
    proposals: usize,
    events: usize,
    scratch: usize,
    feedback: usize,
    journal: usize,
}

impl BufferSizes {
    fn for_actors(actors: usize, stores: StoreNetwork) -> Self {
        Self {
            proposals: actors * ProposalLayout::WORDS,
            events: (actors.div_ceil(crate::accounting::audit::TILE_ACTORS) * SummaryLayout::WORDS)
                .max(actors.div_ceil(WORD_BITS as usize)),
            scratch: scratch::scratch_words(actors),
            feedback: match stores {
                StoreNetwork::Separate => feedback::initial_words(actors),
                StoreNetwork::Combined => CONTROL_WORDS + actors * TICK_WORDS,
            },
            journal: feedback::journal_capacity(actors),
        }
    }
}

impl PhaseBuffers {
    pub fn new(device: &Device, actors: usize, stores: StoreNetwork) -> Self {
        let sizes = BufferSizes::for_actors(actors, stores);
        Self {
            events: device.empty(sizes.events),
            scratch: device.empty(sizes.scratch),
            proposals: device.empty(sizes.proposals),
            feedback: device.tensor(&vec![0; sizes.feedback]),
            journal: device.empty(sizes.journal),
        }
    }

    pub(crate) fn resized(&self, device: &Device, actors: usize, stores: StoreNetwork) -> Self {
        let sizes = BufferSizes::for_actors(actors, stores);
        Self {
            proposals: device.resize_scratch(&self.proposals, sizes.proposals),
            events: device.resize_scratch(&self.events, sizes.events),
            scratch: device.resize_scratch(&self.scratch, sizes.scratch),
            feedback: device.resize_scratch(
                &self.feedback,
                sizes.feedback.max(self.feedback.meta.num_elements()),
            ),
            journal: device.resize_scratch(&self.journal, sizes.journal),
        }
    }
}

pub struct MarketWork {
    pub work: PhaseBuffers,
    pub searches: orders::SearchBuffers,
}

impl MarketWork {
    pub fn reserve_journal(&mut self, device: &Device, words: usize) -> Result<()> {
        match self.work.journal.meta.num_elements() >= words {
            true => Ok(()),
            false => {
                device.admit("market feedback journal", (words * WORD_BYTES) as u64)?;
                self.work.journal = device.empty(words);
                Ok(())
            }
        }
    }

    pub fn new(work: PhaseBuffers, searches: orders::SearchBuffers) -> Self {
        Self { work, searches }
    }

    pub fn resized(
        &mut self,
        device: &Device,
        rows: &ActorRows,
        actors: usize,
        stores: StoreNetwork,
    ) -> Self {
        let searches = self.searches.resized(device, rows);
        Self {
            work: self.work.resized(device, actors, stores),
            searches,
        }
    }
}
