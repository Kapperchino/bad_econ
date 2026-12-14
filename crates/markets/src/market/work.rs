use crate::layout::*;
use crate::{market::feedback, market::orders, scratch};
use bad_econ_compute::Device;
use bad_econ_compute::storage::layout::*;
use bad_econ_domain::ActorRows;
use burn_wgpu::CubeTensor;

pub struct PhaseBuffers {
    pub proposals: CubeTensor,
    pub events: CubeTensor,
    pub scratch: CubeTensor,
    pub feedback: CubeTensor,
}

struct BufferSizes {
    proposals: usize,
    events: usize,
    scratch: usize,
    feedback: usize,
}

impl BufferSizes {
    fn for_actors(actors: usize) -> Self {
        Self {
            proposals: actors * ProposalLayout::WORDS,
            events: (actors.div_ceil(crate::accounting::audit::TILE_ACTORS) * SummaryLayout::WORDS)
                .max(actors.div_ceil(WORD_BITS as usize)),
            scratch: scratch::scratch_words(actors),
            feedback: feedback::words(actors),
        }
    }
}

impl PhaseBuffers {
    pub fn new(device: &Device, actors: usize) -> Self {
        let sizes = BufferSizes::for_actors(actors);
        Self {
            events: device.empty(sizes.events),
            scratch: device.empty(sizes.scratch),
            proposals: device.empty(sizes.proposals),
            feedback: device.tensor(&vec![0; sizes.feedback]),
        }
    }

    pub(crate) fn resized(&self, device: &Device, actors: usize) -> Self {
        let sizes = BufferSizes::for_actors(actors);
        Self {
            proposals: device.resize_scratch(&self.proposals, sizes.proposals),
            events: device.resize_scratch(&self.events, sizes.events),
            scratch: device.resize_scratch(&self.scratch, sizes.scratch),
            feedback: device.resize_scratch(&self.feedback, sizes.feedback),
        }
    }
}

pub struct MarketWork {
    pub work: PhaseBuffers,
    pub searches: orders::SearchBuffers,
}

impl MarketWork {
    pub fn new(work: PhaseBuffers, searches: orders::SearchBuffers) -> Self {
        Self { work, searches }
    }

    pub fn resized(&mut self, device: &Device, rows: &ActorRows, actors: usize) -> Self {
        let searches = self.searches.resized(device, rows);
        Self {
            work: self.work.resized(device, actors),
            searches,
        }
    }
}
