//! What the timing log hears about a batch: when each of its passes ran on the
//! GPU, and how many threadgroups each launch took.

use crate::memory::MetalResource;
use bad_econ_timing::{Clock, Detail, DeviceSpan, Log, Moment, Plan, Ran, Tag};
use cubecl_common::sync::Mutex;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSRange;
use objc2_metal::{
    MTLBlitPassDescriptor, MTLBuffer, MTLCommandBuffer, MTLCommonCounterSetTimestamp,
    MTLComputeCommandEncoder, MTLComputePassDescriptor,
    MTLComputePipelineState, MTLCounterSampleBuffer, MTLCounterSampleBufferDescriptor,
    MTLCounterSamplingPoint, MTLCounterSet, MTLDevice, MTLDispatchType, MTLResourceOptions,
    MTLSize, MTLStorageMode,
};
use std::sync::Arc;

type Samples = Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>;

/// What Metal writes for a timestamp it could not take.
const FAILED_SAMPLE: u64 = u64::MAX;

/// Where one batch's timestamps and threadgroup counts land.
struct Sheet {
    /// `None` when the device samples no timestamps between passes, or has no
    /// room for more of them.
    samples: Option<Samples>,
    counts: Retained<ProtocolObject<dyn MTLBuffer>>,
}

/// A stream's sheets, each used again once its batch has run.
pub(crate) struct Sheets {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    idle: Mutex<Vec<Sheet>>,
}

impl Sheets {
    pub(crate) fn new(device: Retained<ProtocolObject<dyn MTLDevice>>) -> Self {
        Self {
            device,
            idle: Mutex::new(Vec::new()),
        }
    }

    fn take(&self) -> Option<Sheet> {
        let idle = self.idle.lock().pop();
        idle.or_else(|| {
            let counts = self.device.newBufferWithLength_options(
                Plan::COUNTS * size_of::<[u32; 3]>(),
                MTLResourceOptions::StorageModeShared,
            )?;
            Some(Sheet {
                samples: self.samples(),
                counts,
            })
        })
    }

    fn samples(&self) -> Option<Samples> {
        if !self
            .device
            .supportsCounterSampling(MTLCounterSamplingPoint::AtStageBoundary)
        {
            return None;
        }
        // SAFETY: the constant is a string Metal defines.
        let timestamps = unsafe { MTLCommonCounterSetTimestamp };
        let counters = self
            .device
            .counterSets()?
            .iter()
            .find(|counters| *counters.name() == *timestamps)?;
        let descriptor = MTLCounterSampleBufferDescriptor::new();
        descriptor.setCounterSet(Some(&counters));
        descriptor.setStorageMode(MTLStorageMode::Shared);
        // SAFETY: the count is under Metal's limit of 32 KB to a buffer.
        unsafe { descriptor.setSampleCount(2 * Plan::PASSES) };
        self.device
            .newCounterSampleBufferWithDescriptor_error(&descriptor)
            .ok()
    }
}

/// The record of one batch, open while the timing log listens.
pub(crate) struct Trace {
    log: Arc<Log>,
    counters: Vec<super::lanes::Counters>,
    plan: Plan,
    sheet: Sheet,
    sheets: Arc<Sheets>,
}

impl Trace {
    pub(crate) fn open(sheets: &Arc<Sheets>) -> Option<Self> {
        let log = Log::current()?;
        let sheet = sheets.take()?;
        let detail = match sheet.samples {
            Some(_) => Detail::Passes,
            None => Detail::Whole,
        };
        Some(Self {
            plan: Plan::open(&log, detail),
            log,
            counters: Vec::new(),
            sheet,
            sheets: sheets.clone(),
        })
    }

    /// Whether the next piece of work can have a pass, and so timestamps, of
    /// its own.
    pub(crate) fn splits(&self) -> bool {
        self.plan.has_room()
    }

    /// A compute pass that writes down when it began and ended.
    pub(crate) fn compute_pass(&mut self) -> Retained<MTLComputePassDescriptor> {
        let descriptor = MTLComputePassDescriptor::computePassDescriptor();
        descriptor.setDispatchType(MTLDispatchType::Concurrent);
        if let (Some(pass), Some(samples)) = (self.plan.pass(), &self.sheet.samples) {
            // SAFETY: a pass has one sample attachment at least, and the plan
            // hands out no more passes than the buffer has pairs of samples.
            unsafe {
                let attachment = descriptor
                    .sampleBufferAttachments()
                    .objectAtIndexedSubscript(0);
                attachment.setSampleBuffer(Some(samples));
                attachment.setStartOfEncoderSampleIndex(2 * pass);
                attachment.setEndOfEncoderSampleIndex(2 * pass + 1);
            }
        }
        descriptor
    }

    /// As [`compute_pass`](Self::compute_pass), for copies.
    pub(crate) fn blit_pass(&mut self) -> Retained<MTLBlitPassDescriptor> {
        let descriptor = MTLBlitPassDescriptor::blitPassDescriptor();
        if let (Some(pass), Some(samples)) = (self.plan.pass(), &self.sheet.samples) {
            // SAFETY: as for a compute pass.
            unsafe {
                let attachment = descriptor
                    .sampleBufferAttachments()
                    .objectAtIndexedSubscript(0);
                attachment.setSampleBuffer(Some(samples));
                attachment.setStartOfEncoderSampleIndex(2 * pass);
                attachment.setEndOfEncoderSampleIndex(2 * pass + 1);
            }
        }
        descriptor
    }

    pub(crate) fn instrument(
        &mut self,
        tag: Tag,
        kernel: &mut super::pipelines::MetalCompiledKernel,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        slots: usize,
    ) {
        if self.log.probes(tag) {
            match super::lanes::Counters::bind(tag, kernel, &self.sheets.device, encoder, slots) {
                Ok(record) => self.counters.push(record),
                Err(reason) => self.log.record_lanes(Err(reason)),
            }
        }
    }

    pub(crate) fn launched(&mut self, tag: Tag, (x, y, z): (u32, u32, u32)) {
        self.plan.launch(tag, [x, y, z]);
    }

    /// Notes a launch whose threadgroups the GPU counts, and has `copy` keep
    /// the count, which the next launch may write over.
    pub(crate) fn launched_counted(
        &mut self,
        tag: Tag,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        copy: &ProtocolObject<dyn MTLComputePipelineState>,
        grid: &MetalResource,
    ) {
        let Some(slot) = self.plan.counted_launch(tag) else {
            return;
        };
        let words = MTLSize {
            width: 3,
            height: 1,
            depth: 1,
        };
        encoder.setComputePipelineState(copy);
        // SAFETY: the grid and the slot are three words each, and the batch
        // keeps both buffers until its work completes.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(grid.buffer()), grid.offset(), 0);
            encoder.setBuffer_offset_atIndex(
                Some(&self.sheet.counts),
                slot * size_of::<[u32; 3]>(),
                1,
            );
        }
        encoder.dispatchThreads_threadsPerThreadgroup(words, words);
    }

    pub(crate) fn wrote(&mut self, tag: Tag) {
        self.plan.write(tag);
    }

    pub(crate) fn copied(&mut self, tag: Tag) {
        self.plan.copy(tag);
    }

    /// Reports the batch, which has just run.
    pub(crate) fn finish(
        self,
        command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
        committed: Moment,
        finished: Moment,
    ) {
        for counters in self.counters {
            self.log.record_lanes(Ok(counters.read()));
        }
        let spans = match &self.sheet.samples {
            Some(samples) => sampled(samples, self.plan.passes()),
            None => vec![Some(DeviceSpan {
                began: (command_buffer.GPUStartTime() * 1e9) as i64,
                ended: (command_buffer.GPUEndTime() * 1e9) as i64,
            })],
        };
        // SAFETY: the buffer is shared memory for `COUNTS` counts, and the
        // GPU has written the ones asked for.
        let counts = unsafe {
            std::slice::from_raw_parts(
                self.sheet.counts.contents().as_ptr() as *const [u32; 3],
                self.plan.counted(),
            )
        };
        self.plan.settle(Ran {
            committed,
            finished,
            clock: Clock::Device,
            spans: &spans,
            counts,
        });
        self.sheets.idle.lock().push(self.sheet);
    }
}

/// When each of the first `passes` ran, for those whose samples were taken.
fn sampled(
    samples: &ProtocolObject<dyn MTLCounterSampleBuffer>,
    passes: usize,
) -> Vec<Option<DeviceSpan>> {
    if passes == 0 {
        return Vec::new();
    }
    // SAFETY: the plan hands out no more passes than the buffer has pairs.
    let resolved = unsafe { samples.resolveCounterRange(NSRange::new(0, 2 * passes)) };
    let ticks = resolved.map(|data| data.to_vec()).unwrap_or_default();
    ticks
        .chunks_exact(size_of::<[u64; 2]>())
        .map(|pair| {
            let [began, ended] = bytemuck::pod_read_unaligned::<[u64; 2]>(pair);
            let taken = began != FAILED_SAMPLE && ended != FAILED_SAMPLE && began != 0;
            (taken && began <= ended).then_some(DeviceSpan {
                began: began as i64,
                ended: ended as i64,
            })
        })
        .collect()
}
