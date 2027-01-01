use crate::compute::capture::RecordedDispatch;
use crate::compute::driver::MetalBindings;
use crate::compute::pipelines::MetalCompiledKernel;
use crate::compute::trace::{Sheets, Trace};
use crate::memory::{MetalResource, MetalStorage};
use bad_econ_schedule::{Level, Levels, Touch};
use bad_econ_timing::{Log, Moment, QueueOperation, Tag};
use cubecl_common::sync::Mutex;
use cubecl_core::{
    MemoryConfiguration,
    server::{DeviceCaptures, IoError, LaunchError, ProfilingToken, ServerError},
};
use cubecl_ir::MemoryDeviceProperties;
use cubecl_server::{
    info_memory::{InfoMemory, SlotReuse},
    logging::ServerLogger,
    memory_management::{
        ErrorGraph, FailureId, MemoryAllocationMode, MemoryManagement, MemoryManagementOptions,
        drop_queue::PendingDropQueue,
    },
    server::BufferBinding,
    storage::BytesStorage,
    stream::{EventStreamSyncer, StreamCapture, Tainter},
};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBarrierScope, MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus,
    MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder, MTLDevice, MTLDispatchType,
    MTLEvent, MTLResourceOptions, MTLSharedEvent, MTLSize,
};
use std::cell::{RefCell, RefMut};
use std::collections::VecDeque;
use std::ptr::NonNull;
use std::sync::Arc;

/// The most metadata a dispatch hands the encoder inline; Metal's limit for
/// `setBytes`. Anything larger rides a buffer of its own.
const MAX_INLINE_INFO_BYTES: usize = 4096;

/// Maximum committed command buffers allowed in flight on desktop/laptop tiers before back-pressure
/// waits on the oldest one. Kept well below Metal's 64-buffer per-queue pool while keeping enough
/// batches queued ahead that the GPU never drains idle between submissions.
const MAX_IN_FLIGHT_BUFFER_COUNT: usize = 8;

/// Whether Metal has finished executing `cmd_buf` (either normally or with an error).
fn is_command_buffer_finished(cmd_buf: &ProtocolObject<dyn MTLCommandBuffer>) -> bool {
    matches!(
        cmd_buf.status(),
        MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
    )
}

/// The pass a batch's command buffer has open.
enum Pass {
    Compute(Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>),
    Blit(Retained<ProtocolObject<dyn MTLBlitCommandEncoder>>),
}

impl Pass {
    fn end(self) {
        match self {
            Pass::Compute(encoder) => encoder.endEncoding(),
            Pass::Blit(encoder) => encoder.endEncoding(),
        }
    }
}

/// What a stream has been asked to run and has not encoded yet.
enum Work {
    Dispatch {
        kernel: MetalCompiledKernel,
        count: (u32, u32, u32),
        bindings: MetalBindings,
        info_buffer: Option<Retained<ProtocolObject<dyn MTLBuffer>>>,
    },
    Write {
        source: WriteSource,
        target: MetalResource,
        words: usize,
    },
}

/// Where a host write waits: small ones ride the encoder itself.
enum WriteSource {
    Inline(Vec<u8>),
    Staged(Retained<ProtocolObject<dyn MTLBuffer>>),
}

impl Work {
    fn touches(&self) -> Vec<Touch> {
        match self {
            Work::Dispatch {
                kernel, bindings, ..
            } => kernel
                .touches(&bindings.buffers)
                .into_iter()
                .chain(bindings.grid.iter().map(|grid| Touch::read(grid.span())))
                .collect(),
            Work::Write { target, .. } => vec![Touch::write(target.span())],
        }
    }
}

/// Work waiting to be encoded, each piece at the first level whose earlier
/// levels hold everything it depends on. Work that shares a level touches no
/// bytes another piece of that level writes differently, so a level runs
/// concurrently and one barrier separates it from the next.
///
/// Each piece keeps the tag it was asked for under, which the timing log files
/// it by.
#[derive(Default)]
struct Schedule {
    levels: Levels,
    work: Vec<(Level, Tag, Work)>,
}

impl Schedule {
    fn is_empty(&self) -> bool {
        self.work.is_empty()
    }

    fn depth(&self) -> u32 {
        self.levels.depth()
    }

    fn push(&mut self, work: Work) {
        let level = self.levels.place(&work.touches());
        self.work.push((level, Tag::current(), work));
    }

    fn take(&mut self) -> Vec<(Level, Tag, Work)> {
        self.levels.clear();
        let mut work = std::mem::take(&mut self.work);
        work.sort_by_key(|(level, ..)| *level);
        work
    }
}

/// Copies a host write to its destination inside a compute pass, where a blit
/// would have to end the pass and everything running concurrently in it.
struct WordCopy {
    pipeline: Retained<ProtocolObject<dyn objc2_metal::MTLComputePipelineState>>,
}

impl WordCopy {
    const SOURCE: &'static str = "#include <metal_stdlib>\nusing namespace metal;\nkernel void copy_words(device const uint* source [[buffer(0)]], device uint* target [[buffer(1)]], uint at [[thread_position_in_grid]]) {\n    target[at] = source[at];\n}\nkernel void copy_inline(constant uint* source [[buffer(0)]], device uint* target [[buffer(1)]], uint at [[thread_position_in_grid]]) {\n    target[at] = source[at];\n}\n";

    fn pipelines(device: &ProtocolObject<dyn MTLDevice>) -> [Self; 2] {
        use objc2_metal::MTLLibrary;
        let source = objc2_foundation::NSString::from_str(Self::SOURCE);
        let library = device
            .newLibraryWithSource_options_error(&source, None)
            .expect("the copy kernels compile");
        ["copy_inline", "copy_words"].map(|name| Self {
            pipeline: library
                .newFunctionWithName(&objc2_foundation::NSString::from_str(name))
                .and_then(|function| {
                    device
                        .newComputePipelineStateWithFunction_error(&function)
                        .ok()
                })
                .expect("the copy kernels link"),
        })
    }
}

/// The staged GPU-to-host readbacks of one command buffer, copied into their destination host
/// slices by whoever first finds that the command buffer has run: a thread waiting on its event,
/// or its completion handler. Metal calls the handler well after the event is signaled, so a
/// reader that left the copy to it would wait longer than the GPU needs.
struct ReadbackGate {
    staged: Mutex<Vec<PendingReadback>>,
}

impl ReadbackGate {
    fn is_finished(&self) -> bool {
        self.staged.lock().is_empty()
    }

    /// Copies whatever is still staged. The command buffer must have run, or failed; after a
    /// failure the bytes mean nothing, and the stream's fault slot fails the read of them.
    fn finish(&self) {
        let mut staged = self.staged.lock();
        for readback in staged.drain(..) {
            // SAFETY: the GPU blit into `readback.staging` finished before the event the caller
            // saw signaled, and the reader keeps `readback.dst_ptr` alive until it has waited on
            // that event, which copies under this lock.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    readback.staging.contents().as_ptr() as *const u8,
                    readback.dst_ptr as *mut u8,
                    readback.len_bytes,
                );
            }
        }
    }
}

/// Staged GPU-to-host readback whose blit executes in stream order into `staging` and whose final
/// host copy into `dst_ptr` runs in [`ReadbackGate::finish`].
struct PendingReadback {
    pub staging: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub dst_ptr: usize,
    pub len_bytes: usize,
}

/// The command buffer a stream is filling, and the pass open on it.
pub struct Batch {
    command_buffer: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    /// `None` until something is encoded.
    pass: Option<Pass>,
    /// Temporary buffers that must stay alive until this batch's work completes.
    temporaries: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
    /// Staged GPU-to-host copies completed once this batch has run (Arrival Usage: appended as
    /// staged reads are encoded, handed to a [`ReadbackGate`] when the batch commits).
    readbacks: Vec<PendingReadback>,
    /// `None` unless the timing log was listening when the batch opened.
    trace: Option<Trace>,
}

impl Batch {
    fn open(queue: &ProtocolObject<dyn MTLCommandQueue>, sheets: &Arc<Sheets>) -> Self {
        let command_buffer = objc2::rc::autoreleasepool(|_| {
            queue
                .commandBuffer()
                .expect("Failed to create command buffer")
        });
        Self {
            command_buffer,
            pass: None,
            temporaries: Vec::new(),
            readbacks: Vec::new(),
            trace: Trace::open(sheets),
        }
    }

    /// The batch's compute pass, opened in place of whatever pass is open and
    /// past everything already encoded in it. A traced batch opens another each
    /// time, since only a whole pass can be timed.
    pub fn compute(&mut self) -> &ProtocolObject<dyn MTLComputeCommandEncoder> {
        let splits = self.trace.as_ref().is_some_and(Trace::splits);
        if splits || !matches!(self.pass, Some(Pass::Compute(_))) {
            self.end_pass();
            let encoder = objc2::rc::autoreleasepool(|_| {
                match &mut self.trace {
                    Some(trace) => self
                        .command_buffer
                        .computeCommandEncoderWithDescriptor(&trace.compute_pass()),
                    None => self
                        .command_buffer
                        .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent),
                }
                .expect("Failed to create compute command encoder")
            });
            self.pass = Some(Pass::Compute(encoder));
        }
        match &self.pass {
            Some(Pass::Compute(encoder)) => {
                Log::queue(QueueOperation::Barrier, || {
                    encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
                });
                encoder
            }
            _ => unreachable!("the compute pass was opened above"),
        }
    }

    /// The batch's blit pass, opened in place of whatever pass is open.
    pub fn blit(&mut self) -> &ProtocolObject<dyn MTLBlitCommandEncoder> {
        if !matches!(self.pass, Some(Pass::Blit(_))) {
            self.end_pass();
            let encoder = objc2::rc::autoreleasepool(|_| {
                match &mut self.trace {
                    Some(trace) => self
                        .command_buffer
                        .blitCommandEncoderWithDescriptor(&trace.blit_pass()),
                    None => self.command_buffer.blitCommandEncoder(),
                }
                .expect("Failed to create blit command encoder")
            });
            self.pass = Some(Pass::Blit(encoder));
        }
        if let Some(trace) = &mut self.trace {
            trace.copied(Tag::current());
        }
        match &self.pass {
            Some(Pass::Blit(encoder)) => encoder,
            _ => unreachable!("the blit pass was opened above"),
        }
    }

    fn end_pass(&mut self) {
        if let Some(pass) = self.pass.take() {
            pass.end();
        }
    }

    /// End the open pass and commit the command buffer, which signals
    /// `signal` once it has run, returning the committed buffer and any
    /// [`ReadbackGate`] covering staged host copies attached to this batch.
    fn commit(
        mut self,
        signal: (Retained<ProtocolObject<dyn MTLSharedEvent>>, u64),
        fault: Arc<Mutex<Option<String>>>,
    ) -> (
        Retained<ProtocolObject<dyn MTLCommandBuffer>>,
        Option<Arc<ReadbackGate>>,
    ) {
        self.end_pass();
        let (event, value) = &signal;
        let event: &ProtocolObject<dyn MTLEvent> = ProtocolObject::from_ref(&**event);
        self.command_buffer.encodeSignalEvent_value(event, *value);
        let readback_gate = (!self.readbacks.is_empty()).then(|| {
            Arc::new(ReadbackGate {
                staged: Mutex::new(self.readbacks),
            })
        });
        install_completion_handler(
            &self.command_buffer,
            self.temporaries,
            readback_gate.clone(),
            signal,
            fault,
            self.trace,
        );
        Log::queue(QueueOperation::Submit, || self.command_buffer.commit());
        (self.command_buffer, readback_gate)
    }
}

/// Records a command buffer execution fault on the stream's sticky slot and force-signals the
/// batch's event so dependent waiters return promptly and observe the fault.
fn record_command_buffer_fault(
    cmd_buf: &ProtocolObject<dyn MTLCommandBuffer>,
    signal_event: &(Retained<ProtocolObject<dyn MTLSharedEvent>>, u64),
    fault: &Mutex<Option<String>>,
) {
    let reason = match cmd_buf.error() {
        Some(err) => format!(
            "Metal command buffer failed: {}",
            err.localizedDescription()
        ),
        None => "Metal command buffer failed with an unknown error".to_string(),
    };
    log::warn!("{reason}");

    // A fault at execution time can name no buffer: the work's claims were released at enqueue —
    // a claim covers enqueue, not execution — and this handler holds only the event and the
    // staging temporaries. So the fault is recorded on the stream instead, sticky, and every later
    // wait on it fails: reads report the fault instead of returning garbage, and writes taint
    // their destinations with it. First fault wins, and none is ever cleared — clearing is exactly
    // how stale bytes would start reading clean again.
    fault.lock().get_or_insert(reason);

    // Metal leaves encoded events unsignaled on fault; signal manually so a dependent wait returns
    // promptly — with the fault recorded above.
    let (event, value) = signal_event;
    event.setSignaledValue(*value);
}

/// Installs a completion handler that completes any staged host readbacks, drops
/// `temporaries`, and, on a failed command buffer, records the fault on the stream's
/// sticky slot. The event the buffer signals is forced on failure so dependent waiters
/// return promptly — and fail, because [`MetalEvent::sync_host`] checks the fault slot
/// after its event lands.
fn install_completion_handler(
    command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
    temporaries: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
    readback_gate: Option<Arc<ReadbackGate>>,
    signal_event: (Retained<ProtocolObject<dyn MTLSharedEvent>>, u64),
    fault: Arc<Mutex<Option<String>>>,
    trace: Option<Trace>,
) {
    let temporaries = Mutex::new(Some(temporaries));
    let trace = Mutex::new(trace);
    let committed = Moment::now();
    let block = block2::RcBlock::new(
        move |cmd_buf: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
            let finished = Moment::now();
            let cmd_buf = unsafe { cmd_buf.as_ref() };
            if cmd_buf.status() == MTLCommandBufferStatus::Error {
                record_command_buffer_fault(cmd_buf, &signal_event, &fault);
            }
            if let Some(gate) = &readback_gate {
                gate.finish();
            }
            let _ = temporaries.lock().take();
            if let Some(trace) = trace.lock().take() {
                trace.finish(cmd_buf, committed, finished);
            }
        },
    );

    // SAFETY: `addCompletedHandler` copies the block, so the pointer need not outlive
    // this call. The raw-pointer form bypasses block2's `Send` bound, but everything the
    // block touches on the Metal completion thread is thread-safe: `Retained` drops via
    // atomic Obj-C `release`, `setSignaledValue` is an atomic write, the temporaries
    // and the trace are behind a `Mutex` each, and `log` is `Sync`.
    unsafe {
        command_buffer.addCompletedHandler(block2::RcBlock::as_ptr(&block) as *mut _);
    }
}

/// The profile windows open on a stream, and the work-bearing command buffers
/// committed since the first of them opened, whose GPU timestamps a window
/// reads once it closes.
///
/// Windows nest: each measures every command buffer committed from its
/// opening on, so an inner window's work is also the outer's. An autotune
/// round's window holds the per-launch windows of an instrumented run, and the
/// round measures nothing if those replace it.
#[derive(Default)]
pub struct ProfileWindows {
    /// Each open window's token, and where in `committed` it opened.
    open: Vec<(u64, usize)>,
    committed: Vec<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
}

impl ProfileWindows {
    /// Open the window `token` names at this point of the stream.
    pub fn open(&mut self, token: &ProfilingToken) {
        self.open.push((token.id, self.committed.len()));
    }

    /// Record a command buffer that carried work, for the windows open now.
    pub fn committed(&mut self, buffer: &Retained<ProtocolObject<dyn MTLCommandBuffer>>) {
        if !self.open.is_empty() {
            self.committed.push(buffer.clone());
        }
    }

    /// Close the window `token` names: the command buffers committed since it
    /// opened, none for a window this stream did not open. The last window to
    /// close lets go of every command buffer the windows held.
    pub fn close(
        &mut self,
        token: &ProfilingToken,
    ) -> Vec<Retained<ProtocolObject<dyn MTLCommandBuffer>>> {
        let Some(position) = self.open.iter().position(|(id, _)| *id == token.id) else {
            return Vec::new();
        };
        let (_, opened) = self.open.remove(position);
        let buffers = self.committed[opened..].to_vec();
        if self.open.is_empty() {
            self.committed.clear();
        }
        buffers
    }
}

fn encode_dispatch(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    kernel: &MetalCompiledKernel,
    count: (u32, u32, u32),
    bindings: &MetalBindings,
    info_buffer: Option<&ProtocolObject<dyn MTLBuffer>>,
) {
    let info: &[u8] = bytemuck::cast_slice(&bindings.info);
    let info_index = bindings.buffers.len();
    encoder.setComputePipelineState(&kernel.pipeline);
    for (index, resource) in bindings.buffers.iter().enumerate() {
        // SAFETY: the resource is a live slice of its buffer, which the
        // batch's command buffer retains until it completes.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(resource.buffer()), resource.offset(), index)
        };
    }
    match info_buffer {
        // SAFETY: the buffer is fresh and holds the metadata; the batch
        // retains it until its work completes.
        Some(buffer) => unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, info_index) },
        // SAFETY: `setBytes` copies the bytes into the command buffer
        // before it returns.
        None if !info.is_empty() => unsafe {
            encoder.setBytes_length_atIndex(NonNull::from(info).cast(), info.len(), info_index)
        },
        None => {}
    }
    let threadgroup = kernel.threads_per_threadgroup();
    match &bindings.grid {
        // SAFETY: the resource holds the three words of the count, which the
        // schedule keeps behind a barrier from the work that wrote them, and
        // the batch's command buffer retains the buffer until it completes.
        Some(grid) => unsafe {
            encoder.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                grid.buffer(),
                grid.offset(),
                threadgroup,
            )
        },
        None => encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: count.0 as usize,
                height: count.1 as usize,
                depth: count.2 as usize,
            },
            threadgroup,
        ),
    }
}

/// A stream's command queue: the batch it is filling, and what its committed
/// work signals.
pub struct MetalQueue {
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    /// The batch being filled, `None` between batches.
    batch: Option<Batch>,
    schedule: Schedule,
    copies: [WordCopy; 2],
    /// Where traced batches write their timestamps.
    sheets: Arc<Sheets>,
    batch_ops: usize,
    batch_bytes: usize,
    shared_event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    /// Next event signal value.
    event_counter: u64,
    /// Device-specific batch flush thresholds.
    max_ops_per_batch: usize,
    /// Ops submitted across [`in_flight`](Self::in_flight), used for pipelined back-pressure.
    submitted_ops: usize,
    /// Max submitted ops across in-flight buffers before back-pressure waits on the oldest one.
    max_submitted_ops: usize,
    /// Max committed command buffers allowed in flight simultaneously.
    max_in_flight: usize,
    /// Committed command buffers in FIFO order with each buffer's dispatch count (Arrival Usage:
    /// pushed at the back on commit, popped from the front as buffers finish or on back-pressure).
    in_flight: VecDeque<(Retained<ProtocolObject<dyn MTLCommandBuffer>>, usize)>,
    /// Gates for staged GPU-to-host readbacks whose completion handlers have not finished yet
    /// (Arrival Usage: appended on flush, retained until ready and cloned onto events).
    pending_readback_gates: Vec<Arc<ReadbackGate>>,
    /// The profile windows open on this stream, and the command buffers they measure.
    pub profile_windows: ProfileWindows,
    /// The first GPU-time fault a completed command buffer reported, sticky
    /// for the stream's life. Shared with every completion handler and every
    /// [`MetalEvent`], whose waits fail on it — see
    /// [`install_completion_handler`] for why the fault lives here and not on
    /// a buffer.
    fault: Arc<Mutex<Option<String>>>,
}

impl MetalQueue {
    /// The device the queue submits to.
    pub fn device(&self) -> Retained<ProtocolObject<dyn MTLDevice>> {
        self.queue.device()
    }

    /// The batch being filled, opened when none is, holding everything the
    /// stream was asked to run so far.
    pub fn batch(&mut self) -> &mut Batch {
        self.encode_schedule();
        self.batch
            .get_or_insert_with(|| Batch::open(&self.queue, &self.sheets))
    }

    fn encode_schedule(&mut self) {
        let work = self.schedule.take();
        if work.is_empty() {
            return;
        }
        let batch = self
            .batch
            .get_or_insert_with(|| Batch::open(&self.queue, &self.sheets));
        let mut level = Level::default();
        for (at, tag, work) in work {
            if at != level {
                batch.compute();
                level = at;
            }
            let Some(Pass::Compute(encoder)) = &batch.pass else {
                unreachable!("the compute pass was opened above")
            };
            match work {
                Work::Dispatch {
                    kernel,
                    count,
                    bindings,
                    info_buffer,
                } => {
                    let mut kernel = kernel;
                    if let Some(trace) = &mut batch.trace {
                        let slots = bindings.buffers.len() + usize::from(!bindings.info.is_empty());
                        trace.instrument(tag, &mut kernel, encoder, slots);
                    }
                    encode_dispatch(encoder, &kernel, count, &bindings, info_buffer.as_deref());
                    batch.temporaries.extend(info_buffer);
                    match (&mut batch.trace, &bindings.grid) {
                        (Some(trace), Some(grid)) => {
                            let [_, words] = &self.copies;
                            trace.launched_counted(tag, encoder, &words.pipeline, grid);
                        }
                        (Some(trace), None) => trace.launched(tag, count),
                        (None, _) => (),
                    }
                }
                Work::Write {
                    source,
                    target,
                    words,
                } => {
                    let [inline, staged] = &self.copies;
                    let copy = match &source {
                        WriteSource::Inline(_) => inline,
                        WriteSource::Staged(_) => staged,
                    };
                    encoder.setComputePipelineState(&copy.pipeline);
                    // SAFETY: both sides hold `words` words, the inline bytes
                    // are copied before the call returns, and the batch keeps
                    // the staging buffer until its work completes.
                    unsafe {
                        match &source {
                            WriteSource::Inline(bytes) => encoder.setBytes_length_atIndex(
                                NonNull::from(bytes.as_slice()).cast(),
                                bytes.len(),
                                0,
                            ),
                            WriteSource::Staged(buffer) => {
                                encoder.setBuffer_offset_atIndex(Some(buffer), 0, 0)
                            }
                        }
                        encoder.setBuffer_offset_atIndex(Some(target.buffer()), target.offset(), 1);
                    }
                    let line = |width| MTLSize {
                        width,
                        height: 1,
                        depth: 1,
                    };
                    encoder.dispatchThreads_threadsPerThreadgroup(line(words), line(words.min(64)));
                    if let WriteSource::Staged(buffer) = source {
                        batch.temporaries.push(buffer);
                    }
                    if let Some(trace) = &mut batch.trace {
                        trace.wrote(tag);
                    }
                }
            }
        }
    }

    /// Encode one dispatch of `kernel` over `count` threadgroups, given
    /// `bindings`.
    ///
    /// # Errors
    ///
    /// The device's refusal of a buffer for metadata too large to hand the
    /// encoder inline.
    pub fn dispatch(
        &mut self,
        kernel: &MetalCompiledKernel,
        count: (u32, u32, u32),
        bindings: MetalBindings,
    ) -> Result<(), LaunchError> {
        let info: &[u8] = bytemuck::cast_slice(&bindings.info);
        let info_buffer = if info.len() > MAX_INLINE_INFO_BYTES {
            Some(self.info_buffer(info)?)
        } else {
            None
        };
        let bytes = bindings
            .buffers
            .iter()
            .map(|resource| resource.size())
            .sum();
        self.schedule.push(Work::Dispatch {
            kernel: kernel.clone(),
            count,
            bindings,
            info_buffer,
        });
        self.encoded(1, bytes);
        Ok(())
    }

    /// Count `ops` dispatches touching `bytes` of memory toward the open
    /// batch, and submit it once it is past the device's thresholds. Work
    /// that overlaps takes the GPU no longer than one piece of it, so an idle
    /// GPU waits for a depth of work rather than a number of dispatches.
    pub fn encoded(&mut self, ops: usize, bytes: usize) {
        self.batch_ops += ops;
        self.batch_bytes += bytes;
        let pending = self
            .event_counter
            .saturating_sub(self.shared_event.signaledValue());
        let threshold = match pending {
            0 => 4,
            1 => 8,
            2 => 32,
            _ => u32::MAX,
        };
        if self.schedule.depth() >= threshold || self.batch_ops >= self.max_ops_per_batch {
            self.flush();
        }
    }

    /// Commit the open batch, when there is one, and return the event that
    /// signals once everything submitted so far has run.
    pub fn flush(&mut self) -> MetalEvent {
        self.encode_schedule();
        self.prune_completed();
        if let Some(batch) = self.batch.take() {
            self.event_counter += 1;
            let signal = (self.shared_event.clone(), self.event_counter);
            let (command_buffer, readback_gate) = batch.commit(signal, self.fault.clone());
            ACTIVITY.store(activity_clock(), std::sync::atomic::Ordering::Relaxed);

            let ops = std::mem::take(&mut self.batch_ops);
            if ops > 0 {
                self.profile_windows.committed(&command_buffer);
            }
            self.batch_bytes = 0;
            self.pending_readback_gates.extend(readback_gate);
            self.in_flight.push_back((command_buffer, ops));
            self.regulate(ops);
        }
        MetalEvent::with_readbacks(
            self.shared_event.clone(),
            self.event_counter,
            self.fault.clone(),
            self.pending_readback_gates.clone(),
        )
    }

    /// Count `ops` dispatches touching `bytes` of memory toward the open
    /// batch and commit it now, whatever the thresholds say.
    pub fn submit(&mut self, ops: usize, bytes: usize) -> MetalEvent {
        self.batch_ops += ops;
        self.batch_bytes += bytes;
        self.flush()
    }

    /// Commit the open batch and wait until everything submitted has run.
    ///
    /// # Errors
    ///
    /// The fault the wait reveals, when the stream failed at execution time.
    pub fn drain(&mut self) -> Result<(), ServerError> {
        let result = self.flush().sync_host();
        self.prune_completed();
        result
    }

    /// Whether the stream has no scheduled work, no open batch and no unfinished in-flight work on the GPU.
    pub fn is_idle(&mut self) -> bool {
        self.prune_completed();
        self.schedule.is_empty()
            && self.batch.is_none()
            && self.in_flight.is_empty()
            && self.pending_readback_gates.is_empty()
            && (*self.shared_event).signaledValue() >= self.event_counter
    }

    /// Returns the stream's sticky GPU execution fault, if any prior command buffer failed.
    pub fn check_fault(&self) -> Result<(), ServerError> {
        std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        match self.fault.lock().clone() {
            Some(reason) => Err(ServerError::Generic {
                reason: format!("the Metal stream faulted at execution time: {reason}"),
                backtrace: cubecl_common::backtrace::BackTrace::capture(),
            }),
            None => Ok(()),
        }
    }

    /// Schedules a copy of `data` into `target` beside the stream's dispatches, preserving
    /// stream order without draining in-flight GPU work.
    ///
    /// # Assumptions
    ///
    /// `target` holds `data` and starts on a word, and `data` is whole words.
    pub fn copy_bytes_to_buffer(
        &mut self,
        data: &[u8],
        target: &MetalResource,
    ) -> Result<(), IoError> {
        if data.is_empty() {
            return Ok(());
        }
        let source = match data.len() > MAX_INLINE_INFO_BYTES {
            false => WriteSource::Inline(data.to_vec()),
            true => WriteSource::Staged(self.staging_buffer(data)?),
        };
        self.schedule.push(Work::Write {
            source,
            target: target.clone(),
            words: data.len() / size_of::<u32>(),
        });
        self.encoded(1, data.len());
        Ok(())
    }

    /// Enqueues an asynchronous GPU-to-host readback of `len` bytes from `source` into `dst_ptr`,
    /// preserving stream order via a blit into a temporary shared staging buffer and copying into
    /// `dst_ptr` once the batch has run ([`ReadbackGate::finish`]).
    ///
    /// # Safety
    ///
    /// `dst_ptr` must remain valid for writes of `len` bytes until the fence committed after this
    /// call completes (`MetalEvent::sync_host`), and `source` must hold at least `len` bytes.
    pub unsafe fn copy_buffer_to_host(
        &mut self,
        source: &MetalResource,
        dst_ptr: *mut u8,
        len: usize,
    ) -> Result<(), IoError> {
        if len == 0 {
            return Ok(());
        }
        let staging = self
            .device()
            .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| IoError::Unknown {
                description: format!(
                    "failed to allocate a {len} B Metal staging buffer for host read"
                ),
                backtrace: cubecl_common::backtrace::BackTrace::capture(),
            })?;

        let batch = self.batch();
        // SAFETY: `source` holds `len` bytes from `source.offset()`, `staging` was allocated with
        // `len` bytes, and `batch.readbacks` retains `staging` until the command buffer's
        // completion handler finishes copying it to `dst_ptr`.
        unsafe {
            batch
                .blit()
                .copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    source.buffer(),
                    source.offset(),
                    &staging,
                    0,
                    len,
                );
        }
        batch.readbacks.push(PendingReadback {
            staging,
            dst_ptr: dst_ptr as usize,
            len_bytes: len,
        });
        self.batch_ops += 1;
        self.batch_bytes += len;
        Ok(())
    }
}

impl MetalQueue {
    fn staging_buffer(
        &self,
        data: &[u8],
    ) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, IoError> {
        // SAFETY: `data` is a live slice of `data.len()` bytes, which Metal copies into the new
        // buffer before returning.
        unsafe {
            self.device().newBufferWithBytes_length_options(
                NonNull::from(data).cast(),
                data.len(),
                MTLResourceOptions::StorageModeShared,
            )
        }
        .ok_or_else(|| IoError::Unknown {
            description: format!(
                "failed to allocate a {} B Metal staging buffer for host write",
                data.len()
            ),
            backtrace: cubecl_common::backtrace::BackTrace::capture(),
        })
    }

    /// A buffer holding `info`, for metadata too large to hand the encoder
    /// inline.
    fn info_buffer(
        &self,
        info: &[u8],
    ) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, LaunchError> {
        // SAFETY: the pointer and length are a live slice, which the device
        // copies into the new buffer.
        unsafe {
            self.device().newBufferWithBytes_length_options(
                NonNull::from(info).cast(),
                info.len(),
                MTLResourceOptions::StorageModeShared,
            )
        }
        .ok_or_else(|| LaunchError::Unknown {
            reason: format!(
                "failed to allocate a {} B Metal buffer for the kernel's metadata",
                info.len()
            ),
            backtrace: cubecl_common::backtrace::BackTrace::capture(),
        })
    }

    /// Drops already-completed command buffers from the front of the in-flight ring without
    /// blocking.
    fn prune_completed(&mut self) {
        let mut popped = false;
        while let Some((cmd_buf, _)) = self.in_flight.front() {
            if !is_command_buffer_finished(cmd_buf) {
                break;
            }
            let (_, ops) = self
                .in_flight
                .pop_front()
                .expect("in-flight queue should be non-empty when front returned Some");
            self.submitted_ops = self.submitted_ops.saturating_sub(ops);
            popped = true;
        }
        if !self.pending_readback_gates.is_empty() {
            self.pending_readback_gates.retain(|gate| !gate.is_finished());
        }
        if popped {
            std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        }
    }

    /// Keeps queued work bounded by waiting on the oldest in-flight command buffer once queued
    /// ops or buffer count pass their cap, while always leaving at least the newest buffer in
    /// flight so back-pressure never drains the GPU idle.
    fn regulate(&mut self, ops_in_batch: usize) {
        self.submitted_ops += ops_in_batch;

        while self.in_flight.len() > 1
            && (self.submitted_ops > self.max_submitted_ops
                || self.in_flight.len() > self.max_in_flight)
        {
            let (oldest, ops) = self
                .in_flight
                .pop_front()
                .expect("in-flight queue should hold at least two buffers while regulating");
            (*oldest).waitUntilCompleted();
            std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
            self.submitted_ops = self.submitted_ops.saturating_sub(ops);
        }
    }

    fn wait_for_completion(&mut self) {
        if let Some((cmd_buf, _)) = self.in_flight.pop_back() {
            (*cmd_buf).waitUntilCompleted();
        }
        self.in_flight.clear();
        for gate in self.pending_readback_gates.drain(..) {
            gate.finish();
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        self.submitted_ops = 0;
    }
}

/// A stream's queue as the shared command names it: copyable, so a fence can
/// be recorded while the stream's own fields are borrowed.
#[derive(Clone, Copy)]
pub struct QueueRef(NonNull<RefCell<MetalQueue>>);

impl QueueRef {
    /// The queue, borrowed for one call.
    pub fn get(&self) -> RefMut<'_, MetalQueue> {
        // SAFETY: a `QueueRef` is only made by `MetalStream::signal` and used
        // within the command that took it, while the stream — whose box holds
        // the queue — is alive and stays where it is.
        unsafe { self.0.as_ref() }.borrow_mut()
    }
}

/// Metal stream with its own command queue and memory management.
pub struct MetalStream {
    /// Boxed so its address is stable for the [`QueueRef`]s handed out, and
    /// behind a cell because the shared command reaches it through them.
    queue: Box<RefCell<MetalQueue>>,
    pub memory_management: MemoryManagement<MetalStorage>,
    /// The host memory reads are copied into.
    pub host_memory: MemoryManagement<BytesStorage>,
    pub drop_queue: PendingDropQueue<MetalEvent>,
    /// This stream's graph capture (see [`StreamCapture`]): its position in
    /// the lifecycle, and the memory its recorded launches were given.
    pub capturing: StreamCapture,
    /// Always empty: a dispatch hands its metadata to the encoder, and a
    /// recorded one to the graph it seals into, so no launch stages its info
    /// here, and no page is ever allocated. Held because the capture window
    /// seals and releases what a backend stages through it.
    pub info_memory: InfoMemory<MetalStorage>,
    /// The dispatches the open capture window has recorded, in order.
    pub recording: Vec<RecordedDispatch>,
}

impl std::fmt::Debug for MetalStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut debug = f.debug_struct("MetalStream");
        // Formatted from inside a call that holds the queue, such as an error
        // logged mid-replay, the queue is left out rather than panicking.
        if let Ok(queue) = self.queue.try_borrow() {
            debug
                .field("has_batch", &queue.batch.is_some())
                .field("batch_ops", &queue.batch_ops)
                .field("batch_bytes", &queue.batch_bytes)
                .field("event_counter", &queue.event_counter);
        }
        debug.field("recording", &self.recording.len()).finish()
    }
}

impl Tainter for MetalStream {
    fn failure(&self, binding: &BufferBinding) -> Option<FailureId> {
        self.memory_management
            .failure(&binding.memory, binding.range())
    }

    fn taint(&mut self, binding: &BufferBinding, failure: FailureId, failures: &mut ErrorGraph) {
        self.memory_management
            .taint(&binding.memory, binding.range(), failure, failures)
    }

    fn written(&mut self, binding: &BufferBinding, failures: &mut ErrorGraph) {
        self.memory_management
            .written(&binding.memory, binding.range(), failures)
    }
}

impl MetalStream {
    /// A shared event can signal before the command buffer releases its resources.
    /// Finish the batch and wait for completion before handing imported memory back.
    pub(crate) fn complete_import_releases(&mut self) -> Result<(), ServerError> {
        self.memory_management
            .storage()
            .complete_import_releases(|| {
                let mut queue = self.queue.borrow_mut();
                queue.drain()?;
                queue.wait_for_completion();
                Ok(())
            })
    }

    /// The stream's queue, borrowed for one call.
    pub fn queue(&self) -> RefMut<'_, MetalQueue> {
        self.queue.borrow_mut()
    }

    /// The stream's queue, as the shared command names it.
    pub fn queue_ref(&self) -> QueueRef {
        QueueRef(NonNull::from(&*self.queue))
    }

    /// Refuse `operation` while the stream records a graph.
    ///
    /// A recorded graph holds dispatches and nothing else, so a host copy, a
    /// profile or a replay inside the window has no recorded form and must
    /// not silently run once instead of on every replay.
    ///
    /// # Errors
    ///
    /// Fails while [`StreamCapture::is_recording`] holds, naming `operation`.
    pub fn reject_while_recording(&self, operation: &str) -> Result<(), ServerError> {
        if !self.capturing.is_recording() {
            return Ok(());
        }
        Err(ServerError::graph_state(format!(
            "{operation}: a Metal capture window records dispatches only, so this operation \
             cannot be part of a graph"
        )))
    }

    /// Ready the stream's memory for the host to copy into or out of: refused
    /// inside a capture window, and otherwise once everything submitted to
    /// the stream has run.
    ///
    /// # Errors
    ///
    /// The refusal while recording, and the fault the wait reveals.
    pub fn host_access(&self, operation: &str) -> Result<(), IoError> {
        self.reject_while_recording(operation)
            .and_then(|_| self.queue().drain())
            .map_err(|err| IoError::Unknown {
                description: err.to_string(),
                backtrace: cubecl_common::backtrace::BackTrace::capture(),
            })
    }
}

/// Metal event for synchronization using `MTLSharedEvent`.
#[derive(Clone)]
pub struct MetalEvent {
    shared_event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    pub value: u64,
    /// The stream's sticky fault slot, checked after every wait but
    /// [`wait_signaled`](Self::wait_signaled): a forced event completes the wait,
    /// and this is what fails it.
    fault: Arc<Mutex<Option<String>>>,
    /// Gates for staged GPU-to-host readbacks that must finish copying into caller-owned host
    /// memory before this event reports complete on the host (Arrival Usage: cloned from the queue
    /// at event creation and waited in order).
    host_readbacks: Vec<Arc<ReadbackGate>>,
}

// SAFETY: MTLSharedEvent's signaledValue is atomically updated by the GPU, and every
// ReadbackGate synchronizes host memory writes with a Mutex.
unsafe impl Send for MetalEvent {}

impl MetalEvent {
    pub fn new(
        shared_event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
        value: u64,
        fault: Arc<Mutex<Option<String>>>,
    ) -> Self {
        Self::with_readbacks(shared_event, value, fault, Vec::new())
    }

    /// Check if the event has been signaled (non-blocking).
    pub fn is_complete(&self) -> bool {
        let signaled = self.is_signaled();
        if signaled {
            self.finish_readbacks();
        }
        signaled
    }

    /// Block until the event is signaled.
    ///
    /// # Errors
    ///
    /// A timeout, and the stream's recorded GPU-time fault: a faulted command
    /// buffer force-signals its event so the wait itself returns, and this
    /// check is what turns that into the failure every dependent caller has
    /// to hear — a read reports it instead of returning garbage, a write
    /// taints its destinations with it.
    pub fn sync_host(self) -> Result<(), ServerError> {
        self.wait_signaled()?;
        self.fault()
    }

    /// Make the work `queue` submits from here wait for this event.
    pub fn sync_device(self, queue: &mut MetalQueue) {
        if std::ptr::eq(
            &*self.shared_event as *const _,
            &*queue.shared_event as *const _,
        ) {
            return;
        }

        // Encoded between the passes of the batch being filled: what the batch
        // already holds runs as it would have, what follows waits, and the
        // flush that commits it signals after the wait — so the batch's
        // accounting and a drain both cover it.
        let batch = queue.batch();
        batch.end_pass();
        let event_ref: &ProtocolObject<dyn MTLEvent> =
            ProtocolObject::from_ref(&*self.shared_event);
        batch
            .command_buffer
            .encodeWaitForEvent_value(event_ref, self.value);
    }
}

impl MetalEvent {
    fn with_readbacks(
        shared_event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
        value: u64,
        fault: Arc<Mutex<Option<String>>>,
        host_readbacks: Vec<Arc<ReadbackGate>>,
    ) -> Self {
        Self {
            shared_event,
            value,
            fault,
            host_readbacks,
        }
    }

    fn is_signaled(&self) -> bool {
        (*self.shared_event).signaledValue() >= self.value
    }

    /// Block until the event is signaled, by work that succeeded or faulted.
    ///
    /// # Errors
    ///
    /// A timeout.
    fn wait_signaled(&self) -> Result<(), ServerError> {
        let timeout_ms = 60_000;
        let spin = std::time::Instant::now();
        while !self.is_signaled() && spin.elapsed() < std::time::Duration::from_millis(2) {
            std::hint::spin_loop();
        }
        let result = self.is_signaled()
            || (*self.shared_event).waitUntilSignaledValue_timeoutMS(self.value, timeout_ms);
        if !result {
            return Err(ServerError::Generic {
                reason: "Metal event wait timed out".to_string(),
                backtrace: cubecl_common::backtrace::BackTrace::capture(),
            });
        }
        self.finish_readbacks();
        Ok(())
    }

    /// Copies out what the signaled work staged, unless its completion handler already has.
    fn finish_readbacks(&self) {
        std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        for gate in &self.host_readbacks {
            gate.finish();
        }
    }

    /// The stream's sticky fault slot, as the error a wait on a signaled
    /// event fails with. Read after an acquire fence, so it sees every fault
    /// recorded before the event was signaled.
    fn fault(&self) -> Result<(), ServerError> {
        std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        match self.fault.lock().clone() {
            Some(reason) => Err(ServerError::Generic {
                reason: format!("the Metal stream faulted at execution time: {reason}"),
                backtrace: cubecl_common::backtrace::BackTrace::capture(),
            }),
            None => Ok(()),
        }
    }
}

impl cubecl_server::memory_management::drop_queue::StreamSyncer for MetalEvent {
    fn sync_host(self) -> Result<(), ServerError> {
        self.sync_host()
    }

    /// The stream's recorded GPU-time fault answers once the event is
    /// signaled, as [`sync_host`](MetalEvent::sync_host) reports it.
    fn is_reached(&self) -> Result<bool, ServerError> {
        if !self.is_complete() {
            return Ok(false);
        }
        self.fault().map(|()| true)
    }
}

/// Backend for creating Metal streams
#[derive(Debug)]
pub struct MetalEventStreamSyncer {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    mem_props: MemoryDeviceProperties,
    mem_config: MemoryConfiguration,
    logger: Arc<ServerLogger>,
    /// The device's captures, which every stream this creates takes its capture state from.
    captures: DeviceCaptures,
}

impl MetalEventStreamSyncer {
    pub fn new(
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        mem_props: MemoryDeviceProperties,
        mem_config: MemoryConfiguration,
        logger: Arc<ServerLogger>,
        captures: DeviceCaptures,
    ) -> Self {
        Self {
            device,
            mem_props,
            mem_config,
            logger,
            captures,
        }
    }
}

impl EventStreamSyncer for MetalEventStreamSyncer {
    type Stream = MetalStream;
    type Event = MetalEvent;

    fn create_stream(&self) -> Result<Self::Stream, ServerError> {
        static KEEPALIVE: std::sync::Once = std::sync::Once::new();
        KEEPALIVE.call_once(|| KeepAlive::start(&self.device));
        let queue = (*self.device)
            .newCommandQueue()
            .expect("Failed to create command queue");

        let shared_event = (*self.device)
            .newSharedEvent()
            .expect("Failed to create shared event");

        let storage = MetalStorage::new(self.device.clone());

        let memory_management = MemoryManagement::from_configuration(
            storage,
            &self.mem_props,
            self.mem_config.clone(),
            self.logger.clone(),
            MemoryManagementOptions::new("Metal GPU Memory"),
        );
        // Reads land in host memory pooled the way the device's is.
        let host_memory = MemoryManagement::from_configuration(
            BytesStorage::default(),
            &MemoryDeviceProperties::new(
                self.mem_props.max_page_size,
                BytesStorage::ALIGNMENT as u64,
            ),
            self.mem_config.clone(),
            self.logger.clone(),
            MemoryManagementOptions::new("Metal Host Memory").mode(MemoryAllocationMode::Auto),
        );

        // Tier batch limits by GPU architecture: the architecture name's last
        // character encodes the tier ('p' phone, 'g' base/pro, 's' max, 'd' ultra).
        let arch = (*self.device).architecture().name().to_string();
        let (max_ops_per_batch, max_submitted_ops, max_in_flight) = match arch.chars().last() {
            Some('p') => (64, 1024, 4),
            _ => (256, 4096, MAX_IN_FLIGHT_BUFFER_COUNT),
        };

        Ok(MetalStream {
            queue: Box::new(RefCell::new(MetalQueue {
                copies: WordCopy::pipelines(&self.device),
                sheets: Arc::new(Sheets::new(self.device.clone())),
                queue,
                batch: None,
                schedule: Schedule::default(),
                batch_ops: 0,
                batch_bytes: 0,
                shared_event,
                event_counter: 0,
                max_ops_per_batch,
                submitted_ops: 0,
                max_submitted_ops,
                max_in_flight,
                in_flight: VecDeque::with_capacity(max_in_flight + 1),
                pending_readback_gates: Vec::new(),
                profile_windows: ProfileWindows::default(),
                fault: Arc::new(Mutex::new(None)),
            })),
            memory_management,
            host_memory,
            drop_queue: Default::default(),
            capturing: StreamCapture::new(&self.captures),
            info_memory: InfoMemory::new(
                MetalStorage::new(self.device.clone()),
                &self.mem_props,
                SlotReuse::StreamOrdered,
            ),
            recording: Vec::new(),
        })
    }

    fn flush(stream: &mut Self::Stream) -> Self::Event {
        stream.queue().flush()
    }

    fn handle_cursor(stream: &Self::Stream, handle: &BufferBinding) -> u64 {
        // The slice cursor the sync logic compares against the origin stream's `last_synced`
        // to decide whether to wait. A binding never placed falls back to `u64::MAX`,
        // which conservatively forces a wait.
        stream
            .memory_management
            .get_cursor(handle.memory.clone())
            .unwrap_or(u64::MAX)
    }

    fn sync_device(stream: &mut Self::Stream, event: Self::Event) -> Result<(), ServerError> {
        event.sync_device(&mut stream.queue());
        Ok(())
    }

    fn sync_host(event: Self::Event) -> Result<(), ServerError> {
        // A faulted queue keeps its fault, and reporting it here would leak what every later
        // batch pins.
        event.wait_signaled()
    }

    fn capturing_mut(stream: &mut Self::Stream) -> &mut StreamCapture {
        &mut stream.capturing
    }
}

static ACTIVITY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn activity_clock() -> u64 {
    static ORIGIN: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    ORIGIN.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64
}

enum Heat {
    Quiet,
    Busy,
}

struct KeepAlive {
    pipeline: Retained<ProtocolObject<dyn objc2_metal::MTLComputePipelineState>>,
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
}

unsafe impl Send for KeepAlive {}

impl KeepAlive {
    const ITERATIONS: u32 = 100_000;
    const IDLE_AFTER_MICROS: u64 = 10_000;
    const SOURCE: &'static str = "#include <metal_stdlib>\nusing namespace metal;\nkernel void keepalive(device uint* out [[buffer(0)]], constant uint& n [[buffer(1)]]) {\n    uint x = 1;\n    for (uint i = 0; i < n; i++) { x = x * 1664525u + 1013904223u; }\n    if (x == 7) { out[0] = x; }\n}\n";

    fn new(device: &Retained<ProtocolObject<dyn MTLDevice>>) -> Option<Self> {
        use objc2_metal::MTLLibrary;
        let source = objc2_foundation::NSString::from_str(Self::SOURCE);
        let library = device.newLibraryWithSource_options_error(&source, None).ok()?;
        let function =
            library.newFunctionWithName(&objc2_foundation::NSString::from_str("keepalive"))?;
        Some(Self {
            pipeline: device
                .newComputePipelineStateWithFunction_error(&function)
                .ok()?,
            buffer: device.newBufferWithLength_options(16, MTLResourceOptions::StorageModeShared)?,
            queue: device.newCommandQueue()?,
        })
    }

    fn heat() -> Heat {
        let idle = activity_clock()
            .saturating_sub(ACTIVITY.load(std::sync::atomic::Ordering::Relaxed));
        match idle > Self::IDLE_AFTER_MICROS {
            true => Heat::Quiet,
            false => Heat::Busy,
        }
    }

    fn submit(&self) -> Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>> {
        let command_buffer = self.queue.commandBuffer()?;
        let encoder = command_buffer.computeCommandEncoder()?;
        encoder.setComputePipelineState(&self.pipeline);
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(&self.buffer), 0, 0);
            encoder.setBytes_length_atIndex(NonNull::from(&Self::ITERATIONS).cast(), 4, 1);
        }
        let one = MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        };
        encoder.dispatchThreadgroups_threadsPerThreadgroup(one, one);
        encoder.endEncoding();
        command_buffer.commit();
        Some(command_buffer)
    }

    fn pause() -> Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>> {
        std::thread::sleep(std::time::Duration::from_micros(500));
        None
    }

    fn run(self) {
        let mut previous: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>> = None;
        loop {
            let next = match Self::heat() {
                Heat::Quiet => Self::pause(),
                Heat::Busy => self.submit().or_else(Self::pause),
            };
            if let Some(previous) = previous.take() {
                previous.waitUntilCompleted();
            }
            previous = next;
        }
    }

    fn start(device: &Retained<ProtocolObject<dyn MTLDevice>>) {
        if let Some(keepalive) = Self::new(device) {
            let _ = std::thread::Builder::new()
                .name("metal-keepalive".into())
                .spawn(move || {
                    cubecl_common::device_handle::hurry_current_thread();
                    keepalive.run()
                });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_signaled_fault_allows_collection_but_fails_the_host_wait() {
        let device = crate::device::default_device().expect("a Metal device should be available");
        let shared = device
            .newSharedEvent()
            .expect("the device should create an event");
        let fault = Arc::new(Mutex::new(Some("batch failed".to_string())));
        let event = MetalEvent::new(shared, 1, fault);
        event.shared_event.setSignaledValue(event.value);

        MetalEventStreamSyncer::sync_host(event.clone()).unwrap();
        assert!(matches!(
            event.sync_host(),
            Err(ServerError::Generic { reason, .. }) if reason.contains("batch failed")
        ));
    }
}
