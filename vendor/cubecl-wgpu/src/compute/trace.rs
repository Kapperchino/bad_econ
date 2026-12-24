//! What the timing log hears about a submission: when each of its passes ran on
//! the GPU, and how many workgroups each launch took.
//!
//! The timestamps are resolved in a submission of their own, once the one that
//! took them has run. Metal needs that, and every other backend allows it.

use super::{graph::ReplayDispatch, timings::TimestampQuerySetBudget};
use bad_econ_timing::{Clock, Detail, DeviceSpan, Log, Moment, Plan, Ran, Tag};
use cubecl_environment::sync::Mutex;
use std::sync::Arc;
use wgpu::{
    Buffer, BufferUsages, CommandEncoder, ComputePassTimestampWrites, Device, Features, MapMode,
    QUERY_SIZE, QuerySet, QuerySetDescriptor, QueryType, Queue,
};

const COUNT_BYTES: u64 = size_of::<[u32; 3]>() as u64;
const TIMES_BYTES: u64 = 2 * Plan::PASSES as u64 * QUERY_SIZE as u64;
const COUNTS_BYTES: u64 = Plan::COUNTS as u64 * COUNT_BYTES;

/// Where one submission's timestamps and workgroup counts land. The host reads
/// both from `results`, the timestamps first.
#[derive(Debug)]
struct Sheet {
    /// `None` when the device takes no timestamps, or has no room for more.
    queries: Option<QuerySet>,
    counts: Buffer,
    resolved: Buffer,
    results: Buffer,
}

/// A stream's sheets, each used again once its submission has been read.
#[derive(Debug)]
pub(crate) struct Sheets {
    device: Device,
    queue: Queue,
    budget: Arc<TimestampQuerySetBudget>,
    idle: Mutex<Vec<Sheet>>,
}

impl Sheets {
    pub(crate) fn new(device: Device, queue: Queue, budget: Arc<TimestampQuerySetBudget>) -> Self {
        Self {
            device,
            queue,
            budget,
            idle: Mutex::new(Vec::new()),
        }
    }

    fn take(&self) -> Sheet {
        let idle = self.idle.lock().pop();
        idle.unwrap_or_else(|| {
            let buffer = |size, usage| {
                self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("CubeCL timing log"),
                    size,
                    usage,
                    mapped_at_creation: false,
                })
            };
            Sheet {
                queries: self.queries(),
                counts: buffer(COUNTS_BYTES, BufferUsages::COPY_SRC | BufferUsages::COPY_DST),
                resolved: buffer(
                    TIMES_BYTES,
                    BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_SRC,
                ),
                results: buffer(
                    TIMES_BYTES + COUNTS_BYTES,
                    BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                ),
            }
        })
    }

    fn queries(&self) -> Option<QuerySet> {
        let supported = self.device.features().contains(Features::TIMESTAMP_QUERY);
        (supported && self.budget.try_acquire()).then(|| {
            self.device.create_query_set(&QuerySetDescriptor {
                label: Some("CubeCL timing log"),
                ty: QueryType::Timestamp,
                count: 2 * Plan::PASSES as u32,
            })
        })
    }
}

impl Drop for Sheets {
    fn drop(&mut self) {
        let timed = self
            .idle
            .lock()
            .iter()
            .filter(|sheet| sheet.queries.is_some())
            .count();
        self.budget.release(timed as u32);
    }
}

/// The record of one submission, open while the timing log listens.
pub(crate) struct Trace {
    plan: Plan,
    sheet: Sheet,
    sheets: Arc<Sheets>,
}

impl core::fmt::Debug for Trace {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Trace")
            .field("sheet", &self.sheet)
            .finish_non_exhaustive()
    }
}

impl Trace {
    pub(crate) fn open(sheets: &Arc<Sheets>) -> Option<Self> {
        let log = Log::current()?;
        let sheet = sheets.take();
        let detail = match sheet.queries {
            Some(_) => Detail::Passes,
            None => Detail::Whole,
        };
        Some(Self {
            plan: Plan::open(&log, detail),
            sheet,
            sheets: sheets.clone(),
        })
    }

    /// Opens the record of a pass that will run `launches`, and says where the
    /// pass writes down when it began and ended.
    pub(crate) fn pass<'a>(
        &mut self,
        encoder: &mut CommandEncoder,
        launches: impl Iterator<Item = (Tag, &'a ReplayDispatch)>,
    ) -> Option<ComputePassTimestampWrites<'_>> {
        let pass = self.plan.pass();
        launches.for_each(|(tag, count)| self.launch(encoder, tag, count));
        let (pass, query_set) = (pass? as u32, self.sheet.queries.as_ref()?);
        Some(ComputePassTimestampWrites {
            query_set,
            beginning_of_pass_write_index: Some(2 * pass),
            end_of_pass_write_index: Some(2 * pass + 1),
        })
    }

    /// Notes a launch of the pass opened last. The GPU writes some counts
    /// itself, and `encoder` copies those before the pass runs, since a later
    /// launch may write over them.
    fn launch(&mut self, encoder: &mut CommandEncoder, tag: Tag, count: &ReplayDispatch) {
        match count {
            ReplayDispatch::Static(x, y, z) => self.plan.launch(tag, [*x, *y, *z]),
            ReplayDispatch::Dynamic(grid) => {
                if let Some(slot) = self.plan.counted_launch(tag) {
                    encoder.copy_buffer_to_buffer(
                        &grid.buffer,
                        grid.offset,
                        &self.sheet.counts,
                        slot as u64 * COUNT_BYTES,
                        Some(COUNT_BYTES),
                    );
                }
            }
        }
    }

    /// Reports the submission just made, once it has run. `polling` keeps the
    /// device polled until then.
    pub(crate) fn submitted(self, committed: Moment, polling: Arc<()>) {
        let queue = self.sheets.queue.clone();
        queue.on_submitted_work_done(move || {
            let finished = Moment::now();
            self.read(committed, finished, polling);
        });
    }

    fn read(self, committed: Moment, finished: Moment, polling: Arc<()>) {
        let Self {
            plan,
            sheet,
            sheets,
        } = self;
        let mut encoder = sheets
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("CubeCL timing log"),
            });
        let times = 2 * plan.passes() as u32;
        if let Some(queries) = sheet.queries.as_ref().filter(|_| times > 0) {
            encoder.resolve_query_set(queries, 0..times, &sheet.resolved, 0);
        }
        let mut copy = |source, at, size| {
            encoder.copy_buffer_to_buffer(source, 0, &sheet.results, at, Some(size));
        };
        copy(&sheet.resolved, 0, TIMES_BYTES);
        copy(&sheet.counts, TIMES_BYTES, COUNTS_BYTES);
        sheets.queue.submit([encoder.finish()]);
        let results = sheet.results.clone();
        results.map_async(MapMode::Read, .., move |mapped| {
            let _polling = polling;
            if mapped.is_err() {
                return;
            }
            settle(plan, &sheet, &sheets, committed, finished);
            sheet.results.unmap();
            sheets.idle.lock().push(sheet);
        });
    }
}

fn settle(plan: Plan, sheet: &Sheet, sheets: &Sheets, committed: Moment, finished: Moment) {
    let Ok(results) = sheet.results.get_mapped_range(..) else {
        return;
    };
    let (times, counts) = results.split_at(TIMES_BYTES as usize);
    let period = f64::from(sheets.queue.get_timestamp_period());
    let nanoseconds = |ticks: u64| (ticks as f64 * period) as i64;
    let (clock, spans) = match sheet.queries {
        Some(_) => {
            let spans = bytemuck::pod_collect_to_vec::<u8, [u64; 2]>(times);
            let span = |[began, ended]: [u64; 2]| {
                (began != 0 && began <= ended).then_some(DeviceSpan {
                    began: nanoseconds(began),
                    ended: nanoseconds(ended),
                })
            };
            let spans = spans.into_iter().take(plan.passes()).map(span);
            (Clock::Device, spans.collect())
        }
        None => {
            let whole = DeviceSpan {
                began: committed.nanoseconds(),
                ended: finished.nanoseconds(),
            };
            (Clock::Host, vec![Some(whole)])
        }
    };
    let counts = bytemuck::pod_collect_to_vec::<u8, [u32; 3]>(counts);
    let counted = plan.counted();
    plan.settle(Ran {
        committed,
        finished,
        clock,
        spans: &spans,
        counts: &counts[..counted],
    });
}
