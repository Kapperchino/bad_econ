use super::{DayProfile, Location};
use bad_econ_compute::{
    Device,
    gpu::ledger::{Doing, Transfer},
};
use bad_econ_timing::{Clock, QueueOperation, Span, Spans, Tag, Work};
use serde::Serialize;

#[derive(Serialize)]
pub struct SubmissionReport {
    incremental: Vec<super::super::incremental::Decision>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    lanes: Vec<Lanes>,
    #[serde(skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    compiler_counts: std::collections::BTreeMap<&'static str, usize>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    sources: Vec<bad_econ_compute::system::RuleSource>,
    device: String,
    backend: String,
    workgroup: u32,
    claim_peak: Option<super::super::audit::ClaimPeak>,
    subgroup_min: u32,
    subgroup_max: u32,
    elapsed_ns: i64,
    busy_ns: i64,
    idle_ns: i64,
    clock_uncertainty_ns: u64,
    lost_batches: usize,
    host_timed_batches: usize,
    submissions: usize,
    submit_host_ns: i64,
    barriers: usize,
    barrier_host_ns: i64,
    flushes: usize,
    flush_host_ns: i64,
    uploads: Transfers,
    readbacks: Transfers,
    synchronizations: Transfers,
    calls: Vec<Call>,
    batches: Vec<Submission>,
    places: Vec<Place>,
    systems: Vec<System>,
}

#[derive(Serialize)]
struct Lanes {
    tag: usize,
    system: String,
    location: String,
    shader: String,
    width: usize,
    line: usize,
    lines: usize,
    kind: &'static str,
    logs: usize,
    active: u64,
    visits: u64,
    reached: Option<u64>,
    first: Option<u64>,
    second: Option<u64>,
    divisions: usize,
    statements: usize,
}

#[derive(Serialize, Default)]
struct Transfers {
    count: usize,
    bytes: u64,
    host_ns: i64,
}

impl Transfers {
    fn add(&mut self, bytes: u64, span: Span) {
        self.count += 1;
        self.bytes += bytes;
        self.host_ns += span.nanoseconds();
    }
}

#[derive(Serialize)]
struct Call {
    operation: &'static str,
    location: String,
    offset_ns: i64,
    host_ns: i64,
    bytes: Option<u64>,
}

#[derive(Serialize)]
struct Submission {
    submitted_ns: i64,
    completion_observed_ns: i64,
    clock: &'static str,
    busy_ns: i64,
    passes: Vec<Pass>,
}

#[derive(Serialize)]
struct Pass {
    offset_ns: i64,
    duration_ns: i64,
    launches: Vec<Launch>,
}

#[derive(Serialize)]
struct Launch {
    system: String,
    location: String,
    groups: Option<u64>,
}

#[derive(Serialize)]
struct Place {
    location: String,
    visits: usize,
    launches: usize,
    host_ns: i64,
    busy_ns: i64,
    idle_ns: i64,
}

#[derive(Serialize)]
struct System {
    name: String,
    launches: usize,
    busy_ns: i64,
    exclusive_ns: i64,
    groups: Option<u64>,
    rows: Option<u64>,
}

impl SubmissionReport {
    pub(super) fn of(profile: &DayProfile, device: &Device) -> Self {
        let trace = &profile.trace;
        let traced = &trace.traced;
        let zero = profile.whole.began.nanoseconds();
        let location = |tag: Tag| Location::of(trace, tag).to_string();
        let mut uploads = Transfers::default();
        let mut readbacks = Transfers::default();
        let mut synchronizations = Transfers::default();
        let mut calls = traced
            .queue
            .iter()
            .map(|call| Call {
                operation: call.operation.name(),
                location: location(call.tag),
                offset_ns: call.span.began.nanoseconds() - zero,
                host_ns: call.span.nanoseconds(),
                bytes: None,
            })
            .collect::<Vec<_>>();
        for (tag, entry) in trace.tagged() {
            if let Doing::Transfer(transfer) = entry.doing {
                let (operation, bytes) = match transfer {
                    Transfer::Read { bytes } => {
                        readbacks.add(bytes, entry.span);
                        ("read", Some(bytes))
                    }
                    Transfer::Write { bytes } => {
                        uploads.add(bytes, entry.span);
                        ("write", Some(bytes))
                    }
                    Transfer::Sync => {
                        synchronizations.add(0, entry.span);
                        ("sync", None)
                    }
                };
                calls.push(Call {
                    operation,
                    bytes,
                    location: location(tag),
                    offset_ns: entry.span.began.nanoseconds() - zero,
                    host_ns: entry.span.nanoseconds(),
                });
            }
        }
        calls.sort_by_key(|call| call.offset_ns);
        let batches = traced
            .batches
            .iter()
            .map(|batch| {
                let span = |pass: &bad_econ_timing::Pass| pass.span.on_host(trace.clock.ahead());
                let busy = Spans::covering(batch.passes.iter().map(span));
                let passes = batch
                    .passes
                    .iter()
                    .map(|pass| {
                        let launches = pass
                            .runs
                            .iter()
                            .map(|run| {
                                let system = match trace.entry(run.tag).map(|entry| &entry.doing) {
                                    Some(Doing::Launch { system, .. }) => system.clone(),
                                    _ => match run.work {
                                        Work::Write => "write",
                                        Work::Copy => "copy",
                                        _ => "unnamed launch",
                                    }
                                    .to_string(),
                                };
                                Launch {
                                    system,
                                    location: location(run.tag),
                                    groups: match run.work {
                                        Work::Launch { groups } => Some(groups),
                                        _ => None,
                                    },
                                }
                            })
                            .collect();
                        Pass {
                            offset_ns: span(pass).began.nanoseconds() - zero,
                            duration_ns: span(pass).nanoseconds(),
                            launches,
                        }
                    })
                    .collect();
                Submission {
                    submitted_ns: batch.committed.nanoseconds() - zero,
                    completion_observed_ns: batch.finished.nanoseconds() - zero,
                    clock: match batch.clock {
                        Clock::Device => "device",
                        Clock::Host => "host_estimate",
                    },
                    busy_ns: busy.nanoseconds(),
                    passes,
                }
            })
            .collect();
        let calls_for = |operation| {
            traced
                .queue
                .iter()
                .filter(move |call| call.operation == operation)
        };
        let host_ns = |operation| {
            calls_for(operation)
                .map(|call| call.span.nanoseconds())
                .sum()
        };
        Self {
            lanes: traced
                .lanes
                .iter()
                .filter_map(|record| {
                    let Doing::Launch { system, .. } = &trace.entry(record.tag)?.doing else {
                        None?
                    };
                    Some(Lanes {
                        tag: record.tag.index(),
                        system: system.clone(),
                        location: location(record.tag),
                        shader: record.shader.to_string(),
                        width: record.width,
                        line: record.line,
                        lines: record.lines,
                        kind: record.kind,
                        logs: record.logs,
                        active: record.active,
                        visits: record.visits,
                        reached: record.reached,
                        first: record.first,
                        second: record.second,
                        divisions: record.divisions,
                        statements: record.statements,
                    })
                })
                .collect(),
            incremental: profile.incremental.clone(),
            compiler_counts: bad_econ_compute::system::RuleSource::compiler_counts(),
            sources: profile.sources.clone(),
            device: device.name.clone(),
            backend: format!("{:?}", device.capabilities.backend),
            workgroup: device.workgroup(),
            claim_peak: profile.claims.clone(),
            subgroup_min: device.capabilities.planes.min,
            subgroup_max: device.capabilities.planes.max,
            elapsed_ns: profile.whole.nanoseconds(),
            busy_ns: profile.busy.nanoseconds(),
            idle_ns: profile.idle(),
            clock_uncertainty_ns: trace.clock.doubt(),
            lost_batches: traced.lost,
            host_timed_batches: traced
                .batches
                .iter()
                .filter(|b| b.clock == Clock::Host)
                .count(),
            submissions: calls_for(QueueOperation::Submit).count(),
            submit_host_ns: host_ns(QueueOperation::Submit),
            barriers: calls_for(QueueOperation::Barrier).count(),
            barrier_host_ns: host_ns(QueueOperation::Barrier),
            flushes: calls_for(QueueOperation::Flush).count(),
            flush_host_ns: host_ns(QueueOperation::Flush),
            uploads,
            readbacks,
            synchronizations,
            calls,
            batches,
            places: profile
                .places
                .iter()
                .map(|place| Place {
                    location: place.place.to_string(),
                    visits: place.visits,
                    launches: place.launches,
                    host_ns: place.host,
                    busy_ns: place.busy,
                    idle_ns: place.idle,
                })
                .collect(),
            systems: profile
                .systems
                .iter()
                .map(|system| System {
                    name: system.system.clone(),
                    launches: system.launches,
                    busy_ns: system.busy,
                    exclusive_ns: system.alone,
                    groups: system.groups,
                    rows: system.rows,
                })
                .collect(),
        }
    }
}
