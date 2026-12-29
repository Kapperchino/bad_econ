use super::{
    DayProfile,
    compiled::Compiled,
    figures::plural,
    gaps::Gap,
    launched::{Launched, Spread, systems},
    location::Location,
};
use crate::world::timeline::{Details, Microseconds, Timeline, TraceEvent, TrackId};
use bad_econ_compute::gpu::{
    ledger::{Doing, Entry, Scope, Transfer},
    tracing::{TimedPass, Trace},
};
use bad_econ_timing::{Moment, Span, Tag};
use std::collections::{BTreeMap, BTreeSet};

const LANES: u32 = 100;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Process {
    Cpu = 1,
    Gpu,
}

impl Process {
    const ALL: [Self; 2] = [Self::Cpu, Self::Gpu];

    fn name(self) -> &'static str {
        match self {
            Self::Cpu => "CPU",
            Self::Gpu => "GPU",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Track {
    Places = 1,
    Calls,
    Compiling,
    Phases,
    Markets,
    Rounds,
    Passes,
    Idle,
    Queue,
}

impl Track {
    fn process(self) -> Process {
        match self {
            Self::Places | Self::Calls | Self::Compiling | Self::Queue => Process::Cpu,
            Self::Phases | Self::Markets | Self::Rounds | Self::Passes | Self::Idle => Process::Gpu,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Places => "day, phase, market and round",
            Self::Calls => "launches, reads and writes",
            Self::Compiling => "compiling shaders",
            Self::Phases => "phase",
            Self::Markets => "market",
            Self::Rounds => "round",
            Self::Passes => "running",
            Self::Idle => "idle",
            Self::Queue => "queue submissions and barriers",
        }
    }

    fn at(self, lane: usize) -> TrackId {
        TrackId {
            process: self.process() as u32,
            thread: self as u32 * LANES + lane as u32,
        }
    }

    fn of(scope: Scope) -> Option<Self> {
        match scope {
            Scope::Phase => Some(Self::Phases),
            Scope::Market => Some(Self::Markets),
            Scope::Round => Some(Self::Rounds),
            Scope::Day | Scope::Stage | Scope::Step => None,
        }
    }
}

struct Slice {
    track: Track,
    name: String,
    span: Span,
    details: Details,
}

struct Placed {
    at: TrackId,
    slice: Slice,
}

fn details(place: &Location) -> Details {
    let named = |scope, title| Some((title, place.named(scope)?.to_string()));
    [
        named(Scope::Day, "day"),
        named(Scope::Phase, "phase"),
        named(Scope::Stage, "stage"),
        named(Scope::Market, "market"),
        named(Scope::Round, "round"),
        named(Scope::Step, "step"),
    ]
    .into_iter()
    .flatten()
    .collect()
}

fn transfer(transfer: Transfer) -> String {
    match transfer {
        Transfer::Read { bytes } => format!("read {}", plural(bytes, "byte")),
        Transfer::Write { bytes } => format!("write {}", plural(bytes, "byte")),
        Transfer::Sync => "wait for the GPU".to_string(),
    }
}

fn settled(mut slices: Vec<Slice>) -> Vec<Placed> {
    slices.sort_by_key(|slice| (slice.track, slice.span.began));
    let mut lanes = BTreeMap::<Track, Vec<Moment>>::new();
    slices
        .into_iter()
        .map(|slice| {
            let lane = match slice.track {
                Track::Places | Track::Calls => 0,
                track => {
                    let ends = lanes.entry(track).or_default();
                    let free = ends.iter().position(|&ended| ended <= slice.span.began);
                    let lane = free.unwrap_or(ends.len());
                    match ends.get_mut(lane) {
                        Some(ended) => *ended = slice.span.ended,
                        None => ends.push(slice.span.ended),
                    }
                    lane
                }
            };
            Placed {
                at: slice.track.at(lane),
                slice,
            }
        })
        .collect()
}

impl Slice {
    fn called(profile: &DayProfile, tag: Tag, entry: &Entry) -> Self {
        let place = Location::of(&profile.trace, tag);
        let (track, name) = match &entry.doing {
            Doing::Scope { name, .. } => (Track::Places, name.clone()),
            Doing::Launch { system, .. } => (Track::Calls, system.clone()),
            Doing::Transfer(moved) => (Track::Calls, transfer(*moved)),
        };
        Self {
            track,
            name,
            span: entry.span,
            details: details(&place),
        }
    }

    fn compiling(made: &Compiled) -> Self {
        let kernel = [("kernel", made.kernel.clone())];
        Self {
            track: Track::Compiling,
            name: made.name(),
            span: made.span,
            details: details(&made.place).into_iter().chain(kernel).collect(),
        }
    }

    fn running(trace: &Trace, pass: TimedPass<'_>, launched: &BTreeMap<Tag, &Launched>) -> Self {
        let tags = pass.runs.iter().map(|run| run.tag).collect::<BTreeSet<_>>();
        let launches = || tags.iter().filter_map(|tag| launched.get(tag).copied());
        let place = tags.iter().map(|&tag| Location::of(trace, tag)).max();
        let loads = launches().map(|launch| format!("{}: {}", launch.system, launch.load()));
        let crowded = launches()
            .filter(|launch| launch.spread(trace.cores) == Spread::Crowded)
            .map(|launch| ("crowded", format!("{}: {}", launch.system, launch.load())));
        let launches = [("launches", loads.collect::<Vec<_>>().join("; "))];
        Self {
            track: Track::Passes,
            name: systems(trace, pass),
            span: pass.span,
            details: place
                .as_ref()
                .map(details)
                .into_iter()
                .flatten()
                .chain(launches)
                .chain(crowded)
                .collect(),
        }
    }

    fn idle(gap: &Gap) -> Self {
        let causes = [("causes", gap.reasons()), ("until", gap.until())];
        Self {
            track: Track::Idle,
            name: gap.cause().to_string(),
            span: gap.span,
            details: details(&gap.place).into_iter().chain(causes).collect(),
        }
    }
}

fn covered(profile: &DayProfile) -> Vec<Slice> {
    let spans = profile
        .launched
        .iter()
        .fold(BTreeMap::<Tag, Span>::new(), |mut spans, launch| {
            let ran = launch.ran.iter().reduce(Span::joined);
            let around = |tag: &Tag| profile.trace.entry(*tag).map(|entry| entry.within);
            std::iter::successors(Some(launch.tag), around)
                .zip(std::iter::repeat(ran))
                .filter_map(|(tag, ran)| Some((tag, ran?)))
                .for_each(|(tag, ran)| {
                    spans
                        .entry(tag)
                        .and_modify(|span| *span = span.joined(ran))
                        .or_insert(ran);
                });
            spans
        });
    spans
        .into_iter()
        .filter_map(|(tag, span)| match &profile.trace.entry(tag)?.doing {
            Doing::Scope { scope, name } => Some(Slice {
                track: Track::of(*scope)?,
                name: name.clone(),
                span,
                details: details(&Location::of(&profile.trace, tag)),
            }),
            Doing::Launch { .. } | Doing::Transfer(_) => None,
        })
        .collect()
}

pub(super) fn timeline(profile: &DayProfile) -> Timeline {
    let launched = profile
        .launched
        .iter()
        .map(|launch| (launch.tag, launch))
        .collect::<BTreeMap<_, _>>();
    let calls = profile
        .trace
        .tagged()
        .map(|(tag, entry)| Slice::called(profile, tag, entry));
    let running = profile
        .trace
        .passes()
        .map(|pass| Slice::running(&profile.trace, pass, &launched));
    let queue = profile.trace.traced.queue.iter().map(|call| Slice {
        track: Track::Queue,
        name: call.operation.name().to_string(),
        span: call.span,
        details: details(&Location::of(&profile.trace, call.tag)),
    });
    let slices = calls
        .chain(queue)
        .chain(profile.compiled.iter().map(Slice::compiling))
        .chain(covered(profile))
        .chain(running)
        .chain(profile.gaps.iter().map(Slice::idle))
        .collect();
    let placed = settled(slices);
    let tracks = placed
        .iter()
        .map(|placed| (placed.at, placed.slice.track.name()))
        .collect::<BTreeMap<_, _>>();
    let start = profile.whole.began.nanoseconds();
    let microseconds = |nanoseconds: i64| Microseconds(nanoseconds as f64 / 1e3);
    Timeline::of(
        Process::ALL
            .into_iter()
            .map(|process| TraceEvent::process(process as u32, process.name()))
            .chain(
                tracks
                    .into_iter()
                    .map(|(at, name)| TraceEvent::track(at, name)),
            )
            .chain(placed.into_iter().map(|Placed { at, slice }| {
                TraceEvent::slice(
                    at,
                    slice.name,
                    microseconds(slice.span.began.nanoseconds() - start),
                    microseconds(slice.span.nanoseconds()),
                    slice.details,
                )
            }))
            .collect(),
    )
}
