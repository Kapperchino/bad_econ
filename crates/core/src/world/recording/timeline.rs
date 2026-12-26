use super::{Entry, Event, Recording};
use crate::world::timeline::{Microseconds, Timeline, TraceEvent, TrackId};
use std::time::Duration;

const PROCESS: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Track {
    Phases = 1,
    Stages,
    Launches,
    Transfers,
    Gpu,
    Findings,
}

impl Track {
    const ALL: [Self; 6] = [
        Self::Phases,
        Self::Stages,
        Self::Launches,
        Self::Transfers,
        Self::Gpu,
        Self::Findings,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::Phases => "phases",
            Self::Stages => "stages",
            Self::Launches => "launches",
            Self::Transfers => "transfers",
            Self::Gpu => "GPU",
            Self::Findings => "findings",
        }
    }

    const fn id(self) -> TrackId {
        TrackId {
            process: PROCESS,
            thread: self as u32,
        }
    }

    fn of(event: &Event) -> Self {
        match event {
            Event::Phase { .. } => Self::Phases,
            Event::Stage { .. } => Self::Stages,
            Event::Launch { .. } => Self::Launches,
            Event::Read { .. } | Event::Write { .. } | Event::Sync => Self::Transfers,
            Event::Raised { .. }
            | Event::Changed { .. }
            | Event::Wrote { .. }
            | Event::Unbalanced { .. }
            | Event::Tallied { .. }
            | Event::Failed { .. }
            | Event::Lost { .. }
            | Event::Rewound => Self::Findings,
        }
    }
}

fn microseconds(time: Duration) -> Microseconds {
    Microseconds(time.as_secs_f64() * 1e6)
}

fn spanning(
    entry: &Entry,
    name: String,
    track: Track,
    began: Duration,
    took: Duration,
) -> TraceEvent {
    let args = [("phase", &entry.phase), ("stage", &entry.stage)]
        .into_iter()
        .filter_map(|(place, name)| Some((place, name.clone()?)))
        .chain([("day", entry.day.to_string())])
        .collect();
    let slice = TraceEvent::slice(
        track.id(),
        name,
        microseconds(began),
        microseconds(took),
        args,
    );
    match track {
        Track::Findings => slice.instant(),
        _ => slice,
    }
}

fn traced(entry: &Entry) -> TraceEvent {
    let name = match &entry.event {
        Event::Phase { name } | Event::Stage { name } => name.clone(),
        Event::Launch { by, .. } => by.to_string(),
        event => event.to_string(),
    };
    let track = Track::of(&entry.event);
    spanning(entry, name, track, entry.began, entry.took)
}

impl Recording {
    pub fn timeline(&self) -> Timeline {
        let on_gpu = self.entries.iter().filter_map(|entry| match &entry.event {
            Event::Launch {
                by,
                device: Some(device),
                ..
            } => Some((entry, by, *device)),
            _ => None,
        });
        let on_gpu = on_gpu.scan(Duration::ZERO, |free, (entry, by, device)| {
            let began = entry.began.max(*free);
            *free = began + device;
            let name = by.to_string();
            Some(spanning(entry, name, Track::Gpu, began, device))
        });
        Timeline::of(
            Track::ALL
                .into_iter()
                .map(|track| TraceEvent::track(track.id(), track.name()))
                .chain(self.entries.iter().map(traced))
                .chain(on_gpu)
                .collect(),
        )
    }
}
