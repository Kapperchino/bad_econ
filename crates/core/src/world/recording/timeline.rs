use super::{Entry, Event, Recording};
use serde::Serialize;
use std::{collections::BTreeMap, time::Duration};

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
            | Event::Failed { .. }
            | Event::Lost { .. }
            | Event::Rewound => Self::Findings,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct TraceEvent {
    pub name: String,
    pub ph: &'static str,
    pub ts: f64,
    pub dur: f64,
    pub pid: u32,
    pub tid: u32,
    pub args: BTreeMap<&'static str, String>,
}

fn microseconds(time: Duration) -> f64 {
    time.as_secs_f64() * 1e6
}

impl TraceEvent {
    fn labelling(track: Track) -> Self {
        Self {
            name: "thread_name".to_string(),
            ph: "M",
            ts: 0.0,
            dur: 0.0,
            pid: PROCESS,
            tid: track as u32,
            args: BTreeMap::from([("name", track.name().to_string())]),
        }
    }

    fn spanning(
        entry: &Entry,
        name: String,
        track: Track,
        began: Duration,
        took: Duration,
    ) -> Self {
        Self {
            name,
            ph: match track {
                Track::Findings => "i",
                _ => "X",
            },
            ts: microseconds(began),
            dur: microseconds(took),
            pid: PROCESS,
            tid: track as u32,
            args: [("phase", &entry.phase), ("stage", &entry.stage)]
                .into_iter()
                .filter_map(|(place, name)| Some((place, name.clone()?)))
                .chain([("day", entry.day.to_string())])
                .collect(),
        }
    }

    fn of(entry: &Entry) -> Self {
        let name = match &entry.event {
            Event::Phase { name } | Event::Stage { name } => name.clone(),
            Event::Launch { by, .. } => by.to_string(),
            event => event.to_string(),
        };
        let track = Track::of(&entry.event);
        Self::spanning(entry, name, track, entry.began, entry.took)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Timeline {
    pub trace_events: Vec<TraceEvent>,
    pub display_time_unit: &'static str,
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
            Some(TraceEvent::spanning(entry, name, Track::Gpu, began, device))
        });
        Timeline {
            trace_events: Track::ALL
                .into_iter()
                .map(TraceEvent::labelling)
                .chain(self.entries.iter().map(TraceEvent::of))
                .chain(on_gpu)
                .collect(),
            display_time_unit: "ms",
        }
    }
}
