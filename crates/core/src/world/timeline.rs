use serde::Serialize;
use std::collections::BTreeMap;

pub(super) type Details = BTreeMap<&'static str, String>;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct TrackId {
    pub process: u32,
    pub thread: u32,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Microseconds(pub f64);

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

impl TraceEvent {
    fn naming(kind: &str, track: TrackId, name: &str) -> Self {
        Self {
            name: kind.to_string(),
            ph: "M",
            ts: 0.0,
            dur: 0.0,
            pid: track.process,
            tid: track.thread,
            args: BTreeMap::from([("name", name.to_string())]),
        }
    }

    pub(super) fn process(process: u32, name: &str) -> Self {
        Self::naming("process_name", TrackId { process, thread: 0 }, name)
    }

    pub(super) fn track(track: TrackId, name: &str) -> Self {
        Self::naming("thread_name", track, name)
    }

    pub(super) fn slice(
        track: TrackId,
        name: String,
        began: Microseconds,
        took: Microseconds,
        args: Details,
    ) -> Self {
        Self {
            name,
            ph: "X",
            ts: began.0,
            dur: took.0,
            pid: track.process,
            tid: track.thread,
            args,
        }
    }

    pub(super) fn instant(self) -> Self {
        Self { ph: "i", ..self }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Timeline {
    pub trace_events: Vec<TraceEvent>,
    pub display_time_unit: &'static str,
}

impl Timeline {
    pub(super) fn of(trace_events: Vec<TraceEvent>) -> Self {
        Self {
            trace_events,
            display_time_unit: "ms",
        }
    }
}
