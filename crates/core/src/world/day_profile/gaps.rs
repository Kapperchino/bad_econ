use super::{figures::Milliseconds, launched::systems, location::Location};
use bad_econ_compute::gpu::{
    ledger::{Doing, Entry, Transfer},
    tracing::Trace,
};
use bad_econ_timing::{Span, Spans};
use std::{cmp::Reverse, fmt};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Cause {
    Compiling,
    Reading,
    Writing,
    Launching,
    Computing,
}

impl Cause {
    pub const ALL: [Self; 5] = [
        Self::Compiling,
        Self::Reading,
        Self::Writing,
        Self::Launching,
        Self::Computing,
    ];

    fn of(entry: &Entry) -> Option<Self> {
        match entry.doing {
            Doing::Launch { .. } => Some(Self::Launching),
            Doing::Transfer(Transfer::Read { .. } | Transfer::Sync) => Some(Self::Reading),
            Doing::Transfer(Transfer::Write { .. }) => Some(Self::Writing),
            Doing::Scope { .. } => None,
        }
    }
}

impl fmt::Display for Cause {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.pad(match self {
            Self::Compiling => "compiling shaders",
            Self::Reading => "reading results back",
            Self::Writing => "writing to the GPU",
            Self::Launching => "recording launches",
            Self::Computing => "other CPU code",
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Blame {
    pub cause: Cause,
    pub nanoseconds: i64,
}

pub(super) struct Activity {
    spans: Vec<Spans>,
}

impl Activity {
    pub fn of(trace: &Trace) -> Self {
        let compiling = trace.traced.compilations.iter().map(|made| made.span);
        let doing = |cause: Cause| {
            trace
                .tagged()
                .filter(move |(_, entry)| Cause::of(entry) == Some(cause))
                .map(|(_, entry)| entry.span)
        };
        let claimed = Cause::ALL.map(|cause| match cause {
            Cause::Compiling => Spans::covering(compiling.clone()),
            _ => Spans::covering(doing(cause)),
        });
        let spans = (0..claimed.len()).map(|cause| {
            let before = claimed[..cause].iter().flat_map(Spans::iter);
            claimed[cause].without(&Spans::covering(before))
        });
        Self {
            spans: spans.collect(),
        }
    }

    pub fn spent(&self, cause: Cause) -> &Spans {
        &self.spans[cause as usize]
    }

    fn blames(&self, gap: Span) -> Vec<Blame> {
        let known = Cause::ALL.map(|cause| Blame {
            cause,
            nanoseconds: self.spent(cause).overlap(gap),
        });
        let explained = known.iter().map(|blame| blame.nanoseconds).sum::<i64>();
        let mut blames = known
            .into_iter()
            .map(|blame| match blame.cause {
                Cause::Computing => Blame {
                    nanoseconds: gap.nanoseconds() - explained,
                    ..blame
                },
                _ => blame,
            })
            .filter(|blame| blame.nanoseconds > 0)
            .collect::<Vec<_>>();
        blames.sort_by_key(|blame| Reverse(blame.nanoseconds));
        blames
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gap {
    pub span: Span,
    pub blames: Vec<Blame>,
    pub place: Location,
    pub before: Option<String>,
}

impl Gap {
    pub(super) fn all(trace: &Trace, idle: &Spans, activity: &Activity) -> Vec<Self> {
        idle.iter()
            .map(|span| Self {
                span,
                blames: activity.blames(span),
                place: innermost(trace, span),
                before: next(trace, span),
            })
            .collect()
    }

    pub(super) fn cause(&self) -> Cause {
        self.blames
            .first()
            .map_or(Cause::Computing, |blame| blame.cause)
    }

    pub(super) fn reasons(&self) -> String {
        self.blames
            .iter()
            .map(|blame| format!("{} {} ms", blame.cause, Milliseconds(blame.nanoseconds)))
            .collect::<Vec<_>>()
            .join(", ")
    }

    pub(super) fn until(&self) -> String {
        match &self.before {
            Some(system) => format!("before {system}"),
            None => "until the end".to_string(),
        }
    }
}

fn innermost(trace: &Trace, gap: Span) -> Location {
    trace
        .tagged()
        .filter(|(_, entry)| matches!(entry.doing, Doing::Scope { .. }))
        .filter(|(_, entry)| 2 * entry.span.overlap(gap) >= gap.nanoseconds())
        .min_by_key(|(_, entry)| entry.span.nanoseconds())
        .map_or_else(Location::default, |(tag, _)| {
            Location::of(trace, tag).any_day()
        })
}

fn next(trace: &Trace, gap: Span) -> Option<String> {
    trace
        .passes()
        .filter(|pass| pass.span.began >= gap.ended)
        .min_by_key(|pass| pass.span.began)
        .map(|pass| systems(trace, pass))
}
