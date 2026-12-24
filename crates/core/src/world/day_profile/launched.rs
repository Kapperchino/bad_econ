use super::{
    figures::{Milliseconds, plural},
    location::Location,
};
use bad_econ_compute::gpu::{
    ledger::Doing,
    tracing::{TimedPass, Trace},
};
use bad_econ_timing::{Run, Span, Spans, Tag, Work};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
};

const CROWD: u64 = 65_536;

const NAMED: usize = 3;

pub(super) fn systems(trace: &Trace, pass: TimedPass<'_>) -> String {
    let launched = |run: &Run| match &trace.entry(run.tag)?.doing {
        Doing::Launch { system, .. } => Some(system.as_str()),
        Doing::Scope { .. } | Doing::Transfer(_) => None,
    };
    let systems = pass
        .runs
        .iter()
        .filter_map(launched)
        .collect::<BTreeSet<_>>();
    let named = systems.iter().take(NAMED).copied().collect::<Vec<_>>();
    match (systems.len(), pass.runs.first().map(|run| run.work)) {
        (0, Some(Work::Write)) => "write".to_string(),
        (0, Some(Work::Copy) | None) => "copy".to_string(),
        (0, Some(Work::Launch { .. } | Work::Uncounted)) => "unnamed launch".to_string(),
        (count, _) if count > NAMED => {
            format!("{} and {} more", named.join(" + "), count - NAMED)
        }
        _ => named.join(" + "),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Spread {
    Crowded,
    Roomy,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Groups {
    #[default]
    Unseen,
    Counted(u64),
    Uncounted,
}

impl Groups {
    fn and(self, run: Run) -> Self {
        match (self, run.work) {
            (Self::Uncounted, _) | (_, Work::Uncounted) => Self::Uncounted,
            (Self::Unseen, Work::Launch { groups }) => Self::Counted(groups),
            (Self::Counted(counted), Work::Launch { groups }) => Self::Counted(counted + groups),
            (held, Work::Write | Work::Copy) => held,
        }
    }
}

#[derive(Clone, Debug, Default)]
struct Ran {
    groups: Groups,
    spans: Vec<Span>,
    alone: Vec<Span>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Launched {
    pub tag: Tag,
    pub system: String,
    pub place: Location,
    pub rows: Option<usize>,
    pub groups: Option<u64>,
    pub recorded: Span,
    pub ran: Spans,
    pub alone: Spans,
}

impl Launched {
    pub(super) fn all(trace: &Trace) -> Vec<Self> {
        let mut ran = trace
            .passes()
            .fold(BTreeMap::<Tag, Ran>::new(), |mut ran, pass| {
                let alone = pass.runs.iter().all(|run| run.tag == pass.runs[0].tag);
                pass.runs.iter().for_each(|&run| {
                    let held = ran.entry(run.tag).or_default();
                    held.groups = held.groups.and(run);
                    held.spans.push(pass.span);
                    held.alone.extend(alone.then_some(pass.span));
                });
                ran
            });
        trace
            .tagged()
            .filter_map(|(tag, entry)| match &entry.doing {
                Doing::Launch { system, rows } => {
                    let ran = ran.remove(&tag).unwrap_or_default();
                    Some(Self {
                        tag,
                        system: system.clone(),
                        place: Location::of(trace, tag),
                        rows: *rows,
                        groups: match ran.groups {
                            Groups::Counted(groups) => Some(groups),
                            Groups::Unseen | Groups::Uncounted => None,
                        },
                        recorded: entry.span,
                        ran: Spans::covering(ran.spans),
                        alone: Spans::covering(ran.alone),
                    })
                }
                Doing::Scope { .. } | Doing::Transfer(_) => None,
            })
            .collect()
    }

    pub fn spread(&self, cores: usize) -> Spread {
        let rows = self.rows.unwrap_or(0) as u64;
        match self.groups {
            Some(groups) if groups > 0 && groups < cores as u64 && rows / groups >= CROWD => {
                Spread::Crowded
            }
            _ => Spread::Roomy,
        }
    }

    pub(super) fn load(&self) -> String {
        let rows = self.rows.map(|rows| plural(rows as u64, "row"));
        let groups = self.groups.map(|groups| plural(groups, "thread group"));
        match (rows, groups) {
            (Some(rows), Some(groups)) => format!("{rows} in {groups}"),
            (Some(known), None) | (None, Some(known)) => known,
            (None, None) => "nothing counted".to_string(),
        }
    }
}

impl fmt::Display for Launched {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{:>9} ms  {}: {}, in {}",
            Milliseconds(self.ran.nanoseconds()),
            self.system,
            self.load(),
            self.place.clone().any_day(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn launched(rows: usize, groups: u64) -> Launched {
        Launched {
            tag: Tag::at(1),
            system: "muster_buyers".to_string(),
            place: Location::default(),
            rows: Some(rows),
            groups: Some(groups),
            recorded: Span::default(),
            ran: Spans::default(),
            alone: Spans::default(),
        }
    }

    #[test]
    fn many_rows_on_few_groups_are_crowded() {
        const CORES: usize = 20;
        assert_eq!(launched(1_000_000, 1).spread(CORES), Spread::Crowded);
        assert_eq!(launched(1_000_000, 640).spread(CORES), Spread::Roomy);
        assert_eq!(launched(1_000, 1).spread(CORES), Spread::Roomy);
        assert_eq!(launched(1_000_000, 0).spread(CORES), Spread::Roomy);
        assert_eq!(
            launched(1_000_000, 1).load(),
            "1,000,000 rows in 1 thread group"
        );
    }
}
