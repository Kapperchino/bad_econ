use super::{
    figures::{Count, Milliseconds},
    launched::Launched,
    location::Location,
};
use bad_econ_compute::gpu::{ledger::Doing, tracing::Trace};
use bad_econ_timing::{Span, Spans};
use std::{cmp::Reverse, collections::BTreeMap, fmt};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocationCost {
    pub place: Location,
    pub visits: usize,
    pub launches: usize,
    pub busy: i64,
    pub idle: i64,
    pub host: i64,
}

impl LocationCost {
    pub(super) fn all(trace: &Trace, launched: &[Launched], idle: &Spans) -> Vec<Self> {
        let ran = launched.iter().fold(
            BTreeMap::<Location, Vec<&Launched>>::new(),
            |mut ran, launch| {
                launch
                    .place
                    .clone()
                    .any_day()
                    .enclosing()
                    .for_each(|place| {
                        ran.entry(place).or_default().push(launch);
                    });
                ran
            },
        );
        let mut order = Vec::new();
        let visits = trace
            .tagged()
            .filter(|(_, entry)| matches!(entry.doing, Doing::Scope { .. }))
            .fold(
                BTreeMap::<Location, Vec<Span>>::new(),
                |mut visits, (tag, entry)| {
                    let place = Location::of(trace, tag).any_day();
                    let spans = visits.entry(place.clone()).or_default();
                    order.extend(spans.is_empty().then_some(place));
                    spans.push(entry.span);
                    visits
                },
            );
        order
            .into_iter()
            .filter(|place| !place.labels().is_empty())
            .map(|place| {
                let spans = &visits[&place];
                let launches = ran.get(&place).map_or(&[][..], Vec::as_slice);
                Self {
                    visits: spans.len(),
                    launches: launches.len(),
                    busy: Spans::covering(launches.iter().flat_map(|launch| launch.ran.iter()))
                        .nanoseconds(),
                    idle: spans.iter().map(|&span| idle.overlap(span)).sum(),
                    host: spans.iter().map(|span| span.nanoseconds()).sum(),
                    place,
                }
            })
            .collect()
    }

    pub(super) const HEADING: &'static str = "   GPU ms   idle ms    CPU ms  launches  place";
}

impl fmt::Display for LocationCost {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let labels = self.place.labels();
        let name = labels.last().map_or("", |label| label.name.as_str());
        let visits = match self.visits {
            1 => String::new(),
            visits => format!(" ({visits} times)"),
        };
        write!(
            formatter,
            "{:>9} {:>9} {:>9} {:>9}  {}{name}{visits}",
            Milliseconds(self.busy),
            Milliseconds(self.idle),
            Milliseconds(self.host),
            Count(self.launches as u64),
            "  ".repeat(labels.len().saturating_sub(1)),
        )
    }
}

fn counted(count: Option<u64>) -> String {
    count.map_or_else(|| "-".to_string(), |count| Count(count).to_string())
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SystemLoad {
    pub system: String,
    pub launches: usize,
    pub busy: i64,
    pub alone: i64,
    pub rows: Option<u64>,
    pub groups: Option<u64>,
}

impl SystemLoad {
    pub(super) fn all(launched: &[Launched]) -> Vec<Self> {
        let systems = launched.iter().fold(
            BTreeMap::<&str, Vec<&Launched>>::new(),
            |mut systems, launch| {
                systems.entry(&launch.system).or_default().push(launch);
                systems
            },
        );
        let mut loads = systems
            .into_iter()
            .map(|(system, launches)| {
                let each = || launches.iter();
                Self {
                    system: system.to_string(),
                    launches: launches.len(),
                    busy: Spans::covering(each().flat_map(|launch| launch.ran.iter()))
                        .nanoseconds(),
                    alone: Spans::covering(each().flat_map(|launch| launch.alone.iter()))
                        .nanoseconds(),
                    rows: each()
                        .filter_map(|launch| launch.rows)
                        .map(|rows| rows as u64)
                        .reduce(u64::strict_add),
                    groups: each()
                        .filter_map(|launch| launch.groups)
                        .reduce(u64::strict_add),
                }
            })
            .collect::<Vec<_>>();
        loads.sort_by_key(|load| Reverse(load.busy));
        loads
    }

    pub(super) const HEADING: &'static str =
        "   GPU ms  alone ms  launches          rows        groups  system";
}

impl fmt::Display for SystemLoad {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{:>9} {:>9} {:>9} {:>13} {:>13}  {}",
            Milliseconds(self.busy),
            Milliseconds(self.alone),
            Count(self.launches as u64),
            counted(self.rows),
            counted(self.groups),
            self.system,
        )
    }
}
