use super::World;
use crate::{
    Buffer,
    index::IndexId,
    table::{ColumnId, Domain},
};
use anyhow::Result;
use bad_econ_compute::{Device, gpu::device::WordRange};
use serde::Serialize;
use std::cell::RefCell;

thread_local! {
    static CURRENT: RefCell<Option<Vec<Pending>>> = const { RefCell::new(None) };
}

#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Action {
    Hit,
    Rebuild,
    Refresh,
    Difference,
    Repair,
    Reorder,
    Audit,
}

#[derive(Clone, Copy)]
pub(crate) enum Subject {
    Rule(&'static str),
    Index(IndexId),
    Audit(ColumnId),
}

impl Subject {
    fn name(self) -> String {
        match self {
            Self::Rule(name) => name.rsplit("::").next().unwrap_or(name).into(),
            Self::Audit(column) => column.to_string(),
            Self::Index(id) => id.label(),
        }
    }

    fn system(self, action: Action) -> &'static str {
        match self {
            Self::Rule(name) => name.rsplit("::").next().unwrap_or(name),
            Self::Audit(_) => "sum_column",
            Self::Index(id) => match (id.domain, action) {
                (Domain::Ranked { .. }, _) => "rank_blocks",
                (_, Action::Reorder) => "adjust_order",
                _ => "build_ranges",
            },
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct Decision {
    day: u32,
    subject: String,
    system: &'static str,
    unit: &'static str,
    action: Action,
    reason: String,
    population: usize,
    range_start: Option<u32>,
    selected: Option<usize>,
    visited: Option<usize>,
}

pub(crate) enum Work<'a> {
    All,
    None,
    Rows { counts: &'a Buffer, dense_at: usize },
    Order(&'a Buffer),
    Blocks(&'a Buffer),
}

enum Measurement {
    Rows { counts: Buffer, dense_at: usize },
    Order(Buffer),
    Blocks(Buffer),
}

struct Pending {
    decision: Decision,
    measurement: Option<Measurement>,
}

impl Pending {
    fn range(&self) -> Option<WordRange<'_>> {
        Some(match self.measurement.as_ref()? {
            Measurement::Rows { counts, .. } => WordRange::prefix(counts, 5),
            Measurement::Order(choices) => WordRange::prefix(choices, 1),
            Measurement::Blocks(words) => WordRange::prefix(words, self.decision.population),
        })
    }

    fn resolve(mut self, data: &mut impl Iterator<Item = Vec<u32>>) -> Decision {
        match self.measurement {
            Some(Measurement::Rows { dense_at, .. }) => {
                let words = data.next().expect("profile count");
                let count = words[0] as usize;
                if count < dense_at {
                    self.decision.range_start = words[4].checked_sub(1);
                }
                self.decision.selected = Some(count);
                self.decision.visited = Some(if count >= dense_at {
                    self.decision.population
                } else {
                    count
                });
            }
            Some(Measurement::Order(_)) => {
                let count = data.next().expect("profile edit count")[0] as usize;
                self.decision.visited = Some(self.decision.population);
                if count <= bad_econ_compute::parallel::group::REPAIR_LIMIT {
                    self.decision.selected = Some(count);
                } else {
                    self.decision.action = Action::Rebuild;
                    self.decision.system = "build_ranges";
                    self.decision.reason = "too many changed keys".into();
                }
            }
            Some(Measurement::Blocks(_)) => {
                let blocks = data
                    .next()
                    .expect("profile blocks")
                    .into_iter()
                    .filter(|w| *w != 0)
                    .count();
                self.decision.selected = Some(blocks);
                self.decision.visited = Some(blocks);
            }
            None => (),
        }
        self.decision
    }
}

pub(super) struct Capture(Option<Vec<Pending>>);

impl Capture {
    pub fn begin() -> Self {
        Self(CURRENT.replace(Some(Vec::new())))
    }

    pub fn finish(self, device: &Device) -> Result<Vec<Decision>> {
        let events = CURRENT.take().unwrap_or_default();
        let mut data = device
            .read_batch(events.iter().filter_map(Pending::range))?
            .into_iter();
        Ok(events
            .into_iter()
            .map(|event| event.resolve(&mut data))
            .collect())
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        CURRENT.set(self.0.take());
    }
}

pub(crate) fn record(
    world: &World,
    subject: Subject,
    action: Action,
    reason: impl FnOnce() -> String,
    population: usize,
    work: Work<'_>,
) {
    CURRENT.with_borrow_mut(|slot| {
        if let Some(events) = slot {
            let mut decision = Decision {
                day: world.moment.day,
                subject: subject.name(),
                system: subject.system(action),
                unit: match subject {
                    Subject::Audit(_) => "blocks",
                    _ => "rows",
                },
                action,
                reason: reason(),
                population,
                range_start: None,
                selected: None,
                visited: None,
            };
            let measurement = match work {
                Work::All => {
                    decision.visited = Some(population);
                    None
                }
                Work::None => {
                    decision.visited = Some(0);
                    None
                }
                Work::Rows { counts, dense_at } => Some(Measurement::Rows {
                    counts: counts.clone(),
                    dense_at,
                }),
                Work::Order(choices) => Some(Measurement::Order(choices.clone())),
                Work::Blocks(words) => Some(Measurement::Blocks(words.clone())),
            };
            events.push(Pending {
                decision,
                measurement,
            });
        }
    });
}
