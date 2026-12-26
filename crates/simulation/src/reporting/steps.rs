use anyhow::{Result, anyhow};
use bad_econ_core::world::{Entry, Event, Outcome, Recording, Tally};
use bad_econ_domain::{ActorRows, Field};
use bad_econ_economy::runtime::RESET_DAILY;
use bad_econ_world::tables::LedgerCell;
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fmt::{self, Display, Formatter},
};

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Step {
    Start,
    System { phase: String, name: String },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepTotal {
    pub step: Step,
    pub field: Field,
    pub total: u64,
}

pub(crate) struct Followed {
    fields: BTreeMap<String, Field>,
    pub tallies: Vec<Tally>,
}

impl Step {
    fn of(phase: &Option<String>, stage: &Option<String>, writers: &[String]) -> Self {
        match (phase, stage) {
            (Some(phase), Some(stage)) if stage != RESET_DAILY => Self::System {
                phase: phase.clone(),
                name: match writers {
                    [] => stage.clone(),
                    writers => writers.join(" + "),
                },
            },
            _ => Self::Start,
        }
    }
}

impl Display for Step {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Start => formatter.write_str("start"),
            Self::System { phase, name } => write!(formatter, "{phase}: {name}"),
        }
    }
}

fn settled(entries: &[Entry]) -> impl Iterator<Item = &Entry> {
    let replayed = entries
        .iter()
        .rposition(|entry| matches!(entry.event, Event::Rewound))
        .unwrap_or(0);
    let opening = entries[..replayed]
        .iter()
        .filter(|entry| entry.phase.is_none());
    opening.chain(&entries[replayed..])
}

impl Followed {
    pub fn households(fields: &[Field], actors: &ActorRows) -> Self {
        let rows = (0..actors.len())
            .collect::<Vec<_>>()
            .chunk_by(|&row, &next| actors.is_firm(row) == actors.is_firm(next))
            .filter(|rows| !actors.is_firm(rows[0]))
            .map(|rows| rows[0]..rows[0] + rows.len())
            .collect::<Vec<_>>();
        let tally = |field: Field| {
            let LedgerCell { column, key } = LedgerCell::of(field);
            Tally {
                column,
                key,
                rows: rows.clone(),
            }
        };
        Self {
            fields: fields
                .iter()
                .map(|&field| (tally(field).to_string(), field))
                .collect(),
            tallies: fields.iter().copied().map(tally).collect(),
        }
    }

    pub fn totals(&self, recording: &Recording) -> Result<Vec<StepTotal>> {
        match &recording.outcome {
            Outcome::Finished => Ok(settled(&recording.entries)
                .filter_map(|entry| match &entry.event {
                    Event::Tallied {
                        writers,
                        cell,
                        total,
                    } => Some(StepTotal {
                        step: Step::of(&entry.phase, &entry.stage, writers),
                        field: self.fields[cell],
                        total: *total,
                    }),
                    _ => None,
                })
                .collect()),
            Outcome::Failed(message) => Err(anyhow!("the day failed: {message}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn entry(place: Option<&str>, event: Event) -> Entry {
        Entry {
            day: 1,
            phase: place.map(str::to_owned),
            stage: place.map(str::to_owned),
            began: Duration::ZERO,
            took: Duration::ZERO,
            event,
        }
    }

    fn tallied(total: u64) -> Event {
        Event::Tallied {
            writers: vec!["feed".to_owned()],
            cell: "shortage".to_owned(),
            total,
        }
    }

    #[test]
    fn a_day_that_was_replayed_counts_once() -> Result<()> {
        let followed = Followed {
            fields: BTreeMap::from([("shortage".to_owned(), Field::Shortage)]),
            tallies: Vec::new(),
        };
        let recording = Recording {
            entries: vec![
                entry(None, tallied(9)),
                entry(Some("work"), tallied(20)),
                entry(None, Event::Rewound),
                entry(Some("work"), tallied(12)),
            ],
            outcome: Outcome::Finished,
        };
        let totals = followed.totals(&recording)?;
        let seen = totals
            .iter()
            .map(|step| (step.step.to_string(), step.total))
            .collect::<Vec<_>>();
        assert_eq!(
            seen,
            [("start".to_owned(), 9), ("work: feed".to_owned(), 12)]
        );
        Ok(())
    }
}
