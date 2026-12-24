use super::{Author, Entry, Event, Recording};
use anyhow::{Context, Result};
use std::{collections::BTreeMap, fmt};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Place {
    pub day: u32,
    pub phase: Option<String>,
    pub stage: Option<String>,
}

impl Place {
    fn of(entry: &Entry) -> Self {
        Self {
            day: entry.day,
            phase: entry.phase.clone(),
            stage: entry.stage.clone(),
        }
    }
}

impl fmt::Display for Place {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "day {}", self.day)?;
        self.phase
            .iter()
            .chain(&self.stage)
            .try_for_each(|name| write!(formatter, " / {name}"))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Difference {
    Contents { by: Author, columns: Vec<String> },
    Order { right: Place },
    Length { left: usize, right: usize },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Divergence {
    pub after: usize,
    pub place: Place,
    pub difference: Difference,
}

type Contents<'a> = BTreeMap<&'a str, u64>;

struct Written<'a> {
    by: &'a Author,
    contents: &'a BTreeMap<String, u64>,
}

impl Written<'_> {
    fn parts_from(&self, other: &Self) -> bool {
        let mut contents = self.contents.iter();
        contents.any(|(column, held)| {
            other
                .contents
                .get(column)
                .is_some_and(|theirs| theirs != held)
        })
    }
}

struct Step<'a> {
    place: Place,
    writes: Vec<Written<'a>>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Footing {
    #[default]
    Advancing,
    Restoring {
        day: u32,
    },
}

#[derive(Default)]
struct Surviving<'a> {
    steps: Vec<Step<'a>>,
    footing: Footing,
}

impl<'a> Surviving<'a> {
    fn with(mut self, entry: &'a Entry) -> Self {
        match (&entry.event, self.footing, &entry.stage) {
            (Event::Rewound, ..) => self.footing = Footing::Restoring { day: entry.day },
            (Event::Wrote { .. }, Footing::Restoring { .. }, None) => {}
            (Event::Wrote { by, contents }, footing, _) => {
                if let Footing::Restoring { day } = footing {
                    self.steps.retain(|step| step.place.day < day);
                }
                self.footing = Footing::Advancing;
                self.write(Place::of(entry), Written { by, contents });
            }
            _ => {}
        }
        self
    }

    fn write(&mut self, place: Place, written: Written<'a>) {
        match self.steps.last_mut().filter(|step| step.place == place) {
            Some(step) => step.writes.push(written),
            None => self.steps.push(Step {
                place,
                writes: vec![written],
            }),
        }
    }
}

impl<'a> Step<'a> {
    fn all(recording: &'a Recording) -> Result<Vec<Self>> {
        let steps = recording
            .entries
            .iter()
            .fold(Surviving::default(), Surviving::with)
            .steps;
        (!steps.is_empty())
            .then_some(steps)
            .context("a recording can be compared only if it was made with Lens::contents")
    }

    fn settle(&self, held: &mut Contents<'a>) {
        self.writes.iter().for_each(|written| {
            let contents = written.contents.iter();
            held.extend(contents.map(|(column, &hash)| (column.as_str(), hash)));
        });
    }

    fn blamed(&self, other: &Self, columns: &[String]) -> Author {
        let pairs = self.writes.iter().zip(&other.writes);
        let parted = pairs
            .take_while(|(left, right)| left.by == right.by)
            .find(|(left, right)| left.parts_from(right))
            .map(|(left, _)| left);
        let touching = |written: &&Written<'_>| {
            let mut columns = columns.iter();
            columns.any(|column| written.contents.contains_key(column))
        };
        parted
            .or_else(|| self.writes.iter().rfind(touching))
            .map_or_else(Author::default, |written| written.by.clone())
    }
}

#[derive(Default)]
struct Held<'a> {
    left: Contents<'a>,
    right: Contents<'a>,
}

impl<'a> Held<'a> {
    fn step(&mut self, left: &Step<'a>, right: &Step<'a>) -> Option<Difference> {
        left.settle(&mut self.left);
        right.settle(&mut self.right);
        let columns = self
            .left
            .iter()
            .filter(|(column, hash)| self.right.get(*column).is_some_and(|held| held != *hash))
            .map(|(column, _)| column.to_string())
            .collect::<Vec<_>>();
        match (left.place == right.place, columns.is_empty()) {
            (false, _) => Some(Difference::Order {
                right: right.place.clone(),
            }),
            (true, false) => Some(Difference::Contents {
                by: left.blamed(right, &columns),
                columns,
            }),
            (true, true) => None,
        }
    }
}

impl Recording {
    pub fn divergence(&self, other: &Self) -> Result<Option<Divergence>> {
        let (left, right) = (Step::all(self)?, Step::all(other)?);
        let mut held = Held::default();
        let mut pairs = left.iter().zip(&right).enumerate();
        let parted = pairs.find_map(|(after, (left, right))| {
            held.step(left, right).map(|difference| Divergence {
                after,
                place: left.place.clone(),
                difference,
            })
        });
        let shared = left.len().min(right.len());
        let length = (left.len() != right.len()).then(|| Divergence {
            after: shared,
            place: left[shared - 1].place.clone(),
            difference: Difference::Length {
                left: left.len(),
                right: right.len(),
            },
        });
        Ok(parted.or(length))
    }
}

impl fmt::Display for Divergence {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(formatter, "the first {} stages agree", self.after)?;
        match &self.difference {
            Difference::Contents { by, columns } => write!(
                formatter,
                "  {}: {by} left other values in {}",
                self.place,
                columns.join(", ")
            ),
            Difference::Order { right } => write!(
                formatter,
                "  the first recording goes on with {}, the second with {right}",
                self.place
            ),
            Difference::Length { left, right } => write!(
                formatter,
                "  after {} the first recording ends at {left} stages, the second at {right}",
                self.place
            ),
        }
    }
}
