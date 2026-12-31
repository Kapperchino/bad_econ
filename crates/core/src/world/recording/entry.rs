use crate::system::Extent;
use bad_econ_compute::system::Cast;
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, fmt, time::Duration};

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Author {
    pub system: String,
    pub serving: Option<String>,
}

impl Author {
    pub(super) fn of(system: &str, serving: &[Cast]) -> Self {
        let served = serving
            .iter()
            .map(|cast| cast.spec.name)
            .collect::<Vec<_>>()
            .join(" + ");
        Self {
            system: system.to_string(),
            serving: Some(served).filter(|served| !served.is_empty() && served != system),
        }
    }
}

impl fmt::Display for Author {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.serving {
            Some(serving) => write!(formatter, "{} for {serving}", self.system),
            None => formatter.write_str(&self.system),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Witnesses {
    #[serde(default)]
    pub locations: Vec<String>,
    pub systems: Vec<String>,
    pub rows_of: String,
    pub first: u32,
    pub count: u32,
    pub cells: BTreeMap<String, String>,
}

pub(super) fn walked(extent: Extent) -> &'static str {
    match extent {
        Extent::Rows { table, .. } => table,
        Extent::Records { record } => record,
        Extent::Listed { list } => list.rsplit("::").next().unwrap_or(list),
        Extent::Dispatched => "thread",
    }
}

impl fmt::Display for Witnesses {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} row {}", self.rows_of, self.first)?;
        match self.count {
            0 | 1 => {}
            count => write!(formatter, " first, {count} times in all")?,
        }
        if !self.locations.is_empty() {
            write!(formatter, " in {}", self.locations.join(" or "))?;
        }
        self.cells
            .iter()
            .try_for_each(|(cell, value)| write!(formatter, "\n      {cell} = {value}"))
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Event {
    Phase {
        name: String,
    },
    Stage {
        name: String,
    },
    Launch {
        by: Author,
        groups: usize,
        device: Option<Duration>,
    },
    Read {
        bytes: u64,
    },
    Write {
        bytes: u64,
    },
    Sync,
    Raised {
        by: Author,
        fault: String,
        witnesses: Option<Witnesses>,
    },
    Changed {
        by: Author,
        cell: String,
        before: Option<String>,
        after: Option<String>,
    },
    Wrote {
        by: Author,
        contents: BTreeMap<String, u64>,
    },
    Unbalanced {
        by: Author,
        quantity: String,
        key: usize,
        before: i128,
        after: i128,
    },
    Tallied {
        writers: Vec<String>,
        cell: String,
        total: u64,
    },
    Failed {
        message: String,
    },
    Lost {
        by: Author,
        message: String,
    },
    Rewound,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Entry {
    pub day: u32,
    pub phase: Option<String>,
    pub stage: Option<String>,
    pub began: Duration,
    pub took: Duration,
    pub event: Event,
}

fn first_line(text: &str) -> &str {
    text.lines().next().unwrap_or_default()
}

fn value(shown: &Option<String>) -> &str {
    shown.as_deref().unwrap_or("nothing")
}

impl fmt::Display for Event {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Phase { name } => write!(formatter, "phase {name}"),
            Self::Stage { name } => write!(formatter, "stage {name}"),
            Self::Launch { by, groups, .. } => write!(formatter, "{by} ran in {groups} groups"),
            Self::Read { bytes } => write!(formatter, "read {bytes} bytes"),
            Self::Write { bytes } => write!(formatter, "wrote {bytes} bytes"),
            Self::Sync => formatter.write_str("waited for the GPU"),
            Self::Raised {
                by,
                fault,
                witnesses,
            } => {
                write!(formatter, "{by} raised {fault}")?;
                witnesses.iter().try_for_each(|witnesses| {
                    let systems = witnesses.systems.join(" or ");
                    match systems == by.system {
                        true => write!(formatter, " at {witnesses}"),
                        false => write!(formatter, ", in {systems}, at {witnesses}"),
                    }
                })
            }
            Self::Changed {
                by,
                cell,
                before,
                after,
            } => write!(
                formatter,
                "{by} changed {cell} from {} to {}",
                value(before),
                value(after)
            ),
            Self::Wrote { by, contents } => {
                let columns = contents.keys().map(String::as_str).collect::<Vec<_>>();
                write!(formatter, "{by} wrote {}", columns.join(", "))
            }
            Self::Unbalanced {
                by,
                quantity,
                key,
                before,
                after,
            } => write!(
                formatter,
                "{by} moved the balance of {quantity}[{key}] from {before} to {after}"
            ),
            Self::Tallied {
                writers,
                cell,
                total,
            } => write!(
                formatter,
                "{} brought the total of {cell} to {total}",
                writers.join(" + ")
            ),
            Self::Failed { message } => write!(formatter, "failed: {}", first_line(message)),
            Self::Lost { by, message } => write!(
                formatter,
                "the GPU stopped answering after {by}: {}",
                first_line(message)
            ),
            Self::Rewound => formatter.write_str("went back to the last save"),
        }
    }
}

impl fmt::Display for Entry {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "  day {}", self.day)?;
        self.phase
            .iter()
            .chain(&self.stage)
            .try_for_each(|place| write!(formatter, " / {place}"))?;
        write!(formatter, ": {}", self.event)
    }
}
