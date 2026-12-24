mod comparison;
mod entry;
mod lens;
mod recorder;
#[cfg(test)]
mod tests;
mod timeline;

pub use comparison::{Difference, Divergence, Place};
pub use entry::{Author, Entry, Event, Witnesses};
pub use lens::{Lens, Watch};
pub(crate) use recorder::{Recorder, Scope, recorded};
pub use timeline::{Timeline, TraceEvent};

use crate::schedule::Driver;
use anyhow::Result;
use bad_econ_compute::gpu::profiling::{LaunchMeter, Metering};
use lens::Looking;
use serde::{Deserialize, Serialize};
use std::{fmt, sync::Arc, time::Duration};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Outcome {
    Finished,
    Failed(String),
}

impl From<Result<()>> for Outcome {
    fn from(outcome: Result<()>) -> Self {
        match outcome {
            Ok(()) => Self::Finished,
            Err(error) => Self::Failed(format!("{error:#}")),
        }
    }
}

struct Attachment {
    meter: LaunchMeter,
    timing: Looking,
}

impl Attachment {
    fn to(meter: LaunchMeter, recorder: Arc<Recorder>, timing: Looking) -> Self {
        match timing {
            Looking::Away => {}
            Looking::Closely => meter.start(Metering::Durations),
        }
        meter.attach(recorder);
        Self { meter, timing }
    }
}

impl Drop for Attachment {
    fn drop(&mut self) {
        self.meter.detach();
        match self.timing {
            Looking::Away => {}
            Looking::Closely => self.meter.start(Metering::Off),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Recording {
    pub outcome: Outcome,
    pub entries: Vec<Entry>,
}

impl Recording {
    pub fn of<C: Driver>(
        context: &mut C,
        lens: Lens,
        work: impl FnOnce(&mut C) -> Result<()>,
    ) -> Result<Self> {
        let timing = lens.timing;
        let recorder = Arc::new(Recorder::open(lens, context.world())?);
        let meter = context.world().device.meter.clone();
        let attachment = Attachment::to(meter, recorder.clone(), timing);
        let outcome = work(context).into();
        drop(attachment);
        Ok(Self {
            outcome,
            entries: recorder.close(),
        })
    }

    pub fn launches(&self) -> usize {
        let launched = |entry: &&Entry| matches!(entry.event, Event::Launch { .. });
        self.entries.iter().filter(launched).count()
    }

    pub fn device_time(&self) -> Duration {
        self.entries
            .iter()
            .filter_map(|entry| match entry.event {
                Event::Launch { device, .. } => device,
                _ => None,
            })
            .sum()
    }

    pub fn lost(&self) -> Option<&Entry> {
        self.entries
            .iter()
            .find(|entry| matches!(entry.event, Event::Lost { .. }))
    }

    pub fn unnoticed(&self) -> Vec<&Entry> {
        self.entries.iter().fold(Vec::new(), |mut raised, entry| {
            match &entry.event {
                Event::Raised { .. } => raised.push(entry),
                Event::Rewound => raised.retain(|held| held.day < entry.day),
                _ => {}
            }
            raised
        })
    }

    pub fn culprit(&self) -> Option<&Entry> {
        let raised = |entry: &&Entry| matches!(entry.event, Event::Raised { .. });
        let rewound = |entry: &&Entry| matches!(entry.event, Event::Rewound);
        let attempts = self.entries.split(|entry| rewound(&entry));
        let mut last = attempts.filter(|attempt| attempt.iter().any(|entry| raised(&entry)));
        match self.outcome {
            Outcome::Finished => None,
            Outcome::Failed(_) => last.next_back().and_then(|attempt| {
                let day = attempt.last().map(|entry| entry.day);
                attempt
                    .iter()
                    .filter(|entry| Some(entry.day) == day)
                    .find(raised)
            }),
        }
    }
}

impl fmt::Display for Recording {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.outcome {
            Outcome::Finished => writeln!(formatter, "finished")?,
            Outcome::Failed(message) => {
                writeln!(
                    formatter,
                    "failed: {}",
                    message.lines().next().unwrap_or("")
                )?;
            }
        }
        let told = self.entries.iter().filter(|entry| {
            matches!(
                entry.event,
                Event::Changed { .. } | Event::Unbalanced { .. } | Event::Failed { .. }
            )
        });
        let found = self.lost().into_iter().chain(self.culprit());
        found
            .chain(told)
            .try_for_each(|entry| writeln!(formatter, "{entry}"))?;
        self.unnoticed().into_iter().try_for_each(|entry| {
            writeln!(formatter, "{entry}\n      and nothing undid the day")
        })?;
        write!(formatter, "{} launches", self.launches())?;
        match self.device_time() {
            Duration::ZERO => writeln!(formatter),
            time => writeln!(formatter, ", {:.3} ms on the GPU", time.as_secs_f64() * 1e3),
        }
    }
}
