mod compiled;
mod costs;
mod figures;
mod gaps;
mod launched;
mod location;
mod submissions;
#[cfg(test)]
mod tests;
mod tracks;

pub use compiled::Compiled;
pub use costs::{LocationCost, SystemLoad};
pub use gaps::{Blame, Cause, Gap};
pub use launched::{Launched, Spread};
pub use location::{Label, Location};
pub use submissions::SubmissionReport;

use super::Timeline;
use crate::schedule::Driver;
use anyhow::Result;
use bad_econ_compute::gpu::{
    ledger::{Doing, Entry, Scope},
    tracing::Trace,
};
use bad_econ_timing::{Clock, Effort, Span, Spans, Tag};
use figures::{Milliseconds, plural, share};
use gaps::Activity;
use std::{cmp::Reverse, fmt};

const PAUSE: i64 = 5_000;
const NOTABLE: i64 = 100;
const LISTED: usize = 12;

#[derive(Clone, Debug)]
pub struct DayProfile {
    incremental: Vec<super::incremental::Decision>,
    pub sources: Vec<bad_econ_compute::system::RuleSource>,
    pub trace: Trace,
    pub whole: Span,
    pub busy: Spans,
    pub gaps: Vec<Gap>,
    pub launched: Vec<Launched>,
    pub compiled: Vec<Compiled>,
    pub places: Vec<LocationCost>,
    pub systems: Vec<SystemLoad>,
    pub waited: i64,
    claims: Option<super::audit::ClaimPeak>,
}

fn day(entry: &Entry) -> Option<&str> {
    match &entry.doing {
        Doing::Scope {
            scope: Scope::Day,
            name,
        } => Some(name),
        _ => None,
    }
}

fn section<T: fmt::Display>(
    formatter: &mut fmt::Formatter<'_>,
    title: &str,
    lines: impl IntoIterator<Item = T>,
) -> fmt::Result {
    let mut lines = lines.into_iter().peekable();
    match lines.peek() {
        None => Ok(()),
        Some(_) => {
            writeln!(formatter, "\n{title}")?;
            lines.try_for_each(|line| writeln!(formatter, "{line}"))
        }
    }
}

impl DayProfile {
    pub fn of<C: Driver>(context: &mut C, work: impl FnOnce(&mut C) -> Result<()>) -> Result<Self> {
        let device = context.world().device.clone();
        let capture = super::incremental::Capture::begin();
        let (outcome, trace) = Trace::of(&device, || work(context))?;
        outcome?;
        Ok(Self {
            incremental: capture.finish(&device)?,
            sources: context.world().sources(),
            claims: context.world().plans.claims.peak(),
            ..Self::new(trace)
        })
    }

    fn new(trace: Trace) -> Self {
        let called = trace
            .tagged()
            .filter(|(_, entry)| entry.within == Tag::NONE)
            .map(|(_, entry)| entry.span);
        let whole = called
            .chain(trace.passes().map(|pass| pass.span))
            .reduce(Span::joined)
            .unwrap_or_default();
        let busy = Spans::bridging(trace.passes().map(|pass| pass.span), PAUSE);
        let idle = busy.gaps(whole);
        let activity = Activity::of(&trace);
        let launched = Launched::all(&trace);
        Self {
            incremental: Vec::new(),
            claims: None,
            sources: Vec::new(),
            whole,
            gaps: Gap::all(&trace, &idle, &activity),
            compiled: Compiled::all(&trace),
            places: LocationCost::all(&trace, &launched, &idle),
            systems: SystemLoad::all(&launched),
            waited: activity.spent(Cause::Reading).common(&busy),
            busy,
            launched,
            trace,
        }
    }

    pub fn timeline(&self) -> Timeline {
        tracks::timeline(self)
    }

    pub fn submissions(&self, device: &bad_econ_compute::Device) -> SubmissionReport {
        SubmissionReport::of(self, device)
    }

    pub fn idle(&self) -> i64 {
        self.gaps.iter().map(|gap| gap.span.nanoseconds()).sum()
    }

    pub fn blamed(&self, cause: Cause) -> i64 {
        self.gaps
            .iter()
            .flat_map(|gap| &gap.blames)
            .filter(|blame| blame.cause == cause)
            .map(|blame| blame.nanoseconds)
            .sum()
    }

    pub fn crowded(&self) -> Vec<&Launched> {
        let mut crowded = self
            .launched
            .iter()
            .filter(|launch| launch.spread(self.trace.cores) == Spread::Crowded)
            .collect::<Vec<_>>();
        crowded.sort_by_key(|launch| Reverse(launch.ran.nanoseconds()));
        crowded
    }

    fn attempts(&self) -> Vec<&str> {
        self.trace
            .tagged()
            .filter_map(|(_, entry)| day(entry))
            .collect()
    }

    fn days(&self) -> String {
        match (self.attempts().first(), self.attempts().last()) {
            (Some(first), Some(last)) if first != last => format!("{first} to {last}"),
            (Some(day), _) => (*day).to_string(),
            (None, _) => "the work".to_string(),
        }
    }

    fn restarts(&self) -> usize {
        let attempts = self.attempts();
        attempts
            .iter()
            .zip(attempts.iter().skip(1))
            .filter(|(before, after)| before == after)
            .count()
    }

    fn cautions(&self) -> Vec<String> {
        let restarted = (self.restarts() > 0).then(|| {
            let restarts = plural(self.restarts() as u64, "time");
            format!("a day started over {restarts} because its tables ran out of room")
        });
        let batches = &self.trace.traced.batches;
        let guessed = batches.iter().any(|batch| batch.clock == Clock::Host);
        let guessed = guessed.then(|| {
            "this GPU cannot time its own work, so GPU times are guesses from when work was \
             sent and when it was done"
                .to_string()
        });
        let lost = (self.trace.traced.lost > 0).then(|| {
            let lost = plural(self.trace.traced.lost as u64, "piece");
            format!("the times of {lost} of GPU work never arrived, so they are missing below")
        });
        restarted.into_iter().chain(guessed).chain(lost).collect()
    }

    fn compiling(&self) -> Option<String> {
        let spent = |efforts: &[Effort]| {
            let made = self.compiled.iter();
            let spans = made
                .filter(|made| efforts.contains(&made.effort))
                .map(|made| made.span);
            Milliseconds(Spans::covering(spans).nanoseconds())
        };
        let made = |effort, done: &str, efforts: &[Effort]| {
            let made = self.compiled.iter().filter(|made| made.effort == effort);
            let count = made.count() as u64;
            let shaders = plural(count, "shader");
            (count > 0).then(|| format!("{done} {shaders} in {} ms", spent(efforts)))
        };
        let building = [Effort::Translating, Effort::Building];
        let built = made(Effort::Building, "built", &building);
        let loaded = made(Effort::Loading, "loaded", &[Effort::Loading]);
        let work = built.into_iter().chain(loaded).collect::<Vec<_>>();
        (!work.is_empty()).then(|| {
            format!(
                "First use only, later days skip this: {}",
                work.join(" and ")
            )
        })
    }
}

impl fmt::Display for DayProfile {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let whole = self.whole.nanoseconds();
        let idle = self.idle();
        let notable = |nanoseconds: i64| nanoseconds >= whole / NOTABLE;
        writeln!(
            formatter,
            "{} took {} ms. The GPU was busy for {} ms and idle for {} ms ({:.1}%).",
            self.days(),
            Milliseconds(whole),
            Milliseconds(whole - idle),
            Milliseconds(idle),
            share(idle, whole),
        )?;
        writeln!(
            formatter,
            "The CPU spent {} ms waiting for the GPU. GPU and CPU times line up to within {} ms.",
            Milliseconds(self.waited),
            Milliseconds(self.trace.clock.doubt() as i64),
        )?;
        if let Some(claims) = &self.claims {
            writeln!(
                formatter,
                "Ownership marks peaked at {} bytes for {}.",
                claims.bytes,
                claims.systems.join(" + ")
            )?;
        }
        self.cautions()
            .iter()
            .try_for_each(|caution| writeln!(formatter, "Careful: {caution}."))?;
        section(
            formatter,
            "What the GPU sat idle for",
            Cause::ALL
                .map(|cause| (cause, self.blamed(cause)))
                .into_iter()
                .filter(|&(_, spent)| spent > 0)
                .map(|(cause, spent)| {
                    let share = share(spent, idle);
                    format!("{:>9} ms {share:>5.1}%  {cause}", Milliseconds(spent))
                }),
        )?;
        let mut gaps = self.gaps.iter().collect::<Vec<_>>();
        gaps.sort_by_key(|gap| Reverse(gap.span.nanoseconds()));
        section(
            formatter,
            "Longest idle stretches",
            gaps.iter().take(LISTED).map(|gap| {
                format!(
                    "{:>9} ms  at {} ms, {} ({}), in {}",
                    Milliseconds(gap.span.nanoseconds()),
                    Milliseconds(gap.span.began.nanoseconds() - self.whole.began.nanoseconds()),
                    gap.until(),
                    gap.reasons(),
                    gap.place,
                )
            }),
        )?;
        section(
            formatter,
            &format!("Where the time went\n{}", LocationCost::HEADING),
            self.places
                .iter()
                .filter(|cost| notable(cost.busy + cost.idle)),
        )?;
        section(
            formatter,
            &format!("Systems\n{}", SystemLoad::HEADING),
            self.systems.iter().take(LISTED),
        )?;
        section(
            formatter,
            "Crowded launches, with many rows on few thread groups",
            self.crowded().into_iter().take(LISTED),
        )?;
        let mut compiled = self.compiled.iter().collect::<Vec<_>>();
        compiled.sort_by_key(|made| Reverse(made.span.nanoseconds()));
        section(
            formatter,
            &self.compiling().unwrap_or_default(),
            compiled.iter().take(LISTED),
        )
    }
}
