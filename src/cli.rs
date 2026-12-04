use crate::domain::CohortSizes;
#[cfg(feature = "compute")]
use crate::{runtime::PhaseTiming, simulation::Simulation};
use anyhow::Result;
use clap::Args;
use serde::Serialize;
#[cfg(feature = "compute")]
use std::time::Duration;
use std::{num::NonZeroU32, ops::Range, path::Path, time::Instant};

#[derive(Args, Clone, Copy, Debug, Default)]
pub struct CohortArgs {
    #[arg(
        long,
        value_parser = CohortSizes::parse_setting,
        help = "Maximum workers per starting cohort (10 through 100, default 10)"
    )]
    pub worker_cohort_size: Option<NonZeroU32>,
    #[arg(
        long,
        value_parser = CohortSizes::parse_setting,
        help = "Maximum farmers per starting cohort (10 through 100, default 10)"
    )]
    pub farmer_cohort_size: Option<NonZeroU32>,
}

impl CohortArgs {
    pub fn over(self, base: CohortSizes) -> CohortSizes {
        CohortSizes {
            workers: self.worker_cohort_size.unwrap_or(base.workers),
            farmers: self.farmer_cohort_size.unwrap_or(base.farmers),
        }
    }

    pub fn sizes(self) -> CohortSizes {
        self.over(CohortSizes::default())
    }

    pub fn specified(self) -> bool {
        self.worker_cohort_size
            .or(self.farmer_cohort_size)
            .is_some()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Trials {
    pub trials: NonZeroU32,
    pub repeats: NonZeroU32,
}

impl Trials {
    pub fn milliseconds_per_repeat<'a>(
        self,
        mut trial: impl FnMut(Range<u32>) -> Result<()> + 'a,
    ) -> impl Iterator<Item = Result<f64>> + 'a {
        (0..self.trials.get()).map(move |_| {
            let start = Instant::now();
            trial(0..self.repeats.get())?;
            Ok(start.elapsed().as_secs_f64() * 1000.0 / f64::from(self.repeats.get()))
        })
    }
}

#[cfg(feature = "compute")]
#[derive(Clone, Debug, Serialize)]
pub struct DayTiming {
    pub day: u64,
    #[serde(serialize_with = "seconds")]
    pub seconds: Duration,
    pub phases: Vec<PhaseTiming>,
}

#[cfg(feature = "compute")]
impl DayTiming {
    pub fn measure(
        simulation: &mut Simulation,
        step: fn(&mut Simulation) -> Result<()>,
    ) -> Result<Self> {
        let start = Instant::now();
        step(simulation)?;
        simulation.device.sync()?;
        let seconds = start.elapsed();
        Ok(Self {
            day: simulation.snapshot.day,
            seconds,
            phases: simulation.timings.clone(),
        })
    }

    pub fn with_memory(self, simulation: &Simulation) -> DayRecord {
        DayRecord {
            timing: self,
            memory: simulation.memory_usage(),
        }
    }
}

#[cfg(feature = "compute")]
#[derive(Serialize)]
pub struct DayRecord {
    #[serde(flatten)]
    pub timing: DayTiming,
    pub memory: cubecl::MemoryUsage,
}

#[cfg(feature = "compute")]
fn seconds<S: serde::Serializer>(
    duration: &Duration,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
    serializer.serialize_f64(duration.as_secs_f64())
}

pub fn canonical(value: &impl Serialize) -> Result<serde_json::Value> {
    Ok(serde_json::to_value(value)?)
}

pub fn pretty(value: &impl Serialize) -> Result<String> {
    Ok(serde_json::to_string_pretty(&canonical(value)?)?)
}

pub fn write_pretty(path: &Path, value: &impl Serialize) -> Result<()> {
    Ok(std::fs::write(path, pretty(value)?)?)
}

pub struct BenchmarkFile<'a> {
    path: &'a Path,
    reports: Vec<serde_json::Value>,
}

impl<'a> BenchmarkFile<'a> {
    pub fn new(path: &'a Path) -> Self {
        Self {
            path,
            reports: Vec::new(),
        }
    }

    pub fn record(&mut self, report: serde_json::Value) -> Result<()> {
        self.reports.push(report);
        Ok(std::fs::write(
            self.path,
            serde_json::to_vec_pretty(&self.reports)?,
        )?)
    }
}
