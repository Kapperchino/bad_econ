use anyhow::Result;
use std::{num::NonZeroU32, ops::Range, path::Path, time::Instant};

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
