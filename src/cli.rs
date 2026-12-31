use anyhow::{Context, Result};
use bad_econ_diagnostics::{Database, Report};
use serde::{Serialize, de::DeserializeOwned};
use std::path::PathBuf;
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

pub fn record_each<T>(
    diagnostics: &Diagnostics,
    sizes: &[T],
    measure: impl Fn(&T) -> Result<serde_json::Value>,
) -> Result<()> {
    let reports = sizes.iter().map(measure).collect::<Result<Vec<_>>>()?;
    diagnostics.record(Report::Throughput, &reports)
}

#[derive(clap::Args, Default)]
pub struct Diagnostics {
    #[arg(
        long,
        help = "Append to a DuckDB file (default target/diagnostics.duckdb)"
    )]
    pub database: Option<PathBuf>,
    #[arg(long, help = "Label this run in the database")]
    pub label: Option<String>,
}

impl Diagnostics {
    pub fn db(&self) -> Database {
        let path = self.database.clone().unwrap_or_else(Database::default_path);
        Database::new(path, self.label.clone())
    }

    pub fn record(&self, kind: Report, value: &impl Serialize) -> Result<()> {
        self.db().record(kind, value)?;
        Ok(())
    }

    pub fn trace(
        &self,
        kind: Report,
        value: &impl Serialize,
        timeline: &impl Serialize,
    ) -> Result<()> {
        self.db().trace(kind, value, timeline)?;
        Ok(())
    }

    pub fn read<T: DeserializeOwned>(&self, id: u64, kind: Report) -> Result<T> {
        self.db().load(id, kind)
    }
}

pub fn json_path(path: &Path) -> Result<&Path> {
    let database = path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("duckdb"))
        || (path.is_file() && std::fs::metadata(path)?.len() >= 12 && {
            use std::io::Read;
            let mut header = [0u8; 12];
            std::fs::File::open(path)?.read_exact(&mut header)?;
            &header[8..] == b"DUCK"
        });
    (!database)
        .then_some(path)
        .context("use --database for DuckDB and a separate path for JSON exports")
}
