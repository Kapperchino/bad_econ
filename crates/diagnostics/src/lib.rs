use anyhow::{Context, Result};
use serde::{Serialize, de::DeserializeOwned};
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    process::{Command, Output},
};
use tempfile::TempDir;

#[derive(Clone, Copy)]
pub enum Stream {
    Trajectory,
    Network,
    Inspection,
}

impl Stream {
    fn name(self) -> &'static str {
        match self {
            Self::Trajectory => "trajectory",
            Self::Network => "network",
            Self::Inspection => "inspection",
        }
    }
}

#[derive(Serialize)]
pub struct Throughput<'a> {
    pub device: &'a str,
    pub workgroup: u32,
    pub workload: &'a str,
    pub rows: usize,
    pub milliseconds: &'a [f64],
}

impl Throughput<'_> {
    pub fn record(&self) -> Result<u64> {
        Database::default().record(Report::Throughput, &[self])
    }
}

pub const DEFAULT_PATH: &str = "target/diagnostics.duckdb";

#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Report {
    Debug,
    Profile,
    Replay,
    Benchmark,
    Comparison,
    Parity,
    Throughput,
    Schedule,
    Steps,
    Run,
    Decisions,
    TestTimings,
}

impl Report {
    fn sql(self) -> &'static str {
        match self {
            Self::Profile => concat!(
                include_str!("profile.sql"),
                "\n",
                include_str!("compiler.sql")
            ),
            Self::Debug => include_str!("debug.sql"),
            Self::Replay | Self::Benchmark | Self::Comparison => include_str!("benchmark.sql"),
            Self::Parity => include_str!("parity.sql"),
            Self::Throughput => include_str!("throughput.sql"),
            Self::Decisions => include_str!("decisions.sql"),
            Self::TestTimings => include_str!("tests.sql"),
            Self::Steps => include_str!("steps.sql"),
            Self::Run | Self::Schedule => include_str!("simulation.sql"),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Database {
    path: PathBuf,
    label: Option<String>,
}

pub struct Run<'a> {
    database: &'a Database,
    kind: Report,
    files: TempDir,
}

#[derive(Serialize)]
struct Metadata<'a> {
    kind: Report,
    label: Option<&'a str>,
    version: &'static str,
    command: Vec<String>,
    capture: Option<serde_json::Value>,
}

pub fn duckdb() -> Command {
    let mut command = Command::new("duckdb");
    command.args(["-batch", "-bail", "-list", "-noheader"]);
    command
}

fn execute(command: &mut Command) -> Result<Output> {
    let output = command
        .output()
        .context("install the DuckDB CLI to record or read diagnostics")?;
    output.status.success().then_some(()).with_context(|| {
        format!(
            "DuckDB failed with {}\n{}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        )
    })?;
    Ok(output)
}

fn write(path: PathBuf, data: &impl Serialize) -> Result<()> {
    let mut file = BufWriter::new(File::create(path)?);
    serde_json::to_writer(&mut file, data)?;
    Ok(file.flush()?)
}

impl Default for Database {
    fn default() -> Self {
        Self::new(Self::default_path(), None)
    }
}

impl Database {
    pub fn default_path() -> PathBuf {
        std::env::var_os("BAD_ECON_DATABASE")
            .map(PathBuf::from)
            .unwrap_or_else(|| DEFAULT_PATH.into())
    }

    pub fn trace(
        &self,
        kind: Report,
        report: &impl Serialize,
        timeline: &impl Serialize,
    ) -> Result<u64> {
        let run = self.begin(kind)?;
        run.timeline(timeline)?;
        run.finish(report)
    }

    pub fn new(path: impl Into<PathBuf>, label: Option<String>) -> Self {
        Self {
            path: path.into(),
            label,
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn begin(&self, kind: Report) -> Result<Run<'_>> {
        let files = tempfile::Builder::new().prefix("simulation-").tempdir()?;
        write(
            files.path().join("metadata.json"),
            &Metadata {
                kind,
                label: self.label.as_deref(),
                version: env!("CARGO_PKG_VERSION"),
                capture: std::env::var_os("BAD_ECON_CAPTURE")
                    .map(|data| serde_json::from_str(&data.to_string_lossy()))
                    .transpose()?,
                command: std::env::args_os()
                    .map(|arg| arg.to_string_lossy().into_owned())
                    .collect(),
            },
        )?;
        Ok(Run {
            database: self,
            kind,
            files,
        })
    }

    pub fn record(&self, kind: Report, report: &impl Serialize) -> Result<u64> {
        self.begin(kind)?.finish(report)
    }

    fn read(&self, sql: &str) -> Result<Vec<u8>> {
        Ok(execute(
            duckdb()
                .arg("-readonly")
                .arg(std::path::absolute(self.path())?)
                .args(["-c", sql]),
        )?
        .stdout)
    }

    pub fn samples<T: DeserializeOwned>(&self, id: u64, stream: Stream) -> Result<Vec<T>> {
        let name = stream.name();
        let raw = self.read(&format!(
            "SELECT sample::VARCHAR FROM run_samples WHERE run_id={id} AND stream='{name}' ORDER BY day"
        ))?;
        let values = serde_json::Deserializer::from_slice(&raw)
            .into_iter::<T>()
            .collect::<serde_json::Result<Vec<_>>>()?;
        (!values.is_empty())
            .then_some(values)
            .with_context(|| format!("no {name} samples in run {id}"))
    }

    pub fn test_history(&self) -> Result<std::collections::BTreeMap<String, f64>> {
        let recorded = self.path.exists() && self.read(
            "SELECT 1 FROM information_schema.tables WHERE table_name='test_timings' LIMIT 1"
        )?.starts_with(b"1");
        match recorded {
            false => Ok(Default::default()),
            true => {
                let rows = self.read(
                    "SELECT to_json(map(list(name),list(seconds))) FROM
                  (SELECT name,arg_max(seconds,run_id) AS seconds FROM test_timings WHERE status='Passed' GROUP BY name)
                  HAVING count(*)>0"
                )?;
                match rows.is_empty() {
                    true => Ok(Default::default()),
                    false => Ok(serde_json::from_slice(&rows)?),
                }
            }
        }
    }

    pub fn export_timeline(&self, id: u64, path: &Path) -> Result<()> {
        let data = self.read(&format!(
            "SELECT json_object('displayTimeUnit','ms','traceEvents',
            list(json_object('pid',pid,'tid',tid,'name',name,'ph',ph,'ts',offset_ns/1000.0,'dur',duration_ns/1000.0,'args',args) ORDER BY event_id))
            FROM timeline_events WHERE run_id={id} HAVING count(*)>0"
        ))?;
        (!data.is_empty())
            .then_some(())
            .with_context(|| format!("run {id} has no timeline"))?;
        Ok(File::create_new(path)?.write_all(&data)?)
    }

    pub fn load<T: DeserializeOwned>(&self, id: u64, kind: Report) -> Result<T> {
        let kind = serde_json::to_value(kind)?;
        let name = kind.as_str().context("expected a report kind")?;
        let sql = format!(
            "SELECT payload::VARCHAR FROM run_documents JOIN runs USING(run_id) WHERE run_id={id} AND kind='{name}'"
        );
        serde_json::from_slice(&self.read(&sql)?)
            .with_context(|| format!("reading {name} run {id} in {}", self.path.display()))
    }
}

impl Run<'_> {
    pub fn folder(&self) -> &Path {
        self.files.path()
    }

    pub fn stream(&self, kind: Stream) -> Result<BufWriter<File>> {
        Ok(BufWriter::new(File::create(
            self.folder().join(format!("{}.jsonl", kind.name())),
        )?))
    }

    pub fn timeline(&self, data: &impl Serialize) -> Result<()> {
        write(self.folder().join("timeline.json"), data)
    }

    pub fn finish(self, report: &impl Serialize) -> Result<u64> {
        write(self.folder().join("report.json"), report)?;
        self.commit()
    }

    fn commit(self) -> Result<u64> {
        let db = std::path::absolute(self.database.path())?;
        if let Some(parent) = db.parent() {
            fs::create_dir_all(parent)?;
        }
        let timeline = match self.folder().join("timeline.json").exists() {
            true => {
                "CREATE TEMP VIEW trace_data AS SELECT content::JSON AS payload FROM read_text('timeline.json');"
            }
            false => "CREATE TEMP VIEW trace_data AS SELECT NULL::JSON AS payload WHERE FALSE;",
        };
        let samples = match [Stream::Trajectory, Stream::Network, Stream::Inspection]
            .iter()
            .any(|stream| {
                self.folder()
                    .join(format!("{}.jsonl", stream.name()))
                    .exists()
            }) {
            true => include_str!("samples.sql"),
            false => "",
        };
        let sql = [
            include_str!("runs.sql"),
            self.kind.sql(),
            samples,
            timeline,
            include_str!("timeline.sql"),
            "COMMIT; SELECT getvariable('run_id');",
        ]
        .join("\n");
        let output = execute(
            duckdb()
                .current_dir(self.folder())
                .arg(&db)
                .args(["-c", &sql]),
        )
        .with_context(|| format!("recording {:?} in {}", self.kind, db.display()))?;
        let id = std::str::from_utf8(&output.stdout)?
            .trim()
            .parse()
            .context("reading DuckDB run number")?;
        eprintln!("DuckDB run {id} in {}", self.database.path().display());
        Ok(id)
    }
}
