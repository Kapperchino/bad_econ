use anyhow::{Context, Result, anyhow};
use clap::Parser;
use serde::Deserialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::{BufRead, BufReader, Write},
    num::NonZeroUsize,
    path::{Path, PathBuf},
    process::{Command, ExitCode, Stdio},
    thread,
    time::{Duration, Instant},
};

#[derive(Parser)]
struct Arguments {
    #[arg(long, default_value = "4")]
    shards: NonZeroUsize,
    #[arg(long, default_value = "target/gpu-tests")]
    output: PathBuf,
    #[arg(long, default_value = "target/gpu-test-times.json")]
    times: PathBuf,
    #[arg(
        long,
        num_args = 1..,
        allow_hyphen_values = true,
        default_values = ["--workspace", "--all-features", "--lib", "--tests"]
    )]
    cargo: Vec<String>,
    #[arg(long, num_args = 1..)]
    only: Vec<String>,
}

#[derive(Deserialize)]
struct Message {
    reason: String,
    profile: Option<Profile>,
    executable: Option<PathBuf>,
}

#[derive(Deserialize)]
struct Profile {
    test: bool,
}

#[derive(Clone)]
struct Case {
    executable: PathBuf,
    name: String,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Status {
    Passed,
    Failed,
    Ignored,
}

impl Status {
    fn parse(text: &str) -> Option<Self> {
        match text.split(',').next()? {
            "ok" => Some(Self::Passed),
            "FAILED" => Some(Self::Failed),
            "ignored" => Some(Self::Ignored),
            _ => None,
        }
    }
}

struct Outcome {
    name: String,
    status: Status,
    seconds: f64,
}

impl Outcome {
    fn parse(line: &str, elapsed: Duration) -> Option<Self> {
        let (name, status) = line.strip_prefix("test ")?.rsplit_once(" ... ")?;
        Some(Self {
            name: name.trim_end_matches(" - should panic").to_owned(),
            status: Status::parse(status)?,
            seconds: elapsed.as_secs_f64(),
        })
    }
}

#[derive(Clone, Default)]
struct Shard {
    load: f64,
    cases: Vec<Case>,
}

struct Timings(BTreeMap<String, f64>);

impl Timings {
    fn load(path: &Path) -> Result<Self> {
        Ok(Self(match path.exists() {
            true => serde_json::from_str(&fs::read_to_string(path)?)?,
            false => BTreeMap::new(),
        }))
    }

    fn seconds(&self, name: &str) -> f64 {
        self.0.get(name).copied().unwrap_or(1.0)
    }

    fn updated(mut self, outcomes: &[Outcome]) -> Self {
        self.0.extend(
            outcomes
                .iter()
                .filter(|outcome| outcome.status == Status::Passed)
                .map(|outcome| (outcome.name.clone(), outcome.seconds)),
        );
        self
    }

    fn save(&self, path: &Path) -> Result<()> {
        Ok(fs::write(path, serde_json::to_string_pretty(&self.0)?)?)
    }
}

struct Report {
    tests: usize,
    passed: usize,
    ignored: usize,
    failed: Vec<String>,
    missing: Vec<String>,
    shards: usize,
    elapsed: Duration,
}

impl Report {
    fn of(cases: &[Case], outcomes: &[Outcome], shards: usize, elapsed: Duration) -> Self {
        let count = |status: Status| {
            outcomes
                .iter()
                .filter(|outcome| outcome.status == status)
                .count()
        };
        let reported = outcomes
            .iter()
            .map(|outcome| outcome.name.as_str())
            .collect::<BTreeSet<_>>();
        Self {
            tests: cases.len(),
            passed: count(Status::Passed),
            ignored: count(Status::Ignored),
            failed: outcomes
                .iter()
                .filter(|outcome| outcome.status == Status::Failed)
                .map(|outcome| outcome.name.clone())
                .collect(),
            missing: cases
                .iter()
                .map(|case| case.name.as_str())
                .filter(|name| !reported.contains(name))
                .map(str::to_owned)
                .collect(),
            shards,
            elapsed,
        }
    }

    fn print(&self) {
        self.failed
            .iter()
            .for_each(|name| println!("FAILED {name}"));
        self.missing
            .iter()
            .for_each(|name| println!("NOT RUN {name}"));
        println!(
            "{} tests: {} passed, {} failed, {} ignored, {} not run in {:.1}s across {} shards",
            self.tests,
            self.passed,
            self.failed.len(),
            self.ignored,
            self.missing.len(),
            self.elapsed.as_secs_f64(),
            self.shards,
        );
    }

    fn exit_code(&self) -> ExitCode {
        match (self.failed.is_empty(), self.missing.is_empty()) {
            (true, true) => ExitCode::SUCCESS,
            _ => ExitCode::FAILURE,
        }
    }
}

fn executables(cargo: &[String]) -> Result<Vec<PathBuf>> {
    let build = Command::new("cargo")
        .args(["test", "--locked"])
        .args(cargo)
        .args(["--no-run", "--message-format", "json"])
        .stderr(Stdio::inherit())
        .output()?;
    build
        .status
        .success()
        .then_some(())
        .ok_or_else(|| anyhow!("building the GPU tests failed"))?;
    Ok(String::from_utf8(build.stdout)?
        .lines()
        .filter_map(|line| serde_json::from_str::<Message>(line).ok())
        .filter(|message| {
            message.reason == "compiler-artifact"
                && message.profile.as_ref().is_some_and(|profile| profile.test)
        })
        .filter_map(|message| message.executable)
        .collect())
}

fn isolated(executables: Vec<PathBuf>, directory: &Path) -> Result<Vec<PathBuf>> {
    match directory.exists() {
        true => fs::remove_dir_all(directory)?,
        false => (),
    }
    fs::create_dir_all(directory)?;
    let directory = directory.canonicalize()?;
    executables
        .into_iter()
        .map(|executable| {
            let copy = directory.join(executable.file_name().context("a test has no file name")?);
            fs::copy(&executable, &copy)?;
            Ok(copy)
        })
        .collect()
}

fn selected(cases: Vec<Case>, only: &[String]) -> Result<Vec<Case>> {
    match only {
        [] => Ok(cases),
        only => only
            .iter()
            .map(|name| {
                cases
                    .iter()
                    .find(|case| case.name == *name)
                    .cloned()
                    .with_context(|| format!("no test is named {name}"))
            })
            .collect(),
    }
}

fn listed(executable: &Path) -> Result<Vec<Case>> {
    let listing = Command::new(executable).arg("--list").output()?;
    Ok(String::from_utf8(listing.stdout)?
        .lines()
        .filter_map(|line| line.strip_suffix(": test"))
        .map(|name| Case {
            executable: executable.to_path_buf(),
            name: name.to_owned(),
        })
        .collect())
}

fn balanced(mut cases: Vec<Case>, shards: NonZeroUsize, timings: &Timings) -> Vec<Shard> {
    cases.sort_by(|a, b| {
        timings
            .seconds(&b.name)
            .total_cmp(&timings.seconds(&a.name))
    });
    cases
        .into_iter()
        .fold(vec![Shard::default(); shards.get()], |mut shards, case| {
            let lightest = shards
                .iter_mut()
                .min_by(|a, b| a.load.total_cmp(&b.load))
                .expect("a run holds at least one shard");
            lightest.load += timings.seconds(&case.name);
            lightest.cases.push(case);
            shards
        })
        .into_iter()
        .filter(|shard| !shard.cases.is_empty())
        .collect()
}

fn run_executable(executable: &Path, names: &[&str], log: &mut File) -> Result<Vec<Outcome>> {
    let mut child = Command::new(executable)
        .args(["--test-threads=1", "--color", "never", "--exact"])
        .args(names)
        .stdout(Stdio::piped())
        .stderr(Stdio::from(log.try_clone()?))
        .spawn()?;
    let stdout = child
        .stdout
        .take()
        .context("the test output pipe is missing")?;
    let mut previous = Instant::now();
    let outcomes = BufReader::new(stdout)
        .lines()
        .map(|line| -> Result<Option<Outcome>> {
            let line = line?;
            writeln!(log, "{line}")?;
            let now = Instant::now();
            let outcome = Outcome::parse(&line, now - previous);
            previous = match (&outcome, line.starts_with("running ")) {
                (Some(_), _) | (None, true) => now,
                (None, false) => previous,
            };
            Ok(outcome)
        })
        .filter_map(Result::transpose)
        .collect::<Result<Vec<_>>>()?;
    child.wait()?;
    Ok(outcomes)
}

fn run_shard(index: usize, shard: &Shard, output: &Path) -> Result<Vec<Outcome>> {
    let mut log = File::create(output.join(format!("shard-{index}.log")))?;
    shard
        .cases
        .iter()
        .map(|case| case.executable.as_path())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .map(|executable| {
            let names = shard
                .cases
                .iter()
                .filter(|case| case.executable == executable)
                .map(|case| case.name.as_str())
                .collect::<Vec<_>>();
            run_executable(executable, &names, &mut log)
        })
        .collect::<Result<Vec<_>>>()
        .map(|outcomes| outcomes.into_iter().flatten().collect())
}

fn main() -> Result<ExitCode> {
    let arguments = Arguments::parse();
    let started = Instant::now();
    fs::create_dir_all(&arguments.output)?;
    let executables = isolated(
        executables(&arguments.cargo)?,
        &arguments.output.join("executables"),
    )?;
    let cases = selected(
        executables
            .iter()
            .map(|executable| listed(executable))
            .collect::<Result<Vec<_>>>()?
            .concat(),
        &arguments.only,
    )?;
    let timings = Timings::load(&arguments.times)?;
    let shards = balanced(cases.clone(), arguments.shards, &timings);
    let output = arguments.output.as_path();
    let outcomes = thread::scope(|scope| {
        shards
            .iter()
            .enumerate()
            .map(|(index, shard)| scope.spawn(move || run_shard(index, shard, output)))
            .collect::<Vec<_>>()
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .map_err(|_| anyhow!("a test shard panicked"))?
            })
            .collect::<Result<Vec<_>>>()
    })?
    .into_iter()
    .flatten()
    .collect::<Vec<_>>();
    timings.updated(&outcomes).save(&arguments.times)?;
    let report = Report::of(&cases, &outcomes, shards.len(), started.elapsed());
    report.print();
    Ok(report.exit_code())
}
