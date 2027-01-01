mod comparison;
pub(super) use comparison::ComparisonArgs;

use super::{Audits, DEFAULT_WORKGROUP, DayRecord, ScenarioArgs, read_json, warm_up, write_line};
use anyhow::{Context, Result};
use bad_econ_core::{Device, gpu::workload::RowPacking};
use bad_econ_domain::{Checkpoint, Restored, STATE_HASH_VERSION, arithmetic};
use bad_econ_simulation::{
    Simulation,
    runtime::{Audit, PhaseTiming},
};
use clap::Args;
use serde::{Deserialize, Serialize};
use std::{
    fs::File,
    io::{self, BufRead, BufWriter},
    num::NonZeroU32,
    path::PathBuf,
    time::Instant,
};

#[derive(Args)]
struct Opening {
    #[arg(long, conflicts_with_all = ["scenario", "people", "households", "groups", "firm_groups", "order_groups", "seed", "economy", "experiment", "labor", "laws"])]
    restore: Option<PathBuf>,
    #[command(flatten)]
    scenario: ScenarioArgs,
    #[arg(
        long,
        help = "Days to advance once before saving the start (default 2, or 0 with --restore)"
    )]
    warmup: Option<u32>,
    #[arg(long, help = "Write a new, validated checkpoint before measuring")]
    save_start: Option<PathBuf>,
}

#[derive(Args)]
pub(super) struct ReplayArgs {
    #[command(flatten)]
    diagnostics: bad_econ::cli::Diagnostics,
    #[command(flatten)]
    audits: Audits,
    #[command(flatten)]
    opening: Opening,
    #[arg(long, default_value_t = DEFAULT_WORKGROUP)]
    workgroup: u32,
    #[arg(long, default_value = "1")]
    days: NonZeroU32,
    #[arg(long, default_value = "1")]
    repeat: NonZeroU32,
    #[arg(
        long,
        help = "Run the entire window once before measuring to populate shader caches"
    )]
    prime: bool,
    #[arg(long, help = "Read one JSON request per line until EOF")]
    interactive: bool,
    #[arg(
        long,
        value_delimiter = ',',
        value_name = "SYSTEM",
        help = "Group eligible active rows by the count read by their filter"
    )]
    partition_by_count: Vec<String>,
    #[arg(long, conflicts_with_all=["partition_by_count","interactive"],help="Apply the winning row order from a matching DuckDB packing comparison")]
    packing_plan: Option<u64>,
}

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct Request {
    audit_every: Option<NonZeroU32>,
    days: Option<NonZeroU32>,
    workgroup: Option<u32>,
    repeat: Option<NonZeroU32>,
}

#[derive(Clone, Copy)]
struct Window {
    audits: Audits,
    workgroup: u32,
    days: NonZeroU32,
    repeat: NonZeroU32,
}

#[derive(Clone, Serialize, Deserialize, PartialEq, Eq)]
struct Start {
    device: String,
    people: Option<u32>,
    population_rows: usize,
    firm_rows: usize,
    starting_day: u64,
    scenario_hash: String,
    state_hash: String,
    state_hash_version: String,
    arithmetic: String,
    policy_table_hash: String,
}

struct Session {
    device: Device,
    point: Restored,
    start: Start,
}

impl Session {
    fn open(
        opening: &Opening,
        workgroup: u32,
        audits: Audits,
        partition_by_count: &[String],
    ) -> Result<Self> {
        let mut device = Device::headless(workgroup)?;
        device.row_packing = RowPacking::by_count(partition_by_count);
        let days = opening
            .warmup
            .unwrap_or(if opening.restore.is_some() { 0 } else { 2 });
        let point = match (&opening.restore, days) {
            (Some(path), 0) => read_json::<Checkpoint>(path)?.restore()?,
            _ => {
                let start = crate::Start::of(opening.restore.as_deref(), &opening.scenario)?;
                let mut simulation = start.simulation(device.for_replay(workgroup)?)?;
                warm_up(&mut simulation, days, audits)?;
                Restored {
                    scenario: simulation.scenario().clone(),
                    state: simulation.download()?,
                }
            }
        };
        if let Some(path) = &opening.save_start {
            path.parent().map(std::fs::create_dir_all).transpose()?;
            let checkpoint = Checkpoint::new(&point.scenario, &point.state)?;
            let file =
                File::create_new(path).with_context(|| format!("creating {}", path.display()))?;
            write_line(&mut BufWriter::new(file), &checkpoint)?;
        }
        let start = Start {
            device: device.name.clone(),
            people: point.scenario.config().people,
            population_rows: point.scenario.population_rows(),
            firm_rows: point.scenario.firm_rows(),
            starting_day: point.state.day,
            scenario_hash: point.scenario.fingerprint()?,
            state_hash: point.state.digest(),
            state_hash_version: STATE_HASH_VERSION.to_owned(),
            arithmetic: arithmetic::PROFILE.to_owned(),
            policy_table_hash: arithmetic::table_hash(),
        };
        Ok(Self {
            device,
            point,
            start,
        })
    }

    fn trial(&self, window: Window) -> Result<Trial> {
        self.trial_with(window, &self.device.row_packing)
    }

    fn trial_with(&self, window: Window, packing: &RowPacking) -> Result<Trial> {
        let clock = Instant::now();
        let mut device = self.device.for_replay(window.workgroup)?;
        device.row_packing = packing.clone();
        let mut simulation = Simulation::replay(&self.point, device)?;
        simulation.device().sync()?;
        let reset_seconds = clock.elapsed().as_secs_f64();
        eprintln!(
            "Starting {} day(s) from day {} with workgroup {}. Reset took {:.3}s.",
            window.days, self.start.starting_day, window.workgroup, reset_seconds
        );
        let before = simulation.readback_bytes();
        let daily = (0..window.days.get())
            .map(|index| {
                let audit = window
                    .audits
                    .window(simulation.day() + 1, window.days.get() - index);
                let record = DayRecord::measure(&mut simulation, audit)?;
                Ok(Day {
                    day: record.day,
                    audit: record.audit,
                    milliseconds: record.seconds * 1000.0,
                    phases: record.phases,
                    reserved_bytes: record.memory.reserved_bytes,
                    in_use_bytes: record.memory.in_use_bytes,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let readback_bytes = simulation.readback_bytes() - before;
        let final_state_hash = simulation.download()?.digest();
        Ok(Trial {
            reset_seconds,
            daily,
            readback_bytes,
            final_state_hash,
        })
    }

    fn measure(&self, window: Window, prime: Option<&Trial>) -> Result<Series> {
        let mut trials = Vec::new();
        for _ in 0..window.repeat.get() {
            let trial = self.trial(window)?;
            if let Some(first) = prime.or_else(|| trials.first()) {
                trial.matches(first, AuditSchedule::Fixed)?;
            }
            trials.push(trial);
        }
        Ok(Series::new(
            self.start.clone(),
            window.workgroup,
            Priming::of(prime),
            trials,
        ))
    }
}

impl ReplayArgs {
    fn measure(&self, session: &Session, request: Request) -> Result<Series> {
        let window = Window {
            audits: Audits {
                audit_every: request.audit_every.or(self.audits.audit_every),
            },
            days: request.days.unwrap_or(self.days),
            repeat: request.repeat.unwrap_or(self.repeat),
            workgroup: request.workgroup.unwrap_or(self.workgroup),
        };
        let prime = self.prime.then(|| session.trial(window)).transpose()?;
        session.measure(window, prime.as_ref())
    }

    pub(super) fn run(self) -> Result<()> {
        let mut session = Session::open(
            &self.opening,
            self.workgroup,
            self.audits,
            &self.partition_by_count,
        )?;
        if let Some(id) = self.packing_plan {
            session.device.row_packing =
                comparison::packing(&self.diagnostics, id, &session.start, self.workgroup)?;
        }
        match self.interactive {
            false => {
                let series = self.measure(&session, Request::default())?;
                let id = self.diagnostics.db().record(crate::Data::Replay, &series)?;
                println!(
                    "Run {id} median {:.3} ms/day, mean {:.3} ms/day",
                    series.median_day_ms, series.mean_day_ms
                );
                Ok(())
            }
            true => {
                let mut output = io::stdout().lock();
                write_line(&mut output, &serde_json::json!({"ready": session.start}))?;
                for line in io::stdin().lock().lines() {
                    let line = line?;
                    let result = serde_json::from_str(&line)
                        .map_err(Into::into)
                        .and_then(|request| self.measure(&session, request))
                        .and_then(|series| {
                            let id = self.diagnostics.db().record(crate::Data::Replay, &series)?;
                            Ok(serde_json::json!({
                                "run_id": id,
                                "median_day_ms": series.median_day_ms,
                                "mean_day_ms": series.mean_day_ms
                            }))
                        });
                    match result {
                        Ok(series) => write_line(&mut output, &series)?,
                        Err(error) => write_line(
                            &mut output,
                            &serde_json::json!({"error": format!("{error:#}")}),
                        )?,
                    }
                }
                Ok(())
            }
        }
    }
}

#[derive(Serialize, Deserialize)]
struct Day {
    day: u64,
    #[serde(default)]
    audit: Audit,
    milliseconds: f64,
    phases: Vec<PhaseTiming>,
    reserved_bytes: u64,
    in_use_bytes: u64,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    reset_seconds: f64,
    daily: Vec<Day>,
    readback_bytes: u64,
    final_state_hash: String,
}

enum AuditSchedule {
    Fixed,
    Varying,
}

impl Trial {
    fn matches(&self, other: &Self, schedule: AuditSchedule) -> Result<()> {
        (self.daily.len() == other.daily.len())
            .then_some(())
            .context("measured day counts differ")?;
        for (day, reference) in self.daily.iter().zip(&other.daily) {
            (day.day == reference.day && day.phases.len() == reference.phases.len())
                .then_some(())
                .with_context(|| format!("day or phase counts differ at day {}", reference.day))?;
            if let AuditSchedule::Fixed = schedule {
                (day.audit == reference.audit)
                    .then_some(())
                    .with_context(|| format!("audit modes differ at day {}", day.day))?;
            }
            for (a, b) in day.phases.iter().zip(&reference.phases) {
                (a.phase == b.phase && a.events == b.events && a.frontier_depth == b.frontier_depth)
                    .then_some(())
                    .with_context(|| format!(
                        "day {} {:?} has {} events and depth {}, expected {:?} with {} events and depth {}",
                        day.day, a.phase, a.events, a.frontier_depth, b.phase, b.events, b.frontier_depth
                    ))?;
            }
        }
        (self.final_state_hash == other.final_state_hash)
            .then_some(())
            .with_context(|| {
                format!(
                    "final state hashes differ ({} vs {})",
                    self.final_state_hash, other.final_state_hash
                )
            })
    }
}

#[derive(Serialize, Deserialize, PartialEq, Eq)]
enum Priming {
    Unprimed,
    Primed,
}

impl Priming {
    fn of(prime: Option<&Trial>) -> Self {
        match prime {
            Some(_) => Self::Primed,
            None => Self::Unprimed,
        }
    }
}

#[derive(Serialize, Deserialize)]
struct Series {
    start: Start,
    workgroup: u32,
    primed: Priming,
    median_day_ms: f64,
    mean_day_ms: f64,
    peak_reserved_bytes: u64,
    peak_in_use_bytes: u64,
    trials: Vec<Trial>,
}

impl Series {
    fn read(id: u64, diagnostics: &bad_econ::cli::Diagnostics) -> Result<Self> {
        let series: Self = diagnostics.read(id, crate::Data::Replay)?;
        let first = series.trials.first().context("replay has no trials")?;
        first.daily.first().context("replay has no measured days")?;
        Ok(series)
    }

    fn compare(&self, reference: &Self) -> Result<()> {
        let start = &self.start;
        let expected = &reference.start;
        (self.workgroup == reference.workgroup)
            .then_some(())
            .context("workgroup sizes differ")?;
        (start.starting_day == expected.starting_day
            && start.scenario_hash == expected.scenario_hash
            && start.population_rows == expected.population_rows
            && start.firm_rows == expected.firm_rows)
            .then_some(())
            .context("starting day or scenario differs")?;
        (start.arithmetic == expected.arithmetic
            && start.policy_table_hash == expected.policy_table_hash
            && start.state_hash_version == expected.state_hash_version)
            .then_some(())
            .context("arithmetic, policy table or state hash version differs")?;
        (start.state_hash == expected.state_hash)
            .then_some(())
            .with_context(|| {
                format!(
                    "day {} starting state hashes differ ({} vs {})",
                    start.starting_day, start.state_hash, expected.state_hash
                )
            })?;
        let first = reference
            .trials
            .first()
            .context("missing reference trial")?;
        self.trials
            .iter()
            .enumerate()
            .try_for_each(|(index, trial)| {
                trial
                    .matches(first, AuditSchedule::Fixed)
                    .with_context(|| format!("trial {}", index + 1))
            })
    }

    fn new(start: Start, workgroup: u32, primed: Priming, trials: Vec<Trial>) -> Self {
        let days = || trials.iter().flat_map(|trial| &trial.daily);
        let mut times = days().map(|day| day.milliseconds).collect::<Vec<_>>();
        times.sort_by(f64::total_cmp);
        let count = times.len();
        Self {
            start,
            workgroup,
            primed,
            median_day_ms: (times[(count - 1) / 2] + times[count / 2]) / 2.0,
            mean_day_ms: times.iter().sum::<f64>() / count as f64,
            peak_reserved_bytes: days()
                .map(|day| day.reserved_bytes)
                .max()
                .unwrap_or_default(),
            peak_in_use_bytes: days().map(|day| day.in_use_bytes).max().unwrap_or_default(),
            trials,
        }
    }
}

#[derive(Args)]
pub(super) struct ReplayChecks {
    #[command(flatten)]
    diagnostics: bad_econ::cli::Diagnostics,
    reference: u64,
    #[arg(required = true)]
    reports: Vec<u64>,
}

impl ReplayChecks {
    pub(super) fn run(self) -> Result<()> {
        let reference = Series::read(self.reference, &self.diagnostics)?;
        reference
            .compare(&reference)
            .context("inconsistent reference")?;
        for id in self.reports {
            let series = Series::read(id, &self.diagnostics)?;
            series
                .compare(&reference)
                .with_context(|| format!("comparing run {id}"))?;
            println!(
                "Run {id} matched run {} across {} trials on {}",
                self.reference,
                series.trials.len(),
                series.start.device
            );
        }
        Ok(())
    }
}
