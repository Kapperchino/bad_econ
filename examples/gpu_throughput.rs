use anyhow::{Context, Result, anyhow};
use bad_econ::{
    cli::{CohortArgs, DayRecord, DayTiming, canonical, write_pretty},
    domain::{Checkpoint, CohortSizes, Economy, Experiment, STATE_HASH_VERSION, Scenario},
    simulation::{Device, Simulation},
};
use clap::Parser;
use mimalloc::MiMalloc;
use serde::Serialize;
use std::{
    num::NonZeroU32,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

#[derive(Parser)]
struct Arguments {
    #[arg(long, value_delimiter = ',', default_value = "10000,100000,1000000")]
    sizes: Vec<u32>,
    #[command(flatten)]
    cohorts: CohortArgs,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[arg(long, default_value_t = 64)]
    workgroup: u32,
    #[arg(long, default_value_t = 2)]
    warmup: u32,
    #[arg(long, default_value_t = 0)]
    start_day: u64,
    #[arg(long, default_value = "60")]
    days: NonZeroU32,
    #[arg(long)]
    max_day_ms: Option<NonZeroU32>,
    #[arg(long)]
    max_median_ms: Option<NonZeroU32>,
    #[arg(long)]
    output: PathBuf,
}

#[derive(Serialize)]
struct ThroughputReport<'a> {
    people: u32,
    seed: u64,
    population_rows: usize,
    cohort_sizes: CohortSizes,
    device: &'a str,
    workgroup: u32,
    days: u32,
    starting_day: u64,
    initial_day: u64,
    warmup_days: u32,
    preflight_days: u32,
    preflight_seconds: f64,
    preflight_state_hash: String,
    startup_seconds: f64,
    seconds: f64,
    max_day_milliseconds: f64,
    median_day_milliseconds: f64,
    target_day_milliseconds: Option<NonZeroU32>,
    target_median_milliseconds: Option<NonZeroU32>,
    readback_bytes: u64,
    device_read_calls: u64,
    final_state_hash: String,
    state_hash_version: &'static str,
    scenario_hash: String,
    estimated_bytes: u64,
    memory_budget_bytes: u64,
    daily: Vec<DayRecord>,
}

struct DayBudget {
    metric: &'static str,
    duration: Duration,
    limit: Option<NonZeroU32>,
}

impl DayBudget {
    fn check(&self, people: u32, report: &Path) -> Result<()> {
        match self
            .limit
            .filter(|limit| self.duration >= Duration::from_millis(u64::from(limit.get())))
        {
            Some(limit) => Err(anyhow!(
                "{people} people: {} day was {:.3} ms, exceeding the strict {} ms budget; report saved to {}",
                self.metric,
                self.duration.as_secs_f64() * 1000.0,
                limit,
                report.display(),
            )),
            None => Ok(()),
        }
    }
}

struct Measurement {
    report: serde_json::Value,
    budgets: [DayBudget; 2],
}

fn starting_simulation(scenario: Scenario, device: Device, day: u64) -> Result<Simulation> {
    let mut simulation = Simulation::new(scenario, device)?;
    match day {
        0 => Ok(simulation),
        _ => {
            let mut state = simulation.download()?;
            state.day = day;
            Simulation::from_checkpoint(
                Checkpoint::new(&simulation.scenario, &state)?,
                simulation.device.clone(),
            )
        }
    }
}

fn main() -> Result<()> {
    let args = Arguments::parse();
    let preflight_days = args
        .warmup
        .checked_add(args.days.get())
        .context("benchmark day count exhausted")?;
    args.sizes
        .iter()
        .try_fold(Vec::new(), |mut reports, &people| -> Result<_> {
            let measurement = measure(people, preflight_days, &args)?;
            reports.push(measurement.report);
            write_pretty(&args.output, &reports)?;
            measurement
                .budgets
                .iter()
                .try_for_each(|budget| budget.check(people, &args.output))?;
            Ok(reports)
        })
        .map(drop)
}

fn measure(people: u32, preflight_days: u32, args: &Arguments) -> Result<Measurement> {
    let days = args.days.get();
    let sizes = args.cohorts.sizes();
    let scenario = Scenario::for_people(
        people,
        sizes,
        Economy::Industrial,
        args.seed,
        Experiment::Baseline,
    )?;
    let device = Device::headless(args.workgroup)?;
    let preflight_start = Instant::now();
    let mut preflight = starting_simulation(scenario.clone(), device.clone(), args.start_day)?;
    (0..preflight_days).try_for_each(|_| preflight.advance())?;
    let expected_hash = preflight.download()?.digest();
    drop(preflight);
    device.sync()?;
    device.client.memory_cleanup()?;
    device.sync()?;
    let preflight_seconds = preflight_start.elapsed().as_secs_f64();
    let startup = Instant::now();
    let mut simulation = starting_simulation(scenario, device, args.start_day)?;
    simulation.device.sync()?;
    let startup_seconds = startup.elapsed().as_secs_f64();
    (0..args.warmup).try_for_each(|_| simulation.advance())?;
    simulation.device.sync()?;
    let starting_day = simulation.snapshot.day;
    let calls_before = Device::thread_readback_calls();
    let readback_before = simulation.readback_bytes();
    let start = Instant::now();
    let daily = (0..days)
        .map(|_| {
            let record =
                DayTiming::measure(&mut simulation, Simulation::advance)?.with_memory(&simulation);
            eprintln!(
                "{people} people day {}: {:.3}s, reserved={} bytes",
                record.timing.day,
                record.timing.seconds.as_secs_f64(),
                record.memory.bytes_reserved
            );
            Ok(record)
        })
        .collect::<Result<Vec<_>>>()?;
    let seconds = start.elapsed().as_secs_f64();
    let mut durations = daily
        .iter()
        .map(|record| record.timing.seconds)
        .collect::<Vec<_>>();
    durations.sort_unstable();
    let slowest = durations[durations.len() - 1];
    let median = (durations[(durations.len() - 1) / 2] + durations[durations.len() / 2]) / 2;
    let readback_bytes = simulation.readback_bytes() - readback_before;
    let read_calls = Device::thread_readback_calls() - calls_before;
    let final_state_hash = simulation.download()?.digest();
    match final_state_hash == expected_hash {
        true => Ok(()),
        false => Err(anyhow!(
            "preflight state hash {expected_hash} differs from measured hash {final_state_hash}"
        )),
    }?;
    let report = canonical(&ThroughputReport {
        people,
        seed: args.seed,
        population_rows: simulation.scenario.population_rows(),
        cohort_sizes: sizes,
        device: &simulation.device.name,
        workgroup: args.workgroup,
        days,
        starting_day,
        initial_day: args.start_day,
        warmup_days: args.warmup,
        preflight_days,
        preflight_seconds,
        preflight_state_hash: expected_hash,
        startup_seconds,
        seconds,
        max_day_milliseconds: slowest.as_secs_f64() * 1000.0,
        median_day_milliseconds: median.as_secs_f64() * 1000.0,
        target_day_milliseconds: args.max_day_ms,
        target_median_milliseconds: args.max_median_ms,
        readback_bytes,
        device_read_calls: read_calls,
        final_state_hash,
        state_hash_version: STATE_HASH_VERSION,
        scenario_hash: simulation.scenario.fingerprint()?,
        estimated_bytes: simulation.scenario.memory_estimate(),
        memory_budget_bytes: simulation.device.memory_budget.bytes(),
        daily,
    })?;
    Ok(Measurement {
        report,
        budgets: [
            DayBudget {
                metric: "slowest",
                duration: slowest,
                limit: args.max_day_ms,
            },
            DayBudget {
                metric: "median",
                duration: median,
                limit: args.max_median_ms,
            },
        ],
    })
}
