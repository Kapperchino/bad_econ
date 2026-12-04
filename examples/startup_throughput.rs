use anyhow::Result;
use bad_econ::{
    cli::{DayTiming, canonical, write_pretty},
    domain::{CohortSizes, Economy, Experiment, ObservationSnapshot, Scenario},
    simulation::{Device, Simulation},
};
use clap::Parser;
use serde::Serialize;
use std::{path::PathBuf, time::Instant};

#[derive(Parser)]
struct Arguments {
    #[arg(long, value_delimiter = ',', default_value = "1000000")]
    sizes: Vec<u32>,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[arg(long, default_value_t = 64)]
    workgroup: u32,
    #[arg(long, default_value_t = 3)]
    days: u32,
    #[arg(long)]
    output: PathBuf,
}

#[derive(Serialize)]
struct StartupReport<'a> {
    people: u32,
    population_rows: usize,
    device: &'a str,
    scenario_seconds: f64,
    device_seconds: f64,
    simulation_seconds: f64,
    startup_seconds: f64,
    scenario_hash: String,
    final_state_hash: String,
    snapshot: &'a ObservationSnapshot,
    daily: Vec<DayTiming>,
}

fn main() -> Result<()> {
    let args = Arguments::parse();
    args.sizes
        .iter()
        .try_fold(Vec::new(), |mut reports, &people| -> Result<_> {
            reports.push(measure(people, &args)?);
            write_pretty(&args.output, &reports)?;
            Ok(reports)
        })
        .map(drop)
}

fn measure(people: u32, args: &Arguments) -> Result<serde_json::Value> {
    let start = Instant::now();
    let scenario = Scenario::for_people(
        people,
        CohortSizes::default(),
        Economy::Industrial,
        args.seed,
        Experiment::Baseline,
    )?;
    let scenario_seconds = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let device = Device::headless(args.workgroup)?;
    let device_seconds = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let mut simulation = Simulation::new(scenario, device)?;
    simulation.device.sync()?;
    let simulation_seconds = start.elapsed().as_secs_f64();
    let startup_seconds = scenario_seconds + device_seconds + simulation_seconds;
    eprintln!(
        "{people} people: {startup_seconds:.3}s (scenario {scenario_seconds:.3}s, device {device_seconds:.3}s, simulation {simulation_seconds:.3}s)"
    );
    let daily = (0..args.days)
        .map(|_| {
            let timing = DayTiming::measure(&mut simulation, Simulation::advance)?;
            eprintln!(
                "{people} people day {}: {:.3}s",
                timing.day,
                timing.seconds.as_secs_f64()
            );
            Ok(timing)
        })
        .collect::<Result<Vec<_>>>()?;
    let scenario_hash = simulation.scenario.fingerprint()?;
    let final_state_hash = simulation.download()?.digest();
    canonical(&StartupReport {
        people,
        population_rows: simulation.scenario.population_rows(),
        device: &simulation.device.name,
        scenario_seconds,
        device_seconds,
        simulation_seconds,
        startup_seconds,
        scenario_hash,
        final_state_hash,
        snapshot: &simulation.snapshot,
        daily,
    })
}
