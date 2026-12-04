use anyhow::{Result, anyhow};
use bad_econ::{
    cli::{Trials, canonical, write_pretty},
    domain::{Experiment, ObservationSnapshot, Scenario},
    simulation::{Device, Simulation},
};
use clap::Parser;
use serde::Serialize;
use std::{num::NonZeroU32, path::PathBuf};

#[derive(Parser)]
struct Arguments {
    #[arg(long, value_delimiter = ',', default_value = "10000,100000,1000000")]
    sizes: Vec<u32>,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[arg(long, default_value_t = 64)]
    workgroup: u32,
    #[arg(long, default_value_t = 2)]
    warmup_days: u32,
    #[arg(long, default_value = "10")]
    repeats: NonZeroU32,
    #[arg(long, default_value = "3")]
    trials: NonZeroU32,
    #[arg(long)]
    output: PathBuf,
}

#[derive(Serialize)]
struct ObservationReport<'a> {
    households: u32,
    firms: u64,
    device: &'a str,
    workgroup: u32,
    warmup_days: u32,
    repeats_per_trial: u32,
    milliseconds_per_observation: Vec<f64>,
    scenario_hash: String,
    state_hash: String,
    snapshot: ObservationSnapshot,
}

fn main() -> Result<()> {
    let args = Arguments::parse();
    args.sizes
        .iter()
        .try_fold(Vec::new(), |mut reports, &households| -> Result<_> {
            reports.push(measure(households, &args)?);
            write_pretty(&args.output, &reports)?;
            Ok(reports)
        })
        .map(drop)
}

fn measure(households: u32, args: &Arguments) -> Result<serde_json::Value> {
    let device = Device::headless(args.workgroup)?;
    let scenario = Scenario::industrial(households, args.seed, Experiment::Baseline)?;
    let mut simulation = Simulation::new(scenario, device)?;
    (0..args.warmup_days).try_for_each(|_| simulation.advance())?;
    let expected = simulation.observe()?;
    let before = simulation.download()?.digest();
    simulation.observe()?;
    let milliseconds = Trials {
        trials: args.trials,
        repeats: args.repeats,
    }
    .milliseconds_per_repeat(|mut repeats| {
        repeats.try_for_each(|_| match simulation.observe()? == expected {
            true => Ok(()),
            false => Err(anyhow!("audit snapshot changed across observations")),
        })?;
        simulation.device.sync()
    })
    .collect::<Result<Vec<_>>>()?;
    let after = simulation.download()?.digest();
    match before == after {
        true => Ok(()),
        false => Err(anyhow!("audit observations changed simulation state")),
    }?;
    eprintln!("{households} households: {milliseconds:?} ms/observation");
    canonical(&ObservationReport {
        households,
        firms: expected.firms,
        device: &simulation.device.name,
        workgroup: args.workgroup,
        warmup_days: args.warmup_days,
        repeats_per_trial: args.repeats.get(),
        milliseconds_per_observation: milliseconds,
        scenario_hash: simulation.scenario.fingerprint()?,
        state_hash: after,
        snapshot: expected,
    })
}
