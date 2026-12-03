use anyhow::{Result, anyhow};
use bad_econ::{
    cli::{Trials, canonical, write_pretty},
    simulation::{
        Device,
        analytics::{
            Coefficient, Contraction, DeviceOperator, DeviceVector, Diagnostic, SolveBudget,
            SparseMatrix,
        },
    },
};
use clap::Parser;
use serde::Serialize;
use std::{num::NonZeroU32, path::PathBuf};

const WARMUP_SOLVES: u32 = 2;

#[derive(Parser)]
struct Arguments {
    #[arg(long, value_delimiter = ',', default_value = "16,128,512")]
    sizes: Vec<usize>,
    #[arg(long, default_value = "128")]
    iterations: NonZeroU32,
    #[arg(long, default_value = "10")]
    repeats: NonZeroU32,
    #[arg(long, default_value = "3")]
    trials: NonZeroU32,
    #[arg(long, default_value_t = 64)]
    workgroup: u32,
    #[arg(long)]
    output: PathBuf,
}

#[derive(Serialize)]
struct SolveReport<'a> {
    rows: usize,
    device: &'a str,
    workgroup: u32,
    iterations: u32,
    repeats_per_trial: u32,
    warmup_solves: u32,
    milliseconds_per_solve: Vec<f64>,
    result: serde_json::Value,
}

fn main() -> Result<()> {
    let args = Arguments::parse();
    let device = Device::headless(args.workgroup)?;
    args.sizes
        .iter()
        .try_fold(Vec::new(), |mut reports, &rows| -> Result<_> {
            reports.push(measure(&device, rows, &args)?);
            write_pretty(&args.output, &reports)?;
            Ok(reports)
        })
        .map(drop)
}

fn measure(device: &Device, rows: usize, args: &Arguments) -> Result<serde_json::Value> {
    match rows {
        0 | 1 => Err(anyhow!("benchmark dimensions must be at least two")),
        _ => Ok(()),
    }?;
    let entries = (0..rows)
        .flat_map(|row| {
            [row, (row + 1) % rows].map(|column| Coefficient {
                row,
                column,
                numerator: 1,
                denominator: 4,
            })
        })
        .collect();
    let operator = DeviceOperator::new(device, &SparseMatrix::new(rows, rows, entries)?);
    let rhs = DeviceVector::from_ticks(device, &vec![1000; rows])?;
    let certificate = Contraction::new(1, 2, vec![1; rows])?;
    let budget = SolveBudget {
        iterations: args.iterations.get(),
        weighted_tolerance: 2,
    };
    let solve = || operator.solve(device, &rhs, &certificate, budget);
    let reference = solve()?.read(device)?;
    let expected = 2000.0 * (1.0 - 0.5f64.powf(f64::from(budget.iterations)));
    let close = |value: f64| (value - expected).abs() <= 2.0;
    match &reference {
        Diagnostic::Available(values)
            if values
                .values
                .iter()
                .all(|value| close(value.lower as f64) && close(value.upper as f64)) =>
        {
            Ok(())
        }
        Diagnostic::Available(_) => Err(anyhow!(
            "solver result differs from the independent reference"
        )),
        _ => Err(anyhow!("benchmark solve was not available")),
    }?;
    let reference = serde_json::to_value(reference)?;
    solve()?;
    device.sync()?;
    let milliseconds = Trials {
        trials: args.trials,
        repeats: args.repeats,
    }
    .milliseconds_per_repeat(|mut repeats| {
        repeats.try_for_each(|_| solve().map(drop))?;
        device.sync()
    })
    .map(|milliseconds| {
        let milliseconds = milliseconds?;
        match serde_json::to_value(solve()?.read(device)?)? == reference {
            true => Ok(milliseconds),
            false => Err(anyhow!("benchmark solve changed across trials")),
        }
    })
    .collect::<Result<Vec<_>>>()?;
    eprintln!("{rows} rows: {milliseconds:?} ms/solve");
    canonical(&SolveReport {
        rows,
        device: &device.name,
        workgroup: args.workgroup,
        iterations: budget.iterations,
        repeats_per_trial: args.repeats.get(),
        warmup_solves: WARMUP_SOLVES,
        milliseconds_per_solve: milliseconds,
        result: reference,
    })
}
