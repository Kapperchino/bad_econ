use anyhow::Result;
use bad_econ::{
    cli::{self, CohortArgs},
    domain::*,
};
use clap::{Parser, ValueEnum, builder::TypedValueParser};
use mimalloc::MiMalloc;
use std::{
    num::NonZeroU32,
    path::{Path, PathBuf},
};

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

#[derive(Parser)]
#[command(about = "An exact spatial industrial economy", version)]
struct Cli {
    #[arg(value_enum, default_value_t = Mode::Run)]
    mode: Mode,
    #[arg(long, default_value_t = 10_000, conflicts_with = "households")]
    people: u32,
    #[arg(long, help = "Generate a legacy household-based population", conflicts_with_all = ["worker_cohort_size", "farmer_cohort_size"])]
    households: Option<u32>,
    #[command(flatten)]
    cohorts: CohortArgs,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[arg(long, value_enum, default_value_t = Experiment::Baseline)]
    experiment: Experiment,
    #[arg(long, value_enum, default_value_t = Economy::Industrial)]
    economy: Economy,
    #[arg(long)]
    scenario: Option<PathBuf>,
    #[arg(long)]
    analysis: Option<PathBuf>,
    #[arg(long, default_value_t = 10)]
    days: u32,
    #[arg(long, default_value_t = 2)]
    warmup: u32,
    #[arg(long, default_value_t = 64)]
    workgroup: u32,
    #[arg(long, value_enum, default_value_t = Backend::Gpu)]
    backend: Backend,
    #[arg(long)]
    restore: Option<PathBuf>,
    #[arg(long)]
    checkpoint: Option<PathBuf>,
    #[arg(long)]
    output: Option<PathBuf>,
    #[arg(long)]
    trajectory: Option<PathBuf>,
    #[cfg(feature = "compute")]
    #[arg(
        long,
        help = "Write CubeCL GPU kernel timings and dispatch details to PATH"
    )]
    kernel_profile: Option<PathBuf>,
    #[arg(long, default_value = "0", value_parser = clap::value_parser!(u32).map(CheckpointInterval::from))]
    checkpoint_every: CheckpointInterval,
    #[arg(long, value_delimiter = ',', default_value = "10000,100000,1000000")]
    sizes: Vec<u32>,
}
#[derive(Clone, Copy, ValueEnum)]
enum Mode {
    Run,
    Scenario,
    Replay,
    Benchmark,
    View,
    ViewCheck,
    Analyze,
}
#[derive(Clone, Copy, ValueEnum)]
enum Backend {
    Cpu,
    Gpu,
}
#[derive(Clone, Copy)]
#[cfg_attr(not(feature = "compute"), allow(dead_code))]
struct CheckpointInterval(Option<NonZeroU32>);
impl From<u32> for CheckpointInterval {
    fn from(days: u32) -> Self {
        Self(NonZeroU32::new(days))
    }
}
#[derive(Clone, Copy)]
enum PopulationMode {
    People(CohortSizes),
    Households,
}
#[cfg_attr(not(feature = "compute"), allow(dead_code))]
enum Workload {
    Run(Scenario),
    Replay(Scenario),
    Benchmark(Scenario),
    Analyze,
}
impl Cli {
    fn population_mode(&self) -> PopulationMode {
        match self.households {
            Some(_) => PopulationMode::Households,
            None => PopulationMode::People(self.cohorts.sizes()),
        }
    }

    fn population(&self) -> u32 {
        self.households.unwrap_or(self.people)
    }

    fn generated_scenario(&self, size: u32) -> Result<Scenario> {
        match (self.population_mode(), self.economy) {
            (PopulationMode::People(cohorts), economy) => {
                Scenario::for_people(size, cohorts, economy, self.seed, self.experiment)
            }
            (PopulationMode::Households, Economy::Industrial) => {
                Scenario::industrial(size, self.seed, self.experiment)
            }
            (PopulationMode::Households, Economy::Agrarian) => {
                Scenario::baseline(size, self.seed, self.experiment)
            }
        }
    }

    fn configured(&self, config: ScenarioConfig) -> ScenarioConfig {
        ScenarioConfig {
            people: config
                .people
                .or_else(|| self.cohorts.specified().then_some(config.households)),
            cohort_sizes: self.cohorts.over(config.cohort_sizes),
            ..config
        }
    }

    fn launch_scenario(&self) -> Result<Scenario> {
        match &self.scenario {
            Some(path) => {
                Scenario::new(self.configured(serde_json::from_slice(&std::fs::read(path)?)?))
            }
            None => self.generated_scenario(self.population()),
        }
    }
}
fn main() -> Result<()> {
    let args = Cli::parse();
    #[cfg(feature = "compute")]
    if let Some(path) = &args.kernel_profile {
        workloads::profile_kernels(path);
    }
    match args.mode {
        Mode::Scenario => output(args.output.as_deref(), args.launch_scenario()?.config()),
        Mode::Run => compute(Workload::Run(args.launch_scenario()?), &args),
        Mode::Replay => compute(Workload::Replay(args.launch_scenario()?), &args),
        Mode::Benchmark => compute(Workload::Benchmark(args.launch_scenario()?), &args),
        Mode::View | Mode::ViewCheck => view(args.launch_scenario()?, args.workgroup, args.mode),
        Mode::Analyze => compute(Workload::Analyze, &args),
    }
}
#[cfg(feature = "compute")]
fn compute(workload: Workload, args: &Cli) -> Result<()> {
    match workload {
        Workload::Run(scenario) => workloads::run(scenario, args),
        Workload::Replay(scenario) => workloads::replay(scenario, args),
        Workload::Benchmark(scenario) => workloads::benchmark(scenario, args),
        Workload::Analyze => workloads::analyze(args),
    }
}
#[cfg(not(feature = "compute"))]
fn compute(_: Workload, _: &Cli) -> Result<()> {
    Err(anyhow::anyhow!("build with the compute feature"))
}
#[cfg(feature = "compute")]
mod workloads {
    use super::{Backend, CheckpointInterval, Cli, output};
    use anyhow::{Context, Result, anyhow};
    use bad_econ::{
        arithmetic,
        cli::{DayRecord, DayTiming, canonical},
        domain::{property::PropertySnapshot, *},
        runtime::PhaseTiming,
        simulation::{Device, MemoryBudget, Simulation, Trace, analytics::AnalysisRequest},
    };
    use cubecl::MemoryUsage;
    use serde::Serialize;
    use std::{io::Write, num::NonZeroU32, path::Path, time::Instant};

    impl Backend {
        fn device(self, workgroup: u32) -> Result<Device> {
            match self {
                Self::Cpu => Device::cpu(workgroup),
                Self::Gpu => Device::headless(workgroup),
            }
        }
    }

    impl Cli {
        fn simulation(&self, scenario: Scenario) -> Result<Simulation> {
            let device = self.backend.device(self.workgroup)?;
            match &self.restore {
                Some(path) => Simulation::from_checkpoint(
                    serde_json::from_slice(&std::fs::read(path)?)?,
                    device,
                ),
                None => Simulation::new(scenario, device),
            }
        }
    }

    impl CheckpointInterval {
        fn due(self, day: u64) -> bool {
            self.0
                .is_some_and(|days| day.is_multiple_of(u64::from(days.get())))
        }
    }

    #[derive(Serialize)]
    struct Provenance {
        state_hash_version: &'static str,
        profile: &'static str,
        policy_table_hash: String,
    }

    impl Provenance {
        fn current() -> Self {
            Self {
                state_hash_version: STATE_HASH_VERSION,
                profile: arithmetic::PROFILE,
                policy_table_hash: arithmetic::table_hash(),
            }
        }
    }

    #[derive(Serialize)]
    struct RunReport<'a> {
        property: Option<PropertySnapshot>,
        backend: &'a str,
        startup_seconds: f64,
        seconds: f64,
        snapshot: &'a ObservationSnapshot,
        opening: &'a InitialTotals,
        last_day_phases: &'a [PhaseTiming],
        readback_bytes: u64,
        memory: MemoryUsage,
        memory_budget_bytes: u64,
        memory_budget: &'a MemoryBudget,
    }

    #[derive(Serialize)]
    struct ReplayReport<'a> {
        days: u32,
        workgroup: u32,
        state_hash: String,
        scenario_hash: String,
        device: &'a str,
        #[serde(flatten)]
        provenance: Provenance,
    }

    #[derive(Serialize)]
    struct BenchmarkReport<'a> {
        population_rows: usize,
        people: u64,
        firms: u32,
        scenario: &'a ScenarioConfig,
        scenario_hash: String,
        device: &'a str,
        workgroup: u32,
        days: NonZeroU32,
        starting_day: u64,
        warmup_days: u32,
        startup_seconds: f64,
        first_day_seconds: Option<f64>,
        seconds: f64,
        days_per_second: f64,
        readback_bytes: u64,
        final_state_hash: String,
        #[serde(flatten)]
        provenance: Provenance,
        estimated_bytes: u64,
        memory_budget_bytes: u64,
        memory_budget: &'a MemoryBudget,
        daily: Vec<DayRecord>,
        snapshot: &'a ObservationSnapshot,
    }

    pub(super) fn profile_kernels(path: &Path) {
        use cubecl::config::{CubeClRuntimeConfig, RuntimeConfig, profiling::ProfilingLogLevel};
        let mut config = CubeClRuntimeConfig::from_current_dir().override_from_env();
        config.profiling.logger.level = ProfilingLogLevel::Full;
        config.profiling.logger.file = Some(path.to_path_buf());
        config.profiling.logger.append = false;
        CubeClRuntimeConfig::set(config);
    }

    pub(super) fn analyze(args: &Cli) -> Result<()> {
        let path = args
            .analysis
            .as_ref()
            .context("analyze requires --analysis PATH")?;
        let request: AnalysisRequest = serde_json::from_slice(&std::fs::read(path)?)?;
        let device = args.backend.device(args.workgroup)?;
        output(args.output.as_deref(), &request.run(&device)?)
    }

    pub(super) fn run(scenario: Scenario, args: &Cli) -> Result<()> {
        let startup = Instant::now();
        let mut simulation = args.simulation(scenario)?;
        let startup_seconds = startup.elapsed().as_secs_f64();
        let mut trajectory = args
            .trajectory
            .as_ref()
            .map(std::fs::File::create)
            .transpose()?
            .map(std::io::BufWriter::new);
        let start = Instant::now();
        (0..args.days).try_for_each(|_| -> Result<()> {
            simulation.advance()?;
            eprintln!(
                "day {}: living={} births={} deaths={:?} employed={} shortage={} elapsed={:.3}s",
                simulation.snapshot.day,
                simulation.snapshot.population.living,
                simulation.snapshot.population.births,
                simulation.snapshot.population.deaths,
                simulation.snapshot.employed,
                simulation.snapshot.shortages,
                start.elapsed().as_secs_f64()
            );
            if let Some(trajectory) = &mut trajectory {
                serde_json::to_writer(&mut *trajectory, &simulation.snapshot)?;
                trajectory.write_all(b"\n")?;
                trajectory.flush()?;
            }
            if let Some(path) = args
                .checkpoint
                .as_ref()
                .filter(|_| args.checkpoint_every.due(simulation.snapshot.day))
            {
                std::fs::write(path, serde_json::to_vec(&simulation.checkpoint()?)?)?;
            }
            Ok(())
        })?;
        let property = simulation.property_snapshot()?;
        output(
            args.output.as_deref(),
            &RunReport {
                property,
                backend: &simulation.device.name,
                startup_seconds,
                seconds: start.elapsed().as_secs_f64(),
                snapshot: &simulation.snapshot,
                opening: simulation.scenario.opening_totals(),
                last_day_phases: &simulation.timings,
                readback_bytes: simulation.readback_bytes(),
                memory: simulation.memory_usage(),
                memory_budget_bytes: simulation.device.memory_budget.bytes(),
                memory_budget: &simulation.device.memory_budget,
            },
        )?;
        if let Some(path) = &args.checkpoint {
            std::fs::write(path, serde_json::to_vec(&simulation.checkpoint()?)?)?;
        }
        Ok(())
    }

    pub(super) fn replay(scenario: Scenario, args: &Cli) -> Result<()> {
        let mut cpu = Simulation::new(scenario.clone(), Device::cpu(args.workgroup)?)?;
        let mut gpu = Simulation::new(scenario, Device::headless(args.workgroup)?)?;
        (0..args.days).try_for_each(|day| -> Result<()> {
            Phase::ALL.into_iter().try_for_each(|phase| {
                let expected = cpu.phase(phase, Trace::Record)?;
                let actual = gpu.phase(phase, Trace::Record)?;
                let state = gpu.download()?;
                match expected.decisions == actual.decisions && state == cpu.download()? {
                    true => Ok(()),
                    false => Err(anyhow!("replay divergence: day {day}, {phase:?}")),
                }
            })?;
            eprintln!("day {day}: identical decisions and state after all nine phases");
            Ok(())
        })?;
        output(
            args.output.as_deref(),
            &ReplayReport {
                days: args.days,
                workgroup: args.workgroup,
                state_hash: cpu.download()?.digest(),
                scenario_hash: cpu.scenario.fingerprint()?,
                device: &gpu.device.name,
                provenance: Provenance::current(),
            },
        )
    }

    pub(super) fn benchmark(scenario: Scenario, args: &Cli) -> Result<()> {
        let days =
            NonZeroU32::new(args.days).ok_or_else(|| anyhow!("benchmark days must be positive"))?;
        let scenarios = match (&args.scenario, &args.restore) {
            (None, None) => args
                .sizes
                .iter()
                .map(|&size| args.generated_scenario(size))
                .collect::<Result<Vec<_>>>()?,
            _ => vec![scenario],
        };
        scenarios
            .into_iter()
            .try_fold(Vec::new(), |mut reports, scenario| -> Result<_> {
                reports.push(measure(scenario, days, args)?);
                output(args.output.as_deref(), &reports)?;
                Ok(reports)
            })
            .map(drop)
    }

    fn measure(scenario: Scenario, days: NonZeroU32, args: &Cli) -> Result<serde_json::Value> {
        let startup = Instant::now();
        let mut simulation = args.simulation(scenario)?;
        simulation.device.sync()?;
        let startup_seconds = startup.elapsed().as_secs_f64();
        let population_rows = simulation.scenario.population_rows();
        let people = simulation.snapshot.population.living;
        let estimate = simulation.scenario.memory_estimate();
        let fingerprint = simulation.scenario.fingerprint()?;
        let warmup_seconds = warm_up(&mut simulation, args.warmup)?;
        let starting_day = simulation.snapshot.day;
        let start = Instant::now();
        let readback_before = simulation.readback_bytes();
        let daily = (0..days.get())
            .map(|_| {
                let record = DayTiming::measure(&mut simulation, Simulation::benchmark_day)?
                    .with_memory(&simulation);
                eprintln!(
                    "{people} people in {population_rows} population accounts day {}: {:.3}s, reserved={} bytes",
                    record.timing.day,
                    record.timing.seconds.as_secs_f64(),
                    record.memory.bytes_reserved
                );
                Ok(record)
            })
            .collect::<Result<Vec<_>>>()?;
        let seconds = start.elapsed().as_secs_f64();
        let first_day_seconds = warmup_seconds.or_else(|| {
            daily
                .first()
                .map(|record| record.timing.seconds.as_secs_f64())
        });
        let readback_bytes = simulation.readback_bytes() - readback_before;
        let final_state_hash = simulation.download()?.digest();
        canonical(&BenchmarkReport {
            population_rows,
            people,
            firms: simulation.scenario.config().firms,
            scenario: simulation.scenario.config(),
            scenario_hash: fingerprint,
            device: &simulation.device.name,
            workgroup: args.workgroup,
            days,
            starting_day,
            warmup_days: args.warmup,
            startup_seconds,
            first_day_seconds,
            seconds,
            days_per_second: f64::from(days.get()) / seconds,
            readback_bytes,
            final_state_hash,
            provenance: Provenance::current(),
            estimated_bytes: estimate,
            memory_budget_bytes: simulation.device.memory_budget.bytes(),
            memory_budget: &simulation.device.memory_budget,
            daily,
            snapshot: &simulation.snapshot,
        })
    }

    fn warm_up(simulation: &mut Simulation, days: u32) -> Result<Option<f64>> {
        let synchronized = [0, days.saturating_sub(1)];
        (0..days).try_fold(None, |first, day| {
            let start = Instant::now();
            simulation.advance()?;
            match synchronized.contains(&day) {
                true => simulation.device.sync(),
                false => Ok(()),
            }?;
            Ok(first.or_else(|| Some(start.elapsed().as_secs_f64())))
        })
    }
}
#[cfg(feature = "viewer")]
fn view(scenario: Scenario, workgroup: u32, mode: Mode) -> Result<()> {
    use bad_econ::viewer::ViewMode;
    bad_econ::viewer::run(
        scenario,
        workgroup,
        match mode {
            Mode::ViewCheck => ViewMode::Verify,
            _ => ViewMode::Interactive,
        },
    )
}
#[cfg(not(feature = "viewer"))]
fn view(_: Scenario, _: u32, _: Mode) -> Result<()> {
    Err(anyhow::anyhow!("build with --features viewer"))
}
fn output(path: Option<&Path>, value: &impl serde::Serialize) -> Result<()> {
    let json = cli::pretty(value)?;
    match path {
        Some(path) => {
            path.parent()
                .filter(|parent| !parent.as_os_str().is_empty())
                .map(std::fs::create_dir_all)
                .transpose()?;
            std::fs::write(path, json)?;
        }
        None => println!("{json}"),
    };
    Ok(())
}
