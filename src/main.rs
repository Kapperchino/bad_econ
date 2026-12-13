use anyhow::{Context, Result};
use bad_econ_analytics::AnalysisRequest;
use bad_econ_compute::{Device, MemoryBudget};
use bad_econ_domain::{arithmetic, property::PropertySnapshot, *};
use bad_econ_simulation::{
    MemoryEstimate, Simulation, reporting::network::NetworkReport, runtime::PhaseTiming,
};
use clap::{Args, Parser, Subcommand, ValueEnum, builder::TypedValueParser};
use cubecl::MemoryUsage;
use mimalloc::MiMalloc;
use serde::{Serialize, de::DeserializeOwned};
use std::{
    fs::File,
    io::{BufWriter, Write},
    num::NonZeroU32,
    path::{Path, PathBuf},
    time::Instant,
};

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

#[derive(Parser)]
#[command(
    about = "An exact spatial industrial economy",
    version,
    args_conflicts_with_subcommands = true
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
    #[command(flatten)]
    run: RunArgs,
}

#[derive(Subcommand)]
enum Command {
    #[command(about = "Advance the economy and report the last day")]
    Run(RunArgs),
    #[command(about = "Print the scenario configuration")]
    Scenario(ExportArgs),
    #[command(about = "Print the compiled day schedule and the reason for each step")]
    ExplainSchedule(ScenarioArgs),
    #[command(about = "Measure startup and daily throughput")]
    Benchmark(BenchmarkArgs),
    #[cfg(feature = "viewer")]
    #[command(about = "Open the interactive viewer")]
    View(ViewArgs),
    #[cfg(feature = "viewer")]
    #[command(about = "Drive the viewer through its scripted self-check")]
    ViewCheck(ViewArgs),
    #[command(about = "Run an analysis request")]
    Analyze(AnalyzeArgs),
}

#[derive(Args, Clone, Copy)]
struct CohortArgs {
    #[arg(
        long,
        value_parser = CohortSizes::parse_setting,
        help = "Maximum workers per starting cohort (10 through 100, default 10)"
    )]
    worker_cohort_size: Option<NonZeroU32>,
    #[arg(
        long,
        value_parser = CohortSizes::parse_setting,
        help = "Maximum farmers per starting cohort (10 through 100, default 10)"
    )]
    farmer_cohort_size: Option<NonZeroU32>,
}

#[derive(Args)]
struct GenerationArgs {
    #[command(flatten)]
    cohorts: CohortArgs,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[arg(long, value_enum, default_value_t = Experiment::Baseline)]
    experiment: Experiment,
    #[arg(long, value_enum, default_value_t = Economy::Industrial)]
    economy: Economy,
}

#[derive(Clone, Copy)]
enum PopulationSpec {
    People(u32),
    Households(u32),
}

#[derive(Args)]
struct ScenarioArgs {
    #[arg(long)]
    scenario: Option<PathBuf>,
    #[arg(long, default_value_t = 10_000, conflicts_with = "households")]
    people: u32,
    #[arg(
        long,
        help = "Generate a legacy household-based population",
        conflicts_with_all = ["worker_cohort_size", "farmer_cohort_size"]
    )]
    households: Option<u32>,
    #[command(flatten)]
    generation: GenerationArgs,
}

#[derive(Args)]
struct RunArgs {
    #[arg(long, conflicts_with = "scenario")]
    restore: Option<PathBuf>,
    #[command(flatten)]
    scenario: ScenarioArgs,
    #[arg(long, default_value_t = 10)]
    days: u32,
    #[arg(long, default_value_t = 64)]
    workgroup: u32,
    #[arg(long)]
    checkpoint: Option<PathBuf>,
    #[arg(long, default_value = "0", value_parser = clap::value_parser!(u32).map(CheckpointInterval::from))]
    checkpoint_every: CheckpointInterval,
    #[arg(long)]
    trajectory: Option<PathBuf>,
    #[arg(long)]
    network: Option<PathBuf>,
    #[arg(long, default_value_t = 7)]
    structure_every: u32,
    #[arg(long)]
    output: Option<PathBuf>,
}

#[derive(Args)]
struct ExportArgs {
    #[command(flatten)]
    scenario: ScenarioArgs,
    #[arg(long)]
    output: Option<PathBuf>,
}

#[derive(Args)]
struct BenchmarkArgs {
    #[arg(long, conflicts_with_all = ["scenario", "sizes"])]
    restore: Option<PathBuf>,
    #[arg(long, conflicts_with = "sizes")]
    scenario: Option<PathBuf>,
    #[arg(long, value_delimiter = ',', default_value = "10000,100000,1000000")]
    sizes: Vec<u32>,
    #[command(flatten)]
    generation: GenerationArgs,
    #[arg(long, default_value = "10")]
    days: NonZeroU32,
    #[arg(long, default_value_t = 2)]
    warmup: u32,
    #[arg(long, default_value_t = 64)]
    workgroup: u32,
    #[arg(long, value_enum, default_value_t = Determinism::Assumed)]
    determinism: Determinism,
    #[arg(long)]
    output: Option<PathBuf>,
}

#[cfg(feature = "viewer")]
#[derive(Args)]
struct ViewArgs {
    #[command(flatten)]
    scenario: ScenarioArgs,
    #[arg(long, default_value_t = 64)]
    workgroup: u32,
}

#[derive(Args)]
struct AnalyzeArgs {
    #[arg(long)]
    analysis: PathBuf,
    #[arg(long, default_value_t = 64)]
    workgroup: u32,
    #[arg(long)]
    output: Option<PathBuf>,
}

#[derive(Clone, Copy)]
struct CheckpointInterval(Option<NonZeroU32>);

#[derive(Clone, Copy, ValueEnum)]
enum Determinism {
    Assumed,
    Verified,
}

enum Start {
    Scenario(Box<Scenario>),
    Checkpoint(Box<Checkpoint>),
}

#[derive(Clone, Copy)]
enum Workload<'a> {
    Restore(&'a Path),
    File(&'a Path),
    People(u32),
}

#[derive(Serialize)]
struct Provenance {
    state_hash_version: &'static str,
    profile: &'static str,
    policy_table_hash: String,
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
struct Startup {
    scenario_seconds: f64,
    device_seconds: f64,
    simulation_seconds: f64,
}

#[derive(Serialize)]
struct DayRecord {
    day: u64,
    seconds: f64,
    phases: Vec<PhaseTiming>,
    memory: MemoryUsage,
}

#[derive(Serialize)]
struct DayStatistics {
    median_day_milliseconds: f64,
    max_day_milliseconds: f64,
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
    startup: Startup,
    first_day_seconds: Option<f64>,
    seconds: f64,
    days_per_second: f64,
    #[serde(flatten)]
    statistics: DayStatistics,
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

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command.unwrap_or(Command::Run(cli.run)) {
        Command::Run(args) => args.run(),
        Command::Scenario(args) => {
            write_output(args.output.as_deref(), args.scenario.scenario()?.config())
        }
        Command::ExplainSchedule(args) => {
            let simulation = Simulation::new(args.scenario()?, Device::headless(64)?)?;
            print!("{}", simulation.explain_schedule());
            Ok(())
        }
        Command::Benchmark(args) => args.benchmark(),
        #[cfg(feature = "viewer")]
        Command::View(args) => args.open(bad_econ_viewer::ViewMode::Interactive),
        #[cfg(feature = "viewer")]
        Command::ViewCheck(args) => args.open(bad_econ_viewer::ViewMode::Verify),
        Command::Analyze(args) => args.analyze(),
    }
}

impl CohortArgs {
    fn over(self, base: CohortSizes) -> CohortSizes {
        CohortSizes {
            workers: self.worker_cohort_size.unwrap_or(base.workers),
            farmers: self.farmer_cohort_size.unwrap_or(base.farmers),
        }
    }

    fn configured(self, config: ScenarioConfig) -> ScenarioConfig {
        ScenarioConfig {
            people: config.people.or(self
                .worker_cohort_size
                .or(self.farmer_cohort_size)
                .map(|_| config.households)),
            cohort_sizes: self.over(config.cohort_sizes),
            ..config
        }
    }
}

impl GenerationArgs {
    fn generate(&self, population: PopulationSpec) -> Result<Scenario> {
        match (population, self.economy) {
            (PopulationSpec::People(people), economy) => Scenario::for_people(
                people,
                self.cohorts.over(CohortSizes::default()),
                economy,
                self.seed,
                self.experiment,
            ),
            (PopulationSpec::Households(households), Economy::Industrial) => {
                Scenario::industrial(households, self.seed, self.experiment)
            }
            (PopulationSpec::Households(households), Economy::Agrarian) => {
                Scenario::baseline(households, self.seed, self.experiment)
            }
        }
    }

    fn load(&self, path: &Path) -> Result<Scenario> {
        Scenario::new(self.cohorts.configured(read_json(path)?))
    }
}

impl ScenarioArgs {
    fn population(&self) -> PopulationSpec {
        self.households.map_or(
            PopulationSpec::People(self.people),
            PopulationSpec::Households,
        )
    }

    fn scenario(&self) -> Result<Scenario> {
        match &self.scenario {
            Some(path) => self.generation.load(path),
            None => self.generation.generate(self.population()),
        }
    }
}

impl From<u32> for CheckpointInterval {
    fn from(days: u32) -> Self {
        Self(NonZeroU32::new(days))
    }
}

impl CheckpointInterval {
    fn due(self, day: u64) -> bool {
        self.0
            .is_some_and(|days| day.is_multiple_of(u64::from(days.get())))
    }
}

impl Start {
    fn restore(path: &Path) -> Result<Self> {
        Ok(Self::Checkpoint(read_json(path)?))
    }

    fn simulation(self, device: Device) -> Result<Simulation> {
        match self {
            Self::Scenario(scenario) => Simulation::new(*scenario, device),
            Self::Checkpoint(checkpoint) => Simulation::from_checkpoint(*checkpoint, device),
        }
    }
}

impl Workload<'_> {
    fn start(self, generation: &GenerationArgs) -> Result<Start> {
        match self {
            Self::Restore(path) => Start::restore(path),
            Self::File(path) => generation.load(path).map(Box::new).map(Start::Scenario),
            Self::People(people) => generation
                .generate(PopulationSpec::People(people))
                .map(Box::new)
                .map(Start::Scenario),
        }
    }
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

impl RunArgs {
    fn start(&self) -> Result<Start> {
        match &self.restore {
            Some(path) => Start::restore(path),
            None => self.scenario.scenario().map(Box::new).map(Start::Scenario),
        }
    }

    fn run(self) -> Result<()> {
        let launch = self.start()?;
        let startup = Instant::now();
        let mut simulation = launch.simulation(Device::headless(self.workgroup)?)?;
        let startup_seconds = startup.elapsed().as_secs_f64();
        let mut trajectory = self
            .trajectory
            .as_ref()
            .map(File::create)
            .transpose()?
            .map(BufWriter::new);
        let mut network = self
            .network
            .as_ref()
            .map(File::create)
            .transpose()?
            .map(BufWriter::new)
            .map(|writer| {
                (
                    writer,
                    NetworkReport::new(&simulation, self.structure_every),
                )
            });
        let start = Instant::now();
        (0..self.days).try_for_each(|_| -> Result<()> {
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
            if let Some((writer, report)) = &mut network {
                serde_json::to_writer(&mut *writer, &report.sample(&simulation)?)?;
                writer.write_all(b"\n")?;
                writer.flush()?;
            }
            if let Some(path) = self
                .checkpoint
                .as_ref()
                .filter(|_| self.checkpoint_every.due(simulation.snapshot.day))
            {
                std::fs::write(path, serde_json::to_vec(&simulation.checkpoint()?)?)?;
            }
            Ok(())
        })?;
        let property = simulation.property_snapshot()?;
        write_output(
            self.output.as_deref(),
            &RunReport {
                property,
                backend: &simulation.device().name,
                startup_seconds,
                seconds: start.elapsed().as_secs_f64(),
                snapshot: &simulation.snapshot,
                opening: simulation.scenario().opening_totals(),
                last_day_phases: &simulation.timings,
                readback_bytes: simulation.readback_bytes(),
                memory: simulation.memory_usage(),
                memory_budget_bytes: simulation.device().memory_budget.bytes(),
                memory_budget: &simulation.device().memory_budget,
            },
        )?;
        if let Some(path) = &self.checkpoint {
            std::fs::write(path, serde_json::to_vec(&simulation.checkpoint()?)?)?;
        }
        Ok(())
    }
}

impl BenchmarkArgs {
    fn workloads(&self) -> Vec<Workload<'_>> {
        match (&self.restore, &self.scenario) {
            (Some(path), _) => vec![Workload::Restore(path)],
            (None, Some(path)) => vec![Workload::File(path)],
            (None, None) => self.sizes.iter().copied().map(Workload::People).collect(),
        }
    }

    fn benchmark(&self) -> Result<()> {
        self.workloads()
            .into_iter()
            .try_fold(Vec::new(), |mut reports, workload| {
                reports.push(self.measure(workload)?);
                write_output(self.output.as_deref(), &reports)?;
                Ok(reports)
            })
            .map(drop)
    }

    fn measure(&self, workload: Workload) -> Result<serde_json::Value> {
        let clock = Instant::now();
        let launch = workload.start(&self.generation)?;
        let scenario_seconds = clock.elapsed().as_secs_f64();
        let clock = Instant::now();
        let device = Device::headless(self.workgroup)?;
        let device_seconds = clock.elapsed().as_secs_f64();
        let clock = Instant::now();
        let mut simulation = launch.simulation(device)?;
        simulation.device().sync()?;
        let simulation_seconds = clock.elapsed().as_secs_f64();
        let population_rows = simulation.scenario().population_rows();
        let people = simulation.snapshot.population.living;
        let scenario_hash = simulation.scenario().fingerprint()?;
        let estimated_bytes = MemoryEstimate::of(simulation.scenario()).bytes();
        let warmup_seconds = warm_up(&mut simulation, self.warmup)?;
        let starting_day = simulation.snapshot.day;
        let readback_before = simulation.readback_bytes();
        let start = Instant::now();
        let daily = (0..self.days.get())
            .map(|_| {
                let record = DayRecord::measure(&mut simulation)?;
                eprintln!(
                    "{people} people in {population_rows} population accounts day {}: {:.3}s, reserved={} bytes",
                    record.day, record.seconds, record.memory.reserved_bytes
                );
                Ok(record)
            })
            .collect::<Result<Vec<_>>>()?;
        let seconds = start.elapsed().as_secs_f64();
        let readback_bytes = simulation.readback_bytes() - readback_before;
        let final_state_hash = simulation.download()?.digest();
        let report = serde_json::to_value(BenchmarkReport {
            population_rows,
            people,
            firms: simulation.scenario().config().firms,
            scenario: simulation.scenario().config(),
            scenario_hash,
            device: &simulation.device().name,
            workgroup: self.workgroup,
            days: self.days,
            starting_day,
            warmup_days: self.warmup,
            startup: Startup {
                scenario_seconds,
                device_seconds,
                simulation_seconds,
            },
            first_day_seconds: warmup_seconds.or(daily.first().map(|record| record.seconds)),
            seconds,
            days_per_second: f64::from(self.days.get()) / seconds,
            statistics: DayStatistics::of(&daily),
            readback_bytes,
            final_state_hash: final_state_hash.clone(),
            provenance: Provenance::current(),
            estimated_bytes,
            memory_budget_bytes: simulation.device().memory_budget.bytes(),
            memory_budget: &simulation.device().memory_budget,
            daily,
            snapshot: &simulation.snapshot,
        })?;
        drop(simulation);
        self.verify(workload, &final_state_hash)?;
        Ok(report)
    }

    fn verify(&self, workload: Workload, measured: &str) -> Result<()> {
        match self.determinism {
            Determinism::Assumed => Ok(()),
            Determinism::Verified => {
                let mut rerun = workload
                    .start(&self.generation)?
                    .simulation(Device::headless(self.workgroup)?)?;
                (0..self.warmup + self.days.get()).try_for_each(|_| rerun.advance())?;
                let rerun = rerun.download()?.digest();
                (rerun == measured).then_some(()).with_context(|| {
                    format!("rerun state hash {rerun} differs from measured hash {measured}")
                })
            }
        }
    }
}

impl DayRecord {
    fn measure(simulation: &mut Simulation) -> Result<Self> {
        let start = Instant::now();
        simulation.benchmark_day()?;
        simulation.device().sync()?;
        let seconds = start.elapsed().as_secs_f64();
        Ok(Self {
            day: simulation.snapshot.day,
            seconds,
            phases: simulation.timings.clone(),
            memory: simulation.memory_usage(),
        })
    }
}

impl DayStatistics {
    fn of(daily: &[DayRecord]) -> Self {
        let mut milliseconds = daily
            .iter()
            .map(|record| record.seconds * 1000.0)
            .collect::<Vec<_>>();
        milliseconds.sort_by(f64::total_cmp);
        let count = milliseconds.len();
        Self {
            median_day_milliseconds: (milliseconds[(count - 1) / 2] + milliseconds[count / 2])
                / 2.0,
            max_day_milliseconds: milliseconds[count - 1],
        }
    }
}

#[cfg(feature = "viewer")]
impl ViewArgs {
    fn open(&self, mode: bad_econ_viewer::ViewMode) -> Result<()> {
        bad_econ_viewer::run(self.scenario.scenario()?, self.workgroup, mode)
    }
}

impl AnalyzeArgs {
    fn analyze(&self) -> Result<()> {
        let request: AnalysisRequest = read_json(&self.analysis)?;
        write_output(
            self.output.as_deref(),
            &request.run(&Device::headless(self.workgroup)?)?,
        )
    }
}

fn warm_up(simulation: &mut Simulation, days: u32) -> Result<Option<f64>> {
    let synchronized = [0, days.saturating_sub(1)];
    (0..days).try_fold(None, |first, day| {
        let start = Instant::now();
        simulation.advance()?;
        if synchronized.contains(&day) {
            simulation.device().sync()?;
        }
        Ok(first.or_else(|| Some(start.elapsed().as_secs_f64())))
    })
}

fn read_json<T: DeserializeOwned>(path: &Path) -> Result<T> {
    Ok(serde_json::from_slice(&std::fs::read(path)?)?)
}

fn write_output(path: Option<&Path>, value: &impl Serialize) -> Result<()> {
    let text = serde_json::to_string_pretty(&serde_json::to_value(value)?)?;
    match path {
        Some(path) => {
            path.parent()
                .filter(|parent| !parent.as_os_str().is_empty())
                .map(std::fs::create_dir_all)
                .transpose()?;
            Ok(std::fs::write(path, text)?)
        }
        None => {
            println!("{text}");
            Ok(())
        }
    }
}
