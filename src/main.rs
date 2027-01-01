mod capture;
mod replay;

use anyhow::{Context, Result};
use bad_econ::{
    decisions::Survey,
    diagnostics::{Report as Data, Stream},
    parity::{Plan, Report},
    query::{self, Answer, Trait},
};
use bad_econ_analytics::AnalysisRequest;
use bad_econ_core::MemoryUsage;
use bad_econ_core::gpu::profiling::{LaunchCost, Metering};
use bad_econ_core::world::{Lens, Recording, Watch};
use bad_econ_core::{Device, MemoryBudget, threads};
use bad_econ_domain::{arithmetic, labor::LaborRelations, property::PropertySnapshot, *};
use bad_econ_simulation::{
    MemoryEstimate, Simulation, affordable_groups,
    reporting::network::NetworkReport,
    runtime::{Audit, PhaseTiming},
};
use clap::{Args, Parser, Subcommand, ValueEnum};
use mimalloc::MiMalloc;
use serde::{Serialize, de::DeserializeOwned};
use std::collections::BTreeMap;
use std::{
    fs::File,
    io::{BufWriter, Write},
    num::NonZeroU32,
    path::{Path, PathBuf},
    time::Instant,
};

const DEFAULT_WORKGROUP: u32 = 64;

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
    ExplainSchedule {
        #[command(flatten)]
        scenario: ScenarioArgs,
        #[command(flatten)]
        diagnostics: bad_econ::cli::Diagnostics,
    },
    #[command(about = "Record chosen days closely and report faults, changes and timings")]
    Debug(DebugArgs),
    #[command(about = "Show where a day goes on the GPU and the CPU, and what the GPU waits for")]
    Profile(ProfileArgs),
    #[command(about = "Record a profile under a native GPU profiler")]
    Capture(capture::CaptureArgs),
    #[command(
        about = "Find the first stage where two DuckDB run IDs recorded with --contents differ"
    )]
    Compare(CompareArgs),
    #[command(about = "Export a recorded DuckDB timeline for Perfetto")]
    ExportTimeline {
        #[arg(long)]
        database: Option<PathBuf>,
        run_id: u64,
        output: PathBuf,
    },
    #[command(about = "List the tables and columns that --watch can name")]
    Tables(ScenarioArgs),
    #[command(about = "Measure startup and daily throughput")]
    Benchmark(BenchmarkArgs),
    #[command(
        about = "Repeat a measured window from one in-memory checkpoint on a persistent GPU device"
    )]
    Replay(replay::ReplayArgs),
    #[command(about = "Check saved GPU replays against a reference across builds and devices")]
    CompareReplays(replay::ReplayChecks),
    #[command(
        about = "Compare two workgroup sizes or builds, checking state and daily phase counts"
    )]
    BenchAb(replay::ComparisonArgs),
    #[command(about = "Compare grouped worlds with ungrouped ones and show where gaps start")]
    Parity(ParityArgs),
    #[command(about = "Put the people of a saved ungrouped world into groups")]
    Compress(CompressArgs),
    #[command(about = "Break down fields of saved worlds by wealth, job, housing and more")]
    Query(QueryArgs),
    #[command(about = "Record what every separate person and firm decides into a DuckDB file")]
    Decisions(DecisionsArgs),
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
struct GroupArgs {
    #[arg(
        long,
        help = "Number of population groups to aim for, or \"each\" to simulate every person alone (default: as many as this machine can hold, up to 250,000, which keeps a day near a tenth of a second)"
    )]
    groups: Option<GroupTarget>,
    #[arg(
        long,
        conflicts_with_all = ["scenario", "households"],
        help = "Number of firm groups to aim for, or \"each\" to simulate every firm alone (default: one for every 24 population groups, but at least 1,000)"
    )]
    firm_groups: Option<GroupTarget>,
    #[arg(
        long,
        conflicts_with_all = ["scenario", "households"],
        help = "Number of groups to aim for when people shop or look for work, or \"each\" to let everybody go alone (default: 40,000)"
    )]
    order_groups: Option<GroupTarget>,
}

#[derive(Args)]
struct GenerationArgs {
    #[command(flatten)]
    detail: GroupArgs,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[arg(long, value_enum, default_value_t = Experiment::Baseline)]
    experiment: Experiment,
    #[arg(long, value_enum, default_value_t = Economy::Industrial)]
    economy: Economy,
    #[arg(
        long,
        value_enum,
        default_value_t = LaborMarket::Configured,
        help = "Keep the scenario's labor rules, let workers form unions, or keep them unorganized"
    )]
    labor: LaborMarket,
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
        conflicts_with = "groups"
    )]
    households: Option<u32>,
    #[command(flatten)]
    generation: GenerationArgs,
    #[arg(
        long = "law",
        value_parser = Amendment::parse,
        help = "Enact a statute at launch as name=setting, for example income_tax=120 (repeatable)"
    )]
    laws: Vec<Amendment>,
}

#[derive(Args)]
struct RunArgs {
    #[command(flatten)]
    diagnostics: bad_econ::cli::Diagnostics,
    #[command(flatten)]
    audits: Audits,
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
    #[arg(long, default_value_t = 0)]
    checkpoint_every: u32,
    #[arg(long, help = "Store daily observations in DuckDB")]
    trajectory: bool,
    #[arg(long, help = "Store trade network samples in DuckDB")]
    network: bool,
    #[arg(long, default_value_t = 7)]
    structure_every: u32,
    #[arg(long)]
    output: Option<PathBuf>,
}

#[derive(Args)]
struct DebugArgs {
    #[command(flatten)]
    diagnostics: bad_econ::cli::Diagnostics,
    #[arg(long, conflicts_with = "scenario")]
    restore: Option<PathBuf>,
    #[command(flatten)]
    scenario: ScenarioArgs,
    #[arg(long, default_value_t = 0, help = "Days to run at full speed first")]
    skip: u32,
    #[arg(long, default_value_t = 1, help = "Days to record")]
    days: u32,
    #[arg(long, default_value_t = 64)]
    workgroup: u32,
    #[arg(
        long = "watch",
        help = "Report every change to Table::column@row, Table::column[key]@row or Table@row \
                (repeatable)"
    )]
    watches: Vec<Watch>,
    #[arg(
        long,
        help = "Fingerprint what each launch writes, so that recordings can be compared"
    )]
    contents: bool,
    #[arg(long, help = "Time each launch separately for the recorded timeline")]
    timed: bool,
}

#[derive(Args)]
struct ProfileArgs {
    #[command(flatten)]
    diagnostics: bad_econ::cli::Diagnostics,
    #[command(flatten)]
    audits: Audits,
    #[arg(long, conflicts_with = "scenario")]
    restore: Option<PathBuf>,
    #[command(flatten)]
    scenario: ScenarioArgs,
    #[arg(
        long,
        default_value_t = 2,
        help = "Days to run first, so that shaders are built and buffers have settled"
    )]
    skip: u32,
    #[arg(long, default_value_t = NonZeroU32::MIN, help = "Days to profile")]
    days: NonZeroU32,
    #[arg(long, default_value_t = 64)]
    workgroup: u32,
    #[arg(
        long,
        help = "Record static operations and memory sites for each source line"
    )]
    sources: bool,
    #[arg(
        long,
        value_delimiter = ',',
        value_name = "SYSTEM",
        help = "Measure active Metal lanes in named systems. Instrumentation changes timings"
    )]
    lanes: Vec<String>,
    #[arg(
        long,
        value_delimiter = ',',
        value_name = "SYSTEM",
        help = "Group eligible active rows by the count read by their filter"
    )]
    partition_by_count: Vec<String>,
}

#[derive(Args)]
struct CompareArgs {
    #[command(flatten)]
    diagnostics: bad_econ::cli::Diagnostics,
    left: u64,
    right: u64,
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
    #[command(flatten)]
    diagnostics: bad_econ::cli::Diagnostics,
    #[command(flatten)]
    audits: Audits,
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
    #[arg(
        long,
        value_enum,
        default_value_t = Meter::Off,
        help = "Report each system's launches, or also its GPU time, which slows the run"
    )]
    meter: Meter,
}

#[derive(Args, Clone, Copy, Default)]
struct Audits {
    #[arg(
        long,
        help = "Fully reconcile every N days, checking balances incrementally in between. Use 1 for strict daily reconciliation. Omit for normal daily reporting"
    )]
    audit_every: Option<NonZeroU32>,
}

impl Audits {
    fn on(self, day: u64) -> Audit {
        match self.audit_every {
            None => Audit::Daily,
            Some(period) if day.is_multiple_of(u64::from(period.get())) => Audit::Full,
            Some(_) => Audit::Incremental,
        }
    }

    fn window(self, day: u64, remaining: u32) -> Audit {
        match (self.on(day), remaining) {
            (Audit::Incremental, 1) => Audit::Full,
            (audit, _) => audit,
        }
    }
}

#[derive(Args)]
struct ParityArgs {
    #[command(flatten)]
    diagnostics: bad_econ::cli::Diagnostics,
    #[arg(long, default_value_t = 100_000)]
    people: u32,
    #[arg(
        long,
        value_delimiter = ',',
        default_value = "10000,1000,100",
        help = "Numbers of groups to compare with the ungrouped world"
    )]
    groups: Vec<GroupTarget>,
    #[arg(
        long,
        help = "Use one order limit for every world, including traced days"
    )]
    order_groups: Option<GroupTarget>,
    #[arg(
        long,
        help = "Require savings CDF, production mix and production volume gaps below this percentage for every seed"
    )]
    distribution_limit: Option<f64>,
    #[arg(
        long,
        help = "Require gaps in consumption volume and bread per person in each savings fifth to stay below this percentage for every seed"
    )]
    consumption_limit: Option<f64>,
    #[arg(
        long,
        default_value_t = 8,
        value_parser = clap::value_parser!(u64).range(2..),
        help = "How many seeds to run; more seeds tell smaller gaps from chance"
    )]
    seeds: u64,
    #[arg(long, default_value_t = 1)]
    first_seed: u64,
    #[arg(long, default_value_t = 60, value_parser = clap::value_parser!(u32).range(1..))]
    days: u32,
    #[arg(
        long,
        default_value_t = 31,
        help = "Days to average at the end of each run"
    )]
    averaged: u32,
    #[arg(
        long,
        default_value_t = 5,
        help = "Days, spread over the run, on which to group the ungrouped world and find the system that adds each error"
    )]
    traced: u32,
    #[arg(
        long,
        default_value_t = 0,
        help = "Days to run both worlds after grouping before the traced day; 0 shows the first error, more show the lasting one"
    )]
    settled: u32,
    #[arg(long, value_enum, default_value_t = Economy::Industrial)]
    economy: Economy,
    #[arg(long, value_enum, default_value_t = Experiment::Baseline)]
    experiment: Experiment,
    #[arg(
        long,
        help = "Compare against this parity run ID and fail on a headline regression"
    )]
    against: Option<u64>,
}

#[derive(Args)]
struct CompressArgs {
    #[arg(help = "A checkpoint of a world run with --groups each")]
    state: PathBuf,
    #[arg(long, help = "Number of population groups to aim for")]
    groups: GroupTarget,
    #[arg(long, help = "Where to save the grouped checkpoint")]
    output: PathBuf,
}

#[derive(Args)]
struct QueryArgs {
    #[arg(required = true, help = "Checkpoints to read")]
    states: Vec<PathBuf>,
    #[arg(
        long,
        value_delimiter = ',',
        value_parser = query::field,
        default_value = "Cash",
        help = "Fields to break down, such as Cash,RentArrears"
    )]
    fields: Vec<Field>,
    #[arg(
        long,
        value_enum,
        default_value_t = Trait::Wealth,
        help = "What to sort people by; a group counts as one, by its average cash or main job"
    )]
    by: Trait,
    #[arg(long, help = "Save the answers as JSON")]
    output: Option<PathBuf>,
}

#[derive(Args)]
struct DecisionsArgs {
    #[arg(long, default_value_t = 200_000)]
    people: u32,
    #[arg(
        long,
        default_value = "each",
        help = "Number of population groups; with groups, only firms are recorded"
    )]
    groups: GroupTarget,
    #[arg(long, default_value = "each", help = "Number of firm groups")]
    firm_groups: GroupTarget,
    #[arg(long, default_value_t = 400)]
    days: u32,
    #[arg(
        long,
        value_delimiter = ',',
        default_value = "1,2",
        help = "Seeds to record; a pattern that holds in several is not chance"
    )]
    seeds: Vec<u64>,
    #[command(flatten)]
    diagnostics: bad_econ::cli::Diagnostics,
}

impl DecisionsArgs {
    fn record(self) -> Result<()> {
        Survey {
            people: self.people,
            detail: Detail {
                firms: self.firm_groups,
                ..Detail::from(self.groups)
            },
            days: self.days,
            seeds: self.seeds,
        }
        .record(
            &Device::headless(DEFAULT_WORKGROUP)?,
            &self.diagnostics.db(),
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum Meter {
    Off,
    Launches,
    Durations,
}

impl From<Meter> for Metering {
    fn from(meter: Meter) -> Self {
        match meter {
            Meter::Off => Self::Off,
            Meter::Launches => Self::Launches,
            Meter::Durations => Self::Durations,
        }
    }
}

#[derive(Serialize)]
struct SystemCost {
    system: String,
    launches_per_day: f64,
    groups_per_launch: f64,
    microseconds_per_day: f64,
}

impl SystemCost {
    fn all(costs: BTreeMap<String, LaunchCost>, days: NonZeroU32) -> Vec<Self> {
        let days = f64::from(days.get());
        let mut costs = costs
            .into_iter()
            .map(|(system, cost)| Self {
                system,
                launches_per_day: cost.launches as f64 / days,
                groups_per_launch: cost.groups as f64 / cost.launches as f64,
                microseconds_per_day: cost.elapsed.as_secs_f64() * 1e6 / days,
            })
            .collect::<Vec<_>>();
        costs.sort_by(|left, right| {
            right
                .microseconds_per_day
                .total_cmp(&left.microseconds_per_day)
                .then(right.launches_per_day.total_cmp(&left.launches_per_day))
        });
        costs
    }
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

#[derive(Clone, Copy, ValueEnum)]
enum LaborMarket {
    Configured,
    Unions,
    Individual,
}

impl LaborMarket {
    fn over(self, scenario: Scenario) -> Result<Scenario> {
        let configured = scenario.config().labor;
        let labor = match self {
            Self::Configured => configured,
            Self::Unions => configured.or(Some(LaborRelations::default())),
            Self::Individual => None,
        };
        match labor == configured {
            true => Ok(scenario),
            false => Scenario::new(ScenarioConfig {
                labor,
                ..scenario.config().clone()
            }),
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum Determinism {
    Assumed,
    Verified,
}

enum Start {
    Scenario(Scenario),
    Checkpoint(Checkpoint),
}

#[derive(Clone, Copy)]
enum Workload<'a> {
    Restore(&'a Path),
    File(&'a Path),
    People(u32),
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
    audit: Audit,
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
    firm_rows: usize,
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
    state_hash_version: &'static str,
    profile: &'static str,
    policy_table_hash: String,
    estimated_bytes: u64,
    memory_budget_bytes: u64,
    memory_budget: &'a MemoryBudget,
    systems: Vec<SystemCost>,
    daily: Vec<DayRecord>,
    snapshot: &'a ObservationSnapshot,
}

fn main() -> Result<()> {
    threads::hurry();
    let cli = Cli::parse();
    match cli.command.unwrap_or(Command::Run(cli.run)) {
        Command::Run(args) => args.run(),
        Command::Scenario(args) => {
            write_output(args.output.as_deref(), args.scenario.scenario()?.config())
        }
        Command::ExplainSchedule {
            scenario,
            diagnostics,
        } => {
            let simulation = Simulation::new(scenario.scenario()?, Device::headless(64)?)?;
            let plan = simulation.explain_schedule();
            print!("{plan}");
            diagnostics.record(
                Data::Schedule,
                &serde_json::json!({
                    "device": simulation.device().name,
                    "workgroup": simulation.device().workgroup(),
                    "scenario_hash": simulation.scenario().fingerprint()?,
                    "schedule": plan.lines().collect::<Vec<_>>()
                }),
            )
        }
        Command::Debug(args) => args.debug(),
        Command::Profile(args) => args.profile(),
        Command::Capture(args) => args.run(),
        Command::Compare(args) => args.compare(),
        Command::ExportTimeline {
            database,
            run_id,
            output,
        } => bad_econ::cli::Diagnostics {
            database,
            label: None,
        }
        .db()
        .export_timeline(run_id, &output),
        Command::Tables(args) => {
            let simulation = Simulation::new(args.scenario()?, Device::headless(64)?)?;
            print!("{}", simulation.inventory());
            Ok(())
        }
        Command::Benchmark(args) => args.benchmark(),
        Command::Replay(args) => args.run(),
        Command::CompareReplays(args) => args.run(),
        Command::BenchAb(args) => args.run(),
        Command::Parity(args) => args.parity(),
        Command::Compress(args) => args.compress(),
        Command::Query(args) => args.query(),
        Command::Decisions(args) => args.record(),
        #[cfg(feature = "viewer")]
        Command::View(args) => args.open(bad_econ_viewer::ViewMode::Interactive),
        #[cfg(feature = "viewer")]
        Command::ViewCheck(args) => args.open(bad_econ_viewer::ViewMode::Verify),
        Command::Analyze(args) => args.analyze(),
    }
}

impl GroupArgs {
    fn target(self) -> Result<Detail> {
        let usual = match self.groups {
            Some(groups) => Detail::from(groups),
            None => Detail::from(affordable_groups(
                Device::headless(DEFAULT_WORKGROUP)?.memory_budget,
            )),
        };
        Ok(Detail {
            firms: self.firm_groups.unwrap_or(usual.firms),
            orders: self.order_groups.unwrap_or(usual.orders),
            ..usual
        })
    }

    fn configured(self, config: ScenarioConfig) -> ScenarioConfig {
        ScenarioConfig {
            people: config.people.or(self.groups.map(|_| config.households)),
            groups: self.groups.or(config.groups),
            ..config
        }
    }
}

impl GenerationArgs {
    fn people(&self, people: u32) -> Result<Scenario> {
        Scenario::for_people(
            people,
            self.detail.target()?,
            self.economy,
            self.seed,
            self.experiment,
        )
        .and_then(|scenario| self.labor.over(scenario))
    }

    fn households(&self, households: u32) -> Result<Scenario> {
        match self.economy {
            Economy::Industrial => Scenario::industrial(households, self.seed, self.experiment),
            Economy::Agrarian => Scenario::baseline(households, self.seed, self.experiment),
        }
        .and_then(|scenario| self.labor.over(scenario))
    }

    fn load(&self, path: &Path) -> Result<Scenario> {
        Scenario::new(self.detail.configured(read_json(path)?))
            .and_then(|scenario| self.labor.over(scenario))
    }
}

impl ScenarioArgs {
    fn scenario(&self) -> Result<Scenario> {
        let scenario = match (&self.scenario, self.households) {
            (Some(path), _) => self.generation.load(path),
            (None, Some(households)) => self.generation.households(households),
            (None, None) => self.generation.people(self.people),
        }?;
        match self.laws.as_slice() {
            [] => Ok(scenario),
            laws => Scenario::new(ScenarioConfig {
                legislation: Amendment::amend(laws, scenario.config().legislation),
                ..scenario.config().clone()
            }),
        }
    }
}

impl Start {
    fn of(checkpoint: Option<&Path>, scenario: &ScenarioArgs) -> Result<Self> {
        match checkpoint {
            Some(path) => Self::restore(path),
            None => scenario.scenario().map(Self::Scenario),
        }
    }

    fn restore(path: &Path) -> Result<Self> {
        read_json(path).map(Self::Checkpoint)
    }

    fn simulation(self, device: Device) -> Result<Simulation> {
        match self {
            Self::Scenario(scenario) => Simulation::new(scenario, device),
            Self::Checkpoint(checkpoint) => Simulation::from_checkpoint(checkpoint, device),
        }
    }
}

impl Workload<'_> {
    fn start(self, generation: &GenerationArgs) -> Result<Start> {
        match self {
            Self::Restore(path) => Start::restore(path),
            Self::File(path) => generation.load(path).map(Start::Scenario),
            Self::People(people) => generation.people(people).map(Start::Scenario),
        }
    }
}

impl DebugArgs {
    fn lens(&self) -> Lens {
        let lens = match self.contents {
            true => Lens::default().contents(),
            false => Lens::default(),
        };
        let lens = match self.timed {
            true => lens.timed(),
            false => lens,
        };
        self.watches
            .iter()
            .cloned()
            .fold(lens.faults(), Lens::watching)
    }

    fn debug(self) -> Result<()> {
        let start = Start::of(self.restore.as_deref(), &self.scenario)?;
        let mut simulation = start.simulation(Device::headless(self.workgroup)?)?;
        (0..self.skip).try_for_each(|_| simulation.advance())?;
        let recording = simulation.record(self.lens(), self.days)?;
        print!("{recording}");
        self.diagnostics
            .trace(Data::Debug, &recording, &recording.timeline())
    }
}

impl ProfileArgs {
    fn profile(self) -> Result<()> {
        let _capture = match self.lanes.is_empty() {
            true => None,
            false => {
                if !cfg!(target_os = "macos") {
                    Err(anyhow::anyhow!("lane capture requires Metal on macOS"))?;
                }
                Some(
                    bad_econ_core::world::LaneCapture::select(&self.lanes)
                        .context("another lane capture is running")?,
                )
            }
        };
        if self.sources {
            bad_econ_core::system::RuleSource::enable();
        }
        let start = Start::of(self.restore.as_deref(), &self.scenario)?;
        let mut device = Device::headless(self.workgroup)?;
        device.row_packing =
            bad_econ_core::gpu::workload::RowPacking::by_count(&self.partition_by_count);
        let mut simulation = start.simulation(device)?;
        (0..self.skip)
            .try_for_each(|_| simulation.advance_with(self.audits.on(simulation.day() + 1)))?;
        let profile = simulation.profile_with(self.days.get(), |day| self.audits.on(day))?;
        if !self.partition_by_count.is_empty()
            && !profile.systems.iter().any(|s| s.system == "pack_workloads")
        {
            Err(anyhow::anyhow!(
                "no eligible count filters were partitioned during this profile"
            ))?;
        }
        for requested in &self.lanes {
            let measured = profile.trace.traced.lanes.iter().any(|count| {
                matches!(profile.trace.entry(count.tag).map(|e| &e.doing),
                Some(bad_econ_core::gpu::ledger::Doing::Launch {system,..}) if system == requested)
            });
            if !measured {
                Err(anyhow::anyhow!(
                    "no Metal lane measurements for {requested} in the selected days"
                ))?;
            }
        }
        if !self.lanes.is_empty() {
            println!("Metal lane capture enabled. Use an uninstrumented profile for timings.");
        }
        print!("{profile}");
        self.diagnostics.trace(
            Data::Profile,
            &profile.submissions(simulation.device()),
            &profile.timeline(),
        )
    }
}

impl CompareArgs {
    fn compare(&self) -> Result<()> {
        let left: Recording = self.diagnostics.read(self.left, Data::Debug)?;
        let right: Recording = self.diagnostics.read(self.right, Data::Debug)?;
        match left.divergence(&right)? {
            Some(divergence) => println!("{divergence}"),
            None => println!("the recordings are the same"),
        }
        Ok(())
    }
}

fn explain_failure(
    simulation: &mut Simulation,
    finished: u32,
    diagnostics: &bad_econ::cli::Diagnostics,
) {
    let replayed = simulation
        .device()
        .sync()
        .and_then(|()| simulation.investigate());
    match replayed {
        Ok(recording) => {
            eprint!("replaying the failed day: {recording}");
            if let Err(error) = diagnostics.trace(Data::Debug, &recording, &recording.timeline()) {
                eprintln!("Could not save the failure in DuckDB. {error:#}");
            }
        }
        Err(_) => eprintln!(
            "the GPU stopped answering on day {}; run `debug --skip {finished}` with the same \
             scenario options to find the launch responsible",
            simulation.day() + 1
        ),
    }
}

impl RunArgs {
    fn run(self) -> Result<()> {
        let launch = Start::of(self.restore.as_deref(), &self.scenario)?;
        let startup = Instant::now();
        let mut simulation = launch.simulation(Device::headless(self.workgroup)?)?;
        let startup_seconds = startup.elapsed().as_secs_f64();
        let db = self.diagnostics.db();
        let sampled = self.trajectory || self.network;
        let requested = self.diagnostics.database.is_some()
            || self.diagnostics.label.is_some()
            || std::env::var_os("BAD_ECON_DATABASE").is_some();
        let run = (sampled || requested)
            .then(|| db.begin(Data::Run))
            .transpose()?;
        let mut trajectory = run
            .as_ref()
            .filter(|_| self.trajectory)
            .map(|r| r.stream(Stream::Trajectory))
            .transpose()?;
        let mut network = match &run {
            Some(run) if self.network => Some((
                run.stream(Stream::Network)?,
                NetworkReport::new(&simulation, self.structure_every)?,
            )),
            _ => None,
        };
        let start = Instant::now();
        (0..self.days).try_for_each(|finished| -> Result<()> {
            let day = simulation.day() + 1;
            let checkpoint = day.checked_rem(u64::from(self.checkpoint_every)) == Some(0);
            let audit = match self.audits.window(day, self.days - finished) {
                Audit::Incremental if checkpoint && self.checkpoint.is_some() => Audit::Full,
                Audit::Incremental if trajectory.is_some() => Audit::Daily,
                mode => mode,
            };
            let advanced = simulation.advance_with(audit);
            if advanced.is_err() {
                explain_failure(&mut simulation, finished, &self.diagnostics);
            }
            advanced?;
            match simulation.current_snapshot() {
                None => eprintln!("day {day} elapsed={:.3}s", start.elapsed().as_secs_f64()),
                Some(snapshot) => eprintln!(
                "day {}: living={} births={} deaths={:?} employed={} shortage={} elapsed={:.3}s",
                snapshot.day,
                snapshot.population.living,
                snapshot.population.births,
                snapshot.population.deaths,
                snapshot.employed,
                snapshot.shortages,
                start.elapsed().as_secs_f64()
                ),
            }
            if let Some(trajectory) = &mut trajectory {
                write_line(trajectory, &simulation.snapshot)?;
            }
            if let Some((writer, report)) = &mut network {
                write_line(writer, &report.sample(&simulation)?)?;
            }
            match checkpoint {
                true => self.save_checkpoint(&mut simulation),
                false => Ok(()),
            }
        })?;
        let property = simulation.property_snapshot()?;
        let report = RunReport {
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
        };
        drop(trajectory);
        drop(network);
        if let Some(run) = run {
            run.finish(&report)?;
        }
        write_output(self.output.as_deref(), &report)?;
        self.save_checkpoint(&mut simulation)
    }

    fn save_checkpoint(&self, simulation: &mut Simulation) -> Result<()> {
        if let Some(path) = &self.checkpoint {
            let mut file = BufWriter::new(File::create(bad_econ::cli::json_path(path)?)?);
            serde_json::to_writer(&mut file, &simulation.checkpoint()?)?;
            file.flush()?;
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
        let reports = self
            .workloads()
            .into_iter()
            .map(|workload| self.measure(workload))
            .collect::<Result<Vec<_>>>()?;
        self.diagnostics.record(Data::Benchmark, &reports)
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
        let warmup_seconds = warm_up(&mut simulation, self.warmup, self.audits)?;
        let starting_day = simulation.snapshot.day;
        let readback_before = simulation.readback_bytes();
        simulation.device().meter.start(self.meter.into());
        let start = Instant::now();
        let daily = (0..self.days.get())
            .map(|index| {
                let audit = self.audits.window(simulation.day() + 1, self.days.get() - index);
                let record = DayRecord::measure(&mut simulation, audit)?;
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
            firm_rows: simulation.scenario().firm_rows(),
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
            state_hash_version: STATE_HASH_VERSION,
            profile: arithmetic::PROFILE,
            policy_table_hash: arithmetic::table_hash(),
            estimated_bytes,
            memory_budget_bytes: simulation.device().memory_budget.bytes(),
            memory_budget: &simulation.device().memory_budget,
            systems: SystemCost::all(simulation.device().meter.costs(), self.days),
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

impl ParityArgs {
    fn parity(self) -> Result<()> {
        for limit in [self.distribution_limit, self.consumption_limit]
            .into_iter()
            .flatten()
        {
            (limit.is_finite() && limit > 0.0)
                .then_some(())
                .context("use a positive finite percentage limit")?;
        }
        let before = self
            .against
            .map(|id| self.diagnostics.read::<Report>(id, Data::Parity))
            .transpose()?;
        let plan = Plan {
            people: self.people,
            groups: self.groups,
            order_groups: self.order_groups,
            seeds: (self.first_seed..).take(self.seeds as usize).collect(),
            days: self.days,
            averaged: self.averaged,
            traced: self.traced,
            settled: self.settled,
            economy: self.economy,
            experiment: self.experiment,
        };
        let report = plan.compare(&Device::headless(DEFAULT_WORKGROUP)?)?;
        print!("{report}");
        self.diagnostics.record(Data::Parity, &report)?;
        if let Some(limit) = self.distribution_limit {
            match report.smallest_distribution_target(limit) {
                Some(groups) => println!(
                    "Smallest tested household target below {limit}% for savings, production mix and volume on every seed was {}.",
                    groups.get()
                ),
                None => println!(
                    "No smaller household target passed all three distribution checks below {limit}% on every seed."
                ),
            }
            report.require_distributions_below(limit)?;
        }
        if let Some(limit) = self.consumption_limit {
            report.require_consumption_below(limit)?;
        }
        match before {
            Some(before) => {
                let progress = report.since(&before)?;
                print!("{progress}");
                progress.settle()
            }
            None => Ok(()),
        }
    }
}

impl CompressArgs {
    fn compress(&self) -> Result<()> {
        let alone =
            Start::restore(&self.state)?.simulation(Device::headless(DEFAULT_WORKGROUP)?)?;
        let mut grouped = alone.compressed(self.groups)?;
        println!(
            "{} people in {} population rows, from {}",
            grouped.snapshot.population.living,
            grouped.actors().len() - grouped.actors().firms(),
            alone.actors().len() - alone.actors().firms(),
        );
        save_json(Some(&self.output), &grouped.checkpoint()?)
    }
}

impl QueryArgs {
    fn query(&self) -> Result<()> {
        let answers = self
            .states
            .iter()
            .map(|path| {
                let name = path.display().to_string();
                Answer::of(name, read_json(path)?, &self.fields, self.by)
            })
            .collect::<Result<Vec<_>>>()?;
        answers.iter().for_each(|answer| println!("{answer}"));
        save_json(self.output.as_deref(), &answers)
    }
}

impl DayRecord {
    fn measure(simulation: &mut Simulation, audit: Audit) -> Result<Self> {
        let start = Instant::now();
        let audit = simulation.benchmark_with(audit)?;
        simulation.device().sync()?;
        let seconds = start.elapsed().as_secs_f64();
        Ok(Self {
            day: simulation.day(),
            audit,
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

fn warm_up(simulation: &mut Simulation, days: u32, audits: Audits) -> Result<Option<f64>> {
    let synchronized = [0, days.saturating_sub(1)];
    (0..days).try_fold(None, |first, day| {
        let start = Instant::now();
        simulation.advance_with(audits.window(simulation.day() + 1, days - day))?;
        if synchronized.contains(&day) {
            simulation.device().sync()?;
        }
        Ok(first.or_else(|| Some(start.elapsed().as_secs_f64())))
    })
}

fn read_json<T: DeserializeOwned>(path: &Path) -> Result<T> {
    Ok(serde_json::from_slice(&std::fs::read(path)?)?)
}

fn create(path: Option<&Path>) -> Result<Option<BufWriter<File>>> {
    Ok(path
        .map(bad_econ::cli::json_path)
        .transpose()?
        .map(File::create)
        .transpose()?
        .map(BufWriter::new))
}

fn save_json(path: Option<&Path>, value: &impl Serialize) -> Result<()> {
    match create(path)? {
        Some(mut writer) => write_line(&mut writer, value),
        None => Ok(()),
    }
}

fn write_line(writer: &mut impl Write, value: &impl Serialize) -> Result<()> {
    serde_json::to_writer(&mut *writer, value)?;
    writer.write_all(b"\n")?;
    Ok(writer.flush()?)
}

fn write_output(path: Option<&Path>, value: &impl Serialize) -> Result<()> {
    let text = serde_json::to_string_pretty(&serde_json::to_value(value)?)?;
    match path {
        Some(path) => {
            path.parent()
                .filter(|parent| !parent.as_os_str().is_empty())
                .map(std::fs::create_dir_all)
                .transpose()?;
            Ok(std::fs::write(bad_econ::cli::json_path(path)?, text)?)
        }
        None => {
            println!("{text}");
            Ok(())
        }
    }
}
