use anyhow::{Context, Result, anyhow};
use bad_econ_analytics::AnalysisRequest;
use bad_econ_domain::{
    Checkpoint, Economy, Experiment, GroupTarget, Phase, Scenario, ScenarioConfig,
};
use bad_econ_simulation::{Simulation, Trace};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::PathBuf;

#[derive(Clone, Copy)]
enum Origin {
    People {
        people: u32,
        economy: Economy,
        seed: u64,
        experiment: Experiment,
    },
    Households {
        households: u32,
        seed: u64,
        experiment: Experiment,
    },
    Unorganized {
        people: u32,
        seed: u64,
    },
    File(&'static str),
    Scaled {
        path: &'static str,
        people: u32,
    },
}

impl Origin {
    fn scenario(self) -> Result<Scenario> {
        match self {
            Origin::People {
                people,
                economy,
                seed,
                experiment,
            } => Scenario::for_people(
                people,
                GroupTarget::usual(people),
                economy,
                seed,
                experiment,
            ),
            Origin::Households {
                households,
                seed,
                experiment,
            } => Scenario::industrial(households, seed, experiment),
            Origin::Unorganized { people, seed } => Scenario::new(ScenarioConfig {
                labor: None,
                ..Scenario::for_people(
                    people,
                    GroupTarget::usual(people),
                    Economy::Industrial,
                    seed,
                    Experiment::Baseline,
                )?
                .config()
                .clone()
            }),
            Origin::File(path) => Scenario::new(config(path)?),
            Origin::Scaled { path, people } => Scenario::new(ScenarioConfig {
                people: Some(people),
                ..config(path)?
            }),
        }
    }
}

fn config(path: &str) -> Result<ScenarioConfig> {
    Ok(serde_json::from_slice(&std::fs::read(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(path),
    )?)?)
}

#[derive(Clone, Copy)]
enum Stepping {
    Advance,
    Recorded,
}

impl Stepping {
    fn step(self, simulation: &mut Simulation) -> Result<()> {
        match self {
            Stepping::Advance => simulation.advance(),
            Stepping::Recorded => Phase::ALL
                .into_iter()
                .try_for_each(|phase| simulation.phase(phase, Trace::Record).map(|_| ())),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Day {
    state: String,
    snapshot: String,
}

impl Day {
    fn of(simulation: &mut Simulation) -> Result<Self> {
        Ok(Self {
            state: simulation.download()?.digest(),
            snapshot: fingerprint(&serde_json::to_vec(&simulation.snapshot)?),
        })
    }
}

fn fingerprint(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn trajectory(simulation: &mut Simulation, days: u32, stepping: Stepping) -> Result<Vec<Day>> {
    (0..days)
        .map(|_| {
            stepping.step(simulation)?;
            Day::of(simulation)
        })
        .collect()
}

fn opened(origin: Origin) -> Result<Simulation> {
    Simulation::new(origin.scenario()?, bad_econ_compute::testing::device(64)?)
}

fn simulate(origin: Origin, days: u32, stepping: Stepping) -> Result<Vec<Day>> {
    trajectory(&mut opened(origin)?, days, stepping)
}

#[derive(Clone, Copy)]
enum Golden {
    Verify,
    Bless,
}

impl Golden {
    fn current() -> Self {
        match std::env::var_os("BAD_ECON_BLESS") {
            Some(_) => Golden::Bless,
            None => Golden::Verify,
        }
    }

    fn path(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/golden")
            .join(format!("{name}.json"))
    }

    fn settle<T: Serialize + for<'a> Deserialize<'a> + PartialEq + std::fmt::Debug>(
        self,
        name: &str,
        actual: &T,
    ) -> Result<()> {
        match self {
            Golden::Bless => {
                std::fs::create_dir_all(Self::path(name).parent().context("golden directory")?)?;
                Ok(std::fs::write(
                    Self::path(name),
                    serde_json::to_vec_pretty(actual)?,
                )?)
            }
            Golden::Verify => {
                let expected: T =
                    serde_json::from_slice(&std::fs::read(Self::path(name)).with_context(
                        || format!("missing golden {name}; run with BAD_ECON_BLESS=1"),
                    )?)?;
                (expected == *actual)
                    .then_some(())
                    .ok_or_else(|| anyhow!("golden {name} diverged"))
            }
        }
    }
}

fn first_divergence(expected: &[Day], actual: &[Day]) -> Option<usize> {
    expected
        .iter()
        .zip(actual)
        .position(|(expected, actual)| expected != actual)
        .or_else(|| (expected.len() != actual.len()).then_some(expected.len().min(actual.len())))
}

fn agree(name: &str, expected: &[Day], actual: &[Day]) -> Result<()> {
    first_divergence(expected, actual).map_or(Ok(()), |day| {
        Err(anyhow!("{name} diverged on day {}", day + 1))
    })
}

fn check(name: &str, origin: Origin, days: u32) -> Result<()> {
    compare(name, &simulate(origin, days, Stepping::Advance)?)
}

fn compare(name: &str, actual: &[Day]) -> Result<()> {
    match Golden::current() {
        Golden::Bless => Golden::Bless.settle(name, &actual.to_vec()),
        Golden::Verify => {
            let expected: Vec<Day> =
                serde_json::from_slice(&std::fs::read(Golden::path(name)).with_context(|| {
                    format!("missing golden {name}; run with BAD_ECON_BLESS=1")
                })?)?;
            agree(&format!("golden {name}"), &expected, actual)
        }
    }
}

const INDUSTRIAL: Origin = Origin::People {
    people: 10_000,
    economy: Economy::Industrial,
    seed: 42,
    experiment: Experiment::Baseline,
};

#[test]
fn industrial_people_match_golden_trajectory_when_resumed_or_recorded_on_gpu() -> Result<()> {
    let mut simulation = opened(INDUSTRIAL)?;
    let before = trajectory(&mut simulation, 11, Stepping::Advance)?;
    let checkpoint: Checkpoint =
        serde_json::from_slice(&serde_json::to_vec(&simulation.checkpoint()?)?)?;
    let after = trajectory(&mut simulation, 49, Stepping::Advance)?;
    let mut restored =
        Simulation::from_checkpoint(checkpoint, bad_econ_compute::testing::device(64)?)?;
    let resumed = trajectory(&mut restored, 13, Stepping::Advance)?;
    agree("checkpoint resume", &after[..13], &resumed)?;
    let days = [before, after].concat();
    let recorded = simulate(INDUSTRIAL, 12, Stepping::Recorded)?;
    agree("recorded phases", &days[..12], &recorded)?;
    compare("industrial-people", &days)
}

#[test]
fn unorganized_labor_matches_golden_trajectory_on_gpu() -> Result<()> {
    check(
        "industrial-unorganized",
        Origin::Unorganized {
            people: 10_000,
            seed: 42,
        },
        14,
    )
}

#[test]
fn industrial_households_match_golden_trajectory_on_gpu() -> Result<()> {
    check(
        "industrial-households",
        Origin::Households {
            households: 5_000,
            seed: 7,
            experiment: Experiment::Baseline,
        },
        12,
    )
}

#[test]
fn grouped_firms_match_golden_trajectory_on_gpu() -> Result<()> {
    check(
        "industrial-grouped-firms",
        Origin::People {
            people: 150_000,
            economy: Economy::Industrial,
            seed: 5,
            experiment: Experiment::Baseline,
        },
        30,
    )
}

#[test]
fn agrarian_people_match_golden_trajectory_on_gpu() -> Result<()> {
    check(
        "agrarian-people",
        Origin::People {
            people: 5_000,
            economy: Economy::Agrarian,
            seed: 3,
            experiment: Experiment::Baseline,
        },
        30,
    )
}

#[test]
fn industrial_experiments_match_golden_trajectories_on_gpu() -> Result<()> {
    [
        ("industrial-shortage", Experiment::Shortage, 20),
        ("industrial-transport", Experiment::Transport, 10),
    ]
    .into_iter()
    .try_for_each(|(name, experiment, days)| {
        check(
            name,
            Origin::People {
                people: 4_000,
                economy: Economy::Industrial,
                seed: 11,
                experiment,
            },
            days,
        )
    })
}

const RAILWAY: Origin = Origin::File("scenarios/railway.json");

#[test]
fn scenario_files_match_golden_trajectories_on_gpu() -> Result<()> {
    [
        (
            "file-custom-population",
            Origin::File("scenarios/custom-population.json"),
            5,
        ),
        (
            "file-industrial",
            Origin::File("scenarios/industrial.json"),
            40,
        ),
        (
            "file-institutions",
            Origin::File("scenarios/institutions.json"),
            20,
        ),
        ("file-property", Origin::File("scenarios/property.json"), 40),
    ]
    .into_iter()
    .try_for_each(|(name, origin, days)| check(name, origin, days))
}

#[test]
fn railway_file_matches_golden_trajectory_and_recorded_phases_on_gpu() -> Result<()> {
    let days = simulate(RAILWAY, 20, Stepping::Advance)?;
    let recorded = simulate(RAILWAY, 12, Stepping::Recorded)?;
    agree("recorded phases", &days[..12], &recorded)?;
    compare("file-railway", &days)
}

#[test]
fn a_scaled_scenario_file_matches_golden_trajectory_and_repeats_after_other_work_on_gpu()
-> Result<()> {
    let origin = Origin::Scaled {
        path: "scenarios/shortage.json",
        people: 20_000,
    };
    let first = simulate(origin, 12, Stepping::Advance)?;
    simulate(INDUSTRIAL, 4, Stepping::Advance)?;
    let again = simulate(origin, 4, Stepping::Advance)?;
    agree("a repeated run", &first[..4], &again)?;
    compare("file-shortage-20k-people", &first)
}

#[test]
fn analysis_report_matches_golden_on_gpu() -> Result<()> {
    let request: AnalysisRequest = serde_json::from_slice(&std::fs::read(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("scenarios/analysis.json"),
    )?)?;
    let report = serde_json::to_value(request.run(&bad_econ_compute::testing::device(64)?)?)?;
    Golden::current().settle("analysis", &report)
}
