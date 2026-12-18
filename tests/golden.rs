use anyhow::{Context, Result, anyhow};
use bad_econ_analytics::AnalysisRequest;
use bad_econ_domain::{
    Checkpoint, CohortSizes, Economy, Experiment, Phase, Scenario, ScenarioConfig,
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
            } => Scenario::for_people(people, CohortSizes::default(), economy, seed, experiment),
            Origin::Households {
                households,
                seed,
                experiment,
            } => Scenario::industrial(households, seed, experiment),
            Origin::Unorganized { people, seed } => Scenario::new(ScenarioConfig {
                labor: None,
                ..Scenario::for_people(
                    people,
                    CohortSizes::default(),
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

fn simulate(origin: Origin, days: u32, stepping: Stepping) -> Result<Vec<Day>> {
    let mut simulation =
        Simulation::new(origin.scenario()?, bad_econ_compute::testing::device(64)?)?;
    trajectory(&mut simulation, days, stepping)
}

fn resumed(origin: Origin, days: u32, at: u32) -> Result<Vec<Day>> {
    let mut simulation =
        Simulation::new(origin.scenario()?, bad_econ_compute::testing::device(64)?)?;
    let before = trajectory(&mut simulation, at, Stepping::Advance)?;
    let checkpoint: Checkpoint =
        serde_json::from_slice(&serde_json::to_vec(&simulation.checkpoint()?)?)?;
    let mut restored =
        Simulation::from_checkpoint(checkpoint, bad_econ_compute::testing::device(64)?)?;
    let after = trajectory(&mut restored, days - at, Stepping::Advance)?;
    Ok(before.into_iter().chain(after).collect())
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
            first_divergence(&expected, actual).map_or(Ok(()), |day| {
                Err(anyhow!("golden {name} diverged on day {}", day + 1))
            })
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
fn industrial_people_match_golden_trajectory_on_gpu() -> Result<()> {
    check("industrial-people", INDUSTRIAL, 60)
}

const UNORGANIZED: Origin = Origin::Unorganized {
    people: 10_000,
    seed: 42,
};

#[test]
fn unorganized_labor_matches_golden_trajectory_on_gpu() -> Result<()> {
    check("industrial-unorganized", UNORGANIZED, 40)
}

const INDUSTRIAL_HOUSEHOLDS: Origin = Origin::Households {
    households: 5_000,
    seed: 7,
    experiment: Experiment::Baseline,
};

#[test]
fn industrial_households_above_the_large_market_threshold_match_golden_trajectory_on_gpu()
-> Result<()> {
    check("industrial-households", INDUSTRIAL_HOUSEHOLDS, 12)
}

const INDUSTRIAL_SHORTAGE_HOUSEHOLDS: Origin = Origin::Households {
    households: 8_000,
    seed: 3,
    experiment: Experiment::Shortage,
};

#[test]
fn industrial_shortage_households_in_the_pooled_bread_checkout_match_golden_trajectory_on_gpu()
-> Result<()> {
    check(
        "industrial-households-shortage",
        INDUSTRIAL_SHORTAGE_HOUSEHOLDS,
        12,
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
        ("industrial-shortage", Experiment::Shortage),
        ("industrial-transport", Experiment::Transport),
        ("industrial-concentrated", Experiment::Concentrated),
    ]
    .into_iter()
    .try_for_each(|(name, experiment)| {
        check(
            name,
            Origin::People {
                people: 4_000,
                economy: Economy::Industrial,
                seed: 11,
                experiment,
            },
            20,
        )
    })
}

#[test]
fn scenario_files_match_golden_trajectories_on_gpu() -> Result<()> {
    [
        ("file-custom-population", "scenarios/custom-population.json"),
        ("file-industrial", "scenarios/industrial.json"),
        ("file-institutions", "scenarios/institutions.json"),
        ("file-property", "scenarios/property.json"),
        ("file-railway", "scenarios/railway.json"),
    ]
    .into_iter()
    .try_for_each(|(name, path)| check(name, Origin::File(path), 40))
}

const SCALED: [(&str, Origin); 2] = [
    (
        "file-baseline-20k-people",
        Origin::Scaled {
            path: "scenarios/baseline.json",
            people: 20_000,
        },
    ),
    (
        "file-shortage-20k-people",
        Origin::Scaled {
            path: "scenarios/shortage.json",
            people: 20_000,
        },
    ),
];

#[test]
fn scaled_scenario_files_match_golden_trajectories_and_repeat_after_other_work_on_gpu() -> Result<()>
{
    SCALED.into_iter().try_for_each(|(name, origin)| {
        let first = simulate(origin, 12, Stepping::Advance)?;
        compare(name, &first)?;
        simulate(INDUSTRIAL, 4, Stepping::Advance)?;
        let again = simulate(origin, 4, Stepping::Advance)?;
        first_divergence(&first[..4], &again).map_or(Ok(()), |day| {
            Err(anyhow!(
                "{name} diverged from its first run on day {}",
                day + 1
            ))
        })
    })
}

#[test]
fn recorded_phases_match_advanced_days_on_gpu() -> Result<()> {
    [
        ("industrial-people", INDUSTRIAL),
        ("industrial-unorganized", UNORGANIZED),
        ("file-railway", Origin::File("scenarios/railway.json")),
        ("industrial-households", INDUSTRIAL_HOUSEHOLDS),
        (
            "industrial-households-shortage",
            INDUSTRIAL_SHORTAGE_HOUSEHOLDS,
        ),
    ]
    .into_iter()
    .try_for_each(|(name, origin)| {
        let advanced = simulate(origin, 12, Stepping::Advance)?;
        let recorded = simulate(origin, 12, Stepping::Recorded)?;
        first_divergence(&advanced, &recorded).map_or(Ok(()), |day| {
            Err(anyhow!(
                "{name}: recorded phases diverged from advance on day {}",
                day + 1
            ))
        })
    })
}

#[test]
fn checkpoint_resume_matches_uninterrupted_days_on_gpu() -> Result<()> {
    [INDUSTRIAL, Origin::File("scenarios/institutions.json")]
        .into_iter()
        .try_for_each(|origin| {
            let straight = simulate(origin, 24, Stepping::Advance)?;
            let resumed = resumed(origin, 24, 11)?;
            first_divergence(&straight, &resumed).map_or(Ok(()), |day| {
                Err(anyhow!("checkpoint resume diverged on day {}", day + 1))
            })
        })
}

#[test]
fn analysis_report_matches_golden_on_gpu() -> Result<()> {
    let request: AnalysisRequest = serde_json::from_slice(&std::fs::read(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("scenarios/analysis.json"),
    )?)?;
    let report = serde_json::to_value(request.run(&bad_econ_compute::testing::device(64)?)?)?;
    Golden::current().settle("analysis", &report)
}
