use anyhow::{Context, Result, anyhow};
use bad_econ_domain::{CohortSizes, Economy, Experiment, Phase, Scenario, ScenarioConfig, State};
use bad_econ_simulation::{Simulation, Trace};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, path::PathBuf};

const DAYS: u32 = 3;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct PhaseRecord {
    day: u32,
    phase: String,
    records: String,
    columns: BTreeMap<usize, String>,
}

fn digest(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .take(6)
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn columns(state: &State) -> Vec<String> {
    let actors = state.actors.len().max(1);
    state
        .values
        .chunks(actors)
        .map(|column| digest(bytemuck::cast_slice(column)))
        .collect()
}

fn records(state: &State) -> Result<String> {
    let outside = State {
        values: Vec::new(),
        ..state.clone()
    };
    Ok(digest(&serde_json::to_vec(&outside)?))
}

fn trajectory(scenario: Scenario) -> Result<Vec<PhaseRecord>> {
    let mut simulation = Simulation::new(scenario, bad_econ_compute::testing::device(64)?)?;
    let mut previous = columns(&simulation.download()?);
    (0..DAYS)
        .flat_map(|day| Phase::ALL.into_iter().map(move |phase| (day, phase)))
        .map(|(day, phase)| {
            simulation.phase(phase, Trace::Discard)?;
            let state = simulation.download()?;
            let current = columns(&state);
            let changed = current
                .iter()
                .enumerate()
                .filter(|&(column, digest)| previous.get(column) != Some(digest))
                .map(|(column, digest)| (column, digest.clone()))
                .collect();
            previous = current;
            Ok(PhaseRecord {
                day,
                phase: format!("{phase:?}"),
                records: records(&state)?,
                columns: changed,
            })
        })
        .collect()
}

fn compare(name: &str, expected: &[PhaseRecord], actual: &[PhaseRecord]) -> Result<()> {
    (expected.len() == actual.len())
        .then_some(())
        .with_context(|| format!("{name} recorded another number of phases"))?;
    expected
        .iter()
        .zip(actual)
        .try_for_each(|(expected, actual)| {
            let place = format!("{name}: day {}, {}", expected.day, expected.phase);
            let column = expected
                .columns
                .iter()
                .chain(&actual.columns)
                .map(|(column, _)| *column)
                .filter(|column| expected.columns.get(column) != actual.columns.get(column))
                .min();
            match (column, expected.records == actual.records) {
                (Some(column), _) => Err(anyhow!("{place}: column {column} differs first")),
                (None, false) => Err(anyhow!("{place}: the records outside the columns differ")),
                (None, true) => Ok(()),
            }
        })
}

fn check(name: &str, scenario: Scenario) -> Result<()> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/reference")
        .join(format!("{name}.json"));
    let actual = trajectory(scenario)?;
    match std::env::var_os("BAD_ECON_BLESS_REFERENCE") {
        Some(_) => {
            std::fs::create_dir_all(path.parent().context("the reference has no directory")?)?;
            Ok(std::fs::write(path, serde_json::to_string(&actual)?)?)
        }
        None => {
            let expected: Vec<PhaseRecord> = serde_json::from_slice(&std::fs::read(path)?)?;
            compare(name, &expected, &actual)
        }
    }
}

fn file(path: &str) -> Result<Scenario> {
    let config: ScenarioConfig = serde_json::from_slice(&std::fs::read(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(path),
    )?)?;
    Scenario::new(config)
}

#[test]
fn industrial_phases_match_the_reference_on_gpu() -> Result<()> {
    check(
        "industrial",
        Scenario::for_people(
            6000,
            CohortSizes::default(),
            Economy::Industrial,
            42,
            Experiment::Baseline,
        )?,
    )
}

#[test]
fn agrarian_phases_match_the_reference_on_gpu() -> Result<()> {
    check(
        "agrarian",
        Scenario::for_people(
            4000,
            CohortSizes::default(),
            Economy::Agrarian,
            7,
            Experiment::Baseline,
        )?,
    )
}

#[test]
fn railway_phases_match_the_reference_on_gpu() -> Result<()> {
    check("railway", file("scenarios/railway.json")?)
}

#[test]
fn institution_phases_match_the_reference_on_gpu() -> Result<()> {
    check("institutions", file("scenarios/institutions.json")?)
}

#[test]
fn property_phases_match_the_reference_on_gpu() -> Result<()> {
    check("property", file("scenarios/property.json")?)
}
