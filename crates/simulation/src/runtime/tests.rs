use crate::runtime::RuntimeState;
use crate::{Simulation, Trace};
use anyhow::{Context, Result};
use bad_econ_compute::testing::device;
use bad_econ_domain::*;

#[test]
fn property_allocation_fault_restores_the_audited_gpu_state() -> Result<()> {
    let config = serde_json::from_str(include_str!("../../../../scenarios/property.json"))?;
    let scenario = Scenario::new(config)?;
    let mut initial = scenario.initial()?;
    initial.set(Field::DisplacedPlots, 1, u64::MAX);
    let mut simulation = Simulation::from_state(scenario, initial, device(64)?)?;
    let before = simulation.download()?;
    let checkpoint = simulation.checkpoint()?;
    let phase_error = simulation
        .phase(Phase::Opening, Trace::Discard)
        .unwrap_err();
    match simulation.status {
        RuntimeState::Fault {
            last_audited_day: 0,
            ..
        } => (),
        ref status => panic!("unexpected phase status {status:?}"),
    }
    assert_eq!(simulation.download()?, before);
    simulation.command(crate::runtime::SimulationCommand::Restore(
        checkpoint.clone().into(),
    ))?;
    let day_error = simulation.advance().unwrap_err();
    assert_eq!(phase_error.to_string(), day_error.to_string());
    assert_eq!(simulation.checkpoint()?, checkpoint);
    assert!(matches!(simulation.status, RuntimeState::Fault { .. }));
    assert_eq!(simulation.download()?, before);
    Ok(())
}

#[test]
fn a_faulted_day_keeps_the_old_law_in_force_and_the_bill_pending_on_gpu() -> Result<()> {
    let config = serde_json::from_str(include_str!("../../../../scenarios/property.json"))?;
    let scenario = Scenario::new(config)?;
    let mut initial = scenario.initial()?;
    initial.set(Field::DisplacedPlots, 1, u64::MAX);
    let mut simulation = Simulation::from_state(scenario, initial, device(64)?)?;
    let law = simulation.legislation();
    let bill = law.enact(Statute::WorkdayLimit, 360)?;
    simulation.command(crate::runtime::SimulationCommand::Enact(bill))?;
    let before = simulation.download()?;
    assert_eq!((before.legislation, before.bill), (law, Some(bill)));
    assert!(simulation.advance().is_err());
    assert_eq!(simulation.download()?, before);
    assert_eq!(simulation.legislation(), bill);
    Ok(())
}

#[test]
fn finance_refuses_days_past_the_kernel_day_range_on_gpu() -> Result<()> {
    let mut config = Scenario::baseline(3, 42, Experiment::Baseline)?
        .config()
        .clone();
    config.finance = Some(finance::FinanceConfig {
        banks: vec![finance::BankSeed {
            identity: finance::BankIdentity(10),
            reserves: 100,
            minimum_capital: 100,
            risk_weight: 1000,
        }],
        loans: Vec::new(),
        support: None,
    });
    let mut simulation = Simulation::new(Scenario::new(config)?, device(64)?)?;
    let opening = simulation.observe()?;
    let error = simulation
        .world
        .begin(u64::from(u32::MAX) + 1)
        .err()
        .context("finance must not observe a truncated day")?;
    assert_eq!(simulation.world.clock.day, 0);
    assert_eq!(simulation.observe()?, opening);
    assert!(
        error
            .to_string()
            .contains("day identity capacity exhausted"),
        "{error}"
    );
    Ok(())
}
