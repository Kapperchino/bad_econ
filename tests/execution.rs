use super::fixtures::*;
use anyhow::Result;
use bad_econ_domain::*;
use bad_econ_simulation::{Trace, runtime::*};

#[test]
fn checkpoint_rejects_tampering_and_keeps_last_audited_boundary() -> Result<()> {
    let scenario = Scenario::baseline(30, 8, Experiment::Shortage)?;
    let mut simulation = simulate(&scenario)?;
    simulation.command(SimulationCommand::AdvanceDay)?;
    assert_eq!(simulation.status, RuntimeState::Paused);
    let checkpoint = simulation.checkpoint()?;
    assert!(
        simulation
            .phase(Phase::PhysicalClose, Trace::Record)
            .is_err()
    );
    simulation.phase(Phase::Opening, Trace::Discard)?;
    assert!(simulation.phase(Phase::Opening, Trace::Discard).is_err());
    assert!(simulation.advance().is_err());
    simulation.phase(Phase::Observation, Trace::Discard)?;
    assert_eq!(simulation.checkpoint()?, checkpoint);
    let mut previous = serde_json::to_value(&checkpoint)?;
    previous["version"] = serde_json::json!(66);
    let error = serde_json::from_value::<Checkpoint>(previous).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("unsupported checkpoint format 66")
    );
    let mut json = serde_json::to_value(&checkpoint)?;
    json["state"]["values"][0] = serde_json::json!(0);
    assert!(
        serde_json::from_value::<Checkpoint>(json)?
            .restore()
            .is_err()
    );
    let mut invalid = scenario.initial()?;
    let mut actor = invalid.actors.at(0);
    actor.kind = ActorKind::Firm(Good::Bread);
    invalid.actors.set(0, actor);
    assert!(Checkpoint::new(&scenario, &invalid).is_err());
    invalid = scenario.initial()?;
    invalid.values = StateValues::default();
    assert!(Checkpoint::new(&scenario, &invalid).is_err());
    run_until(&mut simulation, Phase::Opening, Trace::Record)?;
    assert_eq!(simulation.snapshot.day, 2);
    assert_eq!(
        simulation.checkpoint()?.restore()?.state,
        simulation.download()?
    );
    simulation.command(SimulationCommand::Restore(checkpoint.into()))?;
    let state = simulation.download()?;
    for identity in [1, 31] {
        let request = InspectionRequest::new(Identity(identity), &scenario)?;
        let expected = Inspection::from_state(&scenario, &state, &request)?;
        assert_eq!(simulation.inspect(request)?, expected);
    }
    simulation.command(SimulationCommand::Resume)?;
    assert_eq!(simulation.status, RuntimeState::Running);
    simulation.command(SimulationCommand::Pause)?;
    assert_eq!(simulation.status, RuntimeState::Paused);
    Ok(())
}

#[test]
fn arithmetic_fault_rolls_back_and_reset_recovers() -> Result<()> {
    let scenario = Scenario::baseline(1, 42, Experiment::Concentrated)?;
    let mut state = scenario.initial()?;
    state.set(Field::CropWork, 1, 1);
    state.day = 270;
    let grain = state.get(Field::Grain, 0) + state.get(Field::Grain, 1);
    state.set(Field::Grain, 0, grain);
    state.set(Field::Grain, 1, 0);
    state.set(Field::Produced, 1, u64::MAX);
    state.set(Field::Used, 2, u64::MAX);
    state.set(StateColumn::Used(Good::Grain), 2, u64::MAX);
    let mut simulation = simulate(&scenario)?;
    state.ground = simulation.download()?.ground;
    let checkpoint = Checkpoint::new(&scenario, &state)?;
    simulation.command(SimulationCommand::Restore(checkpoint.clone().into()))?;
    let previous = simulation.snapshot.clone();
    assert!(simulation.advance().is_err());
    assert!(matches!(
        simulation.status,
        RuntimeState::Fault {
            last_audited_day: 270,
            ..
        }
    ));
    assert_eq!(simulation.snapshot, previous);
    assert_eq!(simulation.checkpoint()?, checkpoint);
    assert_eq!(simulation.download()?, state);
    assert!(simulation.command(SimulationCommand::Resume).is_err());
    simulation.command(SimulationCommand::Reset(scenario.into()))?;
    simulation.command(SimulationCommand::AdvanceDay)?;
    assert_eq!(simulation.snapshot.day, 1);
    assert_eq!(simulation.status, RuntimeState::Paused);
    Ok(())
}
