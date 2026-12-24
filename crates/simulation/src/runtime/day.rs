use super::lifecycle::PhaseChecks;
use crate::{
    Simulation, registry::commit::commit_enterprises, reporting::observation::observe_with_control,
};
use anyhow::Result;
use bad_econ_compute::system::Sharing;
use bad_econ_core::{
    schedule::{CompiledSchedule, ConflictRule, HostStage, Schedule, StageAccess},
    world::World as CoreWorld,
};
use bad_econ_demography::DemographyRuntime;
use bad_econ_domain::{Phase, PhaseEvidence, Scenario, arithmetic::add};
use bad_econ_economy::{
    accounting::audit::RingValidation,
    runtime::EconomyRuntime,
    subsystem::{CHECK_FAULTS, CLEAR_FAULTS, SETTLE_WORK, START_WORK, Trace, phase_name},
    world::World,
};
use bad_econ_research::ResearchRuntime;
use bad_econ_world::host::Control;
use std::sync::Arc;

pub(crate) type DaySchedule = Arc<CompiledSchedule<Simulation>>;

#[derive(Clone)]
pub(crate) struct DayTurn {
    pub phase: Phase,
    pub trace: Trace,
    pub checks: PhaseChecks,
    pub evidence: PhaseEvidence,
}

impl DayTurn {
    pub fn new(phase: Phase, trace: Trace, checks: PhaseChecks) -> Self {
        Self {
            phase,
            trace,
            checks,
            evidence: PhaseEvidence::default(),
        }
    }
}

fn control_stage(
    sharing: Sharing,
    run: fn(&mut Simulation) -> Result<()>,
) -> HostStage<Simulation> {
    HostStage::new(
        StageAccess::default().touching([Control::touched(sharing)]),
        run,
    )
}

fn idle_stage() -> HostStage<Simulation> {
    HostStage::new(StageAccess::default(), |_| Ok(()))
}

fn settling_stage(phase: Phase) -> HostStage<Simulation> {
    match phase {
        Phase::AccountsDecisions => control_stage(Sharing::Read, check_world),
        Phase::Audit => HostStage::new(StageAccess::everything(), audit_day),
        _ => idle_stage(),
    }
}

fn checking_stage(phase: Phase) -> HostStage<Simulation> {
    match phase {
        Phase::AccountsDecisions | Phase::Audit => idle_stage(),
        _ => control_stage(Sharing::Read, check_faults),
    }
}

fn clear_faults(simulation: &mut Simulation) -> Result<()> {
    match simulation.turn.phase {
        Phase::Opening => simulation.world.clear_faults(),
        _ => simulation.world.clear_progress(),
    }
    Ok(())
}

fn check_world(simulation: &mut Simulation) -> Result<()> {
    simulation.world.check()
}

fn check_faults(simulation: &mut Simulation) -> Result<()> {
    match simulation.turn.checks {
        PhaseChecks::Immediate => check_world(simulation),
        PhaseChecks::Batched => Ok(()),
    }
}

pub(crate) fn admit_memory(world: &World, phase: Phase) -> Result<()> {
    world
        .device
        .admit(format_args!("simulation memory during {phase:?}"), 0)
        .map(drop)
}

fn audit_day(simulation: &mut Simulation) -> Result<()> {
    simulation.snapshot = observe_with_control(simulation, RingValidation::Occupied)?;
    let day = add(simulation.world.clock.day, 1)?;
    simulation.world.begin(day)?;
    simulation.snapshot.day = day;
    simulation.snapshot.weather = simulation
        .world
        .scenario
        .weather(simulation.world.clock.day);
    commit_enterprises(simulation)?;
    check_world(simulation)
}

fn schedule_anchors(schedule: &mut Schedule<Simulation>) {
    Phase::ALL.into_iter().for_each(|phase| {
        let name = phase_name(phase);
        schedule
            .stage(CLEAR_FAULTS, control_stage(Sharing::Write, clear_faults))
            .during(name)
            .stage(START_WORK, idle_stage())
            .during(name)
            .after(CLEAR_FAULTS)
            .stage(SETTLE_WORK, settling_stage(phase))
            .during(name)
            .after(START_WORK)
            .stage(CHECK_FAULTS, checking_stage(phase))
            .during(name)
            .after(SETTLE_WORK);
    });
}

pub(crate) fn compile(scenario: &Scenario, world: &CoreWorld) -> Result<DaySchedule> {
    stages(scenario).compile(world).map(Arc::new)
}

pub(crate) fn stages(scenario: &Scenario) -> Schedule<Simulation> {
    let mut schedule = Schedule::default();
    schedule
        .resolve_conflicts(ConflictRule::Registration)
        .phases(Phase::ALL.map(phase_name));
    schedule_anchors(&mut schedule);
    EconomyRuntime::schedule(&mut schedule, scenario);
    DemographyRuntime::schedule(&mut schedule, scenario);
    bad_econ_enterprise::runtime::schedule(&mut schedule);
    if scenario.config().research.is_some() {
        ResearchRuntime::schedule(&mut schedule);
    }
    if let Some(labor) = scenario.config().labor {
        bad_econ_labor::schedule(&mut schedule, labor);
    }
    if let Some(finance) = &scenario.config().finance {
        bad_econ_finance::schedule(&mut schedule, finance);
    }
    schedule
}
