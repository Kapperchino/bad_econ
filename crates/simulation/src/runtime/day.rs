use super::lifecycle::PhaseChecks;
use crate::Simulation;
use anyhow::Result;
use bad_econ_compute::{Device, system::Sharing};
use bad_econ_core::{
    pipeline::CompiledPipeline,
    play::Theatre,
    schedule::{
        CompiledSchedule, ConflictRule, Context, HostStage, Schedule, StageAccess, StageLaunch,
    },
    world::World as CoreWorld,
};
use bad_econ_demography::DemographyRuntime;
use bad_econ_domain::{Phase, PhaseEvidence, Scenario, arithmetic::add};
use bad_econ_economy::{
    accounting::audit::RingValidation,
    runtime::EconomyRuntime,
    subsystem::{
        CHECK_FAULTS, CLEAR_FAULTS, Hosted, Hosts, SETTLE_WORK, START_WORK, Trace, Turn, phase_name,
    },
    world::World,
};
use bad_econ_enterprise::runtime::EnterpriseRuntime;
use bad_econ_finance::FinanceRuntime;
use bad_econ_research::ResearchRuntime;
use bad_econ_world::host::control;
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

impl Context for Simulation {
    fn day(&self) -> u32 {
        u32::try_from(self.world.clock.day).unwrap_or(u32::MAX)
    }

    fn device(&self) -> &Device {
        &self.world.device
    }

    fn launch(&self, launch: StageLaunch<'_>) -> Result<()> {
        self.hosted()?.launch_stage(launch);
        Ok(())
    }

    fn run_pipeline(&self, pipeline: &CompiledPipeline) -> Result<()> {
        pipeline.run(self.hosted()?.core()).map(|_| ())
    }
}

impl Hosted for Simulation {
    fn world(&self) -> &World {
        &self.world
    }
}

macro_rules! hosts {
    ($($runtime:ty => $field:ident),+ $(,)?) => {
        $(
            impl Hosts<$runtime> for Simulation {
                fn turn(&mut self) -> Turn<'_, $runtime> {
                    Turn {
                        world: &mut self.world,
                        runtime: &mut self.subsystems.$field,
                        trace: self.turn.trace,
                        evidence: &mut self.turn.evidence,
                    }
                }
            }
        )+
    };
}

hosts! {
    EconomyRuntime => economy,
    DemographyRuntime => demography,
    EnterpriseRuntime => enterprise,
    Option<ResearchRuntime> => research,
    Option<FinanceRuntime> => finance,
}

fn control_stage(
    sharing: Sharing,
    run: fn(&mut Simulation) -> Result<()>,
) -> HostStage<Simulation> {
    HostStage::new(StageAccess::default().touching([control(sharing)]), run)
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
        Phase::Opening | Phase::Observation | Phase::Proposal | Phase::PhysicalClose => {
            control_stage(Sharing::Read, check_faults)
        }
        _ => idle_stage(),
    }
}

fn clear_faults(simulation: &mut Simulation) -> Result<()> {
    match simulation.turn.checks.carries_faults(simulation.turn.phase) {
        true => simulation
            .world
            .device
            .clear_except_fault(&simulation.world.economy.control),
        false => simulation.world.faults().clear(),
    }
    Ok(())
}

fn check_world(simulation: &mut Simulation) -> Result<()> {
    simulation.world.faults().check()
}

fn check_faults(simulation: &mut Simulation) -> Result<()> {
    match simulation.turn.checks {
        PhaseChecks::Immediate => check_world(simulation),
        PhaseChecks::Batched => Ok(()),
    }
}

fn audit_day(simulation: &mut Simulation) -> Result<()> {
    simulation.snapshot = simulation
        .observer()
        .observe_with_control(RingValidation::Occupied)?;
    simulation.world.clock.day = add(simulation.world.clock.day, 1)?;
    simulation.snapshot.day = simulation.world.clock.day;
    simulation.snapshot.weather = simulation
        .world
        .scenario
        .weather(simulation.world.clock.day);
    simulation.enterprises().commit_enterprises()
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
    let mut schedule = Schedule::default();
    schedule
        .resolve_conflicts(ConflictRule::Registration)
        .phases(Phase::ALL.map(phase_name));
    schedule_anchors(&mut schedule);
    EconomyRuntime::schedule(&mut schedule, scenario);
    DemographyRuntime::schedule(&mut schedule, scenario);
    EnterpriseRuntime::schedule(&mut schedule);
    if scenario.config().research.is_some() {
        ResearchRuntime::schedule(&mut schedule);
    }
    if let Some(labor) = scenario.config().labor {
        bad_econ_labor::schedule(&mut schedule, labor);
    }
    if let Some(finance) = &scenario.config().finance {
        FinanceRuntime::schedule(&mut schedule, finance);
    }
    schedule.compile(world).map(Arc::new)
}
