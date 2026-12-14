use super::{
    configuration::market_tables,
    host::{control, economy_config},
    recovery::CopyDirection,
    world::World,
};
use anyhow::Result;
use bad_econ_compute::system::{ResourceTouch, Sharing, SystemSet};
use bad_econ_core::{
    schedule::{Context, HostStage, StageHandle},
    world::TableStore,
};
use bad_econ_domain::{Phase, PhaseEvidence, State};
use std::any::type_name;

#[derive(Clone, Copy, Debug)]
pub enum Trace {
    Record,
    Discard,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slot {
    Prepare,
    Open,
    Main,
    Close,
}

pub const CLEAR_FAULTS: &str = "clear_faults";
pub const START_WORK: &str = "start_work";
pub const SETTLE_WORK: &str = "settle_work";
pub const CHECK_FAULTS: &str = "check_faults";

pub const fn phase_name(phase: Phase) -> &'static str {
    match phase {
        Phase::Opening => "opening",
        Phase::Observation => "observation",
        Phase::Proposal => "proposal",
        Phase::Commitment => "commitment",
        Phase::WorkPayment => "work_payment",
        Phase::ProvisionPurchase => "provision_purchase",
        Phase::PhysicalClose => "physical_close",
        Phase::AccountsDecisions => "accounts_decisions",
        Phase::Audit => "audit",
    }
}

pub trait Placed {
    fn within(self, phase: Phase, slot: Slot) -> Self;
}

impl<C> Placed for StageHandle<'_, C> {
    fn within(self, phase: Phase, slot: Slot) -> Self {
        let stage = self.during(phase_name(phase));
        match slot {
            Slot::Prepare => stage.before(CLEAR_FAULTS),
            Slot::Open => stage.after(CLEAR_FAULTS).before(START_WORK),
            Slot::Main => stage.after(START_WORK).before(SETTLE_WORK),
            Slot::Close => stage.after(SETTLE_WORK).before(CHECK_FAULTS),
        }
    }
}

pub struct Turn<'a, R> {
    pub world: &'a mut World,
    pub runtime: &'a mut R,
    pub trace: Trace,
    pub evidence: &'a mut PhaseEvidence,
}

pub trait Hosted: Context + 'static {
    fn world(&self) -> &World;
}

pub trait Hosts<R>: Hosted {
    fn turn(&mut self) -> Turn<'_, R>;
}

pub fn evidence() -> ResourceTouch {
    ResourceTouch::hosted("evidence", Sharing::Write)
}

fn runtime<R>() -> ResourceTouch {
    ResourceTouch::hosted(type_name::<R>(), Sharing::Write)
}

pub fn hosted_stage<C: Hosts<R>, R: 'static>(
    launches: SystemSet,
    run: impl Fn(&World, &mut R) -> Result<()> + Send + Sync + 'static,
) -> HostStage<C> {
    HostStage::launching(launches, move |context: &mut C| {
        let turn = context.turn();
        run(turn.world, turn.runtime)
    })
    .touching([runtime::<R>()])
}

pub fn recorded_stage<C: Hosts<R>, R: 'static>(
    launches: SystemSet,
    run: impl Fn(Turn<'_, R>) -> Result<()> + Send + Sync + 'static,
) -> HostStage<C> {
    HostStage::launching(launches, move |context: &mut C| run(context.turn())).touching([
        runtime::<R>(),
        evidence(),
        economy_config(Sharing::Write),
        market_tables(Sharing::Write),
        control(Sharing::Write),
    ])
}

pub trait Subsystem {
    fn tables(&self, _world: &World) -> Vec<TableStore> {
        Vec::new()
    }

    fn preserve(&self, _world: &World, _direction: CopyDirection) -> Result<()> {
        Ok(())
    }

    fn record(&self, _world: &World, _direction: CopyDirection, _state: &mut State) -> Result<()> {
        Ok(())
    }
}

impl<T: Subsystem> Subsystem for Option<T> {
    fn tables(&self, world: &World) -> Vec<TableStore> {
        self.iter()
            .flat_map(|subsystem| subsystem.tables(world))
            .collect()
    }

    fn preserve(&self, world: &World, direction: CopyDirection) -> Result<()> {
        self.as_ref()
            .map_or(Ok(()), |subsystem| subsystem.preserve(world, direction))
    }

    fn record(&self, world: &World, direction: CopyDirection, state: &mut State) -> Result<()> {
        self.as_ref().map_or(Ok(()), |subsystem| {
            subsystem.record(world, direction, state)
        })
    }
}
