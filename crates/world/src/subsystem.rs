use super::world::World;
use anyhow::Result;
use bad_econ_core::schedule::{Driver, HostStage, StageHandle};
use bad_econ_domain::{Phase, PhaseEvidence, ledger::Decision};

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

pub trait Hosted: Driver + 'static {
    fn economy(&self) -> &World;
    fn note(&mut self, decisions: Vec<Decision>);
}

pub trait Hosts<R>: Hosted {
    fn turn(&mut self) -> Turn<'_, R>;
}

pub fn recorded_stage<C: Hosts<R>, R: 'static>(
    run: impl Fn(Turn<'_, R>) -> Result<()> + Send + Sync + 'static,
) -> HostStage<C> {
    HostStage::open(move |context: &mut C| run(context.turn()))
}
