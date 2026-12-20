pub(super) mod checkpoint;
pub(super) mod day;
#[cfg(test)]
mod fault_tests;
pub(super) mod lifecycle;
pub(super) mod memory;
#[cfg(test)]
mod tests;
pub(super) mod undo;

use bad_econ_domain::{Checkpoint, Legislation, Phase, Scenario};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug)]
pub enum SimulationCommand {
    Pause,
    Resume,
    AdvanceDay,
    Reset(Box<Scenario>),
    Restore(Box<Checkpoint>),
    Enact(Legislation),
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RuntimeState {
    Paused,
    Running,
    Advancing(Phase),
    Fault {
        last_audited_day: u64,
        message: String,
    },
}
impl RuntimeState {
    pub fn operational(&self) -> anyhow::Result<()> {
        match self {
            Self::Fault { .. } => Err(anyhow::anyhow!("reset or restore the faulted simulation")),
            Self::Paused | Self::Running | Self::Advancing(_) => Ok(()),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PhaseTiming {
    pub phase: Phase,
    pub milliseconds: f64,
    pub events: usize,
    pub frontier_depth: usize,
}
