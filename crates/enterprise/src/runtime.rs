use super::{management::EnterpriseManagement, ownership::OwnershipRuntime};
use anyhow::Result;
use bad_econ_domain::{Phase, PhaseEvidence};
use bad_econ_economy::subsystem::{Slot, Step, Subsystem};
use bad_econ_economy::world::World;

pub struct EnterpriseRuntime {
    pub ownership: OwnershipRuntime,
    pub management: EnterpriseManagement,
}

impl Subsystem for EnterpriseRuntime {
    fn step(&mut self, world: &mut World, step: Step, _evidence: &mut PhaseEvidence) -> Result<()> {
        match (step.slot, step.phase) {
            (Slot::Prepare, Phase::Observation) => {
                self.management.assign(
                    &world.device,
                    &world.economy.state,
                    &world.economy.config,
                    world.clock.kernel_day()?,
                );
                Ok(())
            }
            (Slot::Main, Phase::AccountsDecisions) => {
                self.ownership
                    .distribute(world.gpu(), &world.economy.control);
                Ok(())
            }
            _ => Ok(()),
        }
    }
}
