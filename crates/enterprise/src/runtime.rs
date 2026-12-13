use super::{management::EnterpriseManagement, ownership::OwnershipRuntime};
use bad_econ_core::schedule::Schedule;
use bad_econ_domain::Phase;
use bad_econ_world::subsystem::{Hosts, Placed, Slot, Subsystem, Turn, hosted_stage};

pub struct EnterpriseRuntime {
    pub ownership: OwnershipRuntime,
    pub management: EnterpriseManagement,
}

impl EnterpriseRuntime {
    pub fn schedule<C: Hosts<Self>>(schedule: &mut Schedule<C>) {
        schedule
            .stage(
                "assign_management",
                hosted_stage(|turn: Turn<'_, Self>| {
                    turn.runtime.management.assign(&turn.world.hosted()?);
                    Ok(())
                }),
            )
            .within(Phase::Observation, Slot::Prepare);
        schedule
            .stage(
                "distribute_profits",
                hosted_stage(|turn: Turn<'_, Self>| {
                    turn.runtime.ownership.distribute(&turn.world.hosted()?);
                    Ok(())
                }),
            )
            .within(Phase::AccountsDecisions, Slot::Main);
    }
}

impl Subsystem for EnterpriseRuntime {}
