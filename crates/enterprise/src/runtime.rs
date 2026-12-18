use super::{
    management::{EnterpriseManagement, assign_owner_firms},
    ownership::{OwnershipRuntime, declare_dividends, distribute_dividends, levy_corporate_tax},
};
use bad_econ_core::{
    schedule::{Gating, Schedule},
    world::TableStore,
};
use bad_econ_domain::{Phase, Statute};
use bad_econ_world::{
    configuration::HomeProduction,
    subsystem::{Hosted, Placed, Slot, Subsystem},
    world::World,
};

pub struct EnterpriseRuntime {
    pub ownership: OwnershipRuntime,
    pub management: EnterpriseManagement,
}

fn taxing_profits<C: Hosted>(context: &C) -> Gating {
    match context
        .world()
        .economy
        .config
        .legislation
        .setting(Statute::CorporateTax)
    {
        0 => Gating::Skip,
        _ => Gating::Run,
    }
}

fn producing_at_home<C: Hosted>(context: &C) -> Gating {
    match context.world().economy.config.home_production {
        HomeProduction::Available => Gating::Run,
        HomeProduction::Unavailable => Gating::Skip,
    }
}

impl EnterpriseRuntime {
    pub fn schedule<C: Hosted>(schedule: &mut Schedule<C>) {
        schedule
            .stage("assign_management", assign_owner_firms)
            .within(Phase::Observation, Slot::Prepare)
            .when(producing_at_home)
            .stage("levy_corporate_tax", levy_corporate_tax)
            .within(Phase::AccountsDecisions, Slot::Main)
            .when(taxing_profits)
            .stage("declare_dividends", declare_dividends)
            .within(Phase::AccountsDecisions, Slot::Main)
            .stage("distribute_dividends", distribute_dividends)
            .within(Phase::AccountsDecisions, Slot::Main);
    }
}

impl Subsystem for EnterpriseRuntime {
    fn tables(&self, _world: &World) -> Vec<TableStore> {
        self.management
            .tables()
            .into_iter()
            .chain(self.ownership.tables())
            .collect()
    }
}
