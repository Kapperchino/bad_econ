use super::{
    management::assign_owner_firms,
    ownership::{declare_dividends, distribute_dividends, levy_corporate_tax},
};
use bad_econ_core::schedule::{Gating, Schedule};
use bad_econ_domain::{Phase, Statute};
use bad_econ_world::{
    configuration::HomeProduction,
    subsystem::{Hosted, Placed, Slot},
};

fn taxing_profits<C: Hosted>(context: &C) -> Gating {
    match context
        .economy()
        .config()
        .legislation
        .setting(Statute::CorporateTax)
    {
        0 => Gating::Skip,
        _ => Gating::Run,
    }
}

fn producing_at_home<C: Hosted>(context: &C) -> Gating {
    match context.economy().config().home_production {
        HomeProduction::Available => Gating::Run,
        HomeProduction::Unavailable => Gating::Skip,
    }
}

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
