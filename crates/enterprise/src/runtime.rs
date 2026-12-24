use super::{
    FoundingTerms,
    consulting::consult_brokers,
    management::assign_owner_firms,
    ownership::{declare_dividends, distribute_dividends, levy_corporate_tax},
    regrouping::{announce_guests, receive_people, release_people},
};
use bad_econ_core::schedule::{Gating, Schedule, Series};
use bad_econ_domain::{Phase, Statute, enterprise::CommercialNetworks};
use bad_econ_markets::market::exchange::visits::receive_visitors;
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

fn brokering<C: Hosted>(context: &C) -> Gating {
    match context.economy().config().commercial_networks {
        CommercialNetworks::Enabled => Gating::Run,
        _ => Gating::Skip,
    }
}

pub fn schedule<C: Hosted>(schedule: &mut Schedule<C>) {
    schedule
        .tune(|context: &mut C| Ok(FoundingTerms::of(context.economy())))
        .stage(
            "regroup_people",
            Series::of(announce_guests)
                .then(receive_people)
                .then(release_people),
        )
        .within(Phase::Opening, Slot::Open)
        .stage(
            "consult_brokers",
            Series::of(consult_brokers).then(receive_visitors),
        )
        .within(Phase::ProvisionPurchase, Slot::Close)
        .when(brokering)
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
