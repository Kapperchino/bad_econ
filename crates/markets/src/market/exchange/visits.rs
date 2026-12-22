use super::desks::{DESK_MINUTES, desk_of};
use crate::*;
use bad_econ_core::{
    system,
    table::{At, Ref, Unique},
};
use bad_econ_domain::{
    CommercialAccount,
    enterprise::{CommercialNetworks, EnterpriseState},
};
use bad_econ_world::{
    business::{HandlingBatch, distributor},
    commerce::portfolios::portfolio_of,
    tables::{
        ActorView, Actors, Broker, BrokerRow, Brokerage, Consultation, Consultations, Firms,
        Portfolio, Portfolios,
    },
};

#[cube]
fn visit_time(config: &EconomyConfig, broker: &ActorView, visitors: u32) -> Ticks {
    let batch = HandlingBatch::of(config, broker);
    CheckedTicks::ceiling_ratio(
        ticks(visitors * comptime!(DESK_MINUTES as u32), 0),
        batch.units,
        max(batch.minutes, 1),
    )
    .value
}

#[cube]
pub fn visit_fee(broker: &ActorView) -> u32 {
    let margin = min(broker.retail_margin().extract(LOW_WORD), POLICY_SCALE);
    ceildiv(
        comptime!(DESK_MINUTES as u32)
            * max(broker.wage().extract(LOW_WORD), 1)
            * (POLICY_SCALE + margin),
        POLICY_SCALE,
    )
}

#[cube]
pub fn receives_visitors(config: &EconomyConfig, firm: &ActorView) -> bool {
    comptime!(matches!(
        config.commercial_networks,
        CommercialNetworks::Enabled
    )) && distributor(firm)
        && firm
            .code::<EnterpriseState>()
            .is(EnterpriseState::Operating)
        && !lt(firm.retail_open(), visit_time(config, firm, 1u32))
}

#[system(over = Broker)]
pub fn receive_visitors(
    desk: BrokerRow,
    config: EconomyConfig,
    actors: Actors,
    firms: Firms,
    portfolios: Portfolios,
    consultations: Consultations,
) {
    let firm = desk_of(&desk);
    let visitors = consultations
        .at(Ref::<Consultation>::new(firm.row()))
        .visitors();
    if visitors > 0 {
        let mut broker = actors.claim(firm);
        let mut retail = firms.claim_of(firm);
        let mut portfolio = portfolios.claim(Unique::<Portfolio>::assume(portfolio_of(
            &config,
            firm.row(),
        )));
        let time = visit_time(&config, &broker.view(), visitors);
        let earned = times32(visitors, visit_fee(&broker.view()));
        broker.set_retail_open(positive(broker.retail_open(), time));
        broker.add_cash(earned);
        broker.add_business_revenue(earned);
        retail.add_brokerage(
            At::<Brokerage>::new(comptime!(CommercialAccount::Commission as u32)),
            earned,
        );
        portfolio.add_requested_units(time);
        portfolio.add_expected_fees(earned);
    }
}
