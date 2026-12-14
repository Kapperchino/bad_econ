use crate::settlement::{INPUT_SLOTS, input_cost_field, input_good_field};
use crate::*;
use bad_econ_domain::{
    CommercialAccount,
    commerce::{PORTFOLIO_SLOTS, REPEAT_ORDERS, SETTLED_ORDERS},
    enterprise::{CommercialNetworks, EnterpriseState},
};

pub mod brokerage;
pub mod desks;
pub mod flows;
pub mod relationships;
pub mod shortage;

pub(crate) use desks::capacity;
pub use desks::open_desks;
pub use flows::{age_flows, finish};
pub use relationships::Trade;
pub(crate) use relationships::{AddressBook, Connection};
pub(crate) use shortage::SellerShortage;

pub(crate) const fn brokered(market: MarketFlag) -> bool {
    matches!(
        market,
        MarketFlag::Input(InputMarket::Grain | InputMarket::Flour | InputMarket::Other)
    )
}

pub(crate) fn applies_to(networks: CommercialNetworks, market: MarketFlag) -> bool {
    !networks.is_disabled() && matches!(market, MarketFlag::Input(_))
}

pub fn applies(networks: CommercialNetworks, market: bad_econ_domain::Market) -> bool {
    !networks.is_disabled()
        && matches!(market, bad_econ_domain::Market::Input(good)
            if !matches!(good, Good::Construction | Good::Housing | Good::Railway))
}

#[cube]
pub fn commercial_input(
    config: &EconomyConfig,
    parameters: &EconomyParameters,
    buyer: u32,
) -> bool {
    let good = parameters.traded_good();
    comptime!(!config.commercial_networks.is_disabled() && brokered(parameters.market))
        && buyer >= config.first_firm
        && good != good_word(Good::Housing)
        && good != good_word(Good::Railway)
}
