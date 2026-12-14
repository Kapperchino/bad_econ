use crate::settlement::{INPUT_SLOTS, input_cost_field, input_good_field};
use crate::*;
use bad_econ_domain::{
    CommercialAccount,
    commerce::{PORTFOLIO_SLOTS, REPEAT_ORDERS, SETTLED_ORDERS},
    enterprise::{CommercialNetworks, EnterpriseState},
};

pub mod brokerage;
pub mod desks;
pub mod relationships;

pub(crate) use desks::capacity;
pub use desks::open_desks;
pub use relationships::Trade;
pub(crate) use relationships::{AddressBook, Connection};

pub(crate) const fn brokered(market: MarketFlag) -> bool {
    matches!(
        market,
        MarketFlag::Input(InputMarket::Grain | InputMarket::Flour | InputMarket::Other)
    )
}

pub(crate) fn applies_to(networks: CommercialNetworks, market: MarketFlag) -> bool {
    !networks.is_disabled() && matches!(market, MarketFlag::Input(_))
}
