use crate::*;
use bad_econ_domain::{
    CommercialAccount,
    enterprise::{CommercialNetworks, EnterpriseState},
};

pub mod brokerage;
pub mod desks;
pub mod relationships;
pub mod visits;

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
