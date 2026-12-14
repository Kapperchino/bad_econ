use super::*;
use crate::settlement::{INPUT_SLOTS, input_cost_field, input_good_field};
use bad_econ_compute::capabilities::PlaneWidth;
use bad_econ_compute::gpu::device::MAX_WORKGROUP_SIZE;
use bad_econ_compute::parallel::bits::{SetBits, pack_pair};
use bad_econ_compute::storage::codes::code_word;
use bad_econ_domain::{
    CommercialAccount,
    commerce::{PORTFOLIO_SLOTS, REPEAT_ORDERS, SETTLED_ORDERS},
    enterprise::{CommercialNetworks, EnterpriseState},
};
use listings::*;

pub mod allocation;
pub mod brokerage;
pub mod cells;
pub mod commissions;
pub(crate) mod congestion;
pub mod directory;
pub mod geography;
pub mod labor;
pub use bad_econ_world::commerce::{broker_words, layout, listings, words};
pub mod lists;
pub mod masks;
pub mod quotes;
pub mod relationships;
pub mod requests;
pub mod reservation;
pub mod routes;
use allocation::RequestTotals;
pub use allocation::{allocate_grouped, discovery_dispatch};
use cells::queue;
use cells::*;
pub use commissions::{SellerRecovery, begin_day, finish};
pub(crate) use commissions::{
    charge, commercial_input, exhausted, filled_quantity, seller_shortfall, unfilled_units,
};
pub use directory::BrokerDirectory;
pub use geography::locate_customers;
pub(crate) use labor::capacity;
use labor::*;
pub(crate) use layout::portfolio_firms;
use layout::*;
use lists::*;
pub use masks::restore_topology;
use masks::*;
pub use quotes::Propagation;
pub use quotes::QuoteExchange;
use relationships::{Connection, Relationship, Trade};
pub(crate) use relationships::{SupplierTrade, remember_supplier};
pub use requests::ExchangeRequests;
use requests::*;
pub(super) use requests::{
    consider, discoveries, introduction, list_request, mark, queued, retries,
};
use reservation::*;
pub use reservation::{BrokerReservations, fallback_score, save_fallback};
use routes::*;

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
