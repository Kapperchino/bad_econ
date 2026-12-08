use super::*;
use crate::settlement::{INPUT_SLOTS, input_cost_field, input_good_field};
use crate::world::World;
use bad_econ_compute::capabilities::PlaneWidth;
use bad_econ_compute::gpu::device::MAX_WORKGROUP_SIZE;
use bad_econ_compute::parallel::bits::{SetBits, pack_pair};
use bad_econ_compute::storage::codes::code_word;
use bad_econ_compute::system::{Partitioning, System, Tiling};
use bad_econ_domain::{
    CommercialAccount,
    commerce::{PORTFOLIO_SLOTS, REPEAT_ORDERS, SETTLED_ORDERS},
    enterprise::{CommercialNetworks, EnterpriseState},
};
use listings::*;

pub mod allocation;
pub mod cells;
pub mod commissions;
pub(crate) mod congestion;
pub mod directory;
pub mod geography;
pub mod labor;
pub mod layout;
pub mod listings;
pub mod lists;
pub mod masks;
pub mod quotes;
pub mod relationships;
pub mod requests;
pub mod reservation;
pub mod routes;
use allocation::RequestTotals;
pub(crate) use allocation::{allocate_grouped, discovery_dispatch};
use cells::queue;
use cells::*;
pub use commissions::{SellerRecovery, begin_day, finish};
pub(crate) use commissions::{
    charge, commercial_input, exhausted, filled_quantity, seller_shortfall, unfilled_units,
};
pub use directory::BrokerDirectory;
pub(crate) use geography::locate_customers;
pub(crate) use labor::capacity;
use labor::*;
pub(crate) use layout::padded_firms;
use layout::*;
use lists::*;
pub(crate) use masks::restore_topology;
use masks::*;
pub(crate) use quotes::Propagation;
pub use quotes::QuoteExchange;
use relationships::{Connection, Relationship, Trade};
pub use requests::ExchangeRequests;
use requests::*;
pub(super) use requests::{
    consider, discoveries, introduction, list_request, mark, queued, retries,
};
use reservation::*;
pub use reservation::{BrokerReservations, fallback_score, save_fallback};
use routes::*;

pub fn words(networks: CommercialNetworks, firms: usize, households: usize) -> usize {
    match networks {
        CommercialNetworks::Disabled => 0,
        _ => PriceTable::exchange_words(firms, households),
    }
}

pub fn broker_words(firms: usize, brokers: usize) -> usize {
    BrokerTable::sized(firms, brokers).length()
}

pub(crate) const fn brokered(market: MarketFlag) -> bool {
    matches!(
        market,
        MarketFlag::Input(InputMarket::Grain | InputMarket::Flour | InputMarket::Other)
    )
}

pub(crate) fn applies(networks: CommercialNetworks, market: bad_econ_domain::Market) -> bool {
    !networks.is_disabled()
        && matches!(market, bad_econ_domain::Market::Input(good)
            if !matches!(good, Good::Construction | Good::Housing | Good::Railway))
}
