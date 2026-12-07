use super::*;
use crate::domain::{
    CommercialAccount,
    commerce::{PORTFOLIO_SLOTS, REPEAT_ORDERS, SETTLED_ORDERS},
    enterprise::{CommercialNetworks, EnterpriseState},
};
use crate::simulation::Simulation;
use crate::simulation::capabilities::PlaneWidth;
use crate::simulation::economy::settlement::{INPUT_SLOTS, input_cost_field, input_good_field};
use crate::simulation::gpu::device::MAX_WORKGROUP_SIZE;
use crate::simulation::parallel::bits::{SetBits, pack_pair};
use crate::simulation::storage::codes::code_word;
use crate::simulation::system::{Partitioning, System, Tiling};
use listings::*;

mod allocation;
mod cells;
mod commissions;
pub(in crate::simulation::economy) mod congestion;
mod directory;
mod geography;
mod labor;
mod layout;
pub(in crate::simulation) mod listings;
mod lists;
mod masks;
mod quotes;
pub(in crate::simulation::economy) mod relationships;
mod requests;
mod reservation;
mod routes;
#[cfg(test)]
mod tests;
use allocation::RequestTotals;
pub(in crate::simulation) use allocation::{allocate_grouped, discovery_dispatch};
use cells::queue;
use cells::*;
pub(in crate::simulation) use commissions::{SellerRecovery, begin_day, finish};
pub(in crate::simulation::economy) use commissions::{
    charge, commercial_input, exhausted, filled_quantity, seller_shortfall, unfilled_units,
};
pub(in crate::simulation) use directory::BrokerDirectory;
pub(in crate::simulation) use geography::locate_customers;
pub(in crate::simulation::economy) use labor::capacity;
use labor::*;
pub(in crate::simulation) use layout::padded_firms;
use layout::*;
use lists::*;
use masks::*;
pub(in crate::simulation) use masks::{invalidate_topology_everywhere, restore_topology};
pub(in crate::simulation) use quotes::Propagation;
pub(super) use quotes::{list, list_plane, reset, share, share_plane};
use relationships::{Connection, Relationship, Trade};
use requests::*;
pub(super) use requests::{
    consider, discover, discoveries, enqueue, introduction, list_request, mark, queued, request,
    retries,
};
use reservation::*;
pub(super) use reservation::{
    fallback_score, publish, queue_shortfalls, reserve, retry_capacity, save_fallback,
};
use routes::*;

pub(in crate::simulation) fn words(
    networks: CommercialNetworks,
    firms: usize,
    households: usize,
) -> usize {
    match networks {
        CommercialNetworks::Disabled => 0,
        _ => PriceTable::exchange_words(firms, households),
    }
}

pub(in crate::simulation::economy) const fn brokered(market: MarketFlag) -> bool {
    matches!(
        market,
        MarketFlag::Input(InputMarket::Grain | InputMarket::Flour | InputMarket::Other)
    )
}

pub(in crate::simulation) fn applies(
    networks: CommercialNetworks,
    market: crate::domain::Market,
) -> bool {
    !networks.is_disabled()
        && matches!(market, crate::domain::Market::Input(good)
            if !matches!(good, Good::Construction | Good::Housing | Good::Railway))
}

pub(in crate::simulation) fn route_books(
    config: &configuration::Configuration,
    good: Good,
) -> std::ops::Range<usize> {
    BrokerTable::of(config).route_books(good)
}
