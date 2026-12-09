pub mod bids;
pub mod directory;
pub mod layout;
pub mod listings;

use crate::regions::{QUOTE_WORDS, REGIONS, TRIP_FARES};
use bad_econ_domain::enterprise::CommercialNetworks;
use cubecl::prelude::*;
use layout::{BrokerTable, PriceTable};
pub use layout::{padded_firms, portfolio_firms};

pub fn words(networks: CommercialNetworks, firms: usize, households: usize) -> usize {
    match networks {
        CommercialNetworks::Disabled => 0,
        _ => PriceTable::exchange_words(firms, households),
    }
}

pub fn broker_words(firms: usize, brokers: usize) -> usize {
    BrokerTable::sized(firms, brokers).length()
}

#[cube]
pub fn quote_slot(radius: u32, firm: usize) -> usize {
    comptime!(TRIP_FARES + 1 + REGIONS * REGIONS) + radius as usize + firm * comptime!(QUOTE_WORDS)
}
