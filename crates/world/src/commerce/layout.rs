use crate::configuration::MarketTables;
use bad_econ_compute::storage::rows::word_layout;
use bad_econ_domain::{
    arithmetic::PRICE_TABLE, enterprise::CommercialNetworks, ledger::TickLayout,
};
use cubecl::prelude::*;

const FIRM_BLOCK: usize = 256;
const PORTFOLIO_FIRM_BLOCK: usize = 16 * FIRM_BLOCK;

word_layout!(pub struct ShortageLayout {
    seller: u32 => SELLER,
    missing: TickLayout => MISSING,
});

#[cube]
fn padded(firms: usize, #[comptime] block: usize) -> usize {
    firms.div_ceil(block) * block
}

#[cube]
pub fn padded_firms(firms: usize) -> usize {
    padded(firms, FIRM_BLOCK)
}

#[cube]
pub fn portfolio_firms(firms: usize) -> usize {
    padded(firms, PORTFOLIO_FIRM_BLOCK)
}

pub fn shortage_words(networks: CommercialNetworks, firms: usize) -> usize {
    match networks {
        CommercialNetworks::Disabled => 0,
        _ => padded_firms(firms) * ShortageLayout::WORDS,
    }
}

#[cube]
pub fn shortage_row(firm: u32) -> usize {
    comptime!(PRICE_TABLE.len()) + firm as usize * comptime!(ShortageLayout::WORDS)
}

#[cube]
pub fn broker_actor(tables: &MarketTables, slot: u32) -> u32 {
    tables.commercial().brokers[slot as usize]
}
