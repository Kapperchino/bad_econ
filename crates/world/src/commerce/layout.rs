use crate::configuration::MarketTables;
use cubecl::prelude::*;

const FIRM_BLOCK: usize = 256;
const PORTFOLIO_FIRM_BLOCK: usize = 16 * FIRM_BLOCK;

#[cube]
fn padded(firms: usize, #[comptime] block: usize) -> usize {
    firms.div_ceil(block) * block
}

#[cube]
pub fn portfolio_firms(firms: usize) -> usize {
    padded(firms, PORTFOLIO_FIRM_BLOCK)
}

#[cube]
pub fn broker_actor(tables: &MarketTables, slot: u32) -> u32 {
    tables.commercial().brokers[slot as usize]
}
