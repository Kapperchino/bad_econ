use super::*;
use bad_econ_world::commerce::{ShortageLayout, shortage_row};

#[derive(CubeType)]
pub(crate) struct SellerShortage {
    pub seller: u32,
    pub missing: Ticks,
}

#[cube]
impl SellerShortage {
    pub(super) fn none() -> Self {
        SellerShortage {
            seller: no_actor(),
            missing: zero(),
        }
    }

    pub(super) fn load(config: &EconomyConfig, tables: &MarketTables, buyer: u32) -> Self {
        let row = shortage_row(buyer - config.first_firm);
        SellerShortage {
            seller: tables.price_table[row + comptime!(ShortageLayout::SELLER)],
            missing: load_tick_pair(&tables.price_table, row, comptime!(ShortageLayout::MISSING)),
        }
    }

    pub(crate) fn store(&self, config: &EconomyConfig, tables: &mut MarketTables, buyer: u32) {
        let row = shortage_row(buyer - config.first_firm);
        tables.price_table[row + comptime!(ShortageLayout::SELLER)] = self.seller;
        store_tick_pair(
            &mut tables.price_table,
            row,
            comptime!(ShortageLayout::MISSING),
            self.missing,
        );
    }

    pub(crate) fn missing(
        config: &EconomyConfig,
        tables: &MarketTables,
        buyer: u32,
        seller: u32,
    ) -> Ticks {
        let shortage = Self::load(config, tables, buyer);
        select(shortage.seller == seller, shortage.missing, zero())
    }
}
