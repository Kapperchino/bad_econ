use super::*;

#[cube]
pub(super) fn record_slots(
    config: &EconomyConfig,
    tables: &MarketTables,
    buyer: u32,
    key: u32,
) -> u32 {
    let cells = FirmCells::of(config, buyer);
    if cells.get(tables, comptime!(Column::TopologyDirty)) == 0 {
        cells.topology(tables, key)
    } else {
        max_word()
    }
}

#[cube]
pub(super) fn invalidate_topology(config: &EconomyConfig, tables: &mut MarketTables, firm: u32) {
    FirmCells::of(config, firm).set(tables, comptime!(Column::TopologyDirty), 1);
}

#[cube]
pub fn refresh_topology(config: &EconomyConfig, tables: &mut MarketTables, firm: u32) {
    use bad_econ_domain::commerce::{PORTFOLIO_HEADER, RELATIONSHIP_WORDS};
    let cells = FirmCells::of(config, firm);
    if cells.get(tables, comptime!(Column::TopologyDirty)) != 0 {
        cells.set(tables, comptime!(Column::TopologyDirty), 0);
        let mut topology = Array::<u32>::new(comptime!(MASKS));
        for key in 0..comptime!(MASKS) {
            topology[key] = 0;
        }
        let start = relationships::portfolio(config, firm) + comptime!(PORTFOLIO_HEADER);
        for slot in 0..comptime!(PORTFOLIO_SLOTS) {
            let key = tables.commercial().portfolios[start + slot * comptime!(RELATIONSHIP_WORDS)];
            if key > 0 && key <= comptime!(MASKS as u32) {
                topology[key as usize - 1] |= 1u32 << slot as u32;
            }
        }
        for key in 0..comptime!(MASKS) {
            tables.price_table[cells.mask(key)] = topology[key];
        }
    }
}

#[cube]
fn reset_routes(config: &EconomyConfig, tables: &mut MarketTables, firm: u32) {
    if Broker::of(config, tables, firm).slot < config.brokers {
        for good in 1u32..comptime!(Good::COUNT as u32 + 1) {
            let owner =
                RouteBook::new(config, tables, firm, good).at(comptime!(RouteFields::OWNER));
            tables.commercial_mut().brokers[owner] = 0;
        }
    }
}

pub fn restore_topology(host: &EconomyHost<'_>) {
    let config = host.config();
    match (
        config.commercial_networks,
        config.actors - config.first_firm,
    ) {
        (CommercialNetworks::Disabled, _) | (_, 0) => (),
        (_, firms) => host.dispatch::<_, MarketTables>(
            expire_routes,
            Tiling::whole(ITEMS, firms as usize, host.device().workgroup()),
            |_| config.commercial_tables(),
        ),
    }
}

#[system(threads)]
fn expire_routes(books: Books, mut tables: Config<MarketTables>, members: Members) {
    let firm = books.config.first_firm + members.item;
    if firm < books.config.actors {
        invalidate_topology(&books.config, &mut tables.value, firm);
        reset_routes(&books.config, &mut tables.value, firm);
    }
}
