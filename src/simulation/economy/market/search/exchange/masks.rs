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
pub(super) fn refresh_topology(config: &EconomyConfig, tables: &mut MarketTables, firm: u32) {
    use crate::domain::commerce::{PORTFOLIO_HEADER, RELATIONSHIP_WORDS};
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

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum RouteCache {
    Keep,
    Reset,
}

pub(crate) fn restore_topology(simulation: &Simulation) {
    invalidate(simulation, RouteCache::Reset);
}

pub(crate) fn invalidate_topology_everywhere(simulation: &Simulation) {
    invalidate(simulation, RouteCache::Keep);
}

fn invalidate(simulation: &Simulation, routes: RouteCache) {
    let config = &simulation.economy.config;
    match (
        config.commercial_networks,
        config.actors - config.first_firm,
    ) {
        (CommercialNetworks::Disabled, _) | (_, 0) => (),
        (_, firms) => InvalidateTopology::launch_tiled(
            &simulation.device,
            Tiling::whole(ITEMS, firms as usize, simulation.device.workgroup()),
            |_| TopologyInputLaunch {
                config: config.launch(),
                tables: match routes {
                    RouteCache::Keep => config.tables(),
                    RouteCache::Reset => config.commercial_tables(),
                },
                routes,
            },
        ),
    }
}

#[derive(CubeType, CubeLaunch)]
struct TopologyInput {
    config: EconomyConfig,
    tables: MarketTables,
    #[cube(comptime)]
    routes: RouteCache,
}

struct InvalidateTopology;

#[cube]
impl Kernel for InvalidateTopology {
    type Input = TopologyInput;

    fn execute(mut input: TopologyInput, space: &Partitioning) {
        let config = input.config;
        let tables = &mut input.tables;
        for group in space {
            for unit in &group {
                let firm = config.first_firm + Members::of(space, &unit).item;
                if firm < config.actors {
                    invalidate_topology(&config, tables, firm);
                    if comptime!(input.routes == RouteCache::Reset) {
                        reset_routes(&config, tables, firm);
                    }
                }
            }
        }
    }
}
