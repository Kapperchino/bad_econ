use super::*;

#[cube]
pub(in crate::simulation::economy::market::search) fn record_slots(
    config: &EconomyConfig,
    tables: &MarketTables,
    buyer: u32,
    key: u32,
) -> u32 {
    if read(config, tables, buyer, comptime!(Column::TopologyDirty)) == 0 {
        topology(config, tables, buyer, key)
    } else {
        max_word()
    }
}

#[cube]
pub(in crate::simulation::economy::market::search) fn invalidate_topology(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    actor: u32,
) {
    write(config, tables, actor, 1, comptime!(Column::TopologyDirty));
}

#[cube]
pub(super) fn refresh_topology(config: &EconomyConfig, tables: &mut MarketTables, broker: u32) {
    use crate::domain::commerce::{PORTFOLIO_HEADER, RELATIONSHIP_WORDS};
    let dirty = firm_field(config, broker, comptime!(Column::TopologyDirty as usize));
    if tables.price_table[dirty] != 0 {
        tables.price_table[dirty] = 0;
        let masks = firm_field(config, broker, comptime!(FirmRow::TOPOLOGY));
        let mut topology = Array::<u32>::new(comptime!(MASKS));
        for key in 0..comptime!(MASKS) {
            topology[key] = 0;
        }
        let start = relationships::portfolio(config, broker) + comptime!(PORTFOLIO_HEADER);
        for slot in 0..comptime!(PORTFOLIO_SLOTS) {
            let key = tables.commercial().portfolios[start + slot * comptime!(RELATIONSHIP_WORDS)];
            if key > 0 && key <= comptime!(MASKS as u32) {
                topology[key as usize - 1] |= 1u32 << slot as u32;
            }
        }
        for key in 0..comptime!(MASKS) {
            tables.price_table[masks + key * comptime!(FIRM_LANES)] = topology[key];
        }
    }
}

#[cube]
pub(super) fn topology(
    config: &EconomyConfig,
    tables: &MarketTables,
    broker: u32,
    code: u32,
) -> u32 {
    tables.price_table[firm_field(
        config,
        broker,
        comptime!(FirmRow::TOPOLOGY) + code as usize - 1,
    )]
}

pub(in crate::simulation) fn restore_topology(simulation: &Simulation) {
    let count = (simulation.economy.config.actors - simulation.economy.config.first_firm) as usize;
    if count > 0 {
        InvalidatePortfolios::launch_tiled(
            &simulation.device,
            Tiling::whole(ITEMS, count, simulation.device.workgroup),
            |_| TopologyInputLaunch {
                config: simulation.economy.config.launch(),
                tables: simulation.economy.config.commercial_tables(),
            },
        );
    }
}

#[derive(CubeType, CubeLaunch)]
struct TopologyInput {
    config: EconomySettings,
    tables: MarketTables,
}

struct InvalidatePortfolios;

#[cube]
impl Kernel for InvalidatePortfolios {
    type Input = TopologyInput;

    fn execute(mut input: TopologyInput, space: &Partitioning) {
        let config = EconomyConfig::of(input.config);
        let tables = &mut input.tables;
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let slot = members.item;
                if slot < config.actors - config.first_firm {
                    let actor = config.first_firm + slot;
                    invalidate_topology(&config, tables, actor);
                    if broker_slot(&config, tables, actor) < config.brokers {
                        for good in 1u32..comptime!(Good::COUNT as u32 + 1) {
                            let owner = RouteBook::new(&config, tables, actor, good)
                                .at(comptime!(RouteFields::OWNER));
                            tables.commercial_mut().brokers[owner] = 0;
                        }
                    }
                }
            }
        }
    }
}

struct InvalidateFirmTopology;

#[cube]
impl Kernel for InvalidateFirmTopology {
    type Input = TopologyInput;

    fn execute(mut input: TopologyInput, space: &Partitioning) {
        let config = EconomyConfig::of(input.config);
        let tables = &mut input.tables;
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let firm = config.first_firm + members.item;
                if firm < config.actors {
                    invalidate_topology(&config, tables, firm);
                }
            }
        }
    }
}

pub(in crate::simulation) fn invalidate_topology_everywhere(simulation: &Simulation) {
    let count = (simulation.economy.config.actors - simulation.economy.config.first_firm) as usize;
    if count > 0 {
        InvalidateFirmTopology::launch_tiled(
            &simulation.device,
            Tiling::whole(ITEMS, count, simulation.device.workgroup),
            |_| TopologyInputLaunch {
                config: simulation.economy.config.launch(),
                tables: simulation.economy.config.tables(),
            },
        );
    }
}
