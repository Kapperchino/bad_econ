use super::*;

#[cube]
pub(super) fn counter(config: &EconomyConfig, #[comptime] word: Counter) -> usize {
    PriceTable::new(config).counter(word)
}

#[cube]
pub(super) fn firm_field(config: &EconomyConfig, firm: u32, field: usize) -> usize {
    PriceTable::new(config).firm_field((firm - config.first_firm) as usize, field)
}

#[cube]
pub(super) fn queue(config: &EconomyConfig) -> usize {
    PriceTable::new(config).queue()
}

#[cube]
pub(super) fn broker_slot(config: &EconomyConfig, tables: &MarketTables, actor: u32) -> u32 {
    tables.commercial().brokers[actor as usize - config.first_firm as usize]
}

#[cube]
pub(super) fn broker_at(config: &EconomyConfig, tables: &MarketTables, slot: u32) -> u32 {
    tables.commercial().brokers[BrokerTable::new(config).directory() + slot as usize]
}

#[cube]
pub(super) fn mark_active(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    broker: u32,
    active: u32,
) {
    let field = broker_field(config, tables, broker, comptime!(BrokerField::Active));
    tables.commercial_mut().brokers[field] = active;
}

#[cube]
pub(in crate::simulation::economy::market::search) fn active_mask(
    config: &EconomyConfig,
    tables: &MarketTables,
    word: u32,
) -> u32 {
    let table = BrokerTable::new(config);
    let mut mask = 0u32;
    #[unroll]
    for bit in 0..32u32 {
        let slot = min(word * 32 + bit, config.brokers - 1);
        let active =
            tables.commercial().brokers[table.row(slot) + comptime!(BrokerField::Active as usize)];
        mask |= u32::cast_from(word * 32 + bit < config.brokers && active != 0) << bit;
    }
    mask
}

#[cube]
pub(super) fn broker_row(config: &EconomyConfig, tables: &MarketTables, actor: u32) -> usize {
    BrokerTable::new(config).row(broker_slot(config, tables, actor))
}

#[cube]
pub(super) fn broker_field(
    config: &EconomyConfig,
    tables: &MarketTables,
    actor: u32,
    #[comptime] field: BrokerField,
) -> usize {
    broker_row(config, tables, actor) + comptime!(field as usize)
}

#[cube]
pub(super) fn broker_value(
    config: &EconomyConfig,
    tables: &MarketTables,
    actor: u32,
    #[comptime] field: BrokerField,
) -> u32 {
    tables.commercial().brokers[broker_field(config, tables, actor, comptime!(field))]
}

#[derive(CubeType, Clone, Copy)]
pub(super) struct CustomerZones {
    pub(super) start: usize,
}

#[cube]
impl CustomerZones {
    pub(super) fn of(row: usize) -> CustomerZones {
        CustomerZones {
            start: row + comptime!(BrokerRow::CUSTOMERS),
        }
    }

    pub(super) fn zone(&self, zone: usize) -> usize {
        self.start + zone * comptime!(CustomerZone::WORDS)
    }
}

#[cube]
pub(super) fn read(
    config: &EconomyConfig,
    tables: &MarketTables,
    firm: u32,
    #[comptime] column: Column,
) -> u32 {
    tables.price_table[firm_field(config, firm, comptime!(column as usize))]
}

#[cube]
pub(super) fn write(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    firm: u32,
    value: u32,
    #[comptime] column: Column,
) {
    tables.price_table[firm_field(config, firm, comptime!(column as usize))] = value;
}

#[cube]
pub(super) fn read_wide(
    config: &EconomyConfig,
    tables: &MarketTables,
    firm: u32,
    #[comptime] column: WideColumn,
) -> Ticks {
    ticks(
        read(config, tables, firm, comptime!(column.low())),
        read(config, tables, firm, comptime!(column.high())),
    )
}

#[cube]
pub(super) fn write_wide(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    firm: u32,
    value: Ticks,
    #[comptime] column: WideColumn,
) {
    write(
        config,
        tables,
        firm,
        value.extract(LOW_WORD),
        comptime!(column.low()),
    );
    write(
        config,
        tables,
        firm,
        value.extract(HIGH_WORD),
        comptime!(column.high()),
    );
}

#[cube]
pub(super) fn active_good(config: &EconomyConfig, tables: &MarketTables, good: u32) -> bool {
    tables.price_table[counter(config, comptime!(Counter::MarketGood))] == good
}

#[cube]
pub(super) fn operating(ledger: &Ledger<'_>, firm: u32) -> bool {
    ledger
        .code::<EnterpriseState>(firm)
        .is(EnterpriseState::Operating)
}

#[cube]
pub(super) fn clear_customers(tables: &mut MarketTables, record: usize) {
    let customers = &mut tables.commercial_mut().brokers;
    customers[record] = 0;
    customers[record + comptime!(CustomerZone::DEMAND + 1)] = 0;
    customers[record + comptime!(CustomerZone::BUYER)] = no_actor();
}

#[cube]
pub(super) fn lane_broker(config: &EconomyConfig, tables: &MarketTables, slot: u32) -> u32 {
    let mut broker = no_actor();
    if slot < config.brokers {
        broker = broker_at(config, tables, slot);
    }
    broker
}

#[cube]
pub(super) fn broker_index(config: &EconomyConfig, tables: &MarketTables, actor: u32) -> u32 {
    let mut slot = no_actor();
    if actor >= config.first_firm && actor < config.actors {
        slot = broker_slot(config, tables, actor);
    }
    slot
}
