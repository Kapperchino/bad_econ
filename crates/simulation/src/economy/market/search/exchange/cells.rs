use super::*;

#[cube]
pub(super) fn counter(config: &EconomyConfig, #[comptime] word: Counter) -> usize {
    PriceTable::new(config).counter(word)
}

#[cube]
pub(super) fn queue(config: &EconomyConfig) -> usize {
    PriceTable::new(config).queue()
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

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum HeldOffer {
    Save,
    Restore,
}

#[derive(CubeType, Clone, Copy)]
pub(super) struct FirmCells {
    at: usize,
}

#[cube]
impl FirmCells {
    pub(super) fn of(config: &EconomyConfig, firm: u32) -> FirmCells {
        FirmCells {
            at: PriceTable::new(config).firm_field((firm - config.first_firm) as usize, 0),
        }
    }

    pub(super) fn get(&self, tables: &MarketTables, #[comptime] column: Column) -> u32 {
        tables.price_table[self.at + comptime!(column as usize * FIRM_LANES)]
    }

    pub(super) fn set(&self, tables: &mut MarketTables, #[comptime] column: Column, value: u32) {
        tables.price_table[self.at + comptime!(column as usize * FIRM_LANES)] = value;
    }

    pub(super) fn get_wide(&self, tables: &MarketTables, #[comptime] column: WideColumn) -> Ticks {
        ticks(
            self.get(tables, comptime!(column.low())),
            self.get(tables, comptime!(column.high())),
        )
    }

    pub(super) fn set_wide(
        &self,
        tables: &mut MarketTables,
        #[comptime] column: WideColumn,
        value: Ticks,
    ) {
        self.set(tables, comptime!(column.low()), value.extract(LOW_WORD));
        self.set(tables, comptime!(column.high()), value.extract(HIGH_WORD));
    }

    pub(super) fn held(&self, tables: &MarketTables, #[comptime] column: Column) -> u32 {
        tables.price_table[self.at
            + comptime!((FirmRow::HELD + column as usize - Column::Venue as usize) * FIRM_LANES)]
    }

    pub(super) fn clear_held(&self, tables: &mut MarketTables) {
        tables.price_table[self.at + comptime!(FirmRow::HELD * FIRM_LANES)] = NO_ACTOR;
    }

    pub(super) fn transfer(&self, tables: &mut MarketTables, #[comptime] action: HeldOffer) {
        for field in 0..comptime!(OFFER_WORDS) {
            let live =
                self.at + (comptime!(Column::Venue as usize) + field) * comptime!(FIRM_LANES);
            let held = self.at + (comptime!(FirmRow::HELD) + field) * comptime!(FIRM_LANES);
            match comptime!(action) {
                HeldOffer::Save => tables.price_table[held] = tables.price_table[live],
                HeldOffer::Restore => tables.price_table[live] = tables.price_table[held],
            };
        }
    }

    pub(super) fn topology(&self, tables: &MarketTables, code: u32) -> u32 {
        tables.price_table[self.mask(code as usize - 1)]
    }

    pub(super) fn mask(&self, key: usize) -> usize {
        self.at + (comptime!(FirmRow::TOPOLOGY) + key) * comptime!(FIRM_LANES)
    }
}

#[derive(CubeType, Clone, Copy)]
pub(super) struct Broker {
    pub(super) actor: u32,
    pub(super) slot: u32,
    pub(super) row: usize,
}

#[derive(CubeType, Clone, Copy)]
pub(super) struct BrokerLookup {
    pub(super) listed: bool,
    pub(super) broker: Broker,
}

#[cube]
impl Broker {
    pub(super) fn at(config: &EconomyConfig, tables: &MarketTables, slot: u32) -> Broker {
        let table = BrokerTable::new(config);
        Broker {
            actor: tables.commercial().brokers[table.directory() + slot as usize],
            slot,
            row: table.row(slot),
        }
    }

    pub(super) fn lane(config: &EconomyConfig, tables: &MarketTables, slot: u32) -> Broker {
        let mut actor = no_actor();
        if slot < config.brokers {
            actor =
                tables.commercial().brokers[BrokerTable::new(config).directory() + slot as usize];
        }
        Broker {
            actor,
            slot,
            row: BrokerTable::new(config).row(slot),
        }
    }

    pub(super) fn of(config: &EconomyConfig, tables: &MarketTables, actor: u32) -> Broker {
        let slot = tables.commercial().brokers[actor as usize - config.first_firm as usize];
        Broker {
            actor,
            slot,
            row: BrokerTable::new(config).row(slot),
        }
    }

    pub(super) fn lookup(
        config: &EconomyConfig,
        tables: &MarketTables,
        actor: u32,
    ) -> BrokerLookup {
        let firm = actor >= config.first_firm && actor < config.actors;
        let index = select(firm, actor, config.first_firm) - config.first_firm;
        let slot = tables.commercial().brokers[index as usize];
        let listed = firm && slot < config.brokers;
        let safe = select(listed, slot, 0u32);
        BrokerLookup {
            listed,
            broker: Broker {
                actor,
                slot: safe,
                row: BrokerTable::new(config).row(safe),
            },
        }
    }

    pub(super) fn field(&self, #[comptime] field: BrokerField) -> usize {
        self.row + comptime!(field as usize)
    }

    pub(super) fn get(&self, tables: &MarketTables, #[comptime] field: BrokerField) -> u32 {
        tables.commercial().brokers[self.field(comptime!(field))]
    }

    pub(super) fn set(
        &self,
        tables: &mut MarketTables,
        #[comptime] field: BrokerField,
        value: u32,
    ) {
        tables.commercial_mut().brokers[self.field(comptime!(field))] = value;
    }

    pub(super) fn quote(&self, slot: u32) -> usize {
        self.row + comptime!(BrokerRow::QUOTES) + slot as usize * comptime!(ListingQuote::WORDS)
    }

    pub(super) fn customers(&self, zone: usize) -> usize {
        self.row + comptime!(BrokerRow::CUSTOMERS) + zone * comptime!(CustomerZone::WORDS)
    }

    pub(super) fn clear_customers(&self, tables: &mut MarketTables, zone: usize) {
        let record = self.customers(zone);
        let customers = &mut tables.commercial_mut().brokers;
        customers[record] = 0;
        customers[record + comptime!(CustomerZone::DEMAND + 1)] = 0;
        customers[record + comptime!(CustomerZone::BUYER)] = no_actor();
    }
}

#[cube]
pub(super) fn active_mask(config: &EconomyConfig, tables: &MarketTables, word: u32) -> u32 {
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
pub(super) fn broker_index(config: &EconomyConfig, tables: &MarketTables, actor: u32) -> u32 {
    let mut slot = no_actor();
    if actor >= config.first_firm && actor < config.actors {
        slot = Broker::of(config, tables, actor).slot;
    }
    slot
}
