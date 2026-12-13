use super::*;
use bad_econ_compute::parallel::bits::SetBits;
pub use bad_econ_world::commerce::directory::BrokerDirectory;

#[derive(CubeType)]
pub(crate) struct DirectoryIndex<'a> {
    config: &'a EconomyConfig,
    tables: MarketTables,
    parameters: &'a EconomyParameters,
}

#[cube]
impl<'a> DirectoryIndex<'a> {
    pub(crate) fn of(input: &'a MarketSearch) -> Self {
        DirectoryIndex::<'a> {
            config: &input.config,
            tables: input.tables.clone(),
            parameters: &input.parameters,
        }
    }

    pub(super) fn index(&mut self, members: &Members) {
        if members.group == 0 && self.config.brokers > 0 {
            let total = self.rank_brokers(members);
            sync_storage();
            self.offset_regions(total, members);
        }
    }

    fn rank_brokers(&mut self, members: &Members) -> u32 {
        let config = self.config;
        let tables = &mut self.tables;
        let table = BrokerTable::new(config);
        let words = ceildiv(config.brokers, u32::BITS);
        let ranks = table.ranks();
        let list = table.members();
        let mut total = 0u32;
        let mut block = 0u32;
        while block < words {
            let word = block + members.unit;
            let mut mask = 0u32;
            if word < words {
                mask = active_mask(config, tables, word);
            }
            let count = mask.count_ones();
            let scan = parallel::scan_prefix(count, comptime!(self.parameters.scan), members);
            let mut rank = total + scan.inclusive - count;
            if word < words {
                tables.commercial_mut().brokers[ranks + word as usize] = rank;
            }
            let mut bits = SetBits::new(mask);
            while bits.any() {
                let slot = word * 32 + bits.take_lowest();
                let broker = Broker::at(config, tables, slot).actor;
                tables.commercial_mut().brokers[list + rank as usize] = broker;
                let eligible = Broker::of(config, tables, broker)
                    .get(tables, comptime!(BrokerField::EligibleListings));
                tables.commercial_mut().brokers[table.masks() + rank as usize] = eligible;
                rank += 1;
            }
            total += scan.total;
            block += members.width;
            sync_cube();
        }
        total
    }

    fn offset_regions(&mut self, total: u32, members: &Members) {
        let config = self.config;
        let tables = &mut self.tables;
        let table = BrokerTable::new(config);
        let ranks = table.ranks();
        let mut region = members.unit;
        while region <= comptime!(REGIONS as u32) {
            let end = tables.commercial().brokers[table.region_starts() + region as usize];
            let mut offset = total;
            if end < config.brokers {
                let word = end / 32;
                let mask = active_mask(config, tables, word);
                offset = tables.commercial().brokers[ranks + word as usize]
                    + (mask & ((1u32 << (end % 32)) - 1)).count_ones();
            }
            tables.commercial_mut().brokers[table.region_offsets() + region as usize] = offset;
            region += members.width;
        }
    }
}
