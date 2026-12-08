use super::*;

#[derive(CubeType, Clone, Copy)]
pub(super) struct BlockList {
    counts: usize,
    entries: usize,
    capacity: u32,
    blocks: u32,
}

#[cube]
impl BlockList {
    pub fn open(
        config: &EconomyConfig,
        tables: &MarketTables,
        #[comptime] list: BrokerList,
    ) -> BlockList {
        let table = PriceTable::new(config);
        let header = table.list(list);
        BlockList {
            counts: table.list_counts(list),
            entries: table.list_entries(list),
            capacity: tables.price_table[header + comptime!(ListHeader::CAPACITY)],
            blocks: tables.price_table[header + comptime!(ListHeader::BLOCKS)],
        }
    }

    pub fn blocks(&self) -> u32 {
        self.blocks
    }

    pub fn count(&self, tables: &MarketTables, block: u32) -> u32 {
        let mut count = 0u32;
        if block < self.blocks {
            count = tables.price_table[self.counts + block as usize];
        }
        count
    }

    pub fn entry(&self, tables: &MarketTables, block: u32, index: u32) -> u32 {
        tables.price_table[self.entries + (block * self.capacity + index) as usize]
    }
}

#[derive(CubeType, Clone, Copy)]
pub(super) struct ListBlock {
    pub index: u32,
    pub capacity: u32,
    pub blocks: u32,
}

#[cube]
pub(super) fn append_block(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    #[comptime] list: BrokerList,
    entry: u32,
    block: &ListBlock,
    #[comptime] scan: parallel::ScanMode,
    members: &Members,
) {
    let table = PriceTable::new(config);
    let present = entry != NO_ACTOR;
    let prefix = parallel::scan_prefix(u32::cast_from(present), scan, members);
    if present {
        tables.price_table[table.list_entries(list)
            + (block.index * block.capacity + prefix.inclusive - 1) as usize] = entry;
    }
    if members.unit == 0 {
        tables.price_table[table.list_counts(list) + block.index as usize] = prefix.total;
    }
    if members.item == 0 {
        let header = table.list(list);
        tables.price_table[header + comptime!(ListHeader::CAPACITY)] = block.capacity;
        tables.price_table[header + comptime!(ListHeader::BLOCKS)] = block.blocks;
    }
}

#[cube]
pub(super) fn clear_list(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    #[comptime] list: BrokerList,
) {
    tables.price_table[PriceTable::new(config).list(list) + comptime!(ListHeader::BLOCKS)] = 0u32;
}

pub(super) const LIST_RUN: u32 = 4;
pub(super) const QUEUE_RUN: u32 = 16;
pub(super) const LIST_BATCH: u32 = 512;
pub(super) const SALES_BATCH: u32 = 128;

#[cube]
pub(super) trait BatchVisitor: CubeType {
    fn load(&mut self, config: &EconomyConfig, tables: &MarketTables, slot: u32, entry: u32);
    fn consume(
        &mut self,
        config: &EconomyConfig,
        tables: &mut MarketTables,
        count: u32,
        members: &Members,
    );
}

#[cube]
fn load_batch<V: BatchVisitor>(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    ids: &Shared<[u32]>,
    count: u32,
    visitor: &mut V,
    members: &Members,
) {
    let mut slot = members.unit;
    while slot < count {
        visitor.load(config, tables, slot, ids[slot as usize]);
        slot += members.width;
    }
    sync_cube();
    visitor.consume(config, tables, count, members);
    sync_cube();
}

#[cube]
pub(super) fn visit_blocks<V: BatchVisitor>(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    list: &BlockList,
    visitor: &mut V,
    #[comptime] batch: u32,
    #[comptime] scan: parallel::ScanMode,
    members: &Members,
) {
    let mut ids = Shared::<[u32]>::new_slice(comptime!(batch as usize));
    let mut offsets =
        Shared::<[u32]>::new_slice(comptime!((MAX_WORKGROUP_SIZE * LIST_RUN) as usize));
    let span = members.width * comptime!(LIST_RUN);
    let first = members.unit * comptime!(LIST_RUN);
    let mut chunk = 0u32;
    while chunk < list.blocks() {
        let mut own = 0u32;
        #[unroll]
        for offset in 0..LIST_RUN {
            own += list.count(tables, chunk + first + offset);
        }
        let prefix = parallel::scan_prefix(own, scan, members);
        let mut position = prefix.inclusive - own;
        #[unroll]
        for offset in 0..LIST_RUN {
            offsets[(first + offset) as usize] = position;
            position += list.count(tables, chunk + first + offset);
        }
        sync_cube();
        let mut done = 0u32;
        while done < prefix.total {
            let size = min(batch, prefix.total - done);
            let mut slot = members.unit;
            while slot < size {
                let target = done + slot;
                let mut low = 0u32;
                let mut high = span;
                while high - low > 1 {
                    let middle = (low + high) / 2;
                    let below = offsets[middle as usize] <= target;
                    low = select(below, middle, low);
                    high = select(below, high, middle);
                }
                ids[slot as usize] =
                    list.entry(tables, chunk + low, target - offsets[low as usize]);
                slot += members.width;
            }
            sync_cube();
            load_batch::<V>(config, tables, &ids, size, visitor, members);
            done += batch;
        }
        chunk += span;
    }
}

#[cube]
pub(super) fn visit_queue<V: BatchVisitor>(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    start: usize,
    count: u32,
    visitor: &mut V,
    #[comptime] batch: u32,
    members: &Members,
) {
    let mut ids = Shared::<[u32]>::new_slice(comptime!(batch as usize));
    let mut done = 0u32;
    while done < count {
        let size = min(batch, count - done);
        let mut slot = members.unit;
        while slot < size {
            ids[slot as usize] = tables.price_table[start + (done + slot) as usize];
            slot += members.width;
        }
        sync_cube();
        load_batch::<V>(config, tables, &ids, size, visitor, members);
        done += batch;
    }
}

#[derive(CubeType)]
pub(super) struct BatchPrefix {
    pub base: u32,
    pub span: u32,
    pub total: u32,
}

#[cube]
pub(super) fn batch_prefix(
    flags: &Shared<[u32]>,
    count: u32,
    #[comptime] batch: u32,
    #[comptime] scan: parallel::ScanMode,
    members: &Members,
) -> BatchPrefix {
    let span = ceildiv(batch, members.width);
    let first = members.unit * span;
    let mut own = 0u32;
    for offset in 0..span {
        let slot = first + offset;
        own += select(slot < count, flags[min(slot, batch - 1) as usize], 0u32);
    }
    let prefix = parallel::scan_prefix(own, scan, members);
    BatchPrefix {
        base: prefix.inclusive - own,
        span,
        total: prefix.total,
    }
}
