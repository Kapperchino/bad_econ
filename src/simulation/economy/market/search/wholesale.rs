use super::*;
use crate::domain::{enterprise::EnterpriseState, wholesale::*};
use crate::simulation::DeviceEconomy;
use crate::simulation::parallel::bits::{pack_pair, pair_high, pair_low};
use crate::simulation::parallel::group::{Grouped, KeyGroups, clear_key, store_key};
use crate::simulation::storage::rows::word_layout;
use crate::simulation::system::{Partitioning, System, Tiling};
use exchange::PriceTable;
use spatial::Bounds;

word_layout!(struct WarehouseListing {
    next: u32 => NEXT,
    ask: u32 => ASK,
});

word_layout!(struct WarehouseBounds {
    min_x: u32 => MIN_X,
    max_x: u32 => MAX_X,
    min_y: u32 => MIN_Y,
    max_y: u32 => MAX_Y,
    min_sum: u32 => MIN_SUM,
    max_sum: u32 => MAX_SUM,
    min_difference: u32 => MIN_DIFFERENCE,
    max_difference: u32 => MAX_DIFFERENCE,
});

word_layout!(struct QuoteCache {
    good: u32 => GOOD,
    price: u32 => PRICE,
    seller: u32 => SELLER,
    budget: u32 => BUDGET,
});

word_layout!(struct RegionRow {
    count: u32 => COUNT,
    bound: [u32; 2] => BOUND,
});

const _: () = assert!(
    WarehouseBounds::WORDS == BOUND_WORDS
        && QuoteCache::WORDS == QUOTE_WORDS
        && RegionRow::WORDS == ROW_HEADER
        && WarehouseListing::NEXT == 0
        && WarehouseBounds::MIN_X == 0
        && QuoteCache::GOOD == 0
        && RegionRow::COUNT == 0
        && LOWEST_ASKS == Good::COUNT * REGIONS
);

#[derive(CubeType)]
struct RegionDirectory {
    firm_regions: u32,
    site_heads: u32,
    site_links: u32,
    row_stride: u32,
    rows: u32,
    sellers: u32,
}

#[cube]
impl RegionDirectory {
    fn new(base: u32, firms: u32) -> Self {
        let regions = min(firms, comptime!(REGIONS as u32));
        let firm_regions = base + comptime!(FIRM_REGIONS as u32);
        let site_heads = firm_regions + firms;
        let site_links = site_heads + firms;
        let rows = site_links + firms;
        let row_stride =
            comptime!(ROW_HEADER as u32) + ceildiv(regions, comptime!(REGIONS_PER_WORD as u32));
        RegionDirectory {
            firm_regions,
            site_heads,
            site_links,
            row_stride,
            rows,
            sellers: rows + comptime!(Good::COUNT as u32) * regions * row_stride,
        }
    }

    fn site(&self, x: u32, y: u32, firms: u32) -> u32 {
        let hash = x * 0x9e3779b9u32 ^ y * 0x85ebca6bu32;
        self.site_heads + (hash ^ (hash >> 16)) % firms
    }

    fn row(&self, good: u32, origin: u32) -> u32 {
        self.rows + (origin * comptime!(Good::COUNT as u32) + good) * self.row_stride
    }

    fn contiguous(&self, config: &EconomyConfig, slot: u32) -> u32 {
        self.sellers
            + comptime!((WarehouseListing::WORDS * Good::COUNT) as u32)
                * (config.actors - config.first_firm)
            + slot
    }

    fn listing(&self, config: &EconomyConfig, good: u32, firm: u32) -> u32 {
        self.sellers
            + comptime!(WarehouseListing::WORDS as u32)
                * (good * (config.actors - config.first_firm) + (firm - config.first_firm))
    }
}

#[cube]
fn start(actors: u32) -> u32 {
    comptime!(market::farm_offers::MAILBOX_START as u32) + 2 * actors
}

#[derive(CubeType, Clone, Copy)]
struct WholesaleKeys {
    firms: u32,
}

#[cube]
impl WholesaleKeys {
    fn new(firms: u32) -> WholesaleKeys {
        WholesaleKeys { firms }
    }

    fn cell(&self, index: u32, member: u32) -> u32 {
        index * self.firms + member
    }

    fn site(&self, member: u32) -> u32 {
        comptime!(Good::COUNT as u32) * self.firms + member
    }

    fn member(&self, item: u32) -> u32 {
        item % self.firms
    }
}

pub(in crate::simulation) fn publish(gpu: DeviceEconomy<'_>) {
    let firms = gpu.config.actors - gpu.config.first_firm;
    if firms > 0 {
        let device = gpu.device;
        ResetPrices::launch_tiled(
            device,
            Tiling::whole(ITEMS, REGIONAL_ASKS.max(firms as usize), device.workgroup),
            |_| ResetPricesInputLaunch {
                table: gpu.config.market_table.buffer_arg(),
                actors: gpu.config.actors,
                quotes: gpu.config.price_table.buffer_arg(),
                firms,
                radius: gpu.config.search_radius,
            },
        );
        let items = (Good::COUNT + 1) * firms as usize;
        let listings = KeyGroups::new(device, items);
        ListWholesalers::launch_tiled(
            device,
            Tiling::whole(ITEMS, firms as usize, device.workgroup),
            |_| ListWholesalersInputLaunch {
                state: gpu.state.buffer_arg(),
                actors: gpu.actors.buffer_arg(),
                config: gpu.config.launch(),
                table: gpu.config.market_table.buffer_arg(),
                keys: listings.keys.buffer_arg(),
            },
        );
        let order = listings.sort(
            device,
            u32::BITS - (LOWEST_ASKS as u32 + firms).leading_zeros(),
        );
        LinkWholesalers::launch_tiled(
            device,
            Tiling::whole(ITEMS, items, device.workgroup),
            |_| LinkWholesalersInputLaunch {
                table: gpu.config.market_table.buffer_arg(),
                groups: listings.buffer.buffer_arg(),
                config: gpu.config.launch(),
                items: order.items,
                region: order.region,
            },
        );
        CheapestWarehouses::launch_tiled(
            device,
            Tiling::whole(ITEMS, LOWEST_ASKS, REGIONS as u32),
            |_| CheapestWarehousesInputLaunch {
                actors: gpu.actors.buffer_arg(),
                table: gpu.config.market_table.buffer_arg(),
                config: gpu.config.launch(),
                scan: parallel::ScanMode::new(device),
            },
        );
        if let WarehouseLayout::Contiguous = gpu.config.wholesale_layout {
            CsrOffsets::launch_tiled(
                device,
                Tiling::whole(ITEMS, Good::COUNT * REGIONS, REGIONS as u32),
                |_| CsrOffsetsInputLaunch {
                    table: gpu.config.market_table.buffer_arg(),
                    actors: gpu.config.actors,
                    firms,
                    scan: parallel::ScanMode::new(device),
                },
            );
            CsrFill::launch_tiled(
                device,
                Tiling::whole(ITEMS, LOWEST_ASKS, device.workgroup),
                |_| CsrFillInputLaunch {
                    table: gpu.config.market_table.buffer_arg(),
                    config: gpu.config.launch(),
                },
            );
        }
        RankRegions::launch_tiled(
            device,
            Tiling::whole(
                ITEMS,
                firms.min(REGIONS as u32) as usize * device.workgroup as usize,
                device.workgroup,
            )
            .lanes(Good::COUNT as u32),
            |_| RankRegionsInputLaunch {
                table: gpu.config.market_table.buffer_arg(),
                actors: gpu.config.actors,
                radius: gpu.config.search_radius,
                first_firm: gpu.config.first_firm,
                prices: gpu.config.price_table.buffer_arg(),
            },
        );
    }
}

#[derive(CubeType, CubeLaunch)]
struct ResetPricesInput {
    table: Box<[u32]>,
    actors: u32,
    quotes: Box<[u32]>,
    firms: u32,
    radius: u32,
}

#[derive(CubeType)]
struct ResetPricesTiles {
    table: Words,
    actors: u32,
    quotes: Words,
    firms: u32,
    radius: u32,
}

#[cube]
impl ResetPricesTiles {
    fn of(input: ResetPricesInput) -> ResetPricesTiles {
        ResetPricesTiles {
            table: Words::buffer(&input.table),
            actors: input.actors,
            quotes: Words::buffer(&input.quotes),
            firms: input.firms,
            radius: input.radius,
        }
    }
}

struct ResetPrices;

#[cube]
impl Kernel for ResetPrices {
    type Input = ResetPricesInput;

    fn execute(input: ResetPricesInput, space: &Partitioning) {
        let mut input = ResetPricesTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let slot = members.item;
                let base = start(input.actors);
                if slot < input.firms {
                    input.quotes.set(
                        PriceTable::quote_slot(input.radius, slot as usize) as u32,
                        0,
                    );
                    input
                        .table
                        .set(RegionDirectory::new(base, input.firms).site_heads + slot, 0);
                }
                if slot == 0 {
                    input.table.set(base + comptime!(ORIGIN_COUNT as u32), 0);
                }
                if slot < comptime!(REGIONS as u32) {
                    input
                        .table
                        .set(base + comptime!(ORIGIN_FLAGS as u32) + slot, 0);
                }
                if slot < comptime!(Good::COUNT as u32) {
                    input
                        .table
                        .set(base + comptime!(OFFER_COUNTS as u32) + slot, 0);
                }
                if slot < comptime!(REGIONAL_ASKS as u32) {
                    input.table.set(
                        base + slot,
                        select(slot < comptime!(LOWEST_ASKS as u32), 0, u32::MAX),
                    );
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct ListWholesalersInput {
    state: Box<[u32]>,
    actors: Box<[u32]>,
    config: EconomySettings,
    table: Box<[u32]>,
    keys: Box<[u32]>,
}

#[derive(CubeType)]
struct ListWholesalersTiles {
    state: Words,
    actors: ActorTable,
    config: EconomyConfig,
    table: Words,
    keys: Words,
}

#[cube]
impl ListWholesalersTiles {
    fn of(input: ListWholesalersInput) -> ListWholesalersTiles {
        ListWholesalersTiles {
            state: Words::buffer(&input.state),
            actors: ActorTable::buffer(&input.actors),
            config: EconomyConfig::of(input.config),
            table: Words::buffer(&input.table),
            keys: Words::buffer(&input.keys),
        }
    }
}

struct ListWholesalers;

#[cube]
impl Kernel for ListWholesalers {
    type Input = ListWholesalersInput;

    fn execute(input: ListWholesalersInput, space: &Partitioning) {
        let mut input = ListWholesalersTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let firm = input.config.first_firm + members.item;
                list_wholesaler(&mut input, firm);
            }
        }
    }
}

#[cube]
fn list_wholesaler(input: &mut ListWholesalersTiles, firm: u32) {
    let config = &input.config;
    if firm < config.actors {
        let economy = EconomyView::new(&input.state, &input.actors, config);
        let ledger = &economy.ledger;
        let base = start(config.actors);
        let firms = config.actors - config.first_firm;
        let member = firm - config.first_firm;
        let keys = WholesaleKeys::new(firms);
        clear_key(&mut input.keys, keys.site(member));
        for index in 0..comptime!(Good::COUNT as u32) {
            clear_key(&mut input.keys, keys.cell(index, member));
        }
        if pricing::distributor(ledger, firm) {
            let dir = RegionDirectory::new(base, firms);
            let region = observation::histogram_region(&economy.actors, config, firm);
            input.table.set(dir.firm_regions + member, region);
            input
                .table
                .set(base + comptime!(ORIGIN_FLAGS as u32) + region, 1);
            let open = ledger
                .code::<EnterpriseState>(firm)
                .is(EnterpriseState::Operating)
                && lt(
                    ledger.value(Field::Sales, firm),
                    ledger.value(Field::RetailOpen, firm),
                );
            let site = dir.site(economy.actors.x(firm), economy.actors.y(firm), firms);
            store_key(
                &mut input.keys,
                keys.site(member),
                comptime!(LOWEST_ASKS as u32) + site - dir.site_heads,
            );
            for good in 1..Good::COUNT as u32 + 1 {
                let index = good - 1;
                let record = dir.listing(config, index, firm);
                let mut ask = 0u32;
                if open
                    && good != good_word(Good::Construction)
                    && !equal(ledger.value_at(good, firm), zero())
                {
                    let terms =
                        household_production::TradeFields::new(&economy.actors, config, firm, good);
                    ask = ledger.number_at(terms.price, firm);
                    if ask > 0 {
                        store_key(
                            &mut input.keys,
                            keys.cell(index, member),
                            index * comptime!(REGIONS as u32) + region,
                        );
                    }
                }
                input
                    .table
                    .set(record + comptime!(WarehouseListing::ASK as u32), ask);
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct LinkWholesalersInput {
    table: Box<[u32]>,
    groups: Box<[u32]>,
    config: EconomySettings,
    items: u32,
    region: u32,
}

struct LinkWholesalers;

#[cube]
impl Kernel for LinkWholesalers {
    type Input = LinkWholesalersInput;

    fn execute(input: LinkWholesalersInput, space: &Partitioning) {
        let mut table = Words::buffer(&input.table);
        let groups = Words::buffer(&input.groups);
        let config = EconomyConfig::of(input.config);
        let grouped = Grouped::new(input.items, input.region);
        for group in space {
            for unit in &group {
                let position = Members::of(space, &unit).item;
                let count = grouped.count(&groups);
                if position < count {
                    let firms = config.actors - config.first_firm;
                    let base = start(config.actors);
                    let dir = RegionDirectory::new(base, firms);
                    let keys = WholesaleKeys::new(firms);
                    let key = grouped.key(&groups, position);
                    let member = keys.member(grouped.item(&groups, position));
                    let following =
                        keys.member(grouped.item(&groups, min(position + 1, count - 1)));
                    let cell = key < comptime!(LOWEST_ASKS as u32);
                    let head = select(
                        cell,
                        base + key,
                        dir.site_heads + key - comptime!(LOWEST_ASKS as u32),
                    );
                    let link = select(
                        cell,
                        dir.listing(
                            &config,
                            key / comptime!(REGIONS as u32),
                            config.first_firm + member,
                        ),
                        dir.site_links + member,
                    );
                    if grouped.first(&groups, position) {
                        table.set(head, member + 1);
                    }
                    table.set(
                        link,
                        select(grouped.last(&groups, position), 0u32, following + 1),
                    );
                }
            }
        }
    }
}

#[derive(CubeType)]
struct WarehouseListings {
    records: u32,
    head: u32,
}

#[cube]
impl WarehouseListings {
    fn record(&self, link: u32) -> u32 {
        self.records + comptime!(WarehouseListing::WORDS as u32) * (link - 1)
    }

    fn merge(&self, table: &mut Words, left: u32, right: u32) -> u32 {
        let mut left = left;
        let mut right = right;
        let mut tail = self.head;
        while left != 0 && right != 0 {
            let a = self.record(left);
            let b = self.record(right);
            let left_ask = table.get(a + comptime!(WarehouseListing::ASK as u32));
            let right_ask = table.get(b + comptime!(WarehouseListing::ASK as u32));
            let take_left = left_ask < right_ask || (left_ask == right_ask && left < right);
            let record = select(take_left, a, b);
            let next = table.get(record);
            table.set(tail, select(take_left, left, right));
            left = select(take_left, next, left);
            right = select(take_left, right, next);
            tail = record;
        }
        table.set(tail, max(left, right));
        table.get(self.head)
    }
}

#[derive(CubeType, CubeLaunch)]
struct CheapestWarehousesInput {
    actors: Box<[u32]>,
    table: Box<[u32]>,
    config: EconomySettings,
    #[cube(comptime)]
    scan: parallel::ScanMode,
}

#[derive(CubeType)]
struct CheapestWarehousesTiles {
    actors: ActorTable,
    table: Words,
    config: EconomyConfig,
    #[cube(comptime)]
    scan: parallel::ScanMode,
}

#[cube]
impl CheapestWarehousesTiles {
    fn of(input: CheapestWarehousesInput) -> CheapestWarehousesTiles {
        CheapestWarehousesTiles {
            actors: ActorTable::buffer(&input.actors),
            table: Words::buffer(&input.table),
            config: EconomyConfig::of(input.config),
            scan: comptime!(input.scan),
        }
    }
}

struct CheapestWarehouses;

#[cube]
impl Kernel for CheapestWarehouses {
    type Input = CheapestWarehousesInput;

    fn execute(input: CheapestWarehousesInput, space: &Partitioning) {
        let mut input = CheapestWarehousesTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let lowest = cheapest_warehouses(&mut input, members.item);
                index_offers(&mut input, lowest, &members);
            }
        }
    }
}

#[cube]
fn index_offers(input: &mut CheapestWarehousesTiles, lowest: u32, members: &Members) {
    let base = start(input.config.actors);
    let good = members.group;
    let offered = u32::cast_from(lowest != u32::MAX);
    let ask = parallel::reduce::<u32>(lowest, comptime!(Reduction::Minimum), members);
    let slots = parallel::scan_prefix(offered, comptime!(input.scan), members);
    if offered != 0 {
        input.table.set(
            base + comptime!(OFFER_REGIONS as u32)
                + good * comptime!(REGIONS as u32)
                + slots.inclusive
                - 1,
            members.unit,
        );
    }
    if members.unit == 0 {
        input
            .table
            .set(base + comptime!(LOWEST_ASKS as u32) + good, ask);
        input
            .table
            .set(base + comptime!(OFFER_COUNTS as u32) + good, slots.total);
    }
    if members.group == 0 {
        let region = members.unit;
        let flag = input
            .table
            .get(base + comptime!(ORIGIN_FLAGS as u32) + region);
        let origins = parallel::scan_prefix(flag, comptime!(input.scan), members);
        if flag != 0 {
            input.table.set(
                base + comptime!(ORIGIN_IDS as u32) + region,
                origins.inclusive - 1,
            );
            input.table.set(
                base + comptime!(ORIGINS as u32) + origins.inclusive - 1,
                region,
            );
        }
        if region == 0 {
            input
                .table
                .set(base + comptime!(ORIGIN_COUNT as u32), origins.total);
        }
    }
}

#[cube]
fn cheapest_warehouses(input: &mut CheapestWarehousesTiles, cell: u32) -> u32 {
    let config = &input.config;
    let table = &mut input.table;
    let mut lowest = max_word();
    if cell < comptime!(LOWEST_ASKS as u32) {
        let base = start(config.actors);
        let mut link = table.get(base + cell);
        if link != 0 {
            let good = cell / comptime!(REGIONS as u32);
            let dir = RegionDirectory::new(base, config.actors - config.first_firm);
            let lists = WarehouseListings {
                records: dir.listing(config, good, config.first_firm),
                head: base + cell,
            };
            let mut runs = Array::<u32>::new(u32::BITS as usize);
            let mut count = 0u32;
            let sites = &input.actors;
            let mut area = Bounds::starting(config.map_size);
            let mut min_sum = 2 * config.map_size;
            let mut min_difference = 2 * config.map_size;
            let mut max_sum = 0u32;
            let mut max_difference = 0u32;
            while link != 0 {
                let seller = config.first_firm + link - 1;
                let x = sites.x(seller);
                let y = sites.y(seller);
                area.include(x, y);
                let sum = x + y;
                let difference = x + config.map_size - y;
                min_sum = min(min_sum, sum);
                max_sum = max(max_sum, sum);
                min_difference = min(min_difference, difference);
                max_difference = max(max_difference, difference);
                let record = dir.listing(config, good, seller);
                let next = table.get(record);
                table.set(record, 0);
                let mut run = link;
                let mut level = 0u32;
                while (count >> level) & 1 != 0 {
                    run = lists.merge(table, runs[level as usize], run);
                    level += 1;
                }
                runs[level as usize] = run;
                count += 1;
                link = next;
            }
            if comptime!(matches!(
                config.wholesale_layout,
                WarehouseLayout::Contiguous
            )) {
                table.set(base + comptime!(CSR_COUNTS as u32) + cell, count);
            }
            let mut head = 0u32;
            let mut level = 0u32;
            while count != 0 {
                if count & 1 != 0 {
                    head = lists.merge(table, runs[level as usize], head);
                }
                count >>= 1;
                level += 1;
            }
            table.set(base + comptime!(LIVE_HEADS as u32) + cell, head);
            let ask = table.get(lists.record(head) + comptime!(WarehouseListing::ASK as u32));
            lowest = ask;
            table.set(base + comptime!(REGIONAL_ASKS as u32) + cell, ask);
            let bounds =
                base + comptime!(WAREHOUSE_BOUNDS as u32) + comptime!(BOUND_WORDS as u32) * cell;
            table.set(bounds, area.min_x);
            table.set(
                bounds + comptime!(WarehouseBounds::MAX_X as u32),
                area.max_x,
            );
            table.set(
                bounds + comptime!(WarehouseBounds::MIN_Y as u32),
                area.min_y,
            );
            table.set(
                bounds + comptime!(WarehouseBounds::MAX_Y as u32),
                area.max_y,
            );
            table.set(bounds + comptime!(WarehouseBounds::MIN_SUM as u32), min_sum);
            table.set(bounds + comptime!(WarehouseBounds::MAX_SUM as u32), max_sum);
            table.set(
                bounds + comptime!(WarehouseBounds::MIN_DIFFERENCE as u32),
                min_difference,
            );
            table.set(
                bounds + comptime!(WarehouseBounds::MAX_DIFFERENCE as u32),
                max_difference,
            );
        }
    }
    lowest
}

#[derive(CubeType, CubeLaunch)]
struct CsrOffsetsInput {
    table: Box<[u32]>,
    actors: u32,
    firms: u32,
    #[cube(comptime)]
    scan: parallel::ScanMode,
}

#[derive(CubeType)]
struct CsrOffsetsTiles {
    table: Words,
    actors: u32,
    firms: u32,
    #[cube(comptime)]
    scan: parallel::ScanMode,
}

#[cube]
impl CsrOffsetsTiles {
    fn of(input: CsrOffsetsInput) -> CsrOffsetsTiles {
        CsrOffsetsTiles {
            table: Words::buffer(&input.table),
            actors: input.actors,
            firms: input.firms,
            scan: comptime!(input.scan),
        }
    }
}

struct CsrOffsets;

#[cube]
impl Kernel for CsrOffsets {
    type Input = CsrOffsetsInput;

    fn execute(input: CsrOffsetsInput, space: &Partitioning) {
        let mut input = CsrOffsetsTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let base = start(input.actors);
                let good = members.group;
                let cell = good * comptime!(REGIONS as u32) + members.unit;
                let count = select(
                    input.table.get(base + cell) != 0,
                    input.table.get(base + comptime!(CSR_COUNTS as u32) + cell),
                    0,
                );
                let prefix = parallel::scan_prefix(count, comptime!(input.scan), &members);
                input.table.set(
                    base + comptime!(CSR_STARTS as u32) + cell,
                    good * input.firms + prefix.inclusive - count,
                );
                input
                    .table
                    .set(base + comptime!(CSR_COUNTS as u32) + cell, count);
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct CsrFillInput {
    table: Box<[u32]>,
    config: EconomySettings,
}

#[derive(CubeType)]
struct CsrFillTiles {
    table: Words,
    config: EconomyConfig,
}

#[cube]
impl CsrFillTiles {
    fn of(input: CsrFillInput) -> CsrFillTiles {
        CsrFillTiles {
            table: Words::buffer(&input.table),
            config: EconomyConfig::of(input.config),
        }
    }
}

struct CsrFill;

#[cube]
impl Kernel for CsrFill {
    type Input = CsrFillInput;

    fn execute(input: CsrFillInput, space: &Partitioning) {
        let mut input = CsrFillTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let cell = members.item;
                let config = &input.config;
                let table = &mut input.table;
                if cell < comptime!(LOWEST_ASKS as u32) {
                    let base = start(config.actors);
                    let count = table.get(base + comptime!(CSR_COUNTS as u32) + cell);
                    if count > 0 {
                        let good = cell / comptime!(REGIONS as u32);
                        let dir = RegionDirectory::new(base, config.actors - config.first_firm);
                        let offset = table.get(base + comptime!(CSR_STARTS as u32) + cell);
                        let mut link = table.get(base + cell);
                        for slot in 0..count {
                            table.set(dir.contiguous(config, offset + slot), link);
                            link =
                                table.get(dir.listing(config, good, config.first_firm + link - 1));
                        }
                    }
                }
            }
        }
    }
}

#[derive(CubeType)]
struct WarehouseOffers {
    cursor: u32,
    past: u32,
    link: u32,
}

#[cube]
impl WarehouseOffers {
    fn new(config: &EconomyConfig, base: u32, cell: u32) -> Self {
        WarehouseOffers {
            cursor: config
                .market_table
                .get(base + comptime!(CSR_STARTS as u32) + cell),
            past: config
                .market_table
                .get(base + comptime!(CSR_COUNTS as u32) + cell),
            link: config
                .market_table
                .get(base + comptime!(LIVE_HEADS as u32) + cell),
        }
    }

    fn has_next(&self, config: &EconomyConfig) -> bool {
        match comptime!(config.wholesale_layout) {
            WarehouseLayout::Linked => self.link != 0,
            WarehouseLayout::Contiguous => self.past > 0,
        }
    }

    fn next(&mut self, config: &EconomyConfig, dir: &RegionDirectory, good: u32) -> u32 {
        match comptime!(config.wholesale_layout) {
            WarehouseLayout::Linked => {
                let seller = config.first_firm + self.link - 1;
                self.link = config.market_table.get(dir.listing(config, good, seller));
                seller
            }
            WarehouseLayout::Contiguous => {
                let link = config.market_table.get(dir.contiguous(config, self.cursor));
                self.cursor += 1;
                self.past -= 1;
                config.first_firm + link - 1
            }
        }
    }
}

#[cube]
pub(super) fn refresh_offers(input: &mut SearchTiles, members: &Members) {
    let good = input.parameters.traded_good();
    let base = start(input.config.actors);
    let index = good - 1;
    let slot = members.item;
    let count = input
        .config
        .market_table
        .get(base + comptime!(OFFER_COUNTS as u32) + index);
    if input
        .config
        .market_table
        .get(base + comptime!(LOWEST_ASKS as u32) + index)
        > 0
        && slot < count
    {
        let offset = index * comptime!(REGIONS as u32);
        let region = input
            .config
            .market_table
            .get(base + comptime!(OFFER_REGIONS as u32) + offset + slot);
        let dir = RegionDirectory::new(base, input.config.actors - input.config.first_firm);
        let cell = offset + region;
        if comptime!(matches!(
            input.config.wholesale_layout,
            WarehouseLayout::Contiguous
        )) {
            let count = input
                .config
                .market_table
                .get(base + comptime!(CSR_COUNTS as u32) + cell);
            let start = input
                .config
                .market_table
                .get(base + comptime!(CSR_STARTS as u32) + cell);
            let mut written = 0u32;
            let mut head = 0u32;
            for slot in 0..count {
                let link = input
                    .config
                    .market_table
                    .get(dir.contiguous(&input.config, start + slot));
                let seller = input.config.first_firm + link - 1;
                if can_sell(
                    &EconomyView::new(&input.state, &input.actors, &input.config),
                    seller,
                    good,
                ) {
                    head = select(written == 0, link, head);
                    let target = dir.contiguous(&input.config, start + written);
                    input.config.market_table.set(target, link);
                    written += 1;
                }
            }
            input
                .config
                .market_table
                .set(base + comptime!(LIVE_HEADS as u32) + cell, head);
            input
                .config
                .market_table
                .set(base + comptime!(CSR_COUNTS as u32) + cell, written);
        } else {
            let mut tail = base + comptime!(LIVE_HEADS as u32) + cell;
            let mut link = input.config.market_table.get(tail);
            while link != 0 {
                let seller = input.config.first_firm + link - 1;
                let record = dir.listing(&input.config, index, seller);
                let next = input.config.market_table.get(record);
                let available = can_sell(
                    &EconomyView::new(&input.state, &input.actors, &input.config),
                    seller,
                    good,
                );
                if available {
                    tail = record;
                } else {
                    input.config.market_table.set(tail, next);
                }
                link = next;
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct RankRegionsInput {
    table: Box<[u32]>,
    actors: u32,
    radius: u32,
    first_firm: u32,
    prices: Box<[u32]>,
}

#[derive(CubeType)]
struct RankRegionsTiles {
    table: Words,
    actors: u32,
    radius: u32,
    first_firm: u32,
    prices: Words,
}

#[cube]
impl RankRegionsTiles {
    fn of(input: RankRegionsInput) -> RankRegionsTiles {
        RankRegionsTiles {
            table: Words::buffer(&input.table),
            actors: input.actors,
            radius: input.radius,
            first_firm: input.first_firm,
            prices: Words::buffer(&input.prices),
        }
    }
}

struct RankRegions;

#[cube]
impl Kernel for RankRegions {
    type Input = RankRegionsInput;

    fn execute(input: RankRegionsInput, space: &Partitioning) {
        let mut input = RankRegionsTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                rank_regions(&mut input, group.coord(LANES) as u32, &members);
            }
        }
    }
}

#[cube]
fn rank_regions(input: &mut RankRegionsTiles, good: u32, members: &Members) {
    let base = start(input.actors);
    let origin_slot = members.group;
    let offers = input
        .table
        .get(base + comptime!(OFFER_COUNTS as u32) + good);
    if offers > 0 && origin_slot < input.table.get(base + comptime!(ORIGIN_COUNT as u32)) {
        let dir = RegionDirectory::new(base, input.actors - input.first_firm);
        let origin = input
            .table
            .get(base + comptime!(ORIGINS as u32) + origin_slot);
        let length = max(32u32, 1u32 << (32 - (offers - 1).leading_zeros()));
        let mut keys = Shared::<[u64]>::new_slice(REGIONS);
        let mut slot = members.unit;
        let mut occupied = 0u32;
        while slot < length {
            let mut key = u64::cast_from(u64::MAX);
            if slot < offers {
                let source = input.table.get(
                    base + comptime!(OFFER_REGIONS as u32)
                        + good * comptime!(REGIONS as u32)
                        + slot,
                );
                let cell = good * comptime!(REGIONS as u32) + source;
                let ask = input
                    .table
                    .get(base + comptime!(REGIONAL_ASKS as u32) + cell);
                let freight = input.prices.get(PriceTable::region_freight(
                    input.radius,
                    origin as usize,
                    source as usize,
                ) as u32);
                let floor = u64::cast_from(ask) + u64::cast_from(freight);
                if floor < u64::cast_from(u32::MAX) {
                    let leader = input.first_firm + input.table.get(base + cell) - 1;
                    key = (floor << 32) | u64::cast_from(leader);
                    occupied += 1;
                }
            }
            keys[slot as usize] = key;
            slot += members.width;
        }
        let count = parallel::reduce::<u32>(occupied, comptime!(Reduction::Sum), members);
        sync_cube();
        sorting::sort_pairs(&mut keys, length, members);
        let row = dir.row(good, origin_slot);
        if members.unit == 0 {
            input.table.set(row, count);
            input
                .table
                .set(row + comptime!(RegionRow::BOUND as u32), pair_high(keys[0]));
            input.table.set(
                row + comptime!((RegionRow::BOUND + 1) as u32),
                u32::cast_from(keys[0]),
            );
        }
        let mut word = members.unit;
        while word * comptime!(REGIONS_PER_WORD as u32) < count {
            let mut packed = 0u32;
            #[unroll]
            for byte in 0..comptime!(REGIONS_PER_WORD as u32) {
                let rank = word * comptime!(REGIONS_PER_WORD as u32) + byte;
                if rank < count {
                    let leader = u32::cast_from(keys[rank as usize]);
                    let source = input
                        .table
                        .get(dir.firm_regions + leader - input.first_firm);
                    packed |= source << (byte * 8);
                }
            }
            input
                .table
                .set(row + comptime!(ROW_HEADER as u32) + word, packed);
            word += members.width;
        }
    }
}

#[cube]
fn warehouse_area(config: &EconomyConfig, bounds: u32) -> Bounds {
    Bounds {
        min_x: config.market_table.get(bounds),
        max_x: config
            .market_table
            .get(bounds + comptime!(WarehouseBounds::MAX_X as u32)),
        min_y: config
            .market_table
            .get(bounds + comptime!(WarehouseBounds::MIN_Y as u32)),
        max_y: config
            .market_table
            .get(bounds + comptime!(WarehouseBounds::MAX_Y as u32)),
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(in crate::simulation::economy) enum RegionSearch {
    Buyer,
    Workgroup,
}

#[cube]
fn bid_key(price: u64, seller: u32) -> u64 {
    (min(price, u64::cast_from(u32::MAX)) << 32) | u64::cast_from(seller)
}

#[cube]
fn delivered_bid(
    tables: &MarketTables,
    economy: &EconomyView<'_>,
    buyer: u32,
    seller: u32,
    quote: u32,
) -> u64 {
    let config = economy.ledger.config;
    let trip = economy.actors.distance(buyer, seller);
    let freight = tables.price_table[PriceTable::fare(min(trip, config.search_radius))];
    let key = bid_key(u64::cast_from(quote) + u64::cast_from(freight), seller);
    select(trip <= config.search_radius, key, u64::MAX)
}

#[cube]
pub(super) fn reference_price(
    economy: &EconomyView<'_>,
    buyer: u32,
    good: u32,
    incumbent: u32,
) -> u32 {
    let config = economy.ledger.config;
    let base = start(config.actors);
    let good_index = good - 1;
    let side = comptime!(SIDE as u32);
    let region = observation::histogram_region(&economy.actors, config, buyer);
    let x = region % side;
    let y = region / side;
    let access = BuyerLocation::new(&economy.actors, config, buyer).access;
    let mut reference = incumbent;
    for row in max(y, 1) - 1..min(y + 2, side) {
        for column in max(x, 1) - 1..min(x + 2, side) {
            let cell = good_index * comptime!(REGIONS as u32) + row * side + column;
            let listed = config.market_table.get(base + cell);
            let live = select(
                listed > 0,
                config
                    .market_table
                    .get(base + comptime!(LIVE_HEADS as u32) + cell),
                0,
            );
            if live > 0 {
                let seller = config.first_firm + live - 1;
                let trip = economy.actors.distance(buyer, seller);
                if seller != buyer
                    && trip <= config.search_radius
                    && can_sell(economy, seller, good)
                {
                    let directory = RegionDirectory::new(base, config.actors - config.first_firm);
                    let ask = config.market_table.get(
                        directory.listing(config, good_index, seller)
                            + comptime!(WarehouseListing::ASK as u32),
                    );
                    let route = cartage::TransportQuote::new(
                        economy,
                        &railway::DeliveryRequest {
                            buyer,
                            seller,
                            trip,
                            buyer_access: access,
                        },
                    );
                    reference = min(
                        reference,
                        route.buyer_price(ask) + route.route.days * config.delivery_penalty,
                    );
                }
            }
        }
    }
    reference
}

#[derive(CubeType)]
pub(super) struct WarehouseQuote {
    pub seller: u32,
    pub delivered: u32,
}

#[cube]
fn can_sell(economy: &EconomyView<'_>, seller: u32, good: u32) -> bool {
    !equal(economy.ledger.value_at(good, seller), zero())
        && !equal(exchange::capacity(&economy.ledger, seller), zero())
}

#[derive(CubeType)]
struct WarehouseRegion {
    cell: u32,
    live: u32,
    bound: u64,
}

#[cube]
impl WarehouseRegion {
    fn at(
        config: &EconomyConfig,
        tables: &MarketTables,
        base: u32,
        row: u32,
        slot: u32,
        index: u32,
        origin: u32,
    ) -> Self {
        let packed = config
            .market_table
            .get(row + comptime!(ROW_HEADER as u32) + slot / comptime!(REGIONS_PER_WORD as u32));
        let region = (packed >> ((slot % comptime!(REGIONS_PER_WORD as u32)) * 8)) & 255;
        let cell = index * comptime!(REGIONS as u32) + region;
        let freight = tables.price_table
            [PriceTable::region_freight(config.search_radius, origin as usize, region as usize)];
        let ask = config
            .market_table
            .get(base + comptime!(REGIONAL_ASKS as u32) + cell);
        let leader = config.first_firm + config.market_table.get(base + cell) - 1;
        WarehouseRegion {
            cell,
            live: config
                .market_table
                .get(base + comptime!(LIVE_HEADS as u32) + cell),
            bound: bid_key(u64::cast_from(ask) + u64::cast_from(freight), leader),
        }
    }

    fn best_offer(
        &self,
        tables: &MarketTables,
        economy: &EconomyView<'_>,
        dir: &RegionDirectory,
        location: &BuyerLocation,
        buyer: u32,
        good: u32,
        first: u32,
        incumbent: u64,
    ) -> u64 {
        let config = economy.ledger.config;
        let base = start(config.actors);
        let bounds =
            base + comptime!(WAREHOUSE_BOUNDS as u32) + comptime!(BOUND_WORDS as u32) * self.cell;
        let area = warehouse_area(config, bounds);
        let sum = location.x + location.y;
        let difference = location.x + config.map_size - location.y;
        let min_sum = config
            .market_table
            .get(bounds + comptime!(WarehouseBounds::MIN_SUM as u32));
        let max_sum = config
            .market_table
            .get(bounds + comptime!(WarehouseBounds::MAX_SUM as u32));
        let min_difference = config
            .market_table
            .get(bounds + comptime!(WarehouseBounds::MIN_DIFFERENCE as u32));
        let max_difference = config
            .market_table
            .get(bounds + comptime!(WarehouseBounds::MAX_DIFFERENCE as u32));
        let near = max(
            location.distance_to_bounds(&area),
            max(
                road::nearest(min_sum, max_sum, sum),
                road::nearest(min_difference, max_difference, difference),
            ),
        );
        let far = max(
            road::farthest_axis(min_sum, max_sum, sum),
            road::farthest_axis(min_difference, max_difference, difference),
        );
        let freight = tables.price_table[PriceTable::fare(min(max(near, 1), config.search_radius))];
        let index = good - 1;
        let leader = config.first_firm + self.live - 1;
        let ask = config
            .market_table
            .get(dir.listing(config, index, leader) + comptime!(WarehouseListing::ASK as u32));
        let bound = bid_key(u64::cast_from(ask) + u64::cast_from(freight), leader);
        let mut best = incumbent;
        if near <= config.search_radius && bound < best {
            let uniform_fare = far <= config.search_radius
                && tables.price_table[PriceTable::fare(min(max(far, 1), config.search_radius))]
                    == freight;
            let mut offers = WarehouseOffers::new(config, base, self.cell);
            let mut competitive = true;
            while offers.has_next(config) && competitive {
                let seller = offers.next(config, dir, index);
                let record = dir.listing(config, index, seller);
                let quote = config
                    .market_table
                    .get(record + comptime!(WarehouseListing::ASK as u32));
                let floor = bid_key(u64::cast_from(quote) + u64::cast_from(freight), seller);
                if floor < best
                    && seller != first
                    && seller != buyer
                    && can_sell(economy, seller, good)
                {
                    let key = if uniform_fare {
                        floor
                    } else {
                        delivered_bid(tables, economy, buyer, seller, quote)
                    };
                    best = min(key, best);
                }
                competitive = floor < best;
            }
        }
        best
    }
}

#[cube]
fn search_regions(
    tables: &MarketTables,
    economy: &EconomyView<'_>,
    buyer: u32,
    good: u32,
    limit: u64,
    #[comptime] search: RegionSearch,
    #[comptime] scan: parallel::ScanMode,
    members: &Members,
) -> u64 {
    let config = economy.ledger.config;
    let base = start(config.actors);
    let location = BuyerLocation::new(&economy.actors, config, buyer);
    let index = good - 1;
    let mut best = bid_key(limit, NO_ACTOR);
    let firms = config.actors - config.first_firm;
    let dir = RegionDirectory::new(base, firms);
    let mut link = config
        .market_table
        .get(dir.site(location.x, location.y, firms));
    while link != 0 {
        let seller = config.first_firm + link - 1;
        if seller != buyer && economy.actors.distance(buyer, seller) == 0 {
            let ask = config
                .market_table
                .get(dir.listing(config, index, seller) + comptime!(WarehouseListing::ASK as u32));
            if ask > 0 {
                let key = bid_key(u64::cast_from(ask), seller);
                if key < best && can_sell(economy, seller, good) {
                    best = key;
                }
            }
        }
        link = config.market_table.get(dir.site_links + link - 1);
    }
    let origin = config
        .market_table
        .get(dir.firm_regions + buyer - config.first_firm);
    let row = dir.row(
        index,
        config
            .market_table
            .get(base + comptime!(ORIGIN_IDS as u32) + origin),
    );
    let count = config.market_table.get(row);
    let first_bound = (u64::cast_from(
        config
            .market_table
            .get(row + comptime!(RegionRow::BOUND as u32)),
    ) << 32)
        | u64::cast_from(
            config
                .market_table
                .get(row + comptime!((RegionRow::BOUND + 1) as u32)),
        );
    let mut first = no_actor();
    if count > 0 && first_bound < best {
        let region = WarehouseRegion::at(config, tables, base, row, 0, index, origin);
        if region.live != 0 {
            first = config.first_firm + region.live - 1;
            if first != buyer && can_sell(economy, first, good) {
                let quote = config.market_table.get(
                    dir.listing(config, index, first) + comptime!(WarehouseListing::ASK as u32),
                );
                best = min(best, delivered_bid(tables, economy, buyer, first, quote));
            }
        }
    }
    let mut slot = match comptime!(search) {
        RegionSearch::Buyer => 0u32,
        RegionSearch::Workgroup => members.unit,
    };
    let stride = match comptime!(search) {
        RegionSearch::Buyer => 1u32,
        RegionSearch::Workgroup => members.width,
    };
    if count > 0 && first_bound < best {
        while slot < count {
            let region = WarehouseRegion::at(config, tables, base, row, slot, index, origin);
            if region.bound < best && region.live != 0 {
                best =
                    region.best_offer(tables, economy, &dir, &location, buyer, good, first, best);
            }
            slot = select(region.bound >= best, count, slot + stride);
        }
        if let RegionSearch::Workgroup = comptime!(search) {
            if comptime!(scan == parallel::ScanMode::Plane) && members.width <= PLANE_DIM {
                let cost = pair_high(best);
                let cheapest = plane_min(cost);
                let seller = plane_min(select(cost == cheapest, pair_low(best), NO_ACTOR));
                best = pack_pair(cheapest, seller);
            } else {
                best = parallel::reduce::<u64>(best, comptime!(Reduction::Minimum), members);
                sync_cube();
            }
        }
    }
    best
}

#[cube]
fn search_rail(
    economy: &EconomyView<'_>,
    buyer: u32,
    good: u32,
    cash: Ticks,
    limit: u64,
    #[comptime] search: RegionSearch,
    members: &Members,
) -> u64 {
    let config = economy.ledger.config;
    let base = start(config.actors);
    let firms = config.actors - config.first_firm;
    let directory = RegionDirectory::new(base, firms);
    let good_index = good - 1;
    let regions = config
        .market_table
        .get(base + comptime!(OFFER_COUNTS as u32) + good_index);
    let mut region = match comptime!(search) {
        RegionSearch::Buyer => 0u32,
        RegionSearch::Workgroup => members.unit,
    };
    let stride = match comptime!(search) {
        RegionSearch::Buyer => 1u32,
        RegionSearch::Workgroup => members.width,
    };
    let buyer_access = BuyerLocation::new(&economy.actors, config, buyer).access;
    let mut best = bid_key(limit, NO_ACTOR);
    while region < regions {
        let index = config.market_table.get(
            base + comptime!(OFFER_REGIONS as u32)
                + good_index * comptime!(REGIONS as u32)
                + region,
        );
        let cell = good_index * comptime!(REGIONS as u32) + index;
        let bounds =
            base + comptime!(WAREHOUSE_BOUNDS as u32) + comptime!(BOUND_WORDS as u32) * cell;
        let location = BuyerLocation::new(&economy.actors, config, buyer);
        let near = location.distance_to_bounds(&warehouse_area(config, bounds));
        let ask = config
            .market_table
            .get(base + comptime!(REGIONAL_ASKS as u32) + cell);
        let mut offers = WarehouseOffers::new(config, base, cell);
        let mut competitive = near <= config.search_radius && u64::cast_from(ask) <= (best >> 32);
        while offers.has_next(config) && competitive {
            let seller = offers.next(config, &directory, good_index);
            let record = directory.listing(config, good_index, seller);
            let ask = config
                .market_table
                .get(record + comptime!(WarehouseListing::ASK as u32));
            let trip = economy.actors.distance(buyer, seller);
            if seller != buyer && trip <= config.search_radius && can_sell(economy, seller, good) {
                let request = railway::DeliveryRequest {
                    buyer,
                    seller,
                    trip,
                    buyer_access,
                };
                let shipment = cartage::TransportQuote::new(economy, &request);
                if u64::cast_from(shipment.budget_price(ask)) <= native(cash) {
                    best = min(
                        best,
                        bid_key(u64::cast_from(shipment.buyer_price(ask)), seller),
                    );
                }
            }
            competitive = u64::cast_from(ask) <= (best >> 32);
        }
        region += stride;
    }
    if let RegionSearch::Workgroup = comptime!(search) {
        best = parallel::reduce::<u64>(best, comptime!(Reduction::Minimum), members);
        sync_cube();
    }
    best
}

#[cube]
pub(super) fn source(
    tables: &mut MarketTables,
    economy: &EconomyView<'_>,
    buyer: u32,
    good: u32,
    cash: Ticks,
    #[comptime] search: RegionSearch,
    #[comptime] scan: parallel::ScanMode,
    members: &Members,
) -> WarehouseQuote {
    let config = economy.ledger.config;
    let ceiling = market::distribution::resale_ceiling(economy, buyer, good);
    let limit = min(native(cash), u64::cast_from(ceiling - min(ceiling, 1)));
    let mut best = bid_key(limit, NO_ACTOR);
    let lowest = config
        .market_table
        .get(start(config.actors) + comptime!(LOWEST_ASKS as u32) + good - 1);
    if lowest > 0 && u64::cast_from(lowest) <= limit {
        let slot =
            PriceTable::quote_slot(config.search_radius, (buyer - config.first_firm) as usize);
        let mut search_needed = true;
        let rail = config.railway.has_routes();
        let budget = min(native(cash), u64::cast_from(u32::MAX)) as u32;
        if tables.price_table[slot] == good {
            let price = u64::cast_from(tables.price_table[slot + comptime!(QuoteCache::PRICE)]);
            let seller = tables.price_table[slot + comptime!(QuoteCache::SELLER)];
            let budget_covered =
                !rail || budget <= tables.price_table[slot + comptime!(QuoteCache::BUDGET)];
            if budget_covered {
                if seller == NO_ACTOR {
                    search_needed = limit > price;
                } else if limit < price {
                    search_needed = false;
                } else if can_sell(economy, seller, good) {
                    let mut funds_cover = true;
                    if rail {
                        let trip = economy.actors.distance(buyer, seller);
                        let ask = config.market_table.get(
                            RegionDirectory::new(
                                start(config.actors),
                                config.actors - config.first_firm,
                            )
                            .listing(config, good - 1, seller)
                                + comptime!(WarehouseListing::ASK as u32),
                        );
                        let road = tables.price_table[PriceTable::fare(trip)];
                        funds_cover = u64::cast_from(ask) + u64::cast_from(road) <= native(cash);
                    }
                    if funds_cover {
                        best = bid_key(price, seller);
                        search_needed = false;
                    }
                }
            }
        }
        if search_needed {
            if config.railway.has_routes() {
                best = search_rail(
                    economy,
                    buyer,
                    good,
                    cash,
                    limit,
                    comptime!(search),
                    members,
                );
            } else {
                best = search_regions(
                    tables,
                    economy,
                    buyer,
                    good,
                    limit,
                    comptime!(search),
                    comptime!(scan),
                    members,
                );
            }
            if let RegionSearch::Workgroup = comptime!(search) {
                sync_cube();
            }
            if comptime!(matches!(search, RegionSearch::Buyer)) || members.unit == 0 {
                tables.price_table[slot + comptime!(QuoteCache::PRICE)] = pair_high(best);
                tables.price_table[slot + comptime!(QuoteCache::SELLER)] = u32::cast_from(best);
                tables.price_table[slot + comptime!(QuoteCache::BUDGET)] = budget;
                tables.price_table[slot] = good;
            }
        }
    }
    WarehouseQuote {
        seller: u32::cast_from(best),
        delivered: pair_high(best),
    }
}

#[cube]
pub(in crate::simulation::economy) fn consider(
    tables: &mut MarketTables,
    economy: &EconomyView<'_>,
    control: &mut [u32],
    parameters: &EconomyParameters,
    buyer: u32,
    wanted: Ticks,
    cash: Ticks,
    proposal: &mut MarketProposal,
    score: &mut Ticks,
    #[comptime] search: RegionSearch,
    members: &Members,
) -> bool {
    let config = economy.ledger.config;
    let mut complete = false;
    if comptime!(matches!(
        parameters.market,
        MarketFlag::Input(InputMarket::Grain | InputMarket::Flour | InputMarket::Other)
    )) && buyer >= config.first_firm
        && pricing::distributor(&economy.ledger, buyer)
    {
        let quote = source(
            tables,
            economy,
            buyer,
            parameters.traded_good(),
            cash,
            comptime!(search),
            comptime!(parameters.scan),
            members,
        );
        let seller = quote.seller;
        if seller != NO_ACTOR {
            let offer = OfferRequest::located(
                economy,
                buyer,
                seller,
                economy.actors.distance(buyer, seller),
                BuyerDemand::new(wanted, cash),
            )
            .evaluate(tables, economy, control, parameters);
            if offer.eligible && (proposal.peer == NO_ACTOR || lt(offer.score, *score)) {
                proposal.peer = seller;
                proposal.trip = offer.trip;
                proposal.quantity = offer.quantity;
                *score = offer.score;
            }
        }
        if comptime!(
            parameters.market == MarketFlag::Input(InputMarket::Grain)
                && config.separate_stores == Feature::Enabled
        ) && proposal.peer != NO_ACTOR
        {
            let published = config.market_table.get(
                start(config.actors) + comptime!((LOWEST_ASKS + Good::Grain as usize - 1) as u32),
            ) > 0;
            let maximum_days = max(ceildiv(config.search_radius, config.shipment_speed), 1);
            let penalty = u64::cast_from(config.delivery_penalty);
            let maximum_score = u64::cast_from(market::distribution::resale_ceiling(
                economy,
                buyer,
                good_word(Good::Grain),
            )) + penalty * u64::cast_from(maximum_days);
            let mut reliable = true;
            if exchange::commercial_input(config, tables, parameters, buyer) {
                reliable = !lt(
                    exchange::congestion::expected(
                        proposal.quantity,
                        exchange::congestion::risk(config, tables, buyer, proposal.peer),
                    ),
                    wanted,
                );
            }
            complete = published
                && reliable
                && (seller == NO_ACTOR
                    || (maximum_score <= u64::cast_from(u32::MAX)
                        && native(*score) <= u64::cast_from(quote.delivered) + penalty));
        }
    }
    complete
}
