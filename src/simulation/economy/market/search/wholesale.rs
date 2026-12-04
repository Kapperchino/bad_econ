use super::*;
use crate::domain::{enterprise::EnterpriseState, wholesale::*};
use crate::simulation::DeviceEconomy;
use crate::simulation::parallel::bits::{pack_pair, pair_high, pair_low};
use crate::simulation::storage::rows::word_layout;
use crate::simulation::system::{LaunchShape, System};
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
);

#[derive(CubeType)]
struct RegionDirectory {
    firm_regions: usize,
    site_heads: usize,
    site_links: usize,
    row_stride: usize,
    rows: usize,
    sellers: usize,
}

#[cube]
impl RegionDirectory {
    fn new(base: usize, firms: u32) -> Self {
        let regions = min(firms, comptime!(REGIONS as u32));
        let firm_regions = base + comptime!(FIRM_REGIONS);
        let site_heads = firm_regions + firms as usize;
        let site_links = site_heads + firms as usize;
        let rows = site_links + firms as usize;
        let row_stride =
            comptime!(ROW_HEADER) + ceildiv(regions, comptime!(REGIONS_PER_WORD as u32)) as usize;
        RegionDirectory {
            firm_regions,
            site_heads,
            site_links,
            row_stride,
            rows,
            sellers: rows + comptime!(Good::COUNT) * regions as usize * row_stride,
        }
    }

    fn site(&self, x: u32, y: u32, firms: u32) -> usize {
        let hash = x * 0x9e3779b9u32 ^ y * 0x85ebca6bu32;
        self.site_heads + ((hash ^ (hash >> 16)) % firms) as usize
    }

    fn row(&self, good: usize, origin: usize) -> usize {
        self.rows + (origin * comptime!(Good::COUNT) + good) * self.row_stride
    }

    fn contiguous(&self, config: &EconomyConfig, slot: u32) -> usize {
        self.sellers
            + comptime!(WarehouseListing::WORDS * Good::COUNT)
                * (config.actors - config.first_firm) as usize
            + slot as usize
    }

    fn listing(&self, config: &EconomyConfig, good: usize, firm: u32) -> usize {
        self.sellers
            + comptime!(WarehouseListing::WORDS)
                * (good * (config.actors - config.first_firm) as usize
                    + (firm - config.first_firm) as usize)
    }
}

#[cube]
fn start(actors: u32) -> usize {
    comptime!(market::farm_offers::MAILBOX_START) + 2 * actors as usize
}

pub(in crate::simulation) fn publish(gpu: DeviceEconomy<'_>) {
    let firms = gpu.config.actors - gpu.config.first_firm;
    if firms > 0 {
        let device = gpu.device;
        ResetPrices::launch_elements(
            device,
            REGIONAL_ASKS.max(firms as usize),
            ResetPricesInputLaunch {
                table: gpu.config.market_table.buffer_arg(),
                actors: gpu.config.actors,
                quotes: gpu.config.price_table.buffer_arg(),
                firms,
                radius: gpu.config.search_radius,
            },
        );
        ListWholesalers::launch_elements(
            device,
            firms as usize,
            ListWholesalersInputLaunch {
                state: gpu.state.buffer_arg(),
                actors: gpu.actors.buffer_arg(),
                config: gpu.config.launch(),
                table: gpu.config.market_table.buffer_arg(),
            },
        );
        CheapestWarehouses::launch_elements(
            device,
            LOWEST_ASKS,
            CheapestWarehousesInputLaunch {
                actors: gpu.actors.buffer_arg(),
                table: gpu.config.market_table.buffer_arg(),
                config: gpu.config.launch(),
            },
        );
        if let WarehouseLayout::Contiguous = gpu.config.wholesale_layout {
            CsrOffsets::launch(
                device,
                LaunchShape::new(
                    CubeCount::Static(Good::COUNT as u32, 1, 1),
                    CubeDim::new_1d(REGIONS as u32),
                ),
                CsrOffsetsInputLaunch {
                    table: gpu.config.market_table.buffer_arg(),
                    actors: gpu.config.actors,
                    firms,
                    scan: parallel::ScanMode::new(device),
                },
            );
            CsrFill::launch_elements(
                device,
                LOWEST_ASKS,
                CsrFillInputLaunch {
                    table: gpu.config.market_table.buffer_arg(),
                    config: gpu.config.launch(),
                },
            );
        }
        RankRegions::launch(
            device,
            LaunchShape::new(
                CubeCount::Static(firms.min(REGIONS as u32), Good::COUNT as u32, 1),
                CubeDim::new_1d(device.workgroup),
            ),
            RankRegionsInputLaunch {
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

struct ResetPrices;

#[cube]
impl Kernel for ResetPrices {
    type Input = ResetPricesInput;

    fn execute(mut input: ResetPricesInput) {
        let slot = grid_position();
        if slot < input.firms as usize {
            input.quotes[PriceTable::quote_slot(input.radius, slot)] = 0;
            input.table[RegionDirectory::new(start(input.actors), input.firms).site_heads + slot] =
                0;
        }
        if slot == 0 {
            input.table[start(input.actors) + comptime!(ORIGIN_COUNT)] = 0;
        }
        if slot < comptime!(REGIONS) {
            input.table[start(input.actors) + comptime!(ORIGIN_FLAGS) + slot] = 0;
        }
        if slot < comptime!(Good::COUNT) {
            input.table[start(input.actors) + comptime!(OFFER_COUNTS) + slot] = 0;
        }
        if slot < comptime!(REGIONAL_ASKS) {
            input.table[start(input.actors) + slot] =
                select(slot < comptime!(LOWEST_ASKS), 0, u32::MAX);
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct ListWholesalersInput {
    state: Box<[u32]>,
    actors: Box<[u32]>,
    config: EconomyConfig,
    table: Box<[Atomic<u32>]>,
}

struct ListWholesalers;

#[cube]
impl Kernel for ListWholesalers {
    type Input = ListWholesalersInput;

    fn execute(mut input: ListWholesalersInput) {
        let firm = input.config.first_firm + grid_position() as u32;
        if firm < input.config.actors {
            let economy = EconomyView::new(&mut input.state, &input.actors, &input.config);
            let ledger = &economy.ledger;
            if pricing::distributor(ledger, firm) {
                let base = start(input.config.actors);
                let dir = RegionDirectory::new(base, input.config.actors - input.config.first_firm);
                let region =
                    observation::histogram_region(&economy.actors, &input.config, firm) as usize;
                input.table[dir.firm_regions + (firm - input.config.first_firm) as usize]
                    .store(region as u32);
                if input.table[base + comptime!(ORIGIN_FLAGS) + region].exchange(1) == 0 {
                    let slot = input.table[base + comptime!(ORIGIN_COUNT)].fetch_add(1);
                    input.table[base + comptime!(ORIGIN_IDS) + region].store(slot);
                    input.table[base + comptime!(ORIGINS) + slot as usize].store(region as u32);
                }
                let open = ledger
                    .code::<EnterpriseState>(firm)
                    .is(EnterpriseState::Operating)
                    && lt(
                        ledger.value(Field::Sales, firm),
                        ledger.value(Field::RetailOpen, firm),
                    );
                let firms = input.config.actors - input.config.first_firm;
                let member = firm - input.config.first_firm;
                let site = dir.site(economy.actors.x(firm), economy.actors.y(firm), firms);
                let previous = input.table[site].exchange(member + 1);
                input.table[dir.site_links + member as usize].store(previous);
                for good in 1..Good::COUNT as u32 + 1 {
                    let index = (good - 1) as usize;
                    let record = dir.listing(&input.config, index, firm);
                    let mut ask = 0u32;
                    if open
                        && good != good_word(Good::Construction)
                        && !equal(ledger.value_at(good, firm), zero())
                    {
                        let terms = household_production::TradeFields::new(
                            &economy.actors,
                            &input.config,
                            firm,
                            good,
                        );
                        ask = ledger.number_at(terms.price, firm);
                        if ask > 0 {
                            let cell = index * comptime!(REGIONS) + region;
                            let previous = input.table[base + cell]
                                .exchange(firm - input.config.first_firm + 1);
                            input.table[record].store(previous);
                        }
                    }
                    input.table[record + comptime!(WarehouseListing::ASK)].store(ask);
                }
            }
        }
    }
}

#[derive(CubeType)]
struct WarehouseListings {
    records: usize,
    head: usize,
}

#[cube]
impl WarehouseListings {
    fn record(&self, link: u32) -> usize {
        self.records + comptime!(WarehouseListing::WORDS) * (link - 1) as usize
    }

    fn merge(&self, table: &[Atomic<u32>], left: u32, right: u32) -> u32 {
        let mut left = left;
        let mut right = right;
        let mut tail = self.head;
        while left != 0 && right != 0 {
            let a = self.record(left);
            let b = self.record(right);
            let left_ask = table[a + comptime!(WarehouseListing::ASK)].load();
            let right_ask = table[b + comptime!(WarehouseListing::ASK)].load();
            let take_left = left_ask < right_ask || (left_ask == right_ask && left < right);
            let record = select(take_left, a, b);
            let next = table[record].load();
            table[tail].store(select(take_left, left, right));
            left = select(take_left, next, left);
            right = select(take_left, right, next);
            tail = record;
        }
        table[tail].store(max(left, right));
        table[self.head].load()
    }
}

#[derive(CubeType, CubeLaunch)]
struct CheapestWarehousesInput {
    actors: Box<[u32]>,
    table: Box<[Atomic<u32>]>,
    config: EconomyConfig,
}

struct CheapestWarehouses;

#[cube]
impl Kernel for CheapestWarehouses {
    type Input = CheapestWarehousesInput;

    fn execute(input: CheapestWarehousesInput) {
        let cell = grid_position();
        if cell < comptime!(LOWEST_ASKS) {
            let base = start(input.config.actors);
            let mut link = input.table[base + cell].load();
            if link != 0 {
                let good = cell / comptime!(REGIONS);
                let dir = RegionDirectory::new(base, input.config.actors - input.config.first_firm);
                let lists = WarehouseListings {
                    records: dir.listing(&input.config, good, input.config.first_firm),
                    head: base + cell,
                };
                let mut runs = Array::<u32>::new(u32::BITS as usize);
                let mut count = 0u32;
                let sites = ActorTable::new(&input.actors);
                let mut area = Bounds::starting(input.config.map_size);
                let mut min_sum = 2 * input.config.map_size;
                let mut min_difference = 2 * input.config.map_size;
                let mut max_sum = 0u32;
                let mut max_difference = 0u32;
                while link != 0 {
                    let seller = input.config.first_firm + link - 1;
                    let x = sites.x(seller);
                    let y = sites.y(seller);
                    area.include(x, y);
                    let sum = x + y;
                    let difference = x + input.config.map_size - y;
                    min_sum = min(min_sum, sum);
                    max_sum = max(max_sum, sum);
                    min_difference = min(min_difference, difference);
                    max_difference = max(max_difference, difference);
                    let record = dir.listing(&input.config, good, seller);
                    let next = input.table[record].load();
                    input.table[record].store(0);
                    let mut run = link;
                    let mut level = 0u32;
                    while (count >> level) & 1 != 0 {
                        run = lists.merge(&input.table, runs[level as usize], run);
                        level += 1;
                    }
                    runs[level as usize] = run;
                    count += 1;
                    link = next;
                }
                if comptime!(matches!(
                    input.config.wholesale_layout,
                    WarehouseLayout::Contiguous
                )) {
                    input.table[base + comptime!(CSR_COUNTS) + cell].store(count);
                }
                let mut head = 0u32;
                let mut level = 0u32;
                while count != 0 {
                    if count & 1 != 0 {
                        head = lists.merge(&input.table, runs[level as usize], head);
                    }
                    count >>= 1;
                    level += 1;
                }
                input.table[base + comptime!(LIVE_HEADS) + cell].store(head);
                let ask = input.table[lists.record(head) + comptime!(WarehouseListing::ASK)].load();
                input.table[base + comptime!(LOWEST_ASKS) + good].fetch_min(ask);
                input.table[base + comptime!(REGIONAL_ASKS) + cell].store(ask);
                let bounds = base + comptime!(WAREHOUSE_BOUNDS) + comptime!(BOUND_WORDS) * cell;
                input.table[bounds].store(area.min_x);
                input.table[bounds + comptime!(WarehouseBounds::MAX_X)].store(area.max_x);
                input.table[bounds + comptime!(WarehouseBounds::MIN_Y)].store(area.min_y);
                input.table[bounds + comptime!(WarehouseBounds::MAX_Y)].store(area.max_y);
                input.table[bounds + comptime!(WarehouseBounds::MIN_SUM)].store(min_sum);
                input.table[bounds + comptime!(WarehouseBounds::MAX_SUM)].store(max_sum);
                input.table[bounds + comptime!(WarehouseBounds::MIN_DIFFERENCE)]
                    .store(min_difference);
                input.table[bounds + comptime!(WarehouseBounds::MAX_DIFFERENCE)]
                    .store(max_difference);
                let slot = input.table[base + comptime!(OFFER_COUNTS) + good].fetch_add(1);
                input.table
                    [base + comptime!(OFFER_REGIONS) + good * comptime!(REGIONS) + slot as usize]
                    .store((cell % comptime!(REGIONS)) as u32);
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct CsrOffsetsInput {
    table: Box<[u32]>,
    actors: u32,
    firms: u32,
    #[cube(comptime)]
    scan: parallel::ScanMode,
}

struct CsrOffsets;

#[cube]
impl Kernel for CsrOffsets {
    type Input = CsrOffsetsInput;

    fn execute(mut input: CsrOffsetsInput) {
        let base = start(input.actors);
        let good = CUBE_POS_X as usize;
        let cell = good * comptime!(REGIONS) + UNIT_POS as usize;
        let count = select(
            input.table[base + cell] != 0,
            input.table[base + comptime!(CSR_COUNTS) + cell],
            0,
        );
        let prefix = parallel::scan_prefix(count, comptime!(input.scan));
        input.table[base + comptime!(CSR_STARTS) + cell] =
            good as u32 * input.firms + prefix.inclusive - count;
        input.table[base + comptime!(CSR_COUNTS) + cell] = count;
    }
}

#[derive(CubeType, CubeLaunch)]
struct CsrFillInput {
    table: Box<[u32]>,
    config: EconomyConfig,
}

struct CsrFill;

#[cube]
impl Kernel for CsrFill {
    type Input = CsrFillInput;

    fn execute(mut input: CsrFillInput) {
        let cell = grid_position();
        if cell < comptime!(LOWEST_ASKS) {
            let base = start(input.config.actors);
            let count = input.table[base + comptime!(CSR_COUNTS) + cell];
            if count > 0 {
                let good = cell / comptime!(REGIONS);
                let dir = RegionDirectory::new(base, input.config.actors - input.config.first_firm);
                let offset = input.table[base + comptime!(CSR_STARTS) + cell];
                let mut link = input.table[base + cell];
                for slot in 0..count {
                    input.table[dir.contiguous(&input.config, offset + slot)] = link;
                    link = input.table
                        [dir.listing(&input.config, good, input.config.first_firm + link - 1)];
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
    fn new(config: &EconomyConfig, base: usize, cell: usize) -> Self {
        WarehouseOffers {
            cursor: config.market_table[base + comptime!(CSR_STARTS) + cell],
            past: config.market_table[base + comptime!(CSR_COUNTS) + cell],
            link: config.market_table[base + comptime!(LIVE_HEADS) + cell],
        }
    }

    fn has_next(&self, config: &EconomyConfig) -> bool {
        match comptime!(config.wholesale_layout) {
            WarehouseLayout::Linked => self.link != 0,
            WarehouseLayout::Contiguous => self.past > 0,
        }
    }

    fn next(&mut self, config: &EconomyConfig, dir: &RegionDirectory, good: usize) -> u32 {
        match comptime!(config.wholesale_layout) {
            WarehouseLayout::Linked => {
                let seller = config.first_firm + self.link - 1;
                self.link = config.market_table[dir.listing(config, good, seller)];
                seller
            }
            WarehouseLayout::Contiguous => {
                let link = config.market_table[dir.contiguous(config, self.cursor)];
                self.cursor += 1;
                self.past -= 1;
                config.first_firm + link - 1
            }
        }
    }
}

#[cube]
pub(super) fn refresh_offers(input: &mut SearchInput) {
    let good = input.parameters.traded_good();
    let base = start(input.config.actors);
    let index = (good - 1) as usize;
    let slot = grid_position();
    let count = input.config.market_table[base + comptime!(OFFER_COUNTS) + index];
    if input.config.market_table[base + comptime!(LOWEST_ASKS) + index] > 0 && slot < count as usize
    {
        let offset = index * comptime!(REGIONS);
        let region = input.config.market_table[base + comptime!(OFFER_REGIONS) + offset + slot];
        let dir = RegionDirectory::new(base, input.config.actors - input.config.first_firm);
        let cell = offset + region as usize;
        if comptime!(matches!(
            input.config.wholesale_layout,
            WarehouseLayout::Contiguous
        )) {
            let count = input.config.market_table[base + comptime!(CSR_COUNTS) + cell];
            let start = input.config.market_table[base + comptime!(CSR_STARTS) + cell];
            let mut written = 0u32;
            let mut head = 0u32;
            for slot in 0..count {
                let link = input.config.market_table[dir.contiguous(&input.config, start + slot)];
                let seller = input.config.first_firm + link - 1;
                if can_sell(
                    &EconomyView::new(&mut input.state, &input.actors, &input.config),
                    seller,
                    good,
                ) {
                    head = select(written == 0, link, head);
                    let target = dir.contiguous(&input.config, start + written);
                    input.config.market_table[target] = link;
                    written += 1;
                }
            }
            input.config.market_table[base + comptime!(LIVE_HEADS) + cell] = head;
            input.config.market_table[base + comptime!(CSR_COUNTS) + cell] = written;
        } else {
            let mut tail = base + comptime!(LIVE_HEADS) + offset + region as usize;
            let mut link = input.config.market_table[tail];
            while link != 0 {
                let seller = input.config.first_firm + link - 1;
                let record = dir.listing(&input.config, index, seller);
                let next = input.config.market_table[record];
                let available = can_sell(
                    &EconomyView::new(&mut input.state, &input.actors, &input.config),
                    seller,
                    good,
                );
                if available {
                    tail = record;
                } else {
                    input.config.market_table[tail] = next;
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

struct RankRegions;

#[cube]
impl Kernel for RankRegions {
    type Input = RankRegionsInput;

    fn execute(mut input: RankRegionsInput) {
        let base = start(input.actors);
        let slot = CUBE_POS_X as usize;
        let good = CUBE_POS_Y as usize;
        let offers = input.table[base + comptime!(OFFER_COUNTS) + good];
        if offers > 0 && slot < input.table[base + comptime!(ORIGIN_COUNT)] as usize {
            let dir = RegionDirectory::new(base, input.actors - input.first_firm);
            let origin = input.table[base + comptime!(ORIGINS) + slot] as usize;
            let length = max(32u32, 1u32 << (32 - (offers - 1).leading_zeros()));
            let mut keys = Shared::<[u64]>::new_slice(REGIONS);
            let mut slot = UNIT_POS;
            let mut occupied = 0u32;
            while slot < length {
                let mut key = u64::cast_from(u64::MAX);
                if slot < offers {
                    let source = input.table[base
                        + comptime!(OFFER_REGIONS)
                        + good * comptime!(REGIONS)
                        + slot as usize] as usize;
                    let cell = good * comptime!(REGIONS) + source;
                    let ask = input.table[base + comptime!(REGIONAL_ASKS) + cell];
                    let freight =
                        input.prices[PriceTable::region_freight(input.radius, origin, source)];
                    let floor = u64::cast_from(ask) + u64::cast_from(freight);
                    if floor < u64::cast_from(u32::MAX) {
                        let leader = input.first_firm + input.table[base + cell] - 1;
                        key = (floor << 32) | u64::cast_from(leader);
                        occupied += 1;
                    }
                }
                keys[slot as usize] = key;
                slot += CUBE_DIM;
            }
            let count = parallel::reduce::<u32>(occupied, comptime!(Reduction::Sum));
            sync_cube();
            sorting::sort_pairs(&mut keys, length);
            let row = dir.row(good, CUBE_POS_X as usize);
            if UNIT_POS == 0 {
                input.table[row] = count;
                input.table[row + comptime!(RegionRow::BOUND)] = pair_high(keys[0]);
                input.table[row + comptime!(RegionRow::BOUND + 1)] = u32::cast_from(keys[0]);
            }
            let mut word = UNIT_POS;
            while word * comptime!(REGIONS_PER_WORD as u32) < count {
                let mut packed = 0u32;
                #[unroll]
                for byte in 0..comptime!(REGIONS_PER_WORD as u32) {
                    let rank = word * comptime!(REGIONS_PER_WORD as u32) + byte;
                    if rank < count {
                        let leader = u32::cast_from(keys[rank as usize]);
                        let source =
                            input.table[dir.firm_regions + (leader - input.first_firm) as usize];
                        packed |= source << (byte * 8);
                    }
                }
                input.table[row + comptime!(ROW_HEADER) + word as usize] = packed;
                word += CUBE_DIM;
            }
        }
    }
}

#[cube]
fn warehouse_area(config: &EconomyConfig, bounds: usize) -> Bounds {
    Bounds {
        min_x: config.market_table[bounds],
        max_x: config.market_table[bounds + comptime!(WarehouseBounds::MAX_X)],
        min_y: config.market_table[bounds + comptime!(WarehouseBounds::MIN_Y)],
        max_y: config.market_table[bounds + comptime!(WarehouseBounds::MAX_Y)],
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
fn delivered_bid(economy: &EconomyView<'_>, buyer: u32, seller: u32, quote: u32) -> u64 {
    let config = economy.ledger.config;
    let trip = economy.actors.distance(buyer, seller);
    let freight = config.price_table[PriceTable::fare(min(trip, config.search_radius))].load();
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
    let good_index = (good - 1) as usize;
    let side = comptime!(SIDE as u32);
    let region = observation::histogram_region(&economy.actors, config, buyer);
    let x = region % side;
    let y = region / side;
    let access = BuyerLocation::new(&economy.actors, config, buyer).access;
    let mut reference = incumbent;
    for row in max(y, 1) - 1..min(y + 2, side) {
        for column in max(x, 1) - 1..min(x + 2, side) {
            let cell = good_index * comptime!(REGIONS) + (row * side + column) as usize;
            let listed = config.market_table[base + cell];
            let live = select(
                listed > 0,
                config.market_table[base + comptime!(LIVE_HEADS) + cell],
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
                    let ask = config.market_table[directory.listing(config, good_index, seller)
                        + comptime!(WarehouseListing::ASK)];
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

#[cube]
fn available_bid(economy: &EconomyView<'_>, seller: u32, good: u32, key: u64, best: u64) -> u64 {
    let mut bid = best;
    if key < best && can_sell(economy, seller, good) {
        bid = key;
    }
    bid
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
    cell: usize,
    live: u32,
    bound: u64,
}

#[cube]
impl WarehouseRegion {
    fn at(
        config: &EconomyConfig,
        base: usize,
        row: usize,
        slot: u32,
        index: usize,
        origin: usize,
    ) -> Self {
        let packed = config.market_table
            [row + comptime!(ROW_HEADER) + slot as usize / comptime!(REGIONS_PER_WORD)];
        let region = ((packed >> ((slot % comptime!(REGIONS_PER_WORD as u32)) * 8)) & 255) as usize;
        let cell = index * comptime!(REGIONS) + region;
        let freight = config.price_table
            [PriceTable::region_freight(config.search_radius, origin, region)]
        .load();
        let ask = config.market_table[base + comptime!(REGIONAL_ASKS) + cell];
        let leader = config.first_firm + config.market_table[base + cell] - 1;
        WarehouseRegion {
            cell,
            live: config.market_table[base + comptime!(LIVE_HEADS) + cell],
            bound: bid_key(u64::cast_from(ask) + u64::cast_from(freight), leader),
        }
    }

    fn best_offer(
        &self,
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
        let bounds = base + comptime!(WAREHOUSE_BOUNDS) + comptime!(BOUND_WORDS) * self.cell;
        let area = warehouse_area(config, bounds);
        let sum = location.x + location.y;
        let difference = location.x + config.map_size - location.y;
        let min_sum = config.market_table[bounds + comptime!(WarehouseBounds::MIN_SUM)];
        let max_sum = config.market_table[bounds + comptime!(WarehouseBounds::MAX_SUM)];
        let min_difference =
            config.market_table[bounds + comptime!(WarehouseBounds::MIN_DIFFERENCE)];
        let max_difference =
            config.market_table[bounds + comptime!(WarehouseBounds::MAX_DIFFERENCE)];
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
        let freight =
            config.price_table[PriceTable::fare(min(max(near, 1), config.search_radius))].load();
        let index = (good - 1) as usize;
        let leader = config.first_firm + self.live - 1;
        let ask = config.market_table
            [dir.listing(config, index, leader) + comptime!(WarehouseListing::ASK)];
        let bound = bid_key(u64::cast_from(ask) + u64::cast_from(freight), leader);
        let mut best = incumbent;
        if near <= config.search_radius && bound < best {
            let uniform_fare = far <= config.search_radius
                && config.price_table[PriceTable::fare(min(max(far, 1), config.search_radius))]
                    .load()
                    == freight;
            let mut offers = WarehouseOffers::new(config, base, self.cell);
            let mut competitive = true;
            while offers.has_next(config) && competitive {
                let seller = offers.next(config, dir, index);
                let record = dir.listing(config, index, seller);
                let quote = config.market_table[record + comptime!(WarehouseListing::ASK)];
                let floor = bid_key(u64::cast_from(quote) + u64::cast_from(freight), seller);
                if floor < best
                    && seller != first
                    && seller != buyer
                    && can_sell(economy, seller, good)
                {
                    let key = if uniform_fare {
                        floor
                    } else {
                        delivered_bid(economy, buyer, seller, quote)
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
    economy: &EconomyView<'_>,
    buyer: u32,
    good: u32,
    limit: u64,
    #[comptime] search: RegionSearch,
    #[comptime] scan: parallel::ScanMode,
) -> u64 {
    let config = economy.ledger.config;
    let base = start(config.actors);
    let location = BuyerLocation::new(&economy.actors, config, buyer);
    let index = (good - 1) as usize;
    let mut best = bid_key(limit, NO_ACTOR);
    let firms = config.actors - config.first_firm;
    let dir = RegionDirectory::new(base, firms);
    let mut link = config.market_table[dir.site(location.x, location.y, firms)];
    while link != 0 {
        let seller = config.first_firm + link - 1;
        if seller != buyer && economy.actors.distance(buyer, seller) == 0 {
            let ask = config.market_table
                [dir.listing(config, index, seller) + comptime!(WarehouseListing::ASK)];
            if ask > 0 {
                best = available_bid(
                    economy,
                    seller,
                    good,
                    bid_key(u64::cast_from(ask), seller),
                    best,
                );
            }
        }
        link = config.market_table[dir.site_links + (link - 1) as usize];
    }
    let origin =
        config.market_table[dir.firm_regions + (buyer - config.first_firm) as usize] as usize;
    let row = dir.row(
        index,
        config.market_table[base + comptime!(ORIGIN_IDS) + origin] as usize,
    );
    let count = config.market_table[row];
    let first_bound = (u64::cast_from(config.market_table[row + comptime!(RegionRow::BOUND)])
        << 32)
        | u64::cast_from(config.market_table[row + comptime!(RegionRow::BOUND + 1)]);
    let mut first = no_actor();
    if count > 0 && first_bound < best {
        let region = WarehouseRegion::at(config, base, row, 0, index, origin);
        if region.live != 0 {
            first = config.first_firm + region.live - 1;
            if first != buyer && can_sell(economy, first, good) {
                let quote = config.market_table
                    [dir.listing(config, index, first) + comptime!(WarehouseListing::ASK)];
                best = min(best, delivered_bid(economy, buyer, first, quote));
            }
        }
    }
    let mut slot = match comptime!(search) {
        RegionSearch::Buyer => 0u32,
        RegionSearch::Workgroup => UNIT_POS,
    };
    let stride = match comptime!(search) {
        RegionSearch::Buyer => 1u32,
        RegionSearch::Workgroup => CUBE_DIM,
    };
    if count > 0 && first_bound < best {
        while slot < count {
            let region = WarehouseRegion::at(config, base, row, slot, index, origin);
            if region.bound < best && region.live != 0 {
                best = region.best_offer(economy, &dir, &location, buyer, good, first, best);
            }
            slot = select(region.bound >= best, count, slot + stride);
        }
        if let RegionSearch::Workgroup = comptime!(search) {
            if comptime!(scan == parallel::ScanMode::Plane) && CUBE_DIM <= PLANE_DIM {
                let cost = pair_high(best);
                let cheapest = plane_min(cost);
                let seller = plane_min(select(cost == cheapest, pair_low(best), NO_ACTOR));
                best = pack_pair(cheapest, seller);
            } else {
                best = parallel::reduce::<u64>(best, comptime!(Reduction::Minimum));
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
) -> u64 {
    let config = economy.ledger.config;
    let base = start(config.actors);
    let firms = config.actors - config.first_firm;
    let directory = RegionDirectory::new(base, firms);
    let good_index = (good - 1) as usize;
    let regions = config.market_table[base + comptime!(OFFER_COUNTS) + good_index];
    let mut region = match comptime!(search) {
        RegionSearch::Buyer => 0u32,
        RegionSearch::Workgroup => UNIT_POS,
    };
    let stride = match comptime!(search) {
        RegionSearch::Buyer => 1u32,
        RegionSearch::Workgroup => CUBE_DIM,
    };
    let buyer_access = BuyerLocation::new(&economy.actors, config, buyer).access;
    let mut best = bid_key(limit, NO_ACTOR);
    while region < regions {
        let index = config.market_table
            [base + comptime!(OFFER_REGIONS) + good_index * comptime!(REGIONS) + region as usize];
        let cell = good_index * comptime!(REGIONS) + index as usize;
        let bounds = base + comptime!(WAREHOUSE_BOUNDS) + comptime!(BOUND_WORDS) * cell;
        let location = BuyerLocation::new(&economy.actors, config, buyer);
        let near = location.distance_to_bounds(&warehouse_area(config, bounds));
        let ask = config.market_table[base + comptime!(REGIONAL_ASKS) + cell];
        let mut offers = WarehouseOffers::new(config, base, cell);
        let mut competitive = near <= config.search_radius && u64::cast_from(ask) <= (best >> 32);
        while offers.has_next(config) && competitive {
            let seller = offers.next(config, &directory, good_index);
            let record = directory.listing(config, good_index, seller);
            let ask = config.market_table[record + comptime!(WarehouseListing::ASK)];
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
        best = parallel::reduce::<u64>(best, comptime!(Reduction::Minimum));
        sync_cube();
    }
    best
}

#[cube]
pub(super) fn source(
    economy: &EconomyView<'_>,
    buyer: u32,
    good: u32,
    cash: Ticks,
    #[comptime] search: RegionSearch,
    #[comptime] scan: parallel::ScanMode,
) -> WarehouseQuote {
    let config = economy.ledger.config;
    let ceiling = market::distribution::resale_ceiling(economy, buyer, good);
    let limit = min(native(cash), u64::cast_from(ceiling - min(ceiling, 1)));
    let mut best = bid_key(limit, NO_ACTOR);
    let lowest =
        config.market_table[start(config.actors) + comptime!(LOWEST_ASKS) + (good - 1) as usize];
    if lowest > 0 && u64::cast_from(lowest) <= limit {
        let slot =
            PriceTable::quote_slot(config.search_radius, (buyer - config.first_firm) as usize);
        let mut search_needed = true;
        let rail = config.railway.has_routes();
        let budget = min(native(cash), u64::cast_from(u32::MAX)) as u32;
        if config.price_table[slot].load() == good {
            let price =
                u64::cast_from(config.price_table[slot + comptime!(QuoteCache::PRICE)].load());
            let seller = config.price_table[slot + comptime!(QuoteCache::SELLER)].load();
            let budget_covered =
                !rail || budget <= config.price_table[slot + comptime!(QuoteCache::BUDGET)].load();
            if budget_covered {
                if seller == NO_ACTOR {
                    search_needed = limit > price;
                } else if limit < price {
                    search_needed = false;
                } else if can_sell(economy, seller, good) {
                    let mut funds_cover = true;
                    if rail {
                        let trip = economy.actors.distance(buyer, seller);
                        let ask = config.market_table[RegionDirectory::new(
                            start(config.actors),
                            config.actors - config.first_firm,
                        )
                        .listing(config, (good - 1) as usize, seller)
                            + comptime!(WarehouseListing::ASK)];
                        let road = config.price_table[PriceTable::fare(trip)].load();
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
                best = search_rail(economy, buyer, good, cash, limit, comptime!(search));
            } else {
                best = search_regions(
                    economy,
                    buyer,
                    good,
                    limit,
                    comptime!(search),
                    comptime!(scan),
                );
            }
            if let RegionSearch::Workgroup = comptime!(search) {
                sync_cube();
            }
            if comptime!(matches!(search, RegionSearch::Buyer)) || UNIT_POS == 0 {
                config.price_table[slot + comptime!(QuoteCache::PRICE)].store(pair_high(best));
                config.price_table[slot + comptime!(QuoteCache::SELLER)]
                    .store(u32::cast_from(best));
                config.price_table[slot + comptime!(QuoteCache::BUDGET)].store(budget);
                config.price_table[slot].store(good);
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
    economy: &EconomyView<'_>,
    control: &[Atomic<u32>],
    parameters: &EconomyParameters,
    buyer: u32,
    wanted: Ticks,
    cash: Ticks,
    proposal: &mut MarketProposal,
    score: &mut Ticks,
    #[comptime] search: RegionSearch,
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
            economy,
            buyer,
            parameters.traded_good(),
            cash,
            comptime!(search),
            comptime!(parameters.scan),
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
            .evaluate(economy, control, parameters);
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
            let published = config.market_table
                [start(config.actors) + comptime!(LOWEST_ASKS) + Good::Grain as usize - 1]
                > 0;
            let maximum_days = max(ceildiv(config.search_radius, config.shipment_speed), 1);
            let penalty = u64::cast_from(config.delivery_penalty);
            let maximum_score = u64::cast_from(market::distribution::resale_ceiling(
                economy,
                buyer,
                good_word(Good::Grain),
            )) + penalty * u64::cast_from(maximum_days);
            let mut reliable = true;
            if exchange::commercial_input(config, parameters, buyer) {
                reliable = !lt(
                    exchange::congestion::expected(
                        proposal.quantity,
                        exchange::congestion::risk(config, buyer, proposal.peer),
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
