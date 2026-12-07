use crate::domain::{
    ActorRows, Market,
    enterprise::{CommercialNetworks, EnterpriseState},
};
use crate::ledger::TickLayout;
use crate::simulation::capabilities::PlaneWidth;
use crate::simulation::economy::market::search::quotes::{QuoteSource, SEARCH_PLANE};
use crate::simulation::economy::*;
use crate::simulation::parallel::{
    Reduction,
    scatter::{Folds, ScatterGroups, ScatterSink, ScatterSlots, SinkOffsets},
};
use crate::simulation::storage::flags;
use crate::simulation::storage::rows::{RecordView, word_layout};
use crate::simulation::system::{Kernel, Partitioning, Tiling};
use crate::simulation::{Device, DeviceEconomy};
use burn_wgpu::CubeTensor;

pub(in crate::simulation) const MAILBOX_START: usize =
    configuration::HARVEST_CALENDAR_START + crate::domain::calendar::DAYS_PER_YEAR as usize;

const BID_ROWS: u32 = 32;
const BID_BORDERS: usize = BID_ROWS as usize + 1;
const BID_WORDS: usize = BidRecord::WORDS;
const BID_FIELDS: usize = BidTerms::WORDS;
const BID_COLUMNS: usize = BID_FIELDS + BID_WORDS;
const BID_BORDER_WORDS: usize = 2 * BID_BORDERS;
const SURPLUS_VISITS: u32 = 32;
const BID_HALF_PLANE: u32 = 16;

word_layout!(
    struct BidTerms {
        unit_price: u32 => UNIT_PRICE,
        quantity: TickLayout => QUANTITY,
        purchasing_power: TickLayout => PURCHASING_POWER,
    }
);

impl BidTerms {
    const QUANTITY_LOW: usize = Self::QUANTITY + TickLayout::LOW;
    const QUANTITY_HIGH: usize = Self::QUANTITY + TickLayout::HIGH;
    const POWER_LOW: usize = Self::PURCHASING_POWER + TickLayout::LOW;
    const POWER_HIGH: usize = Self::PURCHASING_POWER + TickLayout::HIGH;
}

word_layout!(
    struct BidRecord {
        buyer: u32 => BUYER,
        x: u32 => X,
        y: u32 => Y,
        terms: BidTerms => TERMS,
    }
);

#[derive(CubeType)]
struct Bid {
    buyer: u32,
    x: u32,
    y: u32,
    unit_price: u32,
    quantity: Ticks,
    purchasing_power: Ticks,
}

#[cube]
impl Bid {
    fn load(bids: &Words, table: &BidTable, slot: u32) -> Self {
        let record = RecordView::at(bids, table.record(slot) as usize);
        Bid {
            buyer: record.number(BidRecord::BUYER),
            x: record.number(BidRecord::X),
            y: record.number(BidRecord::Y),
            unit_price: record.number(BidRecord::TERMS + BidTerms::UNIT_PRICE),
            quantity: ticks(
                record.number(BidRecord::TERMS + BidTerms::QUANTITY_LOW),
                record.number(BidRecord::TERMS + BidTerms::QUANTITY_HIGH),
            ),
            purchasing_power: ticks(
                record.number(BidRecord::TERMS + BidTerms::POWER_LOW),
                record.number(BidRecord::TERMS + BidTerms::POWER_HIGH),
            ),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::simulation) enum BidRound {
    Open,
    Continue,
}

#[derive(Clone, Copy)]
pub(in crate::simulation) enum SellerDirectory {
    FarmsAndFirms,
    Firms,
}

impl SellerDirectory {
    pub fn for_market(networks: CommercialNetworks, market: Market, home: Feature) -> Option<Self> {
        match (market, home, networks) {
            (Market::Input(Good::Grain), _, _)
            | (Market::Input(Good::Bread), Feature::Enabled, _) => Some(Self::FarmsAndFirms),
            (Market::Input(good), _, CommercialNetworks::Enabled)
                if !matches!(good, Good::Construction | Good::Housing | Good::Railway) =>
            {
                Some(Self::Firms)
            }
            _ => None,
        }
    }
}

pub(in crate::simulation) struct ProducerBids {
    firms: CubeTensor,
    bids: CubeTensor,
    sellers: CubeTensor,
    offers: CubeTensor,
    count: usize,
}

impl ProducerBids {
    pub(in crate::simulation) fn tensors(&self) -> [&CubeTensor; 3] {
        [&self.firms, &self.bids, &self.sellers]
    }

    pub(in crate::simulation) fn with_tensors(
        &self,
        [firms, bids, sellers]: [CubeTensor; 3],
    ) -> Self {
        Self {
            firms,
            bids,
            sellers,
            offers: self.offers.clone(),
            count: self.count,
        }
    }

    pub fn new(
        device: &Device,
        actors: &ActorRows,
        map_size: u32,
        networks: CommercialNetworks,
        brokers: &market::search::exchange::BrokerDirectory,
    ) -> Self {
        let height = map_size.div_ceil(BID_ROWS);
        let mut firms: Vec<_> = match networks {
            CommercialNetworks::Enabled | CommercialNetworks::Information => {
                brokers.actors.iter().map(|&id| id as usize).collect()
            }
            CommercialNetworks::Disabled | CommercialNetworks::Relationships => {
                actors.firm_indices().collect()
            }
        };
        firms.sort_by_cached_key(|&firm| {
            let position = actors.at(firm).position;
            (position.y / height, position.x, firm)
        });
        let count = firms.len();
        let prefix = BID_COLUMNS * count + BID_BORDER_WORDS;
        let blocks = count.div_ceil(device.workgroup as usize);
        let layout = parallel::ScanHierarchy::new(prefix + count, blocks, device.workgroup, 1);
        let mut bids = vec![0; layout.end];
        let borders = &mut bids[BID_COLUMNS * count..][..BID_BORDERS];
        for &firm in &firms {
            let row = actors.at(firm).position.y / height;
            borders[row as usize + 1] += 1;
        }
        for row in 1..borders.len() {
            borders[row] += borders[row - 1];
        }
        let directory = firms
            .into_iter()
            .map(|firm| firm as u32)
            .collect::<Vec<_>>();
        Self {
            firms: device.record_tensor(&directory),
            bids: device.tensor(&bids),
            sellers: device.empty(actors.len().max(1)),
            offers: device.empty(ScatterGroups::words(actors.len(), 2 * actors.len())),
            count,
        }
    }

    pub fn collect(
        &self,
        gpu: DeviceEconomy<'_>,
        spatial: &CubeTensor,
        control: &CubeTensor,
        parameters: &EconomyParameters,
        round: BidRound,
        sellers: SellerDirectory,
    ) {
        if self.count > 0 {
            let device = gpu.device;
            PublishBids::launch_tiled(
                device,
                Tiling::whole(ITEMS, self.count, device.workgroup),
                |_| PublishInputLaunch {
                    state: gpu.state.buffer_arg(),
                    actors: gpu.actors.buffer_arg(),
                    config: gpu.config.launch(),
                    tables: gpu.config.tables(),
                    spatial: spatial.buffer_arg(),
                    control: control.buffer_arg(),
                    firms: self.firms.buffer_arg(),
                    bids: self.bids.buffer_arg(),
                    inbox: gpu.config.market_table.buffer_arg(),
                    parameters: parameters.launch(),
                    round,
                },
            );
            let totals = BidTotals::new(self.count, device.workgroup);
            match totals {
                BidTotals::Scanned => parallel::scan(
                    device,
                    &self.bids,
                    (BID_COLUMNS + 1) * self.count + BID_BORDER_WORDS,
                    self.count.div_ceil(device.workgroup as usize),
                ),
                BidTotals::Folded => (),
            }
            IndexBids::launch_tiled(
                device,
                Tiling::whole(ITEMS, self.count.max(BID_BORDERS), device.workgroup),
                |_| BidIndexInputLaunch {
                    actors: gpu.actors.buffer_arg(),
                    firms: self.firms.buffer_arg(),
                    bids: self.bids.buffer_arg(),
                    totals,
                },
            );
            let first_seller = match sellers {
                SellerDirectory::FarmsAndFirms => 0,
                SellerDirectory::Firms => gpu.config.first_firm,
            };
            let candidates = (gpu.config.actors - first_seller) as usize;
            let keys = 2 * gpu.config.actors as usize;
            let offers = ScatterGroups::over(
                reserve(device, &self.offers, ScatterGroups::words(candidates, keys)),
                candidates,
                keys,
            );
            let queue = reserve(device, &self.sellers, candidates.max(1));
            let surplus = |limit| {
                SubmitSurplus::launch_tiled(
                    device,
                    Tiling::whole(ITEMS, candidates, device.workgroup),
                    |_| SurplusInputLaunch {
                        state: gpu.state.buffer_arg(),
                        actors: gpu.actors.buffer_arg(),
                        config: gpu.config.launch(),
                        tables: gpu.config.tables(),
                        firms: self.count as u32,
                        first_seller,
                        bids: self.bids.buffer_arg(),
                        offers: offers.buffer.buffer_arg(),
                        control: control.buffer_arg(),
                        sellers: queue.buffer_arg(),
                        limit,
                        parameters: parameters.launch(),
                    },
                )
            };
            let planes = || {
                SubmitSurplusPlanes::launch_tiled(
                    device,
                    Tiling::whole(ITEMS, candidates * SEARCH_PLANE as usize, device.workgroup),
                    |_| PlaneInputLaunch {
                        state: gpu.state.buffer_arg(),
                        actors: gpu.actors.buffer_arg(),
                        config: gpu.config.launch(),
                        tables: gpu.config.tables(),
                        firms: self.count as u32,
                        first_seller,
                        bids: self.bids.buffer_arg(),
                        offers: offers.buffer.buffer_arg(),
                        control: control.buffer_arg(),
                        sellers: queue.buffer_arg(),
                        parameters: parameters.launch(),
                    },
                )
            };
            match SurplusSearch::new(
                gpu.config.commercial_networks,
                device.capabilities.plane_width(),
                sellers,
            ) {
                SurplusSearch::Threads => surplus(u32::MAX),
                SurplusSearch::ThreadsThenPlanes => {
                    surplus(SURPLUS_VISITS);
                    planes();
                }
                SurplusSearch::Planes => {
                    CollectSellers::launch_tiled(
                        device,
                        Tiling::whole(ITEMS, candidates, device.workgroup),
                        |_| SellerInputLaunch {
                            state: gpu.state.buffer_arg(),
                            actors: gpu.actors.buffer_arg(),
                            config: gpu.config.launch(),
                            tables: gpu.config.tables(),
                            firms: self.count as u32,
                            first_seller,
                            bids: self.bids.buffer_arg(),
                            offers: offers.buffer.buffer_arg(),
                            sellers: queue.buffer_arg(),
                            parameters: parameters.launch(),
                        },
                    );
                    planes();
                }
            }
            offers.reduce(
                device,
                Folds {
                    first: Reduction::Minimum,
                    second: Reduction::Minimum,
                },
                ScatterSink::Complement,
                &gpu.config.market_table,
                SinkOffsets {
                    primary: MAILBOX_START as u32,
                    secondary: 0,
                },
            );
        }
    }
}

#[derive(Clone, Copy)]
enum SurplusSearch {
    Threads,
    ThreadsThenPlanes,
    Planes,
}

impl SurplusSearch {
    fn new(networks: CommercialNetworks, width: PlaneWidth, sellers: SellerDirectory) -> Self {
        match (networks, width, sellers) {
            (CommercialNetworks::Enabled, PlaneWidth::Fixed(32), SellerDirectory::Firms) => {
                Self::Planes
            }
            (
                CommercialNetworks::Enabled,
                PlaneWidth::Fixed(32),
                SellerDirectory::FarmsAndFirms,
            ) => Self::ThreadsThenPlanes,
            _ => Self::Threads,
        }
    }
}

#[derive(CubeType, Clone, Copy)]
struct BidTable {
    firms: u32,
}

#[cube]
impl BidTable {
    fn new(firms: u32) -> BidTable {
        BidTable { firms }
    }

    fn terms(&self, slot: u32) -> u32 {
        comptime!(BID_FIELDS as u32) * slot
    }

    fn record(&self, slot: u32) -> u32 {
        comptime!(BID_FIELDS as u32) * self.firms + slot * comptime!(BID_WORDS as u32)
    }

    fn x(&self, bids: &Words, slot: u32) -> u32 {
        bids.get(self.record(slot) + comptime!(BidRecord::X as u32))
    }

    fn row_border(&self, row: u32) -> u32 {
        comptime!(BID_COLUMNS as u32) * self.firms + row
    }

    fn bid_border(&self, row: u32) -> u32 {
        comptime!(BID_COLUMNS as u32) * self.firms + comptime!(BID_BORDERS as u32) + row
    }

    fn bid_count(&self) -> u32 {
        comptime!(BID_COLUMNS as u32) * self.firms + comptime!((BID_BORDER_WORDS - 1) as u32)
    }

    fn prefix(&self) -> u32 {
        comptime!(BID_COLUMNS as u32) * self.firms + comptime!(BID_BORDER_WORDS as u32)
    }

    fn block_total(&self, block: u32) -> u32 {
        self.prefix() + self.firms + block
    }

    fn bids_before(&self, bids: &Words, preceding: &BidBlocks, end: u32, members: &Members) -> u32 {
        let mut total = 0u32;
        if end > 0 {
            let slot = end - 1;
            total = bids.get(self.prefix() + slot);
            let block = slot / members.width;
            if block > 0 {
                total += preceding.through(bids, self, block - 1);
            }
        }
        total
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum BidTotals {
    Scanned,
    Folded,
}

impl BidTotals {
    fn new(firms: usize, workgroup: u32) -> Self {
        match firms.div_ceil(workgroup as usize) <= workgroup as usize {
            true => Self::Folded,
            false => Self::Scanned,
        }
    }
}

#[derive(CubeType)]
struct BidBlocks {
    scanned: Shared<[u32]>,
    #[cube(comptime)]
    totals: BidTotals,
}

#[cube]
impl BidBlocks {
    fn new(
        bids: &Words,
        table: &BidTable,
        #[comptime] totals: BidTotals,
        members: &Members,
    ) -> BidBlocks {
        let mut scanned = Shared::<[u32]>::new_slice(comptime!(
            crate::simulation::gpu::device::MAX_WORKGROUP_SIZE as usize
        ));
        if comptime!(totals == BidTotals::Folded) {
            let blocks = ceildiv(table.firms, members.width);
            let total = select(
                members.unit < blocks,
                bids.get(table.block_total(min(members.unit, max(blocks, 1) - 1))),
                0u32,
            );
            scanned[members.unit as usize] = parallel::prefix_sum::<u32>(total, members).inclusive;
            sync_cube();
        }
        BidBlocks { scanned, totals }
    }

    fn through(&self, bids: &Words, table: &BidTable, block: u32) -> u32 {
        match comptime!(self.totals) {
            BidTotals::Scanned => bids.get(table.block_total(block)),
            BidTotals::Folded => self.scanned[block as usize],
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct PublishInput {
    state: Box<[u32]>,
    actors: Box<[u32]>,
    config: EconomySettings,
    tables: MarketTables,
    spatial: Box<[u32]>,
    control: Box<[u32]>,
    firms: Box<[u32]>,
    bids: Box<[u32]>,
    inbox: Box<[u32]>,
    parameters: EconomyParameters,
    #[cube(comptime)]
    round: BidRound,
}

#[derive(CubeType)]
struct PublishTiles {
    state: Words,
    actors: ActorTable,
    config: EconomyConfig,
    tables: MarketTables,
    spatial: Words,
    control: Box<[u32]>,
    firms: Words,
    bids: Words,
    inbox: Words,
    parameters: EconomyParameters,
    #[cube(comptime)]
    round: BidRound,
}

#[cube]
impl PublishTiles {
    fn of(input: PublishInput) -> PublishTiles {
        PublishTiles {
            state: Words::buffer(&input.state),
            actors: ActorTable::buffer(&input.actors),
            config: EconomyConfig::of(input.config),
            tables: input.tables,
            spatial: Words::buffer(&input.spatial),
            control: input.control,
            firms: Words::buffer(&input.firms),
            bids: Words::buffer(&input.bids),
            inbox: Words::buffer(&input.inbox),
            parameters: input.parameters,
            round: comptime!(input.round),
        }
    }
}

struct PublishBids;

#[cube]
impl Kernel for PublishBids {
    type Input = PublishInput;

    fn execute(input: PublishInput, space: &Partitioning) {
        let mut input = PublishTiles::of(input);
        input.parameters.refresh(&mut input.config);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let config = &input.config;
                let tables = &input.tables;
                let parameters = &input.parameters;
                let control = &mut input.control;
                let firms = &input.firms;
                let table = BidTable::new(firms.len());
                let slot = members.item;
                let mut active = 0u32;
                if slot < firms.len() {
                    let firm = firms.get(slot);
                    let mut economy = EconomyView::new(&input.state, &input.actors, config);
                    let mut budget = zero();
                    let mut quantity = zero();
                    let mut unit_price = max_word();
                    let open = comptime!(input.round == BidRound::Open)
                        || control[flags::PREPARATION_ACTORS_WORD] > 0;
                    if open
                        && pricing::distributor(&economy.ledger, firm)
                        && economy
                            .ledger
                            .code::<EnterpriseState>(firm)
                            .is(EnterpriseState::Operating)
                    {
                        let order = PurchaseRequest::new(
                            tables,
                            &mut economy,
                            &input.spatial,
                            control,
                            parameters,
                            firm,
                            comptime!(QuoteSource::FromLedger),
                        );
                        if order.search {
                            budget = order.purchasing_power;
                            quantity = order.wanted;
                            if comptime!(matches!(
                                config.commercial_networks,
                                CommercialNetworks::Enabled
                            )) {
                                let price =
                                    pricing::posted_price(&economy, firm, parameters.traded_good());
                                unit_price = select(
                                    price > 0,
                                    price,
                                    tables.opening_price(parameters.traded_good() - 1),
                                );
                            } else {
                                budget = minimum(budget, ticks(u32::MAX, 0));
                            }
                        }
                    }
                    active = u32::cast_from(!equal(budget, zero()));
                    if active > 0 {
                        let record = table.terms(slot);
                        input
                            .bids
                            .set(record + comptime!(BidTerms::UNIT_PRICE as u32), unit_price);
                        input.bids.set(
                            record + comptime!(BidTerms::QUANTITY_LOW as u32),
                            quantity.extract(LOW_WORD),
                        );
                        input.bids.set(
                            record + comptime!(BidTerms::QUANTITY_HIGH as u32),
                            quantity.extract(HIGH_WORD),
                        );
                        input.bids.set(
                            record + comptime!(BidTerms::POWER_LOW as u32),
                            budget.extract(LOW_WORD),
                        );
                        input.bids.set(
                            record + comptime!(BidTerms::POWER_HIGH as u32),
                            budget.extract(HIGH_WORD),
                        );
                    }
                    let mailbox = comptime!(MAILBOX_START as u32) + firm;
                    input.inbox.set(mailbox, 0);
                    input.inbox.set(mailbox + config.actors, 0);
                }
                let prefix = table.prefix();
                let rank = parallel::scan_prefix(active, comptime!(parameters.scan), &members);
                if slot < firms.len() {
                    input.bids.set(prefix + slot, rank.inclusive);
                }
                if members.unit == 0 && members.group < ceildiv(firms.len(), members.width) {
                    input.bids.set(table.block_total(members.group), rank.total);
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct BidIndexInput {
    actors: Box<[u32]>,
    firms: Box<[u32]>,
    bids: Box<[u32]>,
    #[cube(comptime)]
    totals: BidTotals,
}

#[derive(CubeType)]
struct BidIndexTiles {
    actors: ActorTable,
    firms: Words,
    bids: Words,
    #[cube(comptime)]
    totals: BidTotals,
}

#[cube]
impl BidIndexTiles {
    fn of(input: BidIndexInput) -> BidIndexTiles {
        BidIndexTiles {
            actors: ActorTable::buffer(&input.actors),
            firms: Words::buffer(&input.firms),
            bids: Words::buffer(&input.bids),
            totals: comptime!(input.totals),
        }
    }
}

struct IndexBids;

#[cube]
impl Kernel for IndexBids {
    type Input = BidIndexInput;

    fn execute(input: BidIndexInput, space: &Partitioning) {
        let mut input = BidIndexTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let firms = &input.firms;
                let count = firms.len() as u32;
                let table = BidTable::new(count);
                let preceding =
                    BidBlocks::new(&input.bids, &table, comptime!(input.totals), &members);
                let slot = members.item;
                let prefix = table.prefix();
                if slot < comptime!(BID_BORDERS as u32) {
                    let end = input.bids.get(table.row_border(slot));
                    input.bids.set(
                        table.bid_border(slot),
                        table.bids_before(&input.bids, &preceding, end, &members),
                    );
                }
                if slot < count {
                    let end = input.bids.get(prefix + slot);
                    let start = select(
                        members.unit > 0,
                        input.bids.get(prefix + max(slot, 1) - 1),
                        0,
                    );
                    if end > start {
                        let start =
                            table.bids_before(&input.bids, &preceding, slot + 1, &members) - 1;
                        let buyers = input.actors.clone();
                        let buyer = firms.get(slot);
                        let record = table.record(start);
                        input
                            .bids
                            .set(record + comptime!(BidRecord::BUYER as u32), buyer);
                        input
                            .bids
                            .set(record + comptime!(BidRecord::X as u32), buyers.x(buyer));
                        input
                            .bids
                            .set(record + comptime!(BidRecord::Y as u32), buyers.y(buyer));
                        let terms = table.terms(slot);
                        #[unroll]
                        for word in 0..comptime!(BID_FIELDS as u32) {
                            input.bids.set(
                                record + comptime!(BidRecord::TERMS as u32) + word,
                                input.bids.get(terms + word),
                            );
                        }
                    }
                }
            }
        }
    }
}

#[derive(CubeType)]
struct Ask {
    seller: u32,
    x: u32,
    y: u32,
    price: u32,
    stock: Ticks,
    rotation: u32,
}

#[derive(CubeType)]
struct DistributorSearch {
    distance: u32,
    priority: u32,
    buyer: u32,
    sold: Ticks,
    visits: u32,
}

#[derive(CubeType)]
struct BidRow {
    first: u32,
    past: u32,
}

#[cube]
impl BidRow {
    fn at(bids: &Words, table: &BidTable, row: u32) -> BidRow {
        let border = table.bid_border(row);
        BidRow {
            first: bids.get(border),
            past: bids.get(border + 1),
        }
    }
}

#[derive(CubeType)]
struct BidChoice {
    buyer: u32,
    exhausted: bool,
}

#[cube]
impl DistributorSearch {
    fn new(config: &EconomyConfig) -> DistributorSearch {
        DistributorSearch {
            distance: config.search_radius,
            priority: u32::MAX,
            buyer: NO_ACTOR,
            sold: zero(),
            visits: 0u32,
        }
    }

    fn radius(&self, config: &EconomyConfig, stock: Ticks) -> u32 {
        if comptime!(matches!(
            config.commercial_networks,
            CommercialNetworks::Enabled
        )) {
            select(equal(self.sold, stock), self.distance, config.search_radius)
        } else {
            self.distance
        }
    }

    fn visit(
        &mut self,
        tables: &MarketTables,
        economy: &EconomyView<'_>,
        table: &BidTable,
        bids: &Words,
        index: u32,
        offer: &Ask,
    ) -> bool {
        self.visits += 1;
        let bid = Bid::load(bids, table, index);
        let config = economy.ledger.config;
        let radius = self.radius(config, offer.stock);
        let dx = max(offer.x, bid.x) - min(offer.x, bid.x);
        let within = dx <= radius;
        let distance = dx + max(offer.y, bid.y) - min(offer.y, bid.y);
        let priority = bid.buyer ^ offer.rotation ^ offer.seller;
        let nearer =
            distance < self.distance || (distance == self.distance && priority < self.priority);
        match comptime!(config.commercial_networks) {
            CommercialNetworks::Enabled => {
                let offered = minimum(bid.quantity, offer.stock);
                let improves = lt(self.sold, offered) || (equal(self.sold, offered) && nearer);
                if improves
                    && distance <= radius
                    && bid.buyer != offer.seller
                    && offer.price > 0
                    && offer.price <= bid.unit_price
                {
                    let freight = tables.price_table
                        [comptime!(crate::domain::wholesale::TRIP_FARES) + distance as usize];
                    let road_price = offer.price + freight;
                    let cost = times(offered, road_price);
                    let mut sold = offered;
                    if !cost.faults.is_empty() || lt(bid.purchasing_power, cost.value) {
                        sold = minimum(sold, divide(bid.purchasing_power, max(road_price, 1)));
                    }
                    if !equal(sold, zero())
                        && (lt(self.sold, sold) || (equal(self.sold, sold) && nearer))
                    {
                        let mut price = road_price;
                        if price > bid.unit_price && config.railway.has_routes() {
                            let route = railway::DeliveryRequest::new(
                                economy,
                                bid.buyer,
                                offer.seller,
                                distance,
                            )
                            .quote(config);
                            price = offer.price
                                + select(
                                    route.carrier < config.railway.company_count,
                                    route.fee,
                                    freight,
                                );
                        }
                        if price <= bid.unit_price {
                            self.buyer = bid.buyer;
                            self.distance = distance;
                            self.priority = priority;
                            self.sold = sold;
                        }
                    }
                }
            }
            _ => {
                if nearer {
                    let delivered = offer.price + cartage::trip_rate(config, distance);
                    if !lt(bid.purchasing_power, ticks(delivered, 0)) {
                        self.buyer = bid.buyer;
                        self.distance = distance;
                        self.priority = priority;
                    }
                }
            }
        }
        within
    }
}

#[cube]
impl Ask {
    fn for_seller(
        tables: &MarketTables,
        economy: &EconomyView<'_>,
        seller: u32,
        good: u32,
        rotation: u32,
    ) -> Ask {
        let terms = household_production::TradeFields::new(
            &economy.actors,
            economy.ledger.config,
            seller,
            good,
        );
        let price = economy.ledger.number_at(terms.price, seller);
        Ask {
            seller,
            x: economy.actors.x(seller),
            y: economy.actors.y(seller),
            price,
            stock: positive(
                economy.ledger.value_at(terms.stock, seller),
                household_production::reserve(tables, economy, seller, good),
            ),
            rotation,
        }
    }

    fn notify(
        &self,
        economy: &mut EconomyView<'_>,
        control: &mut [u32],
        offers: &mut Words,
        parameters: &EconomyParameters,
        surplus: &SurplusOffer,
        good: u32,
        offer: &SellerOffer,
    ) {
        let config = economy.ledger.config;
        let mut urgent = false;
        if surplus.household && good == good_word(Good::Grain) {
            let meals = times32(
                economy.ledger.number(Field::NutritionNeed, self.seller),
                food::HouseholdRation::shopping_days(config) + 1,
            );
            let farm = household_production::HouseholdFarm::new(
                &mut economy.ledger,
                self.seller,
                parameters.day,
            );
            urgent = !equal(farm.grain_to_fund_meals(control, meals), zero());
        }
        ScatterSlots::new(0u32, offer.candidates).store(
            offers,
            offer.item,
            offer.buyer + u32::cast_from(urgent) * config.actors,
            self.seller ^ self.rotation,
            0u32,
        );
    }

    fn visit_row(
        &self,
        tables: &MarketTables,
        search: &mut DistributorSearch,
        economy: &EconomyView<'_>,
        table: &BidTable,
        bids: &Words,
        row: u32,
        limit: u32,
    ) {
        let x = self.x;
        let span = BidRow::at(bids, table, row);
        let first = span.first;
        let past = span.past;
        let mut left = first;
        let mut right = past;
        while left < right {
            let mid = left + (right - left) / 2;
            if table.x(bids, mid) < x {
                left = mid + 1;
            } else {
                right = mid;
            }
        }
        let mut visit_left = left > first;
        let mut visit_right = right < past;
        while (visit_left || visit_right) && search.visits < limit {
            if visit_left {
                left -= 1;
                visit_left = search.visit(tables, economy, table, bids, left, self) && left > first;
            }
            if visit_right {
                let within = search.visit(tables, economy, table, bids, right, self);
                right += 1;
                visit_right = within && right < past;
            }
        }
    }

    fn scan_row_plane(
        &self,
        tables: &MarketTables,
        search: &mut DistributorSearch,
        economy: &EconomyView<'_>,
        table: &BidTable,
        bids: &Words,
        row: u32,
        radius: &mut u32,
    ) {
        let config = economy.ledger.config;
        let span = BidRow::at(bids, table, row);
        let first = span.first;
        let past = span.past;
        let mut low = first;
        let mut high = past;
        while low < high {
            let mid = low + (high - low) / 2;
            if table.x(bids, mid) < self.x {
                low = mid + 1;
            } else {
                high = mid;
            }
        }
        let lane = UNIT_POS_PLANE;
        let left_side = lane < BID_HALF_PLANE;
        let step = lane % BID_HALF_PLANE;
        let mut left = low;
        let mut right = low;
        let mut left_open = left > first;
        let mut right_open = right < past;
        while left_open || right_open {
            let valid = select(
                left_side,
                left_open && left >= first + step + 1,
                right_open && right + step < past,
            );
            let index = select(left_side, left - min(left, step + 1), right + step);
            let mut near = false;
            if valid {
                let x = table.x(bids, index);
                near = max(x, self.x) - min(x, self.x) <= *radius;
                if near {
                    search.visit(tables, economy, table, bids, index, self);
                }
            }
            let last = step == BID_HALF_PLANE - 1;
            left_open = plane_any(left_side && last && near);
            right_open = plane_any(!left_side && last && near);
            *radius = plane_min(search.radius(config, self.stock));
            left -= select(left_open, BID_HALF_PLANE, 0u32);
            right += select(right_open, BID_HALF_PLANE, 0u32);
        }
    }

    fn best_bid_plane(
        &self,
        tables: &MarketTables,
        economy: &EconomyView<'_>,
        table: &BidTable,
        bids: &Words,
        count: u32,
    ) -> u32 {
        let config = economy.ledger.config;
        let mut search = DistributorSearch::new(config);
        if count <= 16 {
            if UNIT_POS_PLANE < count {
                search.visit(tables, economy, table, bids, UNIT_POS_PLANE, self);
            }
        } else {
            let height = ceildiv(config.map_size, comptime!(BID_ROWS));
            let row = self.y / height;
            let offset = self.y - row * height;
            let last = (config.map_size - 1) / height;
            let mut radius = config.search_radius;
            self.scan_row_plane(tables, &mut search, economy, table, bids, row, &mut radius);
            let mut lower = row;
            let mut upper = row;
            let mut below = offset + 1;
            let mut above = height - offset;
            while (lower > 0 && below <= radius) || (upper < last && above <= radius) {
                if lower > 0 && below <= radius {
                    lower -= 1;
                    below += height;
                    self.scan_row_plane(
                        tables,
                        &mut search,
                        economy,
                        table,
                        bids,
                        lower,
                        &mut radius,
                    );
                }
                if upper < last && above <= radius {
                    upper += 1;
                    above += height;
                    self.scan_row_plane(
                        tables,
                        &mut search,
                        economy,
                        table,
                        bids,
                        upper,
                        &mut radius,
                    );
                }
            }
        }
        let high = search.sold.extract(HIGH_WORD);
        let low = search.sold.extract(LOW_WORD);
        let best_high = plane_max(high);
        let best_low = plane_max(select(high == best_high, low, 0u32));
        let top = high == best_high && low == best_low;
        let distance = plane_min(select(top, search.distance, u32::MAX));
        let near = top && search.distance == distance;
        let priority = plane_min(select(near, search.priority, u32::MAX));
        plane_min(select(
            near && search.priority == priority,
            search.buyer,
            NO_ACTOR,
        ))
    }

    fn best_bid(
        &self,
        tables: &MarketTables,
        economy: &EconomyView<'_>,
        table: &BidTable,
        bids: &Words,
        count: u32,
        limit: u32,
    ) -> BidChoice {
        let config = economy.ledger.config;
        let mut search = DistributorSearch::new(config);
        if count <= 16 {
            for slot in 0..count {
                search.visit(tables, economy, table, bids, slot, self);
            }
        } else {
            let y = self.y;
            let height = ceildiv(config.map_size, comptime!(BID_ROWS));
            let row = y / height;
            let offset = y - row * height;
            let mut lower = row;
            let mut upper = row;
            let mut below = offset + 1;
            let mut above = height - offset;
            self.visit_row(tables, &mut search, economy, table, bids, row, limit);
            let last = (config.map_size - 1) / height;
            let mut radius = search.radius(config, self.stock);
            while ((lower > 0 && below <= radius) || (upper < last && above <= radius))
                && search.visits < limit
            {
                if lower > 0 && below <= radius {
                    lower -= 1;
                    below += height;
                    self.visit_row(tables, &mut search, economy, table, bids, lower, limit);
                }
                if upper < last && above <= radius {
                    upper += 1;
                    above += height;
                    self.visit_row(tables, &mut search, economy, table, bids, upper, limit);
                }
                radius = search.radius(config, self.stock);
            }
        }
        BidChoice {
            buyer: search.buyer,
            exhausted: search.visits >= limit,
        }
    }
}

#[derive(CubeType, Clone, Copy)]
struct SellerOffer {
    item: u32,
    buyer: u32,
    candidates: u32,
}

#[derive(CubeType, CubeLaunch)]
struct SurplusInput {
    state: Box<[u32]>,
    actors: Box<[u32]>,
    config: EconomySettings,
    tables: MarketTables,
    firms: u32,
    first_seller: u32,
    bids: Box<[u32]>,
    offers: Box<[u32]>,
    control: Box<[u32]>,
    sellers: Box<[u32]>,
    limit: u32,
    parameters: EconomyParameters,
}

#[derive(CubeType)]
struct SurplusTiles {
    state: Words,
    actors: ActorTable,
    config: EconomyConfig,
    tables: MarketTables,
    firms: u32,
    first_seller: u32,
    bids: Words,
    offers: Words,
    control: Box<[u32]>,
    sellers: Words,
    limit: u32,
    parameters: EconomyParameters,
}

#[cube]
impl SurplusTiles {
    fn of(input: SurplusInput) -> SurplusTiles {
        SurplusTiles {
            state: Words::buffer(&input.state),
            actors: ActorTable::buffer(&input.actors),
            config: EconomyConfig::of(input.config),
            tables: input.tables,
            firms: input.firms,
            first_seller: input.first_seller,
            bids: Words::buffer(&input.bids),
            offers: Words::buffer(&input.offers),
            control: input.control,
            sellers: Words::buffer(&input.sellers),
            limit: input.limit,
            parameters: input.parameters,
        }
    }
}

struct SubmitSurplus;

#[cube]
impl Kernel for SubmitSurplus {
    type Input = SurplusInput;

    fn execute(input: SurplusInput, space: &Partitioning) {
        let mut input = SurplusTiles::of(input);
        input.parameters.refresh(&mut input.config);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let config = &input.config;
                let tables = &input.tables;
                let parameters = &input.parameters;
                let bids = &input.bids;
                let table = BidTable::new(input.firms);
                let seller = input.first_seller + members.item;
                let count = bids.get(table.bid_count());
                let candidates = config.actors - input.first_seller;
                if seller < config.actors {
                    ScatterSlots::new(0u32, candidates).clear(&mut input.offers, members.item);
                    input.sellers.set(members.item, 0u32);
                }
                if seller < config.actors && count > 0 {
                    let mut economy = EconomyView::new(&input.state, &input.actors, config);
                    let surplus = surplus_offer(tables, &economy, parameters, seller);
                    if surplus.eligible {
                        let good = parameters.traded_good();
                        let offer = Ask::for_seller(
                            tables,
                            &economy,
                            seller,
                            good,
                            parameters.settlement_rotation,
                        );
                        let choice =
                            offer.best_bid(tables, &economy, &table, bids, count, input.limit);
                        let buyer = choice.buyer;
                        if choice.exhausted {
                            input.sellers.set(members.item, 1u32);
                        } else if buyer != NO_ACTOR && offer.price > 0 {
                            offer.notify(
                                &mut economy,
                                &mut input.control,
                                &mut input.offers,
                                parameters,
                                &surplus,
                                good,
                                &SellerOffer {
                                    item: members.item,
                                    buyer,
                                    candidates,
                                },
                            );
                        }
                    }
                }
            }
        }
    }
}

#[cube]
fn surplus_offer(
    tables: &MarketTables,
    economy: &EconomyView<'_>,
    parameters: &EconomyParameters,
    seller: u32,
) -> SurplusOffer {
    let config = economy.ledger.config;
    let output = economy.actors.kind(seller).bits();
    let good = parameters.traded_good();
    let household = output == 0 && economy.ledger.number(Field::LandPlots, seller) > 0;
    let producer = (good == good_word(Good::Grain)
        || comptime!(matches!(
            config.commercial_networks,
            CommercialNetworks::Enabled
        )))
        && output == good
        && !pricing::merchant(&economy.ledger, seller);
    SurplusOffer {
        household,
        eligible: (household || producer)
            && household_production::offers(tables, economy, seller, good),
    }
}

#[derive(CubeType)]
struct SurplusOffer {
    household: bool,
    eligible: bool,
}

#[derive(CubeType, CubeLaunch)]
struct SellerInput {
    state: Box<[u32]>,
    actors: Box<[u32]>,
    config: EconomySettings,
    tables: MarketTables,
    firms: u32,
    first_seller: u32,
    bids: Box<[u32]>,
    offers: Box<[u32]>,
    sellers: Box<[u32]>,
    parameters: EconomyParameters,
}

#[derive(CubeType)]
struct SellerTiles {
    state: Words,
    actors: ActorTable,
    config: EconomyConfig,
    tables: MarketTables,
    firms: u32,
    first_seller: u32,
    bids: Words,
    offers: Words,
    sellers: Words,
    parameters: EconomyParameters,
}

#[cube]
impl SellerTiles {
    fn of(input: SellerInput) -> SellerTiles {
        SellerTiles {
            state: Words::buffer(&input.state),
            actors: ActorTable::buffer(&input.actors),
            config: EconomyConfig::of(input.config),
            tables: input.tables,
            firms: input.firms,
            first_seller: input.first_seller,
            bids: Words::buffer(&input.bids),
            offers: Words::buffer(&input.offers),
            sellers: Words::buffer(&input.sellers),
            parameters: input.parameters,
        }
    }
}

struct CollectSellers;

#[cube]
impl Kernel for CollectSellers {
    type Input = SellerInput;

    fn execute(input: SellerInput, space: &Partitioning) {
        let mut input = SellerTiles::of(input);
        input.parameters.refresh(&mut input.config);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let config = &input.config;
                let tables = &input.tables;
                let parameters = &input.parameters;
                let table = BidTable::new(input.firms);
                let seller = input.first_seller + members.item;
                let count = input.bids.get(table.bid_count());
                if seller < config.actors {
                    ScatterSlots::new(0u32, config.actors - input.first_seller)
                        .clear(&mut input.offers, members.item);
                    input.sellers.set(members.item, 0u32);
                }
                if seller < config.actors && count > 0 {
                    let economy = EconomyView::new(&input.state, &input.actors, config);
                    if surplus_offer(tables, &economy, parameters, seller).eligible {
                        input.sellers.set(members.item, 1u32);
                    }
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct PlaneInput {
    state: Box<[u32]>,
    actors: Box<[u32]>,
    config: EconomySettings,
    tables: MarketTables,
    firms: u32,
    first_seller: u32,
    bids: Box<[u32]>,
    offers: Box<[u32]>,
    control: Box<[u32]>,
    sellers: Box<[u32]>,
    parameters: EconomyParameters,
}

#[derive(CubeType)]
struct PlaneTiles {
    state: Words,
    actors: ActorTable,
    config: EconomyConfig,
    tables: MarketTables,
    firms: u32,
    first_seller: u32,
    bids: Words,
    offers: Words,
    control: Box<[u32]>,
    sellers: Words,
    parameters: EconomyParameters,
}

#[cube]
impl PlaneTiles {
    fn of(input: PlaneInput) -> PlaneTiles {
        PlaneTiles {
            state: Words::buffer(&input.state),
            actors: ActorTable::buffer(&input.actors),
            config: EconomyConfig::of(input.config),
            tables: input.tables,
            firms: input.firms,
            first_seller: input.first_seller,
            bids: Words::buffer(&input.bids),
            offers: Words::buffer(&input.offers),
            control: input.control,
            sellers: Words::buffer(&input.sellers),
            parameters: input.parameters,
        }
    }
}

struct SubmitSurplusPlanes;

#[cube]
impl Kernel for SubmitSurplusPlanes {
    type Input = PlaneInput;

    fn execute(input: PlaneInput, space: &Partitioning) {
        let mut input = PlaneTiles::of(input);
        input.parameters.refresh(&mut input.config);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let config = &input.config;
                let tables = &input.tables;
                let parameters = &input.parameters;
                let bids = &input.bids;
                let table = BidTable::new(input.firms);
                let item = members.item / comptime!(SEARCH_PLANE);
                let candidates = config.actors - input.first_seller;
                let count = bids.get(table.bid_count());
                if item < candidates && input.sellers.get(min(item, candidates - 1)) != 0 {
                    let seller = input.first_seller + item;
                    let mut economy = EconomyView::new(&input.state, &input.actors, config);
                    let good = parameters.traded_good();
                    let offer = Ask::for_seller(
                        tables,
                        &economy,
                        seller,
                        good,
                        parameters.settlement_rotation,
                    );
                    let buyer = offer.best_bid_plane(tables, &economy, &table, bids, count);
                    if buyer != NO_ACTOR && offer.price > 0 && UNIT_POS_PLANE == 0 {
                        let surplus = surplus_offer(tables, &economy, parameters, seller);
                        offer.notify(
                            &mut economy,
                            &mut input.control,
                            &mut input.offers,
                            parameters,
                            &surplus,
                            good,
                            &SellerOffer {
                                item,
                                buyer,
                                candidates,
                            },
                        );
                    }
                }
            }
        }
    }
}

fn reserve(device: &Device, tensor: &CubeTensor, words: usize) -> CubeTensor {
    match tensor.meta.num_elements() >= words {
        true => tensor.clone(),
        false => device.empty(words),
    }
}

#[cube]
pub(in crate::simulation::economy) fn sender(
    config: &EconomyConfig,
    buyer: u32,
    rotation: u32,
) -> u32 {
    let mailbox = comptime!(MAILBOX_START as u32) + buyer;
    let urgent = config.market_table.get(mailbox + config.actors);
    let offer = select(urgent > 0, urgent, config.market_table.get(mailbox));
    select(offer == 0, NO_ACTOR, (u32::MAX - offer) ^ rotation)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::{
        Experiment, FirmSeed, HouseholdSeed, PerGood, Population, Position, Scenario, Technique,
        enterprise::MerchantSite,
    };
    use crate::simulation::Simulation;
    use anyhow::Result;

    #[derive(CubeType, CubeLaunch)]
    struct DistributorInput {
        state: Box<[u32]>,
        actors: Box<[u32]>,
        config: EconomySettings,
        tables: MarketTables,
        bids: Box<[u32]>,
        firms: u32,
        stocks: Box<[u32]>,
        buyers: Box<[u32]>,
    }

    #[derive(CubeType)]
    struct DistributorTiles {
        state: Words,
        actors: ActorTable,
        config: EconomyConfig,
        tables: MarketTables,
        bids: Words,
        firms: u32,
        stocks: Words,
        buyers: Words,
    }

    #[cube]
    impl DistributorTiles {
        fn of(input: DistributorInput) -> DistributorTiles {
            DistributorTiles {
                state: Words::buffer(&input.state),
                actors: ActorTable::buffer(&input.actors),
                config: EconomyConfig::of(input.config),
                tables: input.tables,
                bids: Words::buffer(&input.bids),
                firms: input.firms,
                stocks: Words::buffer(&input.stocks),
                buyers: Words::buffer(&input.buyers),
            }
        }
    }

    struct ChooseDistributor;

    #[cube]
    impl Kernel for ChooseDistributor {
        type Input = DistributorInput;

        fn execute(input: DistributorInput, space: &Partitioning) {
            let mut input = DistributorTiles::of(input);
            for group in space {
                for unit in &group {
                    let members = Members::of(space, &unit);
                    let slot = members.item;
                    if slot < input.stocks.len() {
                        let economy = EconomyView::new(&input.state, &input.actors, &input.config);
                        let ask = Ask {
                            seller: 0u32,
                            x: 100u32,
                            y: 31u32,
                            price: 1u32,
                            stock: ticks(input.stocks.get(slot), 0),
                            rotation: 0u32,
                        };
                        let table = BidTable::new(input.firms);
                        input.buyers.set(
                            slot,
                            ask.best_bid(
                                &input.tables,
                                &economy,
                                &table,
                                &input.bids,
                                input.firms,
                                u32::MAX,
                            )
                            .buyer,
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn partial_bids_keep_distant_buyers_and_full_bids_preserve_distance_ties_on_gpu() -> Result<()>
    {
        let mut config = Scenario::baseline(100, 42, Experiment::Baseline)?
            .config()
            .clone();
        config.commercial_networks = CommercialNetworks::Enabled;
        config.map_size = 1024;
        config.search_radius = 100;
        let device = crate::simulation::tests::device(64)?;
        let simulation = Simulation::new(Scenario::new(config)?, device.clone())?;
        let mut orders = vec![
            (7u32, 100u32, 30u32, 1u32),
            (6, 103, 31, 4),
            (2, 100, 34, 4),
            (1, 100, 66, 8),
        ];
        orders.extend((8..22).map(|id| (id, 190 + id, 31, 0)));
        orders.sort_by_key(|&(_, x, y, _)| (y / 32, x));
        let firms = orders.len();
        let mut bids = vec![0; BID_COLUMNS * firms + BID_BORDER_WORDS];
        let borders = BID_COLUMNS * firms + BID_BORDERS;
        for (slot, (buyer, x, y, quantity)) in orders.into_iter().enumerate() {
            let at = BID_FIELDS * firms + slot * BID_WORDS;
            bids[at..at + BID_WORDS]
                .copy_from_slice(&[buyer, x, y, 10_000, quantity, 0, 100_000, 0]);
            bids[borders + (y / 32) as usize + 1] += 1;
        }
        for row in 1..BID_BORDERS {
            bids[borders + row] += bids[borders + row - 1];
        }
        let stocks = device.tensor(&[1, 4, 5, 9]);
        let buyers = device.empty(4);
        ChooseDistributor::launch_tiled(&device, Tiling::whole(ITEMS, 4, device.workgroup), |_| {
            DistributorInputLaunch {
                state: simulation.economy.state.buffer_arg(),
                actors: simulation.economy.actors.buffer_arg(),
                config: simulation.economy.config.launch(),
                tables: simulation.economy.config.tables(),
                bids: (device.tensor(&bids)).buffer_arg(),
                firms: firms as u32,
                stocks: stocks.buffer_arg(),
                buyers: buyers.buffer_arg(),
            }
        });
        assert_eq!(device.read(&buyers)?, [7, 2, 1, 1]);
        Ok(())
    }

    #[test]
    fn producer_bid_compaction_preserves_the_first_wholesalers_terms_on_gpu() -> Result<()> {
        let mut config = Scenario::baseline(1, 42, Experiment::Baseline)?
            .config()
            .clone();
        config.commercial_networks = CommercialNetworks::Enabled;
        let device = crate::simulation::tests::device(64)?;
        config.firms = device.workgroup + 1;
        let site = Position { x: 500, y: 500 };
        let technique = Technique::new(60, 1, 10)?;
        let quote = 137;
        config.population = Some(Population {
            households: vec![HouseholdSeed {
                identity: 1,
                position: site,
                cash: 1000,
                inventories: PerGood::default(),
                fatigue: 0,
            }],
            firms: (2..2 + u64::from(config.firms))
                .map(|identity| {
                    let mut inventories = PerGood::default();
                    inventories[Good::Tools] = 100 * u64::from(identity == 3);
                    FirmSeed {
                        identity,
                        position: site,
                        owner: 1,
                        good: Good::Tools,
                        cash: 1_000_000,
                        inventories,
                        capacity: 1,
                        technique,
                        wage: 1,
                        price: if identity == 2 { quote } else { 80 },
                    }
                })
                .collect(),
        });
        config.distributors = vec![MerchantSite {
            firm: 2,
            good: Good::Tools,
            handling_minutes: 60,
            units_per_shift: 1,
            reserve_days: 3,
            margin_per_mille: crate::domain::PerMille::literal(100),
        }];
        let scenario = Scenario::new(config)?;
        let buyer = scenario.index_of(2).expect("seeded distributor");
        let seller = scenario.index_of(3).expect("seeded producer");
        let simulation = Simulation::new(scenario, device.clone())?;
        let count = simulation.scenario.actors();
        let parameters = simulation.first_round_parameters(
            Phase::ProvisionPurchase,
            Market::Input(Good::Tools),
            count,
        )?;
        let orders = &simulation.economy.config.producer_bids;
        orders.collect(
            simulation.gpu(),
            &simulation.economy.spatial,
            &simulation.economy.control,
            &parameters,
            BidRound::Open,
            SellerDirectory::Firms,
        );
        let bid = device.read_range(&orders.bids, BID_FIELDS * orders.count, BID_WORDS)?;
        assert_eq!(&bid[..4], &[buyer as u32, site.x, site.y, quote]);
        assert!(bid[4] > 0 && bid[6] > 0);
        let offer = device.read_range(
            &simulation.economy.config.market_table,
            MAILBOX_START + buyer,
            1,
        )?;
        assert_eq!(
            offer,
            [u32::MAX - (seller as u32 ^ parameters.settlement_rotation)]
        );
        Ok(())
    }
}
