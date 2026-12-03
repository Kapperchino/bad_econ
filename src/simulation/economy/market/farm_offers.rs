use crate::domain::{
    ActorRows, Market,
    enterprise::{CommercialNetworks, EnterpriseState},
};
use crate::ledger::TickLayout;
use crate::simulation::capabilities::PlaneWidth;
use crate::simulation::economy::*;
use crate::simulation::storage::rows::{RecordView, word_layout};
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
const SURPLUS_GROUPS: usize = 4096;
const SURPLUS_OVERFLOW_GROUPS: usize = 512;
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
    fn load(bids: &[u32], firms: u32, slot: u32) -> Self {
        let record = RecordView::at(
            bids,
            comptime!(BID_FIELDS) * firms as usize + slot as usize * comptime!(BID_WORDS),
        );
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

pub(in crate::simulation) struct CommercialOrders {
    firms: CubeTensor,
    bids: CubeTensor,
    sellers: CubeTensor,
    count: usize,
}

impl CommercialOrders {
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
            sellers: device.empty(actors.len() + 1),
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
            let dim = CubeDim::new_1d(device.workgroup);
            publish_bids::launch(
                &device.client,
                device.count(self.count),
                dim,
                gpu.state.buffer_arg(),
                gpu.actors.buffer_arg(),
                gpu.config.launch(),
                spatial.buffer_arg(),
                control.buffer_arg(),
                self.firms.buffer_arg(),
                self.bids.buffer_arg(),
                gpu.config.market_table.buffer_arg(),
                parameters.launch(),
                round,
            );
            parallel::scan(
                device,
                &self.bids,
                (BID_COLUMNS + 1) * self.count + BID_BORDER_WORDS,
                self.count.div_ceil(device.workgroup as usize),
            );
            index_bids::launch(
                &device.client,
                device.count(self.count.max(BID_BORDERS)),
                dim,
                gpu.actors.buffer_arg(),
                self.firms.buffer_arg(),
                self.bids.buffer_arg(),
                self.sellers.buffer_arg(),
            );
            let first_seller = match sellers {
                SellerDirectory::FarmsAndFirms => 0,
                SellerDirectory::Firms => gpu.config.first_firm,
            };
            let candidates = (gpu.config.actors - first_seller) as usize;
            let plane = matches!(
                (
                    gpu.config.commercial_networks,
                    device.capabilities.plane_width(),
                ),
                (CommercialNetworks::Enabled, PlaneWidth::Fixed(32))
            );
            let limit = match (plane, sellers) {
                (true, SellerDirectory::FarmsAndFirms) => SURPLUS_VISITS,
                _ => u32::MAX,
            };
            match (plane, sellers) {
                (true, SellerDirectory::Firms) => collect_sellers::launch(
                    &device.client,
                    device.count(candidates),
                    dim,
                    gpu.state.buffer_arg(),
                    gpu.actors.buffer_arg(),
                    gpu.config.launch(),
                    self.count as u32,
                    first_seller,
                    self.bids.buffer_arg(),
                    self.sellers.buffer_arg(),
                    parameters.launch(),
                ),
                _ => submit_surplus::launch(
                    &device.client,
                    device.count(candidates),
                    dim,
                    gpu.state.buffer_arg(),
                    gpu.actors.buffer_arg(),
                    gpu.config.launch(),
                    self.count as u32,
                    first_seller,
                    self.bids.buffer_arg(),
                    gpu.config.market_table.buffer_arg(),
                    control.buffer_arg(),
                    self.sellers.buffer_arg(),
                    limit,
                    parameters.launch(),
                ),
            }
            if plane {
                let groups = match sellers {
                    SellerDirectory::Firms => candidates
                        .div_ceil(device.workgroup as usize / 32)
                        .clamp(1, SURPLUS_GROUPS),
                    SellerDirectory::FarmsAndFirms => SURPLUS_OVERFLOW_GROUPS,
                };
                submit_surplus_planes::launch(
                    &device.client,
                    CubeCount::Static(groups as u32, 1, 1),
                    dim,
                    gpu.state.buffer_arg(),
                    gpu.actors.buffer_arg(),
                    gpu.config.launch(),
                    self.count as u32,
                    self.bids.buffer_arg(),
                    gpu.config.market_table.buffer_arg(),
                    control.buffer_arg(),
                    self.sellers.buffer_arg(),
                    parameters.launch(),
                );
            }
        }
    }
}

#[cube(launch)]
fn publish_bids(
    state: &mut [u32],
    actors: &[u32],
    mut config: EconomyConfig,
    spatial: &[u32],
    control: &[Atomic<u32>],
    firms: &[u32],
    bids: &mut [u32],
    inbox: &mut [u32],
    mut parameters: EconomyParameters,
    #[comptime] round: BidRound,
) {
    parameters.refresh(&mut config);
    let slot = grid_position();
    let mut active = 0u32;
    if slot < firms.len() {
        let firm = firms[slot];
        let mut economy = EconomyView::new(state, actors, &config);
        let mut budget = zero();
        let mut quantity = zero();
        let mut unit_price = u32::new(comptime!(i64::from(u32::MAX)));
        let open = comptime!(round == BidRound::Open)
            || control[orders::PREPARATION_ACTORS_WORD].load() > 0;
        if open
            && pricing::distributor(&economy.ledger, firm)
            && economy
                .ledger
                .code::<EnterpriseState>(firm)
                .is(EnterpriseState::Operating)
        {
            let order = PurchaseRequest::new(
                &mut economy,
                spatial,
                control,
                &parameters,
                firm,
                comptime!(pricing::QuoteSource::FromLedger),
            );
            if order.search {
                budget = order.purchasing_power;
                quantity = order.wanted;
                if comptime!(matches!(
                    config.commercial_networks,
                    CommercialNetworks::Enabled
                )) {
                    let terms = household_production::TradeFields::new(
                        &economy.actors,
                        &config,
                        firm,
                        parameters.traded_good(),
                    );
                    let price = economy.ledger.number_at(terms.price, firm);
                    unit_price = select(
                        price > 0,
                        price,
                        config.opening_price(parameters.traded_good() - 1),
                    );
                } else {
                    budget = minimum(budget, ticks(u32::MAX, 0));
                }
            }
        }
        active = u32::cast_from(!equal(budget, zero()));
        if active > 0 {
            let record = comptime!(BID_FIELDS) * slot;
            bids[record + BidTerms::UNIT_PRICE] = unit_price;
            bids[record + BidTerms::QUANTITY_LOW] = quantity.extract(LOW_WORD);
            bids[record + BidTerms::QUANTITY_HIGH] = quantity.extract(HIGH_WORD);
            bids[record + BidTerms::POWER_LOW] = budget.extract(LOW_WORD);
            bids[record + BidTerms::POWER_HIGH] = budget.extract(HIGH_WORD);
        }
        let mailbox = comptime!(MAILBOX_START) + firm as usize;
        inbox[mailbox] = 0;
        inbox[mailbox + config.actors as usize] = 0;
    }
    let prefix = comptime!(BID_COLUMNS) * firms.len() + comptime!(BID_BORDER_WORDS);
    let rank = parallel::scan_prefix(active, comptime!(parameters.scan));
    if slot < firms.len() {
        bids[prefix + slot] = rank.inclusive;
    }
    if UNIT_POS == 0 && grid_cube() < ceildiv(firms.len() as u32, CUBE_DIM) as usize {
        bids[prefix + firms.len() + grid_cube()] = rank.total;
    }
}

#[cube]
fn bid_prefix(bids: &[u32], prefix: usize, firms: u32, end: u32) -> u32 {
    let mut total = 0u32;
    if end > 0 {
        let slot = end - 1;
        total = bids[prefix + slot as usize];
        let block = slot / CUBE_DIM;
        if block > 0 {
            total += bids[prefix + firms as usize + block as usize - 1];
        }
    }
    total
}

#[cube(launch)]
fn index_bids(actors: &[u32], firms: &[u32], bids: &mut [u32], sellers: &mut [u32]) {
    let count = firms.len() as u32;
    let slot = grid_position() as u32;
    if slot == 0 {
        sellers[0usize] = 0;
    }
    let prefix = count as usize * comptime!(BID_COLUMNS) + comptime!(BID_BORDER_WORDS);
    if slot < comptime!(BID_BORDERS as u32) {
        let border = count as usize * comptime!(BID_COLUMNS) + slot as usize;
        let end = bids[border];
        bids[border + comptime!(BID_BORDERS)] = bid_prefix(&*bids, prefix, count, end);
    }
    if slot < count {
        let end = bids[prefix + slot as usize];
        let start = select(UNIT_POS > 0, bids[prefix + (max(slot, 1) - 1) as usize], 0);
        if end > start {
            let start = bid_prefix(&*bids, prefix, count, slot + 1) - 1;
            let buyers = ActorTable::new(actors);
            let buyer = firms[slot as usize];
            let record =
                comptime!(BID_FIELDS) * count as usize + start as usize * comptime!(BID_WORDS);
            bids[record + BidRecord::BUYER] = buyer;
            bids[record + BidRecord::X] = buyers.x(buyer);
            bids[record + BidRecord::Y] = buyers.y(buyer);
            let terms = comptime!(BID_FIELDS) * slot as usize;
            #[unroll]
            for word in 0..BID_FIELDS {
                bids[record + BidRecord::TERMS + word] = bids[terms + word];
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
    fn at(bids: &[u32], firms: u32, row: u32) -> BidRow {
        let border =
            comptime!(BID_COLUMNS) * firms as usize + comptime!(BID_BORDERS) + row as usize;
        BidRow {
            first: bids[border],
            past: bids[border + 1],
        }
    }
}

#[cube]
fn bid_x(bids: &[u32], n: usize, index: u32) -> u32 {
    bids[comptime!(BID_FIELDS) * n + index as usize * comptime!(BID_WORDS) + BidRecord::X]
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
        economy: &EconomyView<'_>,
        firms: u32,
        bids: &[u32],
        index: u32,
        offer: &Ask,
    ) -> bool {
        self.visits += 1;
        let bid = Bid::load(bids, firms, index);
        let config = economy.ledger.config;
        let radius = self.radius(config, offer.stock);
        let dx = max(offer.x, bid.x) - min(offer.x, bid.x);
        let within = dx <= radius;
        let distance = dx + max(offer.y, bid.y) - min(offer.y, bid.y);
        let priority = bid.buyer ^ offer.rotation ^ offer.seller;
        let nearer =
            distance < self.distance || (distance == self.distance && priority < self.priority);
        if comptime!(matches!(
            config.commercial_networks,
            CommercialNetworks::Enabled
        )) {
            let offered = minimum(bid.quantity, offer.stock);
            let improves = lt(self.sold, offered) || (equal(self.sold, offered) && nearer);
            if improves
                && distance <= radius
                && bid.buyer != offer.seller
                && offer.price > 0
                && offer.price <= bid.unit_price
            {
                let freight = config.price_table
                    [comptime!(crate::domain::wholesale::TRIP_FARES) + distance as usize]
                    .load();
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
        } else if nearer {
            let delivered = offer.price + cartage::trip_rate(config, distance);
            if !lt(bid.purchasing_power, ticks(delivered, 0)) {
                self.buyer = bid.buyer;
                self.distance = distance;
                self.priority = priority;
            }
        }
        within
    }
}

#[cube]
impl Ask {
    fn for_seller(economy: &EconomyView<'_>, seller: u32, good: u32, rotation: u32) -> Ask {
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
                household_production::reserve(economy, seller, good),
            ),
            rotation,
        }
    }

    fn notify(
        &self,
        economy: &mut EconomyView<'_>,
        control: &[Atomic<u32>],
        inbox: &[Atomic<u32>],
        parameters: &EconomyParameters,
        surplus: &SurplusOffer,
        good: u32,
        buyer: u32,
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
                control,
                self.seller,
                parameters.day,
            );
            urgent = !equal(farm.grain_to_fund_meals(meals), zero());
        }
        let mailbox = comptime!(MAILBOX_START)
            + buyer as usize
            + u32::cast_from(urgent) as usize * config.actors as usize;
        inbox[mailbox].fetch_max(u32::MAX - (self.seller ^ self.rotation));
    }

    fn visit_row(
        &self,
        search: &mut DistributorSearch,
        economy: &EconomyView<'_>,
        firms: u32,
        bids: &[u32],
        row: u32,
        limit: u32,
    ) {
        let x = self.x;
        let n = firms as usize;
        let span = BidRow::at(bids, firms, row);
        let first = span.first;
        let past = span.past;
        let mut left = first;
        let mut right = past;
        while left < right {
            let mid = left + (right - left) / 2;
            if bid_x(bids, n, mid) < x {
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
                visit_left = search.visit(economy, firms, bids, left, self) && left > first;
            }
            if visit_right {
                let within = search.visit(economy, firms, bids, right, self);
                right += 1;
                visit_right = within && right < past;
            }
        }
    }

    fn scan_row_plane(
        &self,
        search: &mut DistributorSearch,
        economy: &EconomyView<'_>,
        firms: u32,
        bids: &[u32],
        row: u32,
        radius: &mut u32,
    ) {
        let config = economy.ledger.config;
        let n = firms as usize;
        let span = BidRow::at(bids, firms, row);
        let first = span.first;
        let past = span.past;
        let mut low = first;
        let mut high = past;
        while low < high {
            let mid = low + (high - low) / 2;
            if bid_x(bids, n, mid) < self.x {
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
                let x = bid_x(bids, n, index);
                near = max(x, self.x) - min(x, self.x) <= *radius;
                if near {
                    search.visit(economy, firms, bids, index, self);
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
        economy: &EconomyView<'_>,
        firms: u32,
        bids: &[u32],
        count: u32,
    ) -> u32 {
        let config = economy.ledger.config;
        let mut search = DistributorSearch::new(config);
        if count <= 16 {
            if UNIT_POS_PLANE < count {
                search.visit(economy, firms, bids, UNIT_POS_PLANE, self);
            }
        } else {
            let height = ceildiv(config.map_size, comptime!(BID_ROWS));
            let row = self.y / height;
            let offset = self.y - row * height;
            let last = (config.map_size - 1) / height;
            let mut radius = config.search_radius;
            self.scan_row_plane(&mut search, economy, firms, bids, row, &mut radius);
            let mut lower = row;
            let mut upper = row;
            let mut below = offset + 1;
            let mut above = height - offset;
            while (lower > 0 && below <= radius) || (upper < last && above <= radius) {
                if lower > 0 && below <= radius {
                    lower -= 1;
                    below += height;
                    self.scan_row_plane(&mut search, economy, firms, bids, lower, &mut radius);
                }
                if upper < last && above <= radius {
                    upper += 1;
                    above += height;
                    self.scan_row_plane(&mut search, economy, firms, bids, upper, &mut radius);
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
        economy: &EconomyView<'_>,
        firms: u32,
        bids: &[u32],
        count: u32,
        limit: u32,
    ) -> BidChoice {
        let config = economy.ledger.config;
        let mut search = DistributorSearch::new(config);
        if count <= 16 {
            for slot in 0..count {
                search.visit(economy, firms, bids, slot, self);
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
            self.visit_row(&mut search, economy, firms, bids, row, limit);
            let last = (config.map_size - 1) / height;
            let mut radius = search.radius(config, self.stock);
            while ((lower > 0 && below <= radius) || (upper < last && above <= radius))
                && search.visits < limit
            {
                if lower > 0 && below <= radius {
                    lower -= 1;
                    below += height;
                    self.visit_row(&mut search, economy, firms, bids, lower, limit);
                }
                if upper < last && above <= radius {
                    upper += 1;
                    above += height;
                    self.visit_row(&mut search, economy, firms, bids, upper, limit);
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

#[cube(launch)]
fn submit_surplus(
    state: &mut [u32],
    actors: &[u32],
    mut config: EconomyConfig,
    firms: u32,
    first_seller: u32,
    bids: &[u32],
    inbox: &[Atomic<u32>],
    control: &[Atomic<u32>],
    sellers: &[Atomic<u32>],
    limit: u32,
    mut parameters: EconomyParameters,
) {
    parameters.refresh(&mut config);
    let seller = first_seller + grid_position() as u32;
    let count = bids[firms as usize * comptime!(BID_COLUMNS) + comptime!(BID_BORDER_WORDS - 1)];
    if seller < config.actors && count > 0 {
        let mut economy = EconomyView::new(state, actors, &config);
        let surplus = surplus_offer(&economy, &parameters, seller);
        if surplus.eligible {
            let good = parameters.traded_good();
            let offer = Ask::for_seller(&economy, seller, good, parameters.settlement_rotation);
            let choice = offer.best_bid(&economy, firms, bids, count, limit);
            let buyer = choice.buyer;
            if choice.exhausted {
                let index = sellers[0usize].fetch_add(1);
                sellers[(1 + index) as usize].store(seller);
            } else if buyer != NO_ACTOR && offer.price > 0 {
                offer.notify(
                    &mut economy,
                    control,
                    inbox,
                    &parameters,
                    &surplus,
                    good,
                    buyer,
                );
            }
        }
    }
}

#[cube]
fn surplus_offer(
    economy: &EconomyView<'_>,
    parameters: &EconomyParameters,
    seller: u32,
) -> SurplusOffer {
    let config = economy.ledger.config;
    let output = economy.actors.kind(seller).output();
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
        eligible: (household || producer) && household_production::offers(economy, seller, good),
    }
}

#[derive(CubeType)]
struct SurplusOffer {
    household: bool,
    eligible: bool,
}

#[cube(launch)]
fn collect_sellers(
    state: &mut [u32],
    actors: &[u32],
    mut config: EconomyConfig,
    firms: u32,
    first_seller: u32,
    bids: &[u32],
    sellers: &[Atomic<u32>],
    mut parameters: EconomyParameters,
) {
    parameters.refresh(&mut config);
    let seller = first_seller + grid_position() as u32;
    let count = bids[firms as usize * comptime!(BID_COLUMNS) + comptime!(BID_BORDER_WORDS - 1)];
    let mut eligible = 0u32;
    if seller < config.actors && count > 0 {
        let economy = EconomyView::new(state, actors, &config);
        eligible = u32::cast_from(surplus_offer(&economy, &parameters, seller).eligible);
    }
    let prefix = parallel::scan_prefix(eligible, comptime!(parameters.scan));
    let mut base = Shared::<u32>::new();
    if UNIT_POS == 0 {
        *base = match prefix.total {
            0 => 0u32,
            _ => sellers[0usize].fetch_add(prefix.total),
        };
    }
    sync_cube();
    if eligible > 0 {
        sellers[(1 + *base + prefix.inclusive - 1) as usize].store(seller);
    }
}

#[cube(launch)]
fn submit_surplus_planes(
    state: &mut [u32],
    actors: &[u32],
    mut config: EconomyConfig,
    firms: u32,
    bids: &[u32],
    inbox: &[Atomic<u32>],
    control: &[Atomic<u32>],
    sellers: &[u32],
    mut parameters: EconomyParameters,
) {
    parameters.refresh(&mut config);
    let planes = grid_cubes() as u32 * (CUBE_DIM / comptime!(pricing::SEARCH_PLANE));
    let mut slot = grid_position() as u32 / comptime!(pricing::SEARCH_PLANE);
    let total = sellers[0usize];
    let count = bids[firms as usize * comptime!(BID_COLUMNS) + comptime!(BID_BORDER_WORDS - 1)];
    while slot < total {
        let seller = sellers[(1 + slot) as usize];
        let mut economy = EconomyView::new(state, actors, &config);
        let good = parameters.traded_good();
        let offer = Ask::for_seller(&economy, seller, good, parameters.settlement_rotation);
        let buyer = offer.best_bid_plane(&economy, firms, bids, count);
        if buyer != NO_ACTOR && offer.price > 0 && UNIT_POS_PLANE == 0 {
            let surplus = surplus_offer(&economy, &parameters, seller);
            offer.notify(
                &mut economy,
                control,
                inbox,
                &parameters,
                &surplus,
                good,
                buyer,
            );
        }
        slot += planes;
    }
}

#[cube]
pub(in crate::simulation::economy) fn sender(
    config: &EconomyConfig,
    buyer: u32,
    rotation: u32,
) -> u32 {
    let mailbox = comptime!(MAILBOX_START) + buyer as usize;
    let urgent = config.market_table[mailbox + config.actors as usize];
    let offer = select(urgent > 0, urgent, config.market_table[mailbox]);
    select(offer == 0, NO_ACTOR, (u32::MAX - offer) ^ rotation)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::{
        Experiment, FirmSeed, HouseholdSeed, Population, Position, Scenario, Technique,
        enterprise::MerchantSite,
    };
    use crate::simulation::Simulation;
    use anyhow::Result;

    #[cube(launch)]
    fn choose_distributor(
        state: &mut [u32],
        actors: &[u32],
        config: EconomyConfig,
        bids: &[u32],
        firms: u32,
        stocks: &[u32],
        buyers: &mut [u32],
    ) {
        let slot = grid_position();
        if slot < stocks.len() {
            let economy = EconomyView::new(state, actors, &config);
            let ask = Ask {
                seller: 0u32,
                x: 100u32,
                y: 31u32,
                price: 1u32,
                stock: ticks(stocks[slot], 0),
                rotation: 0u32,
            };
            buyers[slot] = ask.best_bid(&economy, firms, bids, firms, u32::MAX).buyer;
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
        choose_distributor::launch(
            &device.client,
            device.count(4),
            CubeDim::new_1d(device.workgroup),
            simulation.state.buffer_arg(),
            simulation.actors.buffer_arg(),
            simulation.config.launch(),
            device.tensor(&bids).buffer_arg(),
            firms as u32,
            stocks.buffer_arg(),
            buyers.buffer_arg(),
        );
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
                inventories: [0; Good::COUNT],
                fatigue: 0,
            }],
            firms: (2..2 + u64::from(config.firms))
                .map(|identity| {
                    let mut inventories = [0; Good::COUNT];
                    inventories[Good::Tools as usize - 1] = 100 * u64::from(identity == 3);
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
        let parameters = simulation.parameters(
            Phase::ProvisionPurchase,
            Market::Input(Good::Tools),
            0,
            count,
        )?;
        let orders = &simulation.config.producer_orders;
        orders.collect(
            simulation.gpu(),
            &simulation.spatial,
            &simulation.control,
            &parameters,
            BidRound::Open,
            SellerDirectory::Firms,
        );
        let bid = device.read_range(&orders.bids, BID_FIELDS * orders.count, BID_WORDS)?;
        assert_eq!(&bid[..4], &[buyer as u32, site.x, site.y, quote]);
        assert!(bid[4] > 0 && bid[6] > 0);
        let offer = device.read_range(&simulation.config.market_table, MAILBOX_START + buyer, 1)?;
        assert_eq!(
            offer,
            [u32::MAX - (seller as u32 ^ parameters.settlement_rotation)]
        );
        Ok(())
    }
}
