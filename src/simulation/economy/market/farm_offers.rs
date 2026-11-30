use crate::domain::{
    ActorRows, Market,
    enterprise::{CommercialNetworks, EnterpriseState},
};
use crate::simulation::economy::*;
use crate::simulation::{Device, DeviceEconomy};
use burn_wgpu::CubeTensor;

pub(in crate::simulation) const MAILBOX_START: usize =
    configuration::HARVEST_CALENDAR_START + crate::domain::calendar::DAYS_PER_YEAR as usize;

const BID_ROWS: u32 = 32;
const BID_BORDERS: usize = BID_ROWS as usize + 1;
const BID_WORDS: usize = 8;
const BID_FIELDS: usize = 6;
const BID_COLUMNS: usize = BID_FIELDS + BID_WORDS;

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
        let record = comptime!(BID_FIELDS) * firms as usize + slot as usize * comptime!(BID_WORDS);
        Bid {
            buyer: bids[record],
            x: bids[record + 1],
            y: bids[record + 2],
            unit_price: bids[record + 3],
            quantity: ticks(bids[record + 4], bids[record + 5]),
            purchasing_power: ticks(bids[record + 6], bids[record + 7]),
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
    count: usize,
}

impl CommercialOrders {
    pub fn new(device: &Device, actors: &ActorRows, map_size: u32) -> Self {
        let height = map_size.div_ceil(BID_ROWS);
        let mut firms = actors.firm_indices().collect::<Vec<_>>();
        firms.sort_by_cached_key(|&firm| {
            let position = actors.at(firm).position;
            (position.y / height, position.x, firm)
        });
        let count = firms.len();
        let mut bids = vec![0; BID_COLUMNS * count + 2 * BID_BORDERS];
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
            count,
        }
    }

    pub fn graph_buffers(&self) -> [&CubeTensor; 2] {
        [&self.firms, &self.bids]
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
            parallel::scan(device, &self.bids, 0, self.count);
            index_bids::launch(
                &device.client,
                device.count(self.count.max(BID_BORDERS)),
                dim,
                gpu.actors.buffer_arg(),
                self.firms.buffer_arg(),
                self.bids.buffer_arg(),
            );
            let first_seller = match sellers {
                SellerDirectory::FarmsAndFirms => 0,
                SellerDirectory::Firms => gpu.config.first_firm,
            };
            submit_surplus::launch(
                &device.client,
                device.count((gpu.config.actors - first_seller) as usize),
                dim,
                gpu.state.buffer_arg(),
                gpu.actors.buffer_arg(),
                gpu.config.launch(),
                self.count as u32,
                first_seller,
                self.bids.buffer_arg(),
                gpu.config.market_table.buffer_arg(),
                control.buffer_arg(),
                parameters.launch(),
            );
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
    let slot = ABSOLUTE_POS;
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
            && economy.ledger.number(Field::EnterpriseStatus, firm)
                == comptime!(EnterpriseState::Operating as u32)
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
        let record = 5 * slot + firms.len();
        bids[record] = unit_price;
        bids[record + 1] = quantity.extract(LOW_WORD);
        bids[record + 2] = quantity.extract(HIGH_WORD);
        bids[record + 3] = budget.extract(LOW_WORD);
        bids[record + 4] = budget.extract(HIGH_WORD);
        bids[slot] = u32::cast_from(!equal(budget, zero()));
        let mailbox = comptime!(MAILBOX_START) + firm as usize;
        inbox[mailbox] = 0;
        inbox[mailbox + config.actors as usize] = 0;
    }
}

#[cube(launch)]
fn index_bids(actors: &[u32], firms: &[u32], bids: &mut [u32]) {
    let count = firms.len() as u32;
    let slot = ABSOLUTE_POS as u32;
    if slot < comptime!(BID_BORDERS as u32) {
        let border = count as usize * comptime!(BID_COLUMNS) + slot as usize;
        let end = bids[border];
        bids[border + comptime!(BID_BORDERS)] =
            select(end > 0, bids[(max(end, 1) - 1) as usize], 0);
    }
    if slot < count {
        let end = bids[slot as usize];
        let start = select(slot > 0, bids[(max(slot, 1) - 1) as usize], 0);
        if end > start {
            let buyers = ActorTable::new(actors);
            let buyer = firms[slot as usize];
            let record =
                comptime!(BID_FIELDS) * count as usize + start as usize * comptime!(BID_WORDS);
            bids[record] = buyer;
            bids[record + 1] = buyers.x(buyer);
            bids[record + 2] = buyers.y(buyer);
            let terms = (count + 5 * slot) as usize;
            #[unroll]
            for word in 0..5 {
                bids[record + 3 + word] = bids[terms + word];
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
}

#[cube]
impl DistributorSearch {
    fn visit(
        &mut self,
        economy: &EconomyView<'_>,
        firms: u32,
        bids: &[u32],
        index: u32,
        offer: &Ask,
    ) -> bool {
        let bid = Bid::load(bids, firms, index);
        let config = economy.ledger.config;
        let radius = if comptime!(matches!(
            config.commercial_networks,
            CommercialNetworks::Enabled
        )) {
            config.search_radius
        } else {
            self.distance
        };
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
    fn visit_row(
        &self,
        search: &mut DistributorSearch,
        economy: &EconomyView<'_>,
        firms: u32,
        bids: &[u32],
        row: u32,
    ) {
        let x = self.x;
        let n = firms as usize;
        let border = comptime!(BID_COLUMNS) * n + comptime!(BID_BORDERS) + row as usize;
        let first = bids[border];
        let past = bids[border + 1];
        let mut left = first;
        let mut right = past;
        while left < right {
            let mid = left + (right - left) / 2;
            if bids[comptime!(BID_FIELDS) * n + mid as usize * comptime!(BID_WORDS) + 1] < x {
                left = mid + 1;
            } else {
                right = mid;
            }
        }
        let mut visit_left = left > first;
        let mut visit_right = right < past;
        while visit_left || visit_right {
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

    fn best_bid(&self, economy: &EconomyView<'_>, firms: u32, bids: &[u32], count: u32) -> u32 {
        let config = economy.ledger.config;
        let mut search = DistributorSearch {
            distance: config.search_radius,
            priority: u32::MAX,
            buyer: NO_ACTOR,
            sold: zero(),
        };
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
            self.visit_row(&mut search, economy, firms, bids, row);
            let last = (config.map_size - 1) / height;
            let mut radius = config.search_radius;
            while (lower > 0 && below <= radius) || (upper < last && above <= radius) {
                if lower > 0 && below <= radius {
                    lower -= 1;
                    below += height;
                    self.visit_row(&mut search, economy, firms, bids, lower);
                }
                if upper < last && above <= radius {
                    upper += 1;
                    above += height;
                    self.visit_row(&mut search, economy, firms, bids, upper);
                }
                if comptime!(matches!(
                    config.commercial_networks,
                    CommercialNetworks::Disabled
                        | CommercialNetworks::Relationships
                        | CommercialNetworks::Information
                )) {
                    radius = search.distance;
                }
            }
        }
        search.buyer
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
    mut parameters: EconomyParameters,
) {
    parameters.refresh(&mut config);
    let seller = first_seller + ABSOLUTE_POS as u32;
    let count = bids[(firms - 1) as usize];
    if seller < config.actors && count > 0 {
        let mut economy = EconomyView::new(state, actors, &config);
        let output = economy.actors.kind(seller).output();
        let good = parameters.traded_good();
        let household = output == 0 && economy.ledger.number(Field::LandPlots, seller) > 0;
        let producer = (good == comptime!(Good::Grain as u32)
            || comptime!(matches!(
                config.commercial_networks,
                CommercialNetworks::Enabled
            )))
            && output == good
            && !pricing::merchant(&economy.ledger, seller);
        if (household || producer) && household_production::offers(&economy, seller, good) {
            let terms =
                household_production::TradeFields::new(&economy.actors, &config, seller, good);
            let price = economy.ledger.number_at(terms.price, seller);
            let offer = Ask {
                seller,
                x: economy.actors.x(seller),
                y: economy.actors.y(seller),
                price,
                stock: positive(
                    economy.ledger.value_at(terms.stock, seller),
                    household_production::reserve(&economy, seller, good),
                ),
                rotation: parameters.settlement_rotation,
            };
            let buyer = offer.best_bid(&economy, firms, bids, count);
            if buyer != NO_ACTOR && price > 0 {
                let mut urgent = false;
                if household && good == comptime!(Good::Grain as u32) {
                    let meals = times32(
                        economy.ledger.number(Field::NutritionNeed, seller),
                        food::HouseholdRation::shopping_days(&config) + 1,
                    );
                    let farm = household_production::HouseholdFarm::new(
                        &mut economy.ledger,
                        control,
                        seller,
                        parameters.day,
                    );
                    urgent = !equal(farm.grain_to_fund_meals(meals), zero());
                }
                let mailbox = comptime!(MAILBOX_START)
                    + buyer as usize
                    + u32::cast_from(urgent) as usize * config.actors as usize;
                inbox[mailbox].fetch_max(u32::MAX - (seller ^ offer.rotation));
            }
        }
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
