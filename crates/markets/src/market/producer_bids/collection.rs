use super::*;
use crate::settlement::InputGoods;

const CLAIM_LIMIT: u32 = 65_535;
const FILL_SCALE: u32 = 65_536;
const VALUE_LIMIT: u32 = u32::MAX / 2;

#[derive(Clone, Copy)]
pub(super) struct Sellers {
    pub first: u32,
    pub candidates: usize,
}

pub(super) fn settle(
    host: &EconomyHost<'_>,
    parameters: &EconomyParameters,
    claims: &ScatterGroups,
    sellers: Sellers,
) {
    let device = host.device();
    let config = host.config();
    let bids = &config.producer_bids;
    let keys = bids.count * config.ring as usize;
    let sums = Folds {
        first: Reduction::Sum,
        second: Reduction::Sum,
    };
    claims.reduce(
        device,
        sums,
        ScatterSink::Pair,
        &bids.collection,
        SinkOffsets {
            primary: 0,
            secondary: 0,
        },
    );
    let deliveries = ScatterGroups::over(
        reserve(
            device,
            &bids.deliveries,
            ScatterGroups::words(sellers.candidates, keys),
        ),
        sellers.candidates,
        keys,
    );
    let input = || ClaimInputLaunch {
        tables: config.tables(),
        firms: bids.count as u32,
        first_seller: sellers.first,
        bids: bids.bids.buffer_arg(),
        claims: claims.buffer.buffer_arg(),
        deliveries: deliveries.buffer.buffer_arg(),
        collection: bids.collection.buffer_arg(),
        inbox: config.market_table.buffer_arg(),
        parameters: parameters.launch(),
    };
    let each_bid = || Tiling::whole(ITEMS, bids.count, device.workgroup());
    host.dispatch::<_, ClaimInput>(fill_grain_claims, each_bid(), |_| input());
    host.dispatch::<_, ClaimInput>(
        settle_grain_claims,
        Tiling::whole(ITEMS, sellers.candidates, device.workgroup()),
        |_| input(),
    );
    deliveries.reduce(
        device,
        sums,
        ScatterSink::Pair,
        &bids.collection,
        SinkOffsets {
            primary: 2 * bids.count as u32,
            secondary: 0,
        },
    );
    host.dispatch::<_, ClaimInput>(receive_grain_claims, each_bid(), |_| input());
}

#[cube]
pub(super) fn units(amount: Ticks) -> u32 {
    select(
        amount.extract(HIGH_WORD) > 0,
        CLAIM_LIMIT,
        min(amount.extract(LOW_WORD), CLAIM_LIMIT),
    )
}

#[cube]
fn whole(amount: Ticks) -> u32 {
    select(
        amount.extract(HIGH_WORD) > 0,
        u32::MAX,
        amount.extract(LOW_WORD),
    )
}

#[cube]
fn capacity(bid: &Bid) -> u32 {
    let price = max(bid.unit_price, 1);
    min(
        min(
            whole(bid.quantity),
            whole(divide(bid.purchasing_power, price)),
        ),
        VALUE_LIMIT / price,
    )
}

#[cube]
fn fill_ratio(capacity: u32, claims: u32) -> u32 {
    let ratio =
        u64::cast_from(capacity) * u64::cast_from(FILL_SCALE) / u64::cast_from(max(claims, 1));
    u32::cast_from(min(ratio, u64::cast_from(FILL_SCALE)))
}

#[derive(CubeType, Clone, Copy)]
struct ClaimLayout {
    firms: u32,
    ring: u32,
}

#[cube]
impl ClaimLayout {
    fn urgent(&self, slot: u32) -> u32 {
        2 * slot
    }

    fn normal(&self, slot: u32) -> u32 {
        2 * slot + 1
    }

    fn delivered(&self, slot: u32, band: u32) -> u32 {
        2 * self.firms + 2 * (slot * self.ring + band)
    }

    fn paid(&self, slot: u32, band: u32) -> u32 {
        self.delivered(slot, band) + 1
    }
}

#[derive(CubeType, CubeLaunch)]
struct ClaimInput {
    tables: MarketTables,
    firms: u32,
    first_seller: u32,
    bids: Words,
    claims: Words,
    deliveries: Words,
    collection: Words,
    inbox: Words,
    parameters: EconomyParameters,
}

#[system(threads)]
fn fill_grain_claims(books: Books, mut input: Config<ClaimInput>, members: Members) {
    let table = BidTable::new(input.value.firms);
    let layout = ClaimLayout {
        firms: input.value.firms,
        ring: books.config.ring,
    };
    let slot = members.item;
    if slot < input.value.bids.get(table.bid_count()) {
        let available = capacity(&Bid::load(&input.value.bids, &table, slot));
        let urgent = input.value.collection.get(layout.urgent(slot));
        let normal = input.value.collection.get(layout.normal(slot));
        input
            .value
            .collection
            .set(layout.urgent(slot), fill_ratio(available, urgent));
        input.value.collection.set(
            layout.normal(slot),
            fill_ratio(available - min(urgent, available), normal),
        );
    }
}

#[system(threads)]
#[access(
    reads(Actor::grain_quote, Actor::price, Firm::retail_quote),
    writes(
        Actor::cash,
        Actor::grain_sales,
        Actor::inventory,
        Actor::pipeline,
        Actor::sales
    )
)]
fn settle_grain_claims(
    mut books: Books,
    mut control: Control,
    mut input: Config<ClaimInput>,
    members: Members,
) {
    input.value.parameters.refresh(&mut books.config);
    let config = &books.config;
    let parameters = &input.value.parameters;
    let candidates = config.actors - input.value.first_seller;
    let item = members.item;
    if item < candidates {
        let table = BidTable::new(input.value.firms);
        let layout = ClaimLayout {
            firms: input.value.firms,
            ring: config.ring,
        };
        let claims = &input.value.claims;
        let collection = &input.value.collection;
        let key = claims.get(item);
        let slot = max(key, 1) - 1;
        let urgent = select(key > 0, claims.get(candidates + item), 0u32);
        let normal = select(key > 0, claims.get(2 * candidates + item), 0u32);
        let filled = u64::cast_from(urgent) * u64::cast_from(collection.get(layout.urgent(slot)))
            + u64::cast_from(normal) * u64::cast_from(collection.get(layout.normal(slot)));
        let sold = u32::cast_from(filled / u64::cast_from(FILL_SCALE));
        let deliveries = ScatterSlots::new(0u32, candidates);
        if sold > 0 {
            let seller = input.value.first_seller + item;
            let buyer = Bid::load(&input.value.bids, &table, slot).buyer;
            let mut economy = EconomyView::of(&books);
            let proceeds = sell(&mut economy, &mut control.words, parameters, seller, sold);
            let band = ceildiv(
                economy.actors.distance(buyer, seller),
                config.shipment_speed,
            );
            deliveries.store(
                &mut input.value.deliveries,
                item,
                slot * config.ring + band,
                sold,
                proceeds,
            );
        } else {
            deliveries.clear(&mut input.value.deliveries, item);
        }
    }
}

#[cube]
fn sell(
    economy: &mut EconomyView<'_>,
    control: &mut [u32],
    parameters: &EconomyParameters,
    seller: u32,
    sold: u32,
) -> u32 {
    let config = economy.ledger.config;
    let terms =
        eligibility::TradeFields::new(&economy.actors, config, seller, parameters.traded_good());
    let quantity = ticks(sold, 0);
    let proceeds = times32(sold, economy.ledger.number_at(terms.price, seller));
    economy
        .ledger
        .increase(control, Field::Cash, seller, proceeds);
    let stock = economy.ledger.value_at(terms.stock, seller);
    economy
        .ledger
        .set_at(terms.stock, seller, minus(stock, quantity));
    economy
        .ledger
        .increase_at(control, terms.sales, seller, quantity);
    proceeds.extract(LOW_WORD)
}

#[derive(CubeType)]
struct Receipt {
    units: Ticks,
    paid: Ticks,
    escrow: Ticks,
    road: Ticks,
}

#[cube]
impl Receipt {
    fn empty() -> Receipt {
        Receipt {
            units: zero(),
            paid: zero(),
            escrow: zero(),
            road: zero(),
        }
    }

    fn book(
        &mut self,
        economy: &mut EconomyView<'_>,
        control: &mut [u32],
        parameters: &EconomyParameters,
        buyer: u32,
        band: u32,
        units: u32,
        paid: u32,
    ) {
        let config = economy.ledger.config;
        let quantity = ticks(units, 0);
        if units > 0 {
            let field = cartage::booking_field(
                config,
                parameters.traded_good(),
                parameters.day,
                max(band, 1),
                band,
            );
            economy.ledger.increase_at(control, field, buyer, quantity);
        }
        self.units = plus(self.units, quantity).record(control);
        self.paid = plus(self.paid, ticks(paid, 0)).record(control);
        self.escrow =
            plus(self.escrow, times32(units, cartage::rate(config, band))).record(control);
        self.road = plus(self.road, select(band > 0, quantity, zero())).record(control);
    }

    fn settle(
        &self,
        economy: &mut EconomyView<'_>,
        control: &mut [u32],
        parameters: &EconomyParameters,
        buyer: u32,
    ) {
        let good = parameters.traded_good();
        let cost = plus(self.paid, self.escrow).record(control);
        let cash = economy.ledger.value(Field::Cash, buyer);
        if lt(cash, cost) {
            KernelFaults::new(comptime!(FaultFlags::UNSETTLED_COMMITMENTS)).record(control);
        }
        economy.ledger.set(Field::Cash, buyer, positive(cash, cost));
        economy
            .ledger
            .increase(control, Field::DeliveryEscrow, buyer, self.escrow);
        economy
            .ledger
            .increase(control, Field::RoadFreight, buyer, self.road);
        economy
            .ledger
            .increase_good(control, GoodAccount::Transit, good, buyer, self.units);
        economy
            .ledger
            .increase(control, Field::Transit, buyer, self.units);
        economy
            .ledger
            .increase(control, Field::Purchased, buyer, self.units);
        let delivered = CheckedTicks::ceiling_ratio(cost, 1, max(self.units.extract(LOW_WORD), 1))
            .record(control);
        InputGoods::record_cost(&mut economy.ledger, &economy.actors, buyer, good, delivered);
    }
}

#[system(threads)]
#[access(
    reads(
        Actor::enterprise_model,
        Actor::first_input,
        Actor::inventory,
        Actor::second_input
    ),
    writes(
        Actor::awaiting_cartage,
        Actor::cash,
        Actor::delivery_escrow,
        Actor::first_input_cost,
        Actor::goods_transit,
        Actor::purchased,
        Actor::replacement_cost,
        Firm::retail_cost,
        Actor::road_freight,
        Actor::second_input_cost,
        Actor::shipments,
        Actor::transit
    )
)]
fn receive_grain_claims(
    mut books: Books,
    mut control: Control,
    mut input: Config<ClaimInput>,
    members: Members,
) {
    input.value.parameters.refresh(&mut books.config);
    let config = &books.config;
    let parameters = &input.value.parameters;
    let table = BidTable::new(input.value.firms);
    let layout = ClaimLayout {
        firms: input.value.firms,
        ring: config.ring,
    };
    let slot = members.item;
    if slot < input.value.bids.get(table.bid_count()) {
        let buyer = Bid::load(&input.value.bids, &table, slot).buyer;
        let mut economy = EconomyView::of(&books);
        let mut receipt = Receipt::empty();
        for band in 0..config.ring {
            receipt.book(
                &mut economy,
                &mut control.words,
                parameters,
                buyer,
                band,
                input.value.collection.get(layout.delivered(slot, band)),
                input.value.collection.get(layout.paid(slot, band)),
            );
            input
                .value
                .collection
                .set(layout.delivered(slot, band), 0u32);
            input.value.collection.set(layout.paid(slot, band), 0u32);
        }
        input.value.collection.set(layout.urgent(slot), 0u32);
        input.value.collection.set(layout.normal(slot), 0u32);
        if !equal(receipt.units, zero()) {
            receipt.settle(&mut economy, &mut control.words, parameters, buyer);
            input
                .value
                .tables
                .mark_ring_occupancy(buyer, parameters.traded_good() - 1);
            input.value.inbox.set(
                comptime!(MAILBOX_START as u32) + buyer,
                parameters.matching_round + 1,
            );
        }
    }
}
