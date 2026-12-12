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
    bids: &ProducerBids,
    gpu: DeviceEconomy<'_>,
    control: &CubeTensor,
    parameters: &EconomyParameters,
    claims: &ScatterGroups,
    sellers: Sellers,
) {
    let device = gpu.device;
    let keys = bids.count * gpu.config.ring as usize;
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
        state: gpu.state.buffer_arg(),
        actors: gpu.actors.buffer_arg(),
        config: gpu.config.launch(),
        tables: gpu.config.tables(),
        firms: bids.count as u32,
        first_seller: sellers.first,
        bids: bids.bids.buffer_arg(),
        claims: claims.buffer.buffer_arg(),
        deliveries: deliveries.buffer.buffer_arg(),
        collection: bids.collection.buffer_arg(),
        inbox: gpu.config.market_table.buffer_arg(),
        control: control.buffer_arg(),
        parameters: parameters.launch(),
    };
    FillClaims::launch_tiled(
        device,
        Tiling::whole(ITEMS, bids.count, device.workgroup()),
        |_| input(),
    );
    SettleClaims::launch_tiled(
        device,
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
    ReceiveClaims::launch_tiled(
        device,
        Tiling::whole(ITEMS, bids.count, device.workgroup()),
        |_| input(),
    );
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
    state: Words,
    actors: ActorTable,
    config: EconomyConfig,
    tables: MarketTables,
    firms: u32,
    first_seller: u32,
    bids: Words,
    claims: Words,
    deliveries: Words,
    collection: Words,
    inbox: Words,
    control: Box<[u32]>,
    parameters: EconomyParameters,
}

struct FillClaims;

#[cube]
impl Kernel for FillClaims {
    type Input = ClaimInput;

    fn execute(mut input: ClaimInput, space: &Partitioning) {
        input.parameters.refresh(&mut input.config);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let table = BidTable::new(input.firms);
                let layout = ClaimLayout {
                    firms: input.firms,
                    ring: input.config.ring,
                };
                let slot = members.item;
                if slot < input.bids.get(table.bid_count()) {
                    let available = capacity(&Bid::load(&input.bids, &table, slot));
                    let urgent = input.collection.get(layout.urgent(slot));
                    let normal = input.collection.get(layout.normal(slot));
                    input
                        .collection
                        .set(layout.urgent(slot), fill_ratio(available, urgent));
                    input.collection.set(
                        layout.normal(slot),
                        fill_ratio(available - min(urgent, available), normal),
                    );
                }
            }
        }
    }
}

struct SettleClaims;

#[cube]
impl Kernel for SettleClaims {
    type Input = ClaimInput;

    fn execute(mut input: ClaimInput, space: &Partitioning) {
        input.parameters.refresh(&mut input.config);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let config = &input.config;
                let parameters = &input.parameters;
                let candidates = config.actors - input.first_seller;
                let item = members.item;
                if item < candidates {
                    let table = BidTable::new(input.firms);
                    let layout = ClaimLayout {
                        firms: input.firms,
                        ring: config.ring,
                    };
                    let key = input.claims.get(item);
                    let slot = max(key, 1) - 1;
                    let urgent = select(key > 0, input.claims.get(candidates + item), 0u32);
                    let normal = select(key > 0, input.claims.get(2 * candidates + item), 0u32);
                    let filled = u64::cast_from(urgent)
                        * u64::cast_from(input.collection.get(layout.urgent(slot)))
                        + u64::cast_from(normal)
                            * u64::cast_from(input.collection.get(layout.normal(slot)));
                    let sold = u32::cast_from(filled / u64::cast_from(FILL_SCALE));
                    let deliveries = ScatterSlots::new(0u32, candidates);
                    if sold > 0 {
                        let seller = input.first_seller + item;
                        let buyer = Bid::load(&input.bids, &table, slot).buyer;
                        let mut economy = EconomyView::new(&input.state, &input.actors, config);
                        let proceeds =
                            sell(&mut economy, &mut input.control, parameters, seller, sold);
                        let band = ceildiv(
                            economy.actors.distance(buyer, seller),
                            config.shipment_speed,
                        );
                        deliveries.store(
                            &mut input.deliveries,
                            item,
                            slot * config.ring + band,
                            sold,
                            proceeds,
                        );
                    } else {
                        deliveries.clear(&mut input.deliveries, item);
                    }
                }
            }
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

struct ReceiveClaims;

#[cube]
impl Kernel for ReceiveClaims {
    type Input = ClaimInput;

    fn execute(mut input: ClaimInput, space: &Partitioning) {
        input.parameters.refresh(&mut input.config);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let config = &input.config;
                let parameters = &input.parameters;
                let table = BidTable::new(input.firms);
                let layout = ClaimLayout {
                    firms: input.firms,
                    ring: config.ring,
                };
                let slot = members.item;
                if slot < input.bids.get(table.bid_count()) {
                    let buyer = Bid::load(&input.bids, &table, slot).buyer;
                    let mut economy = EconomyView::new(&input.state, &input.actors, config);
                    let mut receipt = Receipt::empty();
                    for band in 0..config.ring {
                        receipt.book(
                            &mut economy,
                            &mut input.control,
                            parameters,
                            buyer,
                            band,
                            input.collection.get(layout.delivered(slot, band)),
                            input.collection.get(layout.paid(slot, band)),
                        );
                        input.collection.set(layout.delivered(slot, band), 0u32);
                        input.collection.set(layout.paid(slot, band), 0u32);
                    }
                    input.collection.set(layout.urgent(slot), 0u32);
                    input.collection.set(layout.normal(slot), 0u32);
                    if !equal(receipt.units, zero()) {
                        receipt.settle(&mut economy, &mut input.control, parameters, buyer);
                        input
                            .tables
                            .mark_ring_occupancy(buyer, parameters.traded_good() - 1);
                        input.inbox.set(
                            comptime!(MAILBOX_START as u32) + buyer,
                            parameters.matching_round + 1,
                        );
                    }
                }
            }
        }
    }
}
