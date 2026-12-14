use super::{assignment::SellerRows, search::exchange};
use crate::settlement::InputGoods;
use crate::*;
use bad_econ_compute::{
    parallel::{
        Reduction,
        scatter::{Folds, ScatterGroups, ScatterSink, ScatterSlots, SinkOffsets},
    },
    system::Tiling,
};
use bad_econ_core::operator::{TradeBook, TradeRows};
use bad_econ_core::{system, system::Config};
use bad_econ_domain::RetailAccount;
use bad_econ_world::{
    host::{Books, Control, EconomyHost},
    tables::{actor, firm},
};
use burn_wgpu::CubeTensor;

pub struct Postings<'a> {
    pub buyers: &'a CubeTensor,
    pub claims: usize,
    pub sellers: SellerRows,
    pub book: &'a TradeBook,
}

impl Postings<'_> {
    pub fn post(&self, host: &EconomyHost<'_>, parameters: &EconomyParameters) {
        let device = host.device();
        let config = host.config();
        let trades = self.book.trades.capacity;
        let records = self.book.trades.records();
        let arrivals = self.claims * config.ring as usize;
        let [deliveries, sales] = [arrivals, self.sellers.count].map(|keys| {
            ScatterGroups::over(
                device.empty(ScatterGroups::words(trades, keys)),
                trades,
                keys,
            )
        });
        host.dispatch::<_, PricingInput>(
            price_trades,
            Tiling::whole(ITEMS, trades, device.workgroup()),
            |_| PricingInputLaunch {
                buyers: self.buyers.buffer_arg(),
                first_seller: self.sellers.first as u32,
                trades: records.buffer_arg(),
                trade_count: trades as u32,
                deliveries: deliveries.buffer.buffer_arg(),
                sales: sales.buffer.buffer_arg(),
                parameters: parameters.launch(),
            },
        );
        let [received, sold] =
            [(&deliveries, arrivals), (&sales, self.sellers.count)].map(|(groups, keys)| {
                let totals = device.empty(2 * keys);
                device.clear(&totals);
                groups.reduce(
                    device,
                    Folds {
                        first: Reduction::Sum,
                        second: Reduction::Sum,
                    },
                    ScatterSink::Pair,
                    &totals,
                    SinkOffsets {
                        primary: 0,
                        secondary: 0,
                    },
                );
                totals
            });
        host.dispatch::<_, ReceiptInput>(
            receive_trades,
            Tiling::whole(ITEMS, self.claims, device.workgroup()),
            |_| ReceiptInputLaunch {
                tables: config.commercial_tables(),
                buyers: self.buyers.buffer_arg(),
                claims: self.claims as u32,
                trades: records.buffer_arg(),
                trade_count: trades as u32,
                first_seller: self.sellers.first as u32,
                received: received.buffer_arg(),
                parameters: parameters.launch(),
            },
        );
        host.dispatch::<_, SaleInput>(
            record_sales,
            Tiling::whole(ITEMS, self.sellers.count, device.workgroup()),
            |_| SaleInputLaunch {
                sold: sold.buffer_arg(),
                first_seller: self.sellers.first as u32,
                sellers: self.sellers.count as u32,
                parameters: parameters.launch(),
            },
        );
    }
}

#[derive(CubeType, CubeLaunch)]
struct PricingInput {
    buyers: Words,
    first_seller: u32,
    trades: Words,
    trade_count: u32,
    deliveries: Words,
    sales: Words,
    parameters: EconomyParameters,
}

#[system(threads)]
#[access(reads(
    Actor::enterprise_model,
    Actor::grain_quote,
    Actor::price,
    Firm::retail_quote
))]
fn price_trades(mut books: Books, mut input: Config<PricingInput>, members: Members) {
    input.value.parameters.refresh(&mut books.config);
    let config = &books.config;
    let row = members.item;
    if row < input.value.trade_count {
        let trade = TradeRows::new(&input.value.trades, input.value.trade_count).trade(row);
        let economy = EconomyView::of(&books);
        let seller = input.value.first_seller + trade.offer;
        let buyer = input.value.buyers.get(trade.claim);
        let terms = eligibility::TradeFields::new(
            &economy.actors,
            config,
            seller,
            input.value.parameters.traded_good(),
        );
        let units = select(seller == buyer, 0u32, trade.amount.extract(LOW_WORD));
        let band = ceildiv(
            economy.actors.distance(buyer, seller),
            config.shipment_speed,
        );
        let slots = ScatterSlots::new(0u32, input.value.trade_count);
        slots.store(
            &mut input.value.deliveries,
            row,
            trade.claim * config.ring + band,
            units,
            units * economy.ledger.number_at(terms.price, seller),
        );
        slots.store(
            &mut input.value.sales,
            row,
            trade.offer,
            units,
            select(pricing::merchant(&economy.ledger, buyer), 0u32, units),
        );
    }
}

#[derive(CubeType, CubeLaunch)]
struct SaleInput {
    sold: Words,
    first_seller: u32,
    sellers: u32,
    parameters: EconomyParameters,
}

#[system(threads)]
#[access(
    reads(Actor::grain_quote, Actor::price, Firm::retail_quote),
    writes(
        Actor::cash,
        Actor::grain_sales,
        Actor::inventory,
        Actor::pipeline,
        Actor::retail_sold_final,
        Actor::sales
    )
)]
fn record_sales(
    mut books: Books,
    mut control: Control,
    mut input: Config<SaleInput>,
    members: Members,
) {
    input.value.parameters.refresh(&mut books.config);
    let row = members.item;
    if row < input.value.sellers {
        let sold = input.value.sold.get(2 * row);
        let used = input.value.sold.get(2 * row + 1);
        if sold > 0 {
            sell(
                &mut EconomyView::of(&books),
                &mut control.words,
                &input.value.parameters,
                input.value.first_seller + row,
                sold,
                used,
            );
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
    used: u32,
) {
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
    if used > 0 && seller >= config.first_firm {
        let finally = LedgerField::retail(
            config,
            parameters.traded_good(),
            comptime!(RetailAccount::SoldFinal),
        );
        economy
            .ledger
            .increase_at(control, finally, seller, ticks(used, 0));
    }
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

#[derive(CubeType, CubeLaunch)]
struct ReceiptInput {
    tables: MarketTables,
    buyers: Words,
    claims: u32,
    trades: Words,
    trade_count: u32,
    first_seller: u32,
    received: Words,
    parameters: EconomyParameters,
}

#[system(threads)]
#[access(
    reads(
        Actor::enterprise_model,
        Actor::first_input,
        Actor::grain_quote,
        Actor::price,
        Firm::retail_quote,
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
        Actor::road_freight,
        Actor::second_input_cost,
        Actor::shipments,
        Actor::transit,
        Firm::retail_cost
    )
)]
fn receive_trades(
    mut books: Books,
    mut control: Control,
    mut input: Config<ReceiptInput>,
    members: Members,
) {
    input.value.parameters.refresh(&mut books.config);
    let config = &books.config;
    let parameters = &input.value.parameters;
    let claim = members.item;
    if claim < input.value.claims {
        let buyer = input.value.buyers.get(claim);
        let mut economy = EconomyView::of(&books);
        let mut receipt = Receipt::empty();
        for band in 0..config.ring {
            let at = 2 * (claim * config.ring + band);
            receipt.book(
                &mut economy,
                &mut control.words,
                parameters,
                buyer,
                band,
                input.value.received.get(at),
                input.value.received.get(at + 1),
            );
        }
        if !equal(receipt.units, zero()) {
            receipt.settle(&mut economy, &mut control.words, parameters, buyer);
            input
                .value
                .tables
                .mark_ring_occupancy(buyer, parameters.traded_good() - 1);
            if comptime!(exchange::applies_to(
                config.commercial_networks,
                parameters.market
            )) {
                let trades = TradeRows::new(&input.value.trades, input.value.trade_count);
                let mut row = trades.first(claim);
                while trades.holds(row, claim) {
                    let trade = trades.trade(row);
                    let seller = input.value.first_seller + trade.offer;
                    let terms = eligibility::TradeFields::new(
                        &economy.actors,
                        config,
                        seller,
                        parameters.traded_good(),
                    );
                    let price = economy.ledger.number_at(terms.price, seller);
                    exchange::remember_supplier(
                        config,
                        &mut input.value.tables,
                        &exchange::SupplierTrade {
                            buyer,
                            seller,
                            quantity: trade.amount,
                            value: times(trade.amount, price).value,
                        },
                        parameters,
                    );
                    row += 1;
                }
            }
        }
    }
}
