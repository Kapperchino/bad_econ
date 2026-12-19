use super::{assignment::SellerRows, distribution, exchange};
use crate::settlement::InputGoods;
use crate::*;
use bad_econ_compute::{
    Device,
    parallel::scatter::{ScatterGroups, ScatterSlots},
    system::Tiling,
};
use bad_econ_core::operator::{TradeBook, TradeRows};
use bad_econ_core::{
    system,
    system::{Config, Group, RowId},
};
use bad_econ_domain::{RetailAccount, enterprise::FoodAccess};
use bad_econ_world::{
    host::{Books, Control, EconomyHost},
    tables::{actor, firm},
};
use burn_wgpu::CubeTensor;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SupplierMemory {
    Kept,
    Unused,
}

pub struct Postings<'a> {
    pub buyers: &'a CubeTensor,
    pub claims: usize,
    pub sellers: SellerRows,
    pub book: &'a TradeBook,
    pub memory: SupplierMemory,
}

impl Postings<'_> {
    pub fn post(
        &self,
        host: &EconomyHost<'_>,
        parameters: &EconomyParameters,
        feedback: &CubeTensor,
    ) {
        let device = host.device();
        let config = host.config();
        let trades = self.book.trades.capacity;
        let records = self.book.trades.records();
        let sales = self.sales(device);
        host.dispatch::<_, PricingInput>(count_sales, Tiling::items(trades), |_| {
            PricingInputLaunch {
                buyers: self.buyers.buffer_arg(),
                first_seller: self.sellers.first as u32,
                trades: records.buffer_arg(),
                trade_count: trades as u32,
                sales: sales.buffer.buffer_arg(),
            }
        });
        let sold = sales.sums(device);
        host.dispatch::<_, ReceiptInput>(receive_trades, Tiling::items(trades), |_| {
            ReceiptInputLaunch {
                tables: config.commercial_tables(),
                buyers: self.buyers.buffer_arg(),
                trades: records.buffer_arg(),
                trade_count: trades as u32,
                first_seller: self.sellers.first as u32,
                parameters: parameters.launch(),
            }
        });
        if self.memory == SupplierMemory::Kept
            && exchange::applies_to(config.commercial_networks, parameters.market)
        {
            self.remember_suppliers(host, parameters);
        }
        self.record_sales(host, parameters, &sold, feedback);
    }

    fn remember_suppliers(&self, host: &EconomyHost<'_>, parameters: &EconomyParameters) {
        let trades = self.book.trades.capacity;
        host.dispatch::<_, AcquaintanceInput>(remember_suppliers, Tiling::items(trades), |_| {
            AcquaintanceInputLaunch {
                tables: host.config().commercial_tables(),
                buyers: self.buyers.buffer_arg(),
                trades: self.book.trades.records().buffer_arg(),
                trade_count: trades as u32,
                first_seller: self.sellers.first as u32,
                parameters: parameters.launch(),
            }
        });
    }

    fn sales(&self, device: &Device) -> ScatterGroups {
        ScatterGroups::new(device, self.book.trades.capacity, self.sellers.count)
    }

    pub fn post_purchases(
        &self,
        host: &EconomyHost<'_>,
        parameters: &EconomyParameters,
        feedback: &CubeTensor,
    ) {
        let device = host.device();
        let trades = self.book.trades.capacity;
        let records = self.book.trades.records();
        let sales = self.sales(device);
        host.dispatch::<_, CheckoutInput>(count_purchases, Tiling::items(trades), |_| {
            CheckoutInputLaunch {
                trades: records.buffer_arg(),
                trade_count: trades as u32,
                sales: sales.buffer.buffer_arg(),
                use_kind: UseKind::of(parameters.market),
            }
        });
        let sold = sales.sums(device);
        host.dispatch::<_, PurchaseInput>(receive_purchases, Tiling::items(trades), |_| {
            PurchaseInputLaunch {
                buyers: self.buyers.buffer_arg(),
                trades: records.buffer_arg(),
                trade_count: trades as u32,
                first_seller: self.sellers.first as u32,
                parameters: parameters.launch(),
            }
        });
        self.record_sales(host, parameters, &sold, feedback);
    }

    fn record_sales(
        &self,
        host: &EconomyHost<'_>,
        parameters: &EconomyParameters,
        sold: &CubeTensor,
        feedback: &CubeTensor,
    ) {
        host.dispatch::<_, SaleInput>(record_sales, Tiling::items(self.sellers.count), |_| {
            SaleInputLaunch {
                sold: sold.buffer_arg(),
                first_seller: self.sellers.first as u32,
                sellers: self.sellers.count as u32,
                parameters: parameters.launch(),
                feedback: feedback.buffer_arg(),
            }
        });
    }
}

#[derive(CubeType, CubeLaunch)]
struct PricingInput {
    buyers: Words,
    first_seller: u32,
    trades: Words,
    trade_count: u32,
    sales: Words,
}

#[system(threads)]
#[access(reads(Actor::enterprise_model))]
fn count_sales(books: Books, mut input: Config<PricingInput>, members: Members) {
    let row = members.item;
    if row < input.value.trade_count {
        let trade = TradeRows::new(&input.value.trades, input.value.trade_count).trade(row);
        let economy = EconomyView::of(&books);
        let seller = input.value.first_seller + trade.offer;
        let buyer = input.value.buyers.get(trade.claim);
        let units = trade.units_between(buyer, seller);
        ScatterSlots::new(input.value.trade_count).store(
            &mut input.value.sales,
            row,
            trade.offer,
            units,
            select(pricing::merchant(&economy.ledger, buyer), 0u32, units),
        );
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum UseKind {
    Final,
    Investment,
}

impl UseKind {
    fn of(market: MarketFlag) -> Self {
        match market {
            MarketFlag::Input(InputMarket::Construction) => Self::Investment,
            _ => Self::Final,
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct CheckoutInput {
    trades: Words,
    trade_count: u32,
    sales: Words,
    #[cube(comptime)]
    use_kind: UseKind,
}

#[system(threads)]
fn count_purchases(mut input: Config<CheckoutInput>, members: Members) {
    let row = members.item;
    if row < input.value.trade_count {
        let trade = TradeRows::new(&input.value.trades, input.value.trade_count).trade(row);
        let units = trade.amount.extract(LOW_WORD);
        ScatterSlots::new(input.value.trade_count).store(
            &mut input.value.sales,
            row,
            trade.offer,
            units,
            match comptime!(input.value.use_kind) {
                UseKind::Final => units,
                UseKind::Investment => 0u32,
            },
        );
    }
}

#[derive(CubeType, CubeLaunch)]
struct PurchaseInput {
    buyers: Words,
    trades: Words,
    trade_count: u32,
    first_seller: u32,
    parameters: EconomyParameters,
}

#[system(threads)]
#[access(
    reads(Actor::grain_quote, Actor::price, Firm::retail_quote),
    writes(
        Actor::bread_shop,
        Actor::cash,
        Actor::first_input_cost,
        Actor::food_access,
        Actor::food_price,
        Actor::inventory,
        Actor::purchased
    )
)]
fn receive_purchases(
    mut books: Books,
    mut control: Control,
    mut input: Config<PurchaseInput>,
    members: Members,
) {
    input.value.parameters.refresh(&mut books.config);
    let trades = TradeRows::new(&input.value.trades, input.value.trade_count);
    let mut row = members.item;
    if trades.leads(row) {
        let claim = trades.trade(row).claim;
        let good = input.value.parameters.traded_good();
        let mut economy = EconomyView::of(&books);
        let mut units = zero();
        let mut paid = zero();
        let mut last = Purchase {
            seller: 0u32,
            price: 0u32,
        };
        while trades.holds(row, claim) {
            let trade = trades.trade(row);
            let seller = input.value.first_seller + trade.offer;
            let price = pricing::posted_price(&economy, seller, good);
            last.seller = seller;
            last.price = price;
            units = plus(units, trade.amount).record(&mut control.words);
            paid = plus(paid, times(trade.amount, price).value).record(&mut control.words);
            row += 1;
        }
        if !equal(units, zero()) {
            let buyer = input.value.buyers.get(claim);
            let cash = economy.ledger.value(Field::Cash, buyer);
            if lt(cash, paid) {
                KernelFaults::new(comptime!(FaultFlags::UNSETTLED_COMMITMENTS))
                    .record(&mut control.words);
            }
            economy.ledger.set(Field::Cash, buyer, positive(cash, paid));
            economy.ledger.increase_good(
                &mut control.words,
                GoodAccount::Inventory,
                good,
                buyer,
                units,
            );
            economy
                .ledger
                .increase(&mut control.words, Field::Purchased, buyer, units);
            last.remember(
                &mut economy,
                buyer,
                comptime!(input.value.parameters.market),
            );
        }
    }
}

#[derive(CubeType)]
struct Purchase {
    seller: u32,
    price: u32,
}

#[cube]
impl Purchase {
    fn remember(&self, economy: &mut EconomyView<'_>, buyer: u32, #[comptime] market: MarketFlag) {
        if comptime!(market == MarketFlag::Household) {
            let ledger = &mut economy.ledger;
            ledger.set_number(Field::FoodPrice, buyer, self.price);
            ledger.set_number(Field::BreadShop, buyer, self.seller + 1);
            ledger.set_code(buyer, Code::<FoodAccess>::of(FoodAccess::Satisfied));
        }
        if comptime!(market == MarketFlag::Input(InputMarket::Construction))
            && economy.actors.kind(buyer).produces(Good::Housing)
        {
            economy
                .ledger
                .set_number(Field::FirstInputCost, buyer, self.price);
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct SaleInput {
    sold: Words,
    first_seller: u32,
    sellers: u32,
    parameters: EconomyParameters,
    feedback: Box<[u32]>,
}

#[system(threads)]
#[access(
    reads(
        Actor::enterprise_model,
        Actor::grain_quote,
        Actor::price,
        Actor::replacement_cost,
        Firm::retail_cost,
        Firm::retail_quote
    ),
    writes(
        Actor::business_revenue,
        Actor::cash,
        Actor::grain_sales,
        Actor::inventory,
        Actor::pipeline,
        Actor::primary_retail_unfilled,
        Firm::prior_sales,
        Firm::prior_unfilled,
        Firm::retail_orders,
        Firm::retail_sold,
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
        let seller = input.value.first_seller + row;
        let mut economy = EconomyView::of(&books);
        if sold > 0 {
            sell(
                &mut economy,
                &mut control.words,
                &input.value.parameters,
                seller,
                sold,
                used,
            );
        }
        if seller >= books.config.first_firm {
            distribution::record(
                &mut economy,
                &mut input.value.feedback,
                input.value.parameters.traded_good(),
                seller,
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
        seller: u32,
        units: u32,
    ) {
        if units > 0 {
            let config = economy.ledger.config;
            let quantity = ticks(units, 0);
            let days = ceildiv(
                economy.actors.distance(buyer, seller),
                config.shipment_speed,
            );
            let price = pricing::posted_price(&*economy, seller, parameters.traded_good());
            let field = cartage::booking_field(
                config,
                parameters.traded_good(),
                parameters.day,
                max(days, 1),
                days,
            );
            economy.ledger.increase_at(control, field, buyer, quantity);
            self.units = plus(self.units, quantity).record(control);
            self.paid = plus(self.paid, times32(units, price)).record(control);
            self.escrow = plus(
                self.escrow,
                times32(
                    units,
                    cartage::deposit(config, parameters.traded_good(), days),
                ),
            )
            .record(control);
            self.road = plus(self.road, select(days > 0, quantity, zero())).record(control);
        }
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
    trades: Words,
    trade_count: u32,
    first_seller: u32,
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
    let parameters = &input.value.parameters;
    let trades = TradeRows::new(&input.value.trades, input.value.trade_count);
    let mut row = members.item;
    if trades.leads(row) {
        let claim = trades.trade(row).claim;
        let buyer = input.value.buyers.get(claim);
        let mut economy = EconomyView::of(&books);
        let mut receipt = Receipt::empty();
        while trades.holds(row, claim) {
            let trade = trades.trade(row);
            let seller = input.value.first_seller + trade.offer;
            receipt.book(
                &mut economy,
                &mut control.words,
                parameters,
                buyer,
                seller,
                trade.units_between(buyer, seller),
            );
            row += 1;
        }
        if !equal(receipt.units, zero()) {
            receipt.settle(&mut economy, &mut control.words, parameters, buyer);
            input
                .value
                .tables
                .mark_ring_occupancy(buyer, parameters.traded_good() - 1);
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct AcquaintanceInput {
    tables: MarketTables,
    buyers: Words,
    trades: Words,
    trade_count: u32,
    first_seller: u32,
    parameters: EconomyParameters,
}

#[system(threads, lanes = Search)]
#[access(reads(Actor::grain_quote, Actor::price, Firm::retail_quote))]
fn remember_suppliers(
    mut books: Books,
    mut input: Config<AcquaintanceInput>,
    id: RowId,
    group: Group,
) {
    input.value.parameters.refresh(&mut books.config);
    let config = &books.config;
    let good = input.value.parameters.traded_good();
    let day = input.value.parameters.day;
    let trades = TradeRows::new(&input.value.trades, input.value.trade_count);
    let mut row = id.row;
    if trades.leads(row) {
        let claim = trades.trade(row).claim;
        let buyer = input.value.buyers.get(claim);
        if buyer >= config.first_firm {
            let economy = EconomyView::of(&books);
            let mut contacts =
                exchange::AddressBook::open(config, &input.value.tables, buyer, day, &group);
            while trades.holds(row, claim) {
                let trade = trades.trade(row);
                let seller = input.value.first_seller + trade.offer;
                if seller != buyer {
                    let price = pricing::posted_price(&economy, seller, good);
                    contacts.record(
                        config,
                        &mut input.value.tables,
                        &exchange::Trade {
                            buyer,
                            peer: seller,
                            quantity: trade.amount,
                            value: times(trade.amount, price).value,
                        },
                        exchange::Connection::code(good, comptime!(exchange::Connection::Supplier)),
                    );
                }
                row += 1;
            }
        }
    }
}
