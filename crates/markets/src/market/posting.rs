use super::{
    assignment::Buyers,
    distribution, exchange,
    feedback::Refusals,
    stall::{Booth, Seller, Stall},
};
use crate::settlement::InputGoods;
use crate::*;
use bad_econ_core::{
    list::{List, Listed, Listing},
    operator::Trade,
    play::Play,
    system,
    system::{Config, Group, RowId},
    table::Ref,
    tally::{Post, Sums, Tally},
};
use bad_econ_domain::{RetailAccount, enterprise::FoodAccess};
use bad_econ_world::{
    host::{Books, Control},
    tables::{Contacts, Dealer, Dealers},
};

pub struct Trades;
pub struct Deals;

impl List for Trades {
    type Row = Trade;
}

impl List for Deals {
    type Row = Trade;
}

struct Sold;

impl Tally for Sold {
    type By = Seller;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SupplierMemory {
    Kept,
    Unused,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Handover {
    AtTheCounter,
    OnSite,
    Shipped,
}

impl Handover {
    fn of(side: Buyers, market: MarketFlag) -> Self {
        match (side, market) {
            (_, MarketFlag::Input(InputMarket::Construction)) => Self::OnSite,
            (Buyers::Shoppers, _) => Self::AtTheCounter,
            (Buyers::Firms, _) => Self::Shipped,
        }
    }
}

impl Booth<'_> {
    pub fn settle(&self, day: &Play<'_>, memory: SupplierMemory) {
        let networks = self.world.config().commercial_networks;
        let market = self.parameters.market;
        let memory = match exchange::applies_to(networks, market) {
            true => memory,
            false => SupplierMemory::Unused,
        };
        let received = match (Handover::of(self.stall.side, market), memory) {
            (Handover::AtTheCounter | Handover::OnSite, _) => day.run(receive_purchases),
            (Handover::Shipped, SupplierMemory::Unused) => day.run(receive_trades),
            (Handover::Shipped, SupplierMemory::Kept) => {
                day.run(receive_trades).run(remember_suppliers)
            }
        };
        received.run(record_sales);
    }
}

#[derive(CubeType)]
struct Sale {
    units: u32,
    used: u32,
}

#[cube]
impl Sale {
    fn of(
        ledger: &Ledger<'_>,
        stall: &Stall,
        parameters: &EconomyParameters,
        deal: &Trade,
    ) -> Sale {
        let units = deal.amount.extract(LOW_WORD);
        match comptime!(Handover::of(stall.side, parameters.market)) {
            Handover::AtTheCounter => Sale { units, used: units },
            Handover::OnSite => Sale { units, used: 0u32 },
            Handover::Shipped => {
                let units = deal.units_between(deal.claim, deal.offer);
                Sale {
                    units,
                    used: select(pricing::merchant(ledger, deal.claim), 0u32, units),
                }
            }
        }
    }
}

#[cube]
fn strike(
    ledger: &Ledger<'_>,
    stall: &Stall,
    parameters: &EconomyParameters,
    buyer: u32,
    trade: Trade,
    deals: &mut Listing<Deals>,
    sold: &mut Post<Sold>,
) {
    let deal = Trade {
        claim: buyer,
        offer: stall.first_seller + trade.offer,
        amount: trade.amount,
    };
    let sale = Sale::of(ledger, stall, parameters, &deal);
    sold.post(trade.offer, sale.units, sale.used);
    deals.list(deal);
}

#[system(over = Listed<Trades>)]
pub fn strike_deals(
    id: RowId,
    books: Books,
    stall: Stall,
    terms: Config<EconomyParameters>,
    trades: Listed<Trades>,
    mut deals: Listing<Deals>,
    mut sold: Post<Sold>,
) {
    let trade = trades.at(id.row);
    let ledger = Ledger::new(&books.words, &books.config);
    let buyer = stall.first_buyer + trade.claim;
    strike(
        &ledger,
        &stall,
        &terms.value,
        buyer,
        trade,
        &mut deals,
        &mut sold,
    );
}

#[system(over = Listed<Trades>)]
pub fn strike_dealers_deals(
    id: RowId,
    books: Books,
    dealers: Dealers,
    stall: Stall,
    terms: Config<EconomyParameters>,
    trades: Listed<Trades>,
    mut deals: Listing<Deals>,
    mut sold: Post<Sold>,
) {
    let trade = trades.at(id.row);
    let ledger = Ledger::new(&books.words, &books.config);
    let buyer = dealers.at(Ref::<Dealer>::new(trade.claim)).firm().row();
    strike(
        &ledger,
        &stall,
        &terms.value,
        buyer,
        trade,
        &mut deals,
        &mut sold,
    );
}

#[system(over = Listed<Deals>)]
fn receive_purchases(
    id: RowId,
    mut books: Books,
    mut control: Control,
    terms: Config<EconomyParameters>,
    deals: Listed<Deals>,
) {
    let deals = deals.trades();
    let mut row = id.row;
    if deals.leads(row) {
        let buyer = deals.trade(row).claim;
        let good = terms.value.traded_good();
        let mut economy = EconomyView::of(&books);
        let mut units = zero();
        let mut paid = zero();
        let mut last = Purchase {
            seller: 0u32,
            price: 0u32,
        };
        while deals.holds(row, buyer) {
            let deal = deals.trade(row);
            let price = pricing::posted_price(&economy, deal.offer, good);
            last.seller = deal.offer;
            last.price = price;
            units = plus(units, deal.amount).record(&mut control.words);
            paid = plus(paid, times(deal.amount, price).value).record(&mut control.words);
            row += 1;
        }
        if !equal(units, zero()) {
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
            last.remember(&mut economy, buyer, comptime!(terms.value.market));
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
            && economy
                .profiles
                .at(Ref::new(buyer))
                .kind()
                .produces(Good::Housing)
        {
            economy
                .ledger
                .set_number(Field::FirstInputCost, buyer, self.price);
        }
    }
}

#[system(over = Seller)]
fn record_sales(
    id: RowId,
    mut books: Books,
    mut control: Control,
    stall: Stall,
    terms: Config<EconomyParameters>,
    sold: Sums<Sold>,
    mut refusals: Refusals,
) {
    let seller = stall.first_seller + id.row;
    let units = sold.first(id.row);
    let mut economy = EconomyView::of(&books);
    if units > 0 {
        sell(
            &mut economy,
            &mut control.words,
            &terms.value,
            seller,
            units,
            sold.second(id.row),
        );
    }
    distribution::record(
        &mut economy,
        &refusals,
        &mut control.words,
        terms.value.traded_good(),
        seller,
    );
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
        eligibility::TradeFields::new(economy.profiles, config, seller, parameters.traded_good());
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
    if used > 0 && !economy.profiles.at(Ref::new(seller)).kind().is_household() {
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
            let buyer_at = economy.profiles.at(Ref::new(buyer)).location();
            let trip = buyer_at.distance(&economy.profiles.at(Ref::new(seller)).location());
            let days = ceildiv(trip, config.shipment_speed);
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
        InputGoods::record_cost(
            &mut economy.ledger,
            economy.profiles,
            buyer,
            good,
            delivered,
        );
    }
}

#[system(over = Listed<Deals>)]
fn receive_trades(
    id: RowId,
    mut books: Books,
    mut control: Control,
    mut rings: RingGoods,
    terms: Config<EconomyParameters>,
    deals: Listed<Deals>,
) {
    let deals = deals.trades();
    let mut row = id.row;
    if deals.leads(row) {
        let buyer = deals.trade(row).claim;
        let mut economy = EconomyView::of(&books);
        let mut receipt = Receipt::empty();
        while deals.holds(row, buyer) {
            let deal = deals.trade(row);
            receipt.book(
                &mut economy,
                &mut control.words,
                &terms.value,
                buyer,
                deal.offer,
                deal.units_between(buyer, deal.offer),
            );
            row += 1;
        }
        if !equal(receipt.units, zero()) {
            receipt.settle(&mut economy, &mut control.words, &terms.value, buyer);
            rings.mark(buyer, 1u32 << (terms.value.traded_good() - 1));
        }
    }
}

#[system(over = Listed<Deals>, lanes = Search)]
fn remember_suppliers(
    id: RowId,
    books: Books,
    tables: MarketTables,
    contacts: Contacts,
    terms: Config<EconomyParameters>,
    deals: Listed<Deals>,
    group: Group,
) {
    let config = &books.config;
    let deals = deals.trades();
    let good = terms.value.traded_good();
    let mut row = id.row;
    if deals.leads(row) {
        let buyer = deals.trade(row).claim;
        if !books.profiles.at(Ref::new(buyer)).kind().is_household() {
            let economy = EconomyView::of(&books);
            let mut book =
                exchange::AddressBook::open(config, &contacts, buyer, terms.value.day, &group);
            while deals.holds(row, buyer) {
                let deal = deals.trade(row);
                if deal.offer != buyer {
                    let price = pricing::posted_price(&economy, deal.offer, good);
                    book.record(
                        config,
                        &tables,
                        &contacts,
                        &exchange::Trade {
                            buyer,
                            peer: deal.offer,
                            quantity: deal.amount,
                            value: times(deal.amount, price).value,
                        },
                        exchange::Connection::code(good, comptime!(exchange::Connection::Supplier)),
                    );
                }
                row += 1;
            }
        }
    }
}
