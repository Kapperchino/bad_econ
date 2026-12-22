use super::{
    assignment::Buyers,
    distribution, exchange,
    feedback::Refusals,
    news::{Sourcings, note_supplier},
    stall::{Booth, Seller, Stall},
};
use crate::*;
use bad_econ_core::{
    list::{List, Listed, Listing},
    operator::Trade,
    play::Play,
    system,
    system::{Config, Group, RowId},
    table::{ColumnMarker, Reading, Ref, Unique},
    tally::{Post, Sums, Tally},
};
use bad_econ_domain::enterprise::FoodAccess;
use bad_econ_world::{
    business::{merchant, record_input_cost},
    columns::TradeCells,
    host::Control,
    stock::each_good,
    tables::{Actor, ActorRow, Actors, Contacts, Dealer, Dealers, FirmRow, Firms, actor as ledger},
};
use eligibility::Trader;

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
    fn of(actors: &Actors, stall: &Stall, parameters: &EconomyParameters, deal: &Trade) -> Sale {
        let units = deal.amount.extract(LOW_WORD);
        match comptime!(Handover::of(stall.side, parameters.market)) {
            Handover::AtTheCounter => Sale { units, used: units },
            Handover::OnSite => Sale { units, used: 0u32 },
            Handover::Shipped => {
                let units = deal.units_between(deal.claim, deal.offer);
                Sale {
                    units,
                    used: select(
                        merchant(&actors.at(Ref::<Actor>::new(deal.claim))),
                        0u32,
                        units,
                    ),
                }
            }
        }
    }
}

#[cube]
fn strike(
    actors: &Actors,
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
    let sale = Sale::of(actors, stall, parameters, &deal);
    sold.post(trade.offer, sale.units, sale.used);
    deals.list(deal);
}

#[system(over = Listed<Trades>)]
pub fn strike_deals(
    id: RowId,
    actors: Actors,
    stall: Stall,
    terms: Config<EconomyParameters>,
    trades: Listed<Trades>,
    mut deals: Listing<Deals>,
    mut sold: Post<Sold>,
) {
    let trade = trades.at(id.row);
    let buyer = stall.first_buyer + trade.claim;
    strike(
        &actors,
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
    actors: Actors,
    dealers: Dealers,
    stall: Stall,
    terms: Config<EconomyParameters>,
    trades: Listed<Trades>,
    mut deals: Listing<Deals>,
    mut sold: Post<Sold>,
) {
    let trade = trades.at(id.row);
    let buyer = dealers.at(Ref::<Dealer>::new(trade.claim)).firm().row();
    strike(
        &actors,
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
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    firms: Firms,
    mut control: Control,
    sourcings: Sourcings,
    terms: Config<EconomyParameters>,
    deals: Listed<Deals>,
) {
    let deals = deals.trades();
    let mut row = id.row;
    if deals.leads(row) {
        let first = deals.trade(row).claim;
        let mut buyer = actors.claim(Unique::<Actor>::assume(Ref::<Actor>::new(first)));
        let good = terms.value.traded_good();
        let mut units = zero();
        let mut paid = zero();
        let mut last = Purchase {
            seller: 0u32,
            price: 0u32,
        };
        while deals.holds(row, first) {
            let deal = deals.trade(row);
            let price =
                pricing::posted_price(&profiles, &Trader::at(&actors, &firms, deal.offer), good);
            last.seller = deal.offer;
            last.price = price;
            units = plus(units, deal.amount).record(&mut control.words);
            paid = plus(paid, times(deal.amount, price).value).record(&mut control.words);
            row += 1;
        }
        if !equal(units, zero()) {
            let cash = buyer.cash();
            if lt(cash, paid) {
                KernelFaults::new(comptime!(FaultFlags::UNSETTLED_COMMITMENTS))
                    .record(&mut control.words);
            }
            buyer.set_cash(positive(cash, paid));
            buyer.add_inventory(each_good(good), units);
            buyer.add_purchased(units);
            last.remember(&profiles, &mut buyer, comptime!(terms.value.market));
            note_supplier(&config, &sourcings, first, last.seller, good);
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
    fn remember(
        &self,
        profiles: &Profiles<Reading>,
        buyer: &mut ActorRow,
        #[comptime] market: MarketFlag,
    ) {
        if comptime!(market == MarketFlag::Household) {
            buyer.set_food_price(ticks(self.price, 0));
            buyer.set_bread_shop(ticks(self.seller + 1, 0));
            buyer.set_code::<FoodAccess>(Code::<FoodAccess>::of(FoodAccess::Satisfied));
        }
        if comptime!(market == MarketFlag::Input(InputMarket::Construction))
            && profiles
                .at(Ref::beside(buyer.id()))
                .kind()
                .produces(Good::Housing)
        {
            buyer.set_first_input_cost(ticks(self.price, 0));
        }
    }
}

#[system(over = Seller)]
fn record_sales(
    id: RowId,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    firms: Firms,
    mut control: Control,
    stall: Stall,
    terms: Config<EconomyParameters>,
    sold: Sums<Sold>,
    mut refusals: Refusals,
) {
    let seat = Unique::<Actor>::assume(Ref::<Actor>::new(stall.first_seller + id.row));
    let mut seller = actors.claim(seat);
    let mut retail = firms.claim_of(seat);
    let units = sold.first(id.row);
    if units > 0 {
        sell(
            &profiles,
            &mut seller,
            &retail,
            &terms.value,
            units,
            sold.second(id.row),
            &mut control.words,
        );
    }
    distribution::record(
        &config,
        &profiles,
        &refusals,
        &mut seller,
        &mut retail,
        terms.value.traded_good(),
        &mut control.words,
    );
}

#[cube]
fn sell(
    profiles: &Profiles<Reading>,
    seller: &mut ActorRow,
    retail: &FirmRow,
    parameters: &EconomyParameters,
    sold: u32,
    used: u32,
    control: &mut [u32],
) {
    let good = parameters.traded_good();
    let mut cells = TradeCells::of(profiles, &seller.view(), &retail.view(), good);
    let proceeds = times32(sold, cells.price());
    seller.add_cash(proceeds);
    cells.sell(ticks(sold, 0), control);
    if used > 0 && !profiles.at(Ref::beside(seller.id())).kind().is_household() {
        seller.add_retail_sold_final(each_good(good), ticks(used, 0));
    }
}

#[derive(CubeType)]
struct Lot {
    units: u32,
    trip: u32,
    price: u32,
}

#[cube]
impl Lot {
    fn of(
        profiles: &Profiles<Reading>,
        buyer: &ActorRow,
        seller: &Trader,
        good: u32,
        units: u32,
    ) -> Lot {
        let buyer_at = profiles.at(Ref::beside(buyer.id())).location();
        Lot {
            units,
            trip: buyer_at.distance(&profiles.at(Ref::beside(seller.actor.id())).location()),
            price: pricing::posted_price(profiles, seller, good),
        }
    }
}

#[derive(CubeType)]
struct Receipt {
    units: Ticks,
    paid: Ticks,
    escrow: Ticks,
    owed: Ticks,
    road: Ticks,
}

#[cube]
impl Receipt {
    fn empty() -> Receipt {
        Receipt {
            units: zero(),
            paid: zero(),
            escrow: zero(),
            owed: zero(),
            road: zero(),
        }
    }

    fn book(
        &mut self,
        config: &EconomyConfig,
        buyer: &mut ActorRow,
        parameters: &EconomyParameters,
        lot: &Lot,
        control: &mut [u32],
    ) {
        let units = lot.units;
        if units > 0 {
            let good = parameters.traded_good();
            let quantity = ticks(units, 0);
            let days = ceildiv(lot.trip, config.shipment_speed);
            let price = lot.price;
            let carried = max(days, 1);
            let shelf = (good - 1) * config.ring;
            let mut booked = buyer
                .pick(ledger::awaiting_cartage::ID, shelf + carried)
                .or(
                    days == 0,
                    &buyer.pick(
                        ledger::shipments::ID,
                        shelf + (parameters.day + carried) % config.ring,
                    ),
                );
            let total = plus(booked.get::<Ticks>(), quantity).record(control);
            booked.set::<Ticks>(total);
            self.units = plus(self.units, quantity).record(control);
            self.paid = plus(self.paid, times32(units, price)).record(control);
            let prepaid = cartage::prepaid(config, good, days);
            let unfunded = cartage::deposit(config, good, days) - prepaid;
            self.escrow = plus(self.escrow, times32(units, prepaid)).record(control);
            self.owed = plus(self.owed, times32(units, unfunded)).record(control);
            self.road = plus(self.road, select(days > 0, quantity, zero())).record(control);
        }
    }

    fn settle(
        &self,
        profiles: &Profiles<Reading>,
        buyer: &mut ActorRow,
        retail: &mut FirmRow,
        good: u32,
        control: &mut [u32],
    ) {
        let cost = plus(self.paid, self.escrow).record(control);
        let cash = buyer.cash();
        if lt(cash, cost) {
            KernelFaults::new(comptime!(FaultFlags::UNSETTLED_COMMITMENTS)).record(control);
        }
        buyer.set_cash(positive(cash, cost));
        buyer.add_delivery_escrow(self.escrow);
        buyer.add_cartage_payable(self.owed);
        buyer.add_road_freight(self.road);
        buyer.add_goods_transit(each_good(good), self.units);
        buyer.add_transit(self.units);
        buyer.add_purchased(self.units);
        let delivered = CheckedTicks::ceiling_ratio(cost, 1, max(self.units.extract(LOW_WORD), 1))
            .record(control);
        record_input_cost(buyer, retail, profiles, good, delivered);
    }
}

#[system(over = Listed<Deals>)]
fn receive_trades(
    id: RowId,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    firms: Firms,
    mut control: Control,
    mut rings: RingGoods,
    sourcings: Sourcings,
    terms: Config<EconomyParameters>,
    deals: Listed<Deals>,
) {
    let deals = deals.trades();
    let mut row = id.row;
    if deals.leads(row) {
        let first = deals.trade(row).claim;
        let claim = Unique::<Actor>::assume(Ref::<Actor>::new(first));
        let mut buyer = actors.claim(claim);
        let mut receipt = Receipt::empty();
        let mut supplier = first;
        let mut farthest = 0u32;
        while deals.holds(row, first) {
            let deal = deals.trade(row);
            let lot = Lot::of(
                &profiles,
                &buyer,
                &Trader::at(&actors, &firms, deal.offer),
                terms.value.traded_good(),
                deal.units_between(first, deal.offer),
            );
            receipt.book(&config, &mut buyer, &terms.value, &lot, &mut control.words);
            supplier = select(lot.trip > farthest, deal.offer, supplier);
            farthest = max(farthest, lot.trip);
            row += 1;
        }
        if !equal(receipt.units, zero()) {
            let good = terms.value.traded_good();
            receipt.settle(
                &profiles,
                &mut buyer,
                &mut firms.claim_of(claim),
                good,
                &mut control.words,
            );
            rings.mark(first, 1u32 << (good - 1));
            note_supplier(&config, &sourcings, first, supplier, good);
        }
    }
}

#[system(over = Listed<Deals>, lanes = Search)]
fn remember_suppliers(
    id: RowId,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    firms: Firms,
    tables: MarketTables,
    contacts: Contacts,
    terms: Config<EconomyParameters>,
    deals: Listed<Deals>,
    group: Group,
) {
    let deals = deals.trades();
    let good = terms.value.traded_good();
    let mut row = id.row;
    if deals.leads(row) {
        let buyer = deals.trade(row).claim;
        if !profiles.at(Ref::new(buyer)).kind().is_household() {
            let mut book =
                exchange::AddressBook::open(&config, &contacts, buyer, terms.value.day, &group);
            while deals.holds(row, buyer) {
                let deal = deals.trade(row);
                if deal.offer != buyer {
                    let price = pricing::posted_price(
                        &profiles,
                        &Trader::at(&actors, &firms, deal.offer),
                        good,
                    );
                    book.record(
                        &config,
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
