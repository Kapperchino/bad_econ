use super::{
    assignment::Buyers,
    crew::Crew,
    distribution, exchange,
    feedback::serve,
    news::{Sourcings, note_supplier},
    purses::{
        Basket, BasketRow, Baskets, Budget, BudgetView, Budgets, Errand, ErrandView, Errands, Fund,
        Keepsake, Parcel, Parcels, Shopper, ShopperRow, Shoppers, cell_of,
    },
    stall::{Booth, Company, Payment, Seller, Stall, whole},
};
use crate::*;
use bad_econ_core::{
    bundle,
    groups::Split,
    list::{List, Listed, Listing, Packed},
    operator::Trade,
    play::Play,
    record, system,
    system::{Config, Group, RowId},
    table::{At, Reading, Ref, Unique},
    tally::{Post, Sums, Tally},
};
use bad_econ_domain::enterprise::FoodAccess;
use bad_econ_world::{
    business::{merchant, record_input_cost},
    columns::{TradeCells, book_delivery},
    host::Control,
    purses::{PurchaseDraw, Restock, Wallets, settle_wallets},
    stock::each_good,
    tables::{
        Actor, ActorRow, ActorView, Actors, Contacts, Dealer, Dealers, FirmRow, Firms, Refusals,
    },
};
use bad_econ_world::{
    posting::reserve_delivery,
    trade::{Consignment, MarketPayment, Purchase},
};
use eligibility::Trader;

pub struct Trades;
pub struct Deals;

#[record]
pub struct Recipient {
    household: u32,
}

struct Deliveries;

impl List for Deliveries {
    type Row = Recipient;
}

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

struct Served;

impl Tally for Served {
    type By = Seller;
}

#[cube]
pub(super) fn orders_in(
    profiles: &Profiles<Reading>,
    #[comptime] side: Buyers,
    buyer: u32,
    units: u32,
) -> u32 {
    match comptime!(side) {
        Buyers::Shoppers => units,
        Buyers::Firms => min(units, profiles.at(Ref::new(buyer)).firms()),
    }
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
    fn handover(&self) -> Handover {
        Handover::of(self.stall.side, self.parameters.market)
    }

    pub fn settle(&self, day: &Play<'_>, memory: SupplierMemory) {
        let memory = match self.world.config().commercial_networks.is_disabled() {
            true => SupplierMemory::Unused,
            false => memory,
        };
        let received = match (self.handover(), memory) {
            (Handover::AtTheCounter | Handover::OnSite, _) => day,
            (Handover::Shipped, SupplierMemory::Unused) => day.run(receive_trades),
            (Handover::Shipped, SupplierMemory::Kept) => {
                day.run(receive_trades).run(remember_suppliers)
            }
        };
        received.run(record_sales);
    }
}

pub struct Till<'t, 'w, 'd> {
    pub booth: &'t Booth<'w>,
    pub day: &'t Play<'d>,
}

impl Till<'_, '_, '_> {
    pub fn settle_all(tills: &[Self], memory: SupplierMemory) {
        let carried = tills
            .iter()
            .filter(|till| till.booth.handover() != Handover::Shipped)
            .collect::<Vec<_>>();
        Play::together(carried.iter().map(|till| till.day)).run(tally_purchases);
        if let Some(till) = carried.first() {
            match till.booth.company() {
                Company::Alone => till.day.run(take_home),
                Company::Crowds => {
                    carried.iter().for_each(|counter| {
                        counter
                            .booth
                            .day()
                            .run(divide_hauls)
                            .run(list_deliveries)
                            .pack::<Deliveries>()
                            .run(deliver_baskets);
                    });
                    till.day.run(pay_for_hauls)
                }
            };
            match till.booth.stall.side {
                Buyers::Shoppers => settle_wallets(till.booth.world, till.day),
                Buyers::Firms => {}
            }
        }
        tills
            .iter()
            .for_each(|till| till.booth.settle(till.day, memory));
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
    profiles: &Profiles<Reading>,
    stall: &Stall,
    parameters: &EconomyParameters,
    buyer: u32,
    trade: Trade,
    deals: &mut Listing<Deals>,
    sold: &mut Post<Sold>,
    served: &mut Post<Served>,
) {
    let deal = Trade {
        claim: buyer,
        offer: stall.first_seller + trade.offer,
        amount: trade.amount,
    };
    let sale = Sale::of(actors, stall, parameters, &deal);
    let orders = orders_in(profiles, comptime!(stall.side), buyer, sale.units);
    sold.post(trade.offer, sale.units, sale.used);
    served.post(trade.offer, orders, 0u32);
    deals.list(deal);
}

#[system(over = Listed<Trades>)]
pub fn strike_deals(
    id: RowId,
    actors: Actors,
    profiles: Profiles<Reading>,
    stall: Stall,
    terms: Config<EconomyParameters>,
    trades: Listed<Trades>,
    mut deals: Listing<Deals>,
    mut sold: Post<Sold>,
    mut served: Post<Served>,
) {
    let trade = trades.at(id.row);
    let buyer = stall.first_buyer + trade.claim;
    strike(
        &actors,
        &profiles,
        &stall,
        &terms.value,
        buyer,
        trade,
        &mut deals,
        &mut sold,
        &mut served,
    );
}

#[system(over = Listed<Trades>)]
pub fn strike_dealers_deals(
    id: RowId,
    actors: Actors,
    profiles: Profiles<Reading>,
    dealers: Dealers,
    stall: Stall,
    terms: Config<EconomyParameters>,
    trades: Listed<Trades>,
    mut deals: Listing<Deals>,
    mut sold: Post<Sold>,
    mut served: Post<Served>,
) {
    let trade = trades.at(id.row);
    let buyer = dealers.at(Ref::<Dealer>::new(trade.claim)).firm().row();
    strike(
        &actors,
        &profiles,
        &stall,
        &terms.value,
        buyer,
        trade,
        &mut deals,
        &mut sold,
        &mut served,
    );
}

#[system(over = Listed<Deals>)]
fn tally_purchases(
    id: RowId,
    profiles: Profiles<Reading>,
    actors: Actors,
    firms: Firms,
    mut control: Control,
    stall: Stall,
    shoppers: Shoppers,
    budgets: Budgets,
    terms: Config<EconomyParameters>,
    deals: Listed<Deals>,
) {
    let deals = deals.trades();
    let mut row = id.row;
    if deals.leads(row) {
        let buyer = deals.trade(row).claim;
        let good = terms.value.traded_good();
        let mut units = zero();
        let mut paid = zero();
        let mut shop = 0u32;
        let mut price = 0u32;
        while deals.holds(row, buyer) {
            let deal = deals.trade(row);
            shop = deal.offer;
            price = pricing::posted_price(&profiles, &Trader::at(&actors, &firms, shop), good);
            units = plus(units, deal.amount).record(&mut control.words);
            paid = plus(paid, times(deal.amount, price).value).record(&mut control.words);
            row += 1;
        }
        let cell = cell_of(&stall, &shoppers, buyer).target();
        let mut haul = budgets.claim(Unique::<Budget>::assume(cell));
        haul.set_bought(units);
        haul.set_paid(paid);
        haul.set_shop(shop);
        haul.set_price(price);
    }
}

#[bundle]
struct Homes {
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    sourcings: Sourcings,
    baskets: Baskets,
    parcels: Parcels,
    crew: Crew,
    wallets: Wallets,
}

#[cube]
impl Homes {
    fn basket(&self, seat: u32) -> Unique<Basket> {
        Unique::<Basket>::assume(Ref::<Basket>::new(seat))
    }

    fn member(&self, seat: u32) -> ActorRow {
        let row = Ref::<Actor>::new(self.crew.nth(seat));
        self.actors.claim(Unique::<Actor>::assume(row))
    }

    fn wanted(&self, seat: u32, sought: At<Errand>) -> Ticks {
        ticks(self.baskets.claim(self.basket(seat)).wanted(sought), 0)
    }

    fn payable(&self, seat: u32, errand: &ErrandView, price: u64) -> Ticks {
        let basket = self.baskets.claim(self.basket(seat));
        let member = self.member(seat).view();
        let left = positive(member.cash(), basket.bill());
        let sought = At::<Errand>::new(errand.id().row());
        let mut units = minimum(
            self.wanted(seat, sought),
            narrowed(quotient(native(left), price)),
        );
        if Code::<Fund>::load(errand.fund()).is(Fund::Savings) && !equal(units, zero()) {
            let plan = consumption::savings_plan(&self.config, &member, basket.goal());
            units = minimum(
                units,
                self.wallets.savings_units(member.id().row(), &plan, price),
            );
        }
        units
    }

    fn unpack(
        &self,
        row: u32,
        errand: &ErrandView,
        haul: &BudgetView,
        group: &Group,
        #[comptime] company: Company,
    ) {
        let sought = At::<Errand>::new(errand.id().row());
        let price = max(quotient(native(haul.paid()), native(haul.bought())), 1u64);
        let past = self.crew.past(row);
        let mut payable = 0u64;
        for seat in group.split(self.crew.first(row), past) {
            let units = self.payable(seat, errand, price);
            self.baskets
                .claim(self.basket(seat))
                .set_payable(whole(units));
            payable += native(units);
        }
        let payable = narrowed(group.sum64(payable));
        let covered = minimum(haul.bought(), payable);
        let mut own = Split::new(covered, payable);
        let mut lent = Split::new(minus(haul.bought(), covered), minus(haul.wanted(), payable));
        let mut bills = Split::new(haul.paid(), haul.bought());
        for first in range_stepped(self.crew.first(row), past, group.width()) {
            let seat = first + group.lane();
            let seated = seat < past;
            let mut payable = zero();
            let mut unpaid = zero();
            if seated {
                payable = ticks(self.baskets.claim(self.basket(seat)).payable(), 0);
                unpaid = minus(self.wanted(seat, sought), payable);
            }
            let taken = plus(
                own.next_across(payable, group),
                lent.next_across(unpaid, group),
            )
            .value;
            let bill = bills.next_across(taken, group);
            if !equal(taken, zero()) {
                let mut basket = self.baskets.claim(self.basket(seat));
                let bill = min(native(bill), native(payable) * price);
                basket.set_bill(plus(basket.bill(), narrowed(bill)).value);
                self.stow(seat, errand, haul, taken);
                let draw = self.wallets.purchase_draw();
                match comptime!(company) {
                    Company::Alone => self.deliver(
                        &self.member(seat).view(),
                        &basket,
                        errand,
                        whole(taken),
                        price,
                        draw,
                        comptime!(None),
                    ),
                    Company::Crowds => {
                        let home = Ref::<Parcel>::new(self.crew.nth(seat));
                        let mut parcel = self.parcels.claim(Unique::<Parcel>::assume(home));
                        parcel.set_basket(self.basket(seat));
                        parcel.set_units(whole(taken));
                        parcel.set_unit_price(narrowed(price));
                        parcel.set_savings_draw(draw.savings);
                        parcel.set_spending_draw(draw.spending);
                    }
                }
            }
        }
    }

    fn deliver(
        &self,
        member: &ActorView,
        basket: &BasketRow,
        errand: &ErrandView,
        units: u32,
        price: u64,
        draw: PurchaseDraw,
        #[comptime] fund: Option<Fund>,
    ) {
        let savings = match comptime!(fund) {
            Some(fund) => comptime!(fund == Fund::Savings).runtime(),
            None => Code::<Fund>::load(errand.fund()).is(Fund::Savings),
        };
        if savings {
            let plan = consumption::savings_plan(&self.config, member, basket.goal());
            self.wallets
                .spend_drawn(member.id().row(), &plan, errand.good(), units, price, draw);
        } else {
            let coal = errand.good() == good_word(Good::Coal);
            let fuel = coal || errand.good() == good_word(Good::Wood);
            let heating = select(coal, basket.coal_target(), basket.wood_target());
            let restock = Restock {
                target: select(fuel, heating, basket.bread_target()),
                cycle: select(fuel, zero(), basket.bread_cycle()),
            };
            self.wallets
                .sell_drawn(member, errand.good(), &restock, units, price, draw);
        }
    }

    fn stow(&self, seat: u32, errand: &ErrandView, haul: &BudgetView, taken: Ticks) {
        let mut member = self.member(seat);
        let good = errand.good();
        let purchase = Purchase {
            good: each_good(good),
            units: taken,
        };
        purchase.collect(&mut member);
        let keepsake = Code::<Keepsake>::load(errand.keepsake());
        if keepsake.is(Keepsake::Meal) {
            member.set_food_price(ticks(haul.price(), 0));
            member.set_bread_shop(ticks(haul.shop() + 1, 0));
            member.set_code::<FoodAccess>(Code::<FoodAccess>::of(FoodAccess::Satisfied));
        }
        if keepsake.is(Keepsake::Materials)
            && self
                .profiles
                .at(Ref::beside(member.id()))
                .kind()
                .produces(Good::Housing)
        {
            member.set_first_input_cost(ticks(haul.price(), 0));
        }
        note_supplier(
            &self.config,
            &self.sourcings,
            member.id().row(),
            haul.shop(),
            good,
        );
    }

    fn pay(&self, row: u32, owed: u64, group: &Group, control: &mut [u32]) {
        let past = self.crew.past(row);
        let mut covered = 0u64;
        let mut spare = 0u64;
        for seat in group.split(self.crew.first(row), past) {
            let cash = native(self.member(seat).cash());
            let own = min(native(self.baskets.claim(self.basket(seat)).bill()), cash);
            covered += own;
            spare += cash - own;
        }
        let missing = owed - group.sum64(covered);
        let spare = group.sum64(spare);
        if missing > spare {
            KernelFaults::new(comptime!(FaultFlags::UNSETTLED_COMMITMENTS)).record(control);
        }
        let mut chipped = Split::new(narrowed(min(missing, spare)), narrowed(spare));
        for first in range_stepped(self.crew.first(row), past, group.width()) {
            let seat = first + group.lane();
            let seated = seat < past;
            let mut left = zero();
            let mut own = zero();
            if seated {
                let cash = self.member(seat).cash();
                own = minimum(self.baskets.claim(self.basket(seat)).bill(), cash);
                left = minus(cash, own);
            }
            let chip = chipped.next_across(left, group);
            if seated {
                let payment = MarketPayment {
                    amount: plus(own, chip).record(control),
                };
                payment.pay(&mut self.member(seat));
            }
        }
    }

    fn receive(
        &self,
        shopper: &ShopperRow,
        errands: &Errands,
        budgets: &Budgets,
        group: &Group,
        #[comptime] company: Company,
        control: &mut [u32],
    ) {
        let row = shopper.id().row();
        let mut owed = 0u64;
        for errand in 0..errands.count() {
            let cell = shopper.cell(At::<Errand>::new(errand));
            if cell.is_some() {
                let haul = budgets.at(cell.target());
                if !equal(haul.bought(), zero()) {
                    if comptime!(company == Company::Alone) {
                        self.unpack(
                            row,
                            &errands.at(Ref::<Errand>::new(errand)),
                            &haul,
                            group,
                            company,
                        );
                    }
                    owed += native(haul.paid());
                }
            }
        }
        if owed > 0u64 {
            self.pay(row, owed, group, control);
        }
    }
}

#[system(over = Shopper)]
fn take_home(
    shopper: ShopperRow,
    homes: Homes,
    errands: Errands,
    budgets: Budgets,
    mut control: Control,
) {
    homes.receive(
        &shopper,
        &errands,
        &budgets,
        &Group::alone(),
        comptime!(Company::Alone),
        &mut control.words,
    );
}

#[system(over = Shopper, lanes = Search)]
fn divide_hauls(
    shopper: ShopperRow,
    homes: Homes,
    errands: Errands,
    budgets: Budgets,
    group: Group,
) {
    let errand = homes.crew.stall.errand;
    let cell = shopper.cell(At::<Errand>::new(errand));
    if cell.is_some() {
        let haul = budgets.at(cell.target());
        if !equal(haul.bought(), zero()) {
            homes.unpack(
                shopper.id().row(),
                &errands.at(Ref::<Errand>::new(errand)),
                &haul,
                &group,
                comptime!(Company::Crowds),
            );
        }
    }
}

#[system(over = Parcel)]
fn list_deliveries(id: RowId, parcels: Parcels, mut recipients: Listing<Deliveries>) {
    if parcels.at(Ref::<Parcel>::new(id.row)).units() > 0 {
        recipients.list(Recipient { household: id.row });
    }
}

#[system(over = Listed<Packed<Deliveries>>)]
fn deliver_baskets(
    id: RowId,
    recipients: Packed<Deliveries>,
    homes: Homes,
    errands: Errands,
    payment: Payment,
) {
    if id.row < recipients.count() {
        let row = recipients.at(id.row).household;
        let mut parcel = homes
            .parcels
            .claim(Unique::<Parcel>::assume(Ref::<Parcel>::new(row)));
        let units = parcel.units();
        let basket = homes.baskets.claim(parcel.basket());
        let errand = errands.at(Ref::<Errand>::new(homes.crew.stall.errand));
        let draw = PurchaseDraw {
            savings: parcel.savings_draw(),
            spending: parcel.spending_draw(),
        };
        homes.deliver(
            &homes.actors.at(Ref::<Actor>::new(row)),
            &basket,
            &errand,
            units,
            native(parcel.unit_price()),
            draw,
            comptime!(Some(payment.fund)),
        );
        parcel.set_units(0);
    }
}

#[system(over = Shopper, lanes = Search)]
fn pay_for_hauls(
    shopper: ShopperRow,
    homes: Homes,
    errands: Errands,
    budgets: Budgets,
    group: Group,
    mut control: Control,
) {
    homes.receive(
        &shopper,
        &errands,
        &budgets,
        &group,
        comptime!(Company::Crowds),
        &mut control.words,
    );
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
    served: Sums<Served>,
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
            comptime!(Handover::of(stall.side, terms.value.market)),
            units,
            sold.second(id.row),
            &mut control.words,
        );
    }
    let kind = profiles.at(Ref::beside(seller.id())).kind();
    if kind.bits() == terms.value.traded_good() {
        serve(&refusals, seller.id().row(), served.first(id.row));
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
    #[comptime] handover: Handover,
    sold: u32,
    used: u32,
    control: &mut [u32],
) {
    let good = parameters.traded_good();
    let mut cells = TradeCells::of(profiles, &seller.view(), &retail.view(), good);
    let proceeds = times32(sold, cells.price());
    let payment = MarketPayment { amount: proceeds };
    payment.collect(seller);
    let units = ticks(sold, 0);
    match comptime!(handover) {
        Handover::AtTheCounter | Handover::OnSite => {
            let purchase = Purchase {
                good: each_good(good),
                units,
            };
            purchase.sell(seller);
        }
        Handover::Shipped => {
            let consignment = Consignment {
                good: each_good(good),
                units,
            };
            consignment.ship(seller);
        }
    }
    cells.record_sale(units, control);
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
            let slot = (parameters.day + carried) % config.ring;
            book_delivery(buyer, shelf, days, slot, quantity, control);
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
        let payment = MarketPayment { amount: self.paid };
        payment.pay(buyer);
        reserve_delivery(buyer, self.escrow);
        buyer.add_cartage_payable(self.owed);
        buyer.add_road_freight(self.road);
        let consignment = Consignment {
            good: each_good(good),
            units: self.units,
        };
        consignment.book(buyer);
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
