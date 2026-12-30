use super::{
    assignment::Buyers,
    crew::Crew,
    distribution, exchange,
    feedback::serve,
    news::{Sourcings, note_supplier},
    purses::{
        Basket, BasketRow, Baskets, Budget, BudgetView, Budgets, Errand, ErrandView, Errands, Fund,
        Keepsake, Parcel, ParcelRow, Parcels, Shopper, ShopperRow, Shoppers, cell_of,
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
    proof::advance,
    record,
    settlement::{
        BoxedPlan, Desk, Exchange, Grouped, Invoice, Invoiced, Issue, Issued, Issuer, ListedRows,
        PackedRows, Paid, Plan, Receipts, Sale, Service,
    },
    system,
    system::{Config, Group, RowId},
    table::{At, Reading, Ref, Unique},
};
use bad_econ_domain::enterprise::FoodAccess;
use bad_econ_world::{
    business::{merchant, record_input_cost},
    columns::TradeCells,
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
    parcel: Unique<Parcel>,
}

struct Deliveries;

impl List for Deliveries {
    type Row = Recipient;
}

impl List for Trades {
    type Row = Trade;
}

impl List for Deals {
    type Row = Invoice;
}

impl Exchange for Deals {
    type Source = Trades;
    type Seller = Seller;
    type Account = Actor;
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

enum Tallied {}
enum Divided {}
enum Delivered {}

impl Booth<'_> {
    fn handover(&self) -> Handover {
        Handover::of(self.stall.side, self.parameters.market)
    }

    fn shipment(
        &self,
        memory: SupplierMemory,
    ) -> Plan<Issued<Deals>, Paid<Deals>, impl FnOnce(&Play<'_>) + use<>> {
        let remember = match (
            self.world.config().commercial_networks.is_disabled(),
            memory,
        ) {
            (false, SupplierMemory::Kept) => Some(remember_suppliers()),
            _ => None,
        };
        receive_trades().optionally(remember)
    }
}

#[derive(Clone, Copy)]
pub struct Till<'t, 'w, 'd> {
    pub booth: &'t Booth<'w>,
    pub day: &'t Play<'d>,
    pub memory: SupplierMemory,
}

impl<'t, 'w, 'd> Till<'t, 'w, 'd> {
    pub fn settle_all<R>(
        tills: &[Self],
        inspect: impl FnOnce() -> anyhow::Result<R>,
    ) -> anyhow::Result<R> {
        Self::settle(tills, strike_deals(), inspect)
    }

    pub(super) fn dealers<R>(
        tills: &[Self],
        inspect: impl FnOnce() -> anyhow::Result<R>,
    ) -> anyhow::Result<R> {
        Self::settle(tills, strike_dealers_deals(), inspect)
    }

    fn settle<R>(
        tills: &[Self],
        issue: Issue<Deals, impl bad_econ_core::system::System>,
        inspect: impl FnOnce() -> anyhow::Result<R>,
    ) -> anyhow::Result<R> {
        let desks = tills
            .iter()
            .map(|till| Desk {
                day: till.day,
                item: *till,
                service: match till.booth.handover() {
                    Handover::Shipped => Service::Individual,
                    Handover::AtTheCounter | Handover::OnSite => Service::Shared,
                },
            })
            .collect::<Vec<_>>();
        issue
            .pair(record_sales())
            .settle(&desks, inspect, Self::shared, |till| {
                till.booth.shipment(till.memory)
            })
    }

    fn shared(group: Grouped<'_, 't, 'd, Self>) -> BoxedPlan<'t, Issued<Deals>, Paid<Deals>> {
        let buyer = group.first.item;
        let days = std::iter::once(buyer.day).chain(group.rest.iter().map(|desk| desk.day));
        let tally = tally_purchases(Play::together(days));
        let wallets = move |day: &Play<'_>| match buyer.booth.stall.side {
            Buyers::Shoppers => settle_wallets(buyer.booth.world, day),
            Buyers::Firms => {}
        };
        match buyer.booth.company() {
            Company::Alone => tally.then(take_home()).also(wallets).boxed(),
            Company::Crowds => {
                let deliver = |till: Self| {
                    (
                        till.booth.day(),
                        divide_hauls()
                            .then(list_deliveries())
                            .pack()
                            .then(deliver_baskets()),
                    )
                };
                let others = group
                    .rest
                    .iter()
                    .map(|desk| deliver(desk.item))
                    .collect::<Vec<_>>();
                tally
                    .then_each(deliver(buyer), others)
                    .then(pay_for_hauls())
                    .also(wallets)
                    .boxed()
            }
        }
    }
}

#[derive(CubeType)]
struct PurchaseOrder {
    ticket: Invoice,
    used: u32,
    orders: u32,
}

#[cube]
fn strike(
    actors: &Actors,
    firms: &Firms,
    profiles: &Profiles<Reading>,
    stall: &Stall,
    parameters: &EconomyParameters,
    deal: &Trade,
    control: &mut [u32],
) -> PurchaseOrder {
    let price = pricing::posted_price(
        profiles,
        &Trader::at(actors, firms, deal.offer),
        parameters.traded_good(),
    );
    let mut ticket = Invoice::from_trade(deal, price, control);
    let used = match comptime!(Handover::of(stall.side, parameters.market)) {
        Handover::AtTheCounter => ticket.units,
        Handover::OnSite => 0u32,
        Handover::Shipped => {
            ticket.units = deal.units_between(deal.claim, deal.offer);
            select(
                merchant(&actors.at(Ref::<Actor>::new(deal.claim))),
                0u32,
                ticket.units,
            )
        }
    };
    let orders = orders_in(profiles, comptime!(stall.side), deal.claim, ticket.units);
    PurchaseOrder {
        ticket,
        used,
        orders,
    }
}

#[system(over = Listed<Trades>)]
fn strike_deals(
    id: RowId,
    actors: Actors,
    firms: Firms,
    profiles: Profiles<Reading>,
    stall: Stall,
    terms: Config<EconomyParameters>,
    trades: Listed<Trades>,
    mut control: Control,
    mut invoices: Issuer<Deals>,
) {
    let trade = trades.at(id.row);
    let deal = Trade {
        claim: stall.first_buyer + trade.claim,
        offer: stall.first_seller + trade.offer,
        amount: trade.amount,
    };
    let order = strike(
        &actors,
        &firms,
        &profiles,
        &stall,
        &terms.value,
        &deal,
        &mut control.words,
    );
    invoices.issue(
        stall.first_seller,
        order.ticket,
        order.used,
        order.orders,
        &mut control.words,
    );
}

#[system(over = Listed<Trades>)]
fn strike_dealers_deals(
    id: RowId,
    actors: Actors,
    firms: Firms,
    profiles: Profiles<Reading>,
    dealers: Dealers,
    stall: Stall,
    terms: Config<EconomyParameters>,
    trades: Listed<Trades>,
    mut control: Control,
    mut invoices: Issuer<Deals>,
) {
    let trade = trades.at(id.row);
    let deal = Trade {
        claim: dealers.at(Ref::<Dealer>::new(trade.claim)).firm().row(),
        offer: stall.first_seller + trade.offer,
        amount: trade.amount,
    };
    let order = strike(
        &actors,
        &firms,
        &profiles,
        &stall,
        &terms.value,
        &deal,
        &mut control.words,
    );
    invoices.issue(
        stall.first_seller,
        order.ticket,
        order.used,
        order.orders,
        &mut control.words,
    );
}

#[system(over = Listed<Deals>)]
#[transition(batch Issued<Deals> -> Tallied)]
fn tally_purchases(
    mut control: Control,
    stall: Stall,
    shoppers: Shoppers,
    budgets: Budgets,
    invoices: Invoiced<Deals>,
) {
    let bill = invoices.collect(&mut control.words);
    if bill.leads() {
        let cell = cell_of(&stall, &shoppers, bill.buyer).target();
        let mut haul = budgets.claim(Unique::<Budget>::assume(cell));
        haul.set_bought(bill.quantity);
        haul.set_paid(bill.amount);
        haul.set_shop(bill.shop);
        haul.set_price(bill.price);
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
        self.actors.claim(self.crew.member(seat))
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
                        let home = Unique::<Parcel>::beside(self.crew.member(seat));
                        let mut parcel = self.parcels.claim(home);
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
        let collected = group.sum64(covered);
        let missing = owed - min(owed, collected);
        let spare = group.sum64(spare);
        if collected > owed || missing > spare {
            KernelFaults::new(comptime!(FaultFlags::UNSETTLED_COMMITMENTS)).record(control);
        }
        let mut chipped = Split::new(narrowed(min(missing, spare)), narrowed(spare));
        for first in range_stepped(self.crew.first(row), past, group.width()) {
            let seat = first + group.lane();
            let seated = seat < past;
            let mut left = zero();
            let mut own = zero();
            let mut cash = zero();
            if seated {
                cash = self.member(seat).cash();
                own = minimum(self.baskets.claim(self.basket(seat)).bill(), cash);
                left = minus(cash, own);
            }
            let chip = chipped.next_across(left, group);
            if seated {
                let charge = advance(own, chip, cash);
                if !equal(chip, charge.share) {
                    KernelFaults::new(comptime!(FaultFlags::UNSETTLED_COMMITMENTS)).record(control);
                }
                let payment = MarketPayment {
                    amount: charge.through,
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
        let mut owed = zero();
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
                    owed = plus(owed, haul.paid()).record(control);
                }
            }
        }
        if !equal(owed, zero()) {
            self.pay(row, native(owed), group, control);
        }
    }
}

#[system(over = Shopper)]
#[transition(Tallied -> Paid<Deals>)]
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
#[transition(Tallied -> Divided)]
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
#[transition(Divided -> ListedRows<Deliveries>)]
fn list_deliveries(parcel: ParcelRow, mut recipients: Listing<Deliveries>) {
    if parcel.units() > 0 {
        recipients.list(Recipient {
            parcel: parcel.own(),
        });
    }
}

#[system(over = Listed<Packed<Deliveries>>)]
#[transition(PackedRows<Deliveries> -> Delivered)]
fn deliver_baskets(
    id: RowId,
    recipients: Packed<Deliveries>,
    homes: Homes,
    errands: Errands,
    payment: Payment,
) {
    if id.row < recipients.count() {
        let recipient = recipients.at(id.row).parcel;
        let row = recipient.row();
        let mut parcel = homes.parcels.claim(recipient);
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
#[transition(Delivered -> Paid<Deals>)]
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
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    firms: Firms,
    mut control: Control,
    stall: Stall,
    terms: Config<EconomyParameters>,
    receipts: Receipts<Deals>,
    mut refusals: Refusals,
) {
    let sale = receipts.collect(stall.first_seller);
    let seat = sale.seller;
    let mut seller = actors.claim(seat);
    let mut retail = firms.claim_of(seat);
    if sale.units > 0 {
        sell(
            &profiles,
            &mut seller,
            &retail,
            &terms.value,
            comptime!(Handover::of(stall.side, terms.value.market)),
            &sale,
            &mut control.words,
        );
    }
    let kind = profiles.at(Ref::beside(seller.id())).kind();
    if kind.bits() == terms.value.traded_good() {
        serve(&refusals, seat, sale.orders);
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
    sale: &Sale<Actor>,
    control: &mut [u32],
) {
    let good = parameters.traded_good();
    let mut cells = TradeCells::of(profiles, &seller.view(), &retail.view(), good);
    let payment = MarketPayment {
        amount: sale.amount,
    };
    payment.collect(seller);
    let units = ticks(sale.units, 0);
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
    if sale.used > 0 && !profiles.at(Ref::beside(seller.id())).kind().is_household() {
        seller.add_retail_sold_final(each_good(good), ticks(sale.used, 0));
    }
}

#[derive(CubeType)]
struct Receipt {
    units: Ticks,
    paid: Ticks,
    escrow: Ticks,
    owed: Ticks,
}

#[cube]
impl Receipt {
    fn new(units: Ticks, paid: Ticks) -> Receipt {
        Receipt {
            units,
            paid,
            escrow: zero(),
            owed: zero(),
        }
    }

    fn book(
        &mut self,
        config: &EconomyConfig,
        buyer: &mut ActorRow,
        parameters: &EconomyParameters,
        lot: &Invoice,
        trip: u32,
        control: &mut [u32],
    ) {
        let units = lot.units;
        if units > 0 {
            let good = parameters.traded_good();
            let quantity = ticks(units, 0);
            let days = ceildiv(trip, config.shipment_speed);
            let consignment = Consignment {
                good: each_good(good),
                units: quantity,
            };
            consignment.book(buyer, parameters.day, days, config.ring);
            let prepaid = cartage::prepaid(config, good, days);
            let unfunded = cartage::deposit(config, good, days) - prepaid;
            self.escrow = plus(self.escrow, times32(units, prepaid)).record(control);
            self.owed = plus(self.owed, times32(units, unfunded)).record(control);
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
        let charge = advance(self.paid, self.escrow, buyer.cash());
        let cost = charge.through;
        if !equal(charge.before, self.paid) || !equal(charge.share, self.escrow) {
            KernelFaults::new(comptime!(FaultFlags::UNSETTLED_COMMITMENTS)).record(control);
        }
        let payment = MarketPayment {
            amount: charge.before,
        };
        payment.pay(buyer);
        reserve_delivery(buyer, charge.share);
        buyer.add_cartage_payable(self.owed);
        let delivered = CheckedTicks::ceiling_ratio(cost, 1, max(self.units.extract(LOW_WORD), 1))
            .record(control);
        record_input_cost(buyer, retail, profiles, good, delivered);
    }
}

#[system(over = Listed<Deals>)]
#[transition(Issued<Deals> -> Paid<Deals>)]
fn receive_trades(
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    firms: Firms,
    mut control: Control,
    mut rings: RingGoods,
    sourcings: Sourcings,
    terms: Config<EconomyParameters>,
    invoices: Invoiced<Deals>,
) {
    let bill = invoices.collect(&mut control.words);
    if bill.leads() {
        let first = bill.buyer;
        let claim = bill.account();
        let mut buyer = actors.claim(claim);
        let mut receipt = Receipt::new(bill.quantity, bill.amount);
        let mut supplier = first;
        let mut farthest = 0u32;
        let buyer_at = profiles.at(Ref::beside(buyer.id())).location();
        for row in bill.start..bill.end {
            let lot = bill.at(row);
            let trip = buyer_at.distance(&profiles.at(Ref::new(lot.offer)).location());
            receipt.book(
                &config,
                &mut buyer,
                &terms.value,
                &lot,
                trip,
                &mut control.words,
            );
            supplier = select(trip > farthest, lot.offer, supplier);
            farthest = max(farthest, trip);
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
#[transition(Paid<Deals> -> Paid<Deals>)]
fn remember_suppliers(
    id: RowId,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    tables: MarketTables,
    contacts: Contacts,
    terms: Config<EconomyParameters>,
    deals: Listed<Deals>,
    group: Group,
) {
    let deals = deals.invoices();
    let good = terms.value.traded_good();
    let mut row = id.row;
    if deals.leads(row) {
        let buyer = deals.trade(row).claim;
        if !profiles.at(Ref::new(buyer)).kind().is_household() {
            let mut book =
                exchange::AddressBook::open(&config, &contacts, buyer, terms.value.day, &group);
            while deals.holds(row, buyer) {
                let deal = deals.at(row);
                if deal.offer != buyer {
                    let bill = deal.value();
                    book.record(
                        &config,
                        &tables,
                        &contacts,
                        &exchange::Trade {
                            buyer,
                            peer: deal.offer,
                            quantity: bill.quantity,
                            value: bill.amount,
                        },
                        exchange::Connection::code(good, comptime!(exchange::Connection::Supplier)),
                    );
                }
                row += 1;
            }
        }
    }
}
