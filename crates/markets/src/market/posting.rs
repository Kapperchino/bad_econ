use super::{
    assignment::Buyers,
    crew::Crew,
    distribution, exchange,
    feedback::serve,
    news::{Sourcings, note_supplier},
    purses::{
        Basket, BasketRow, Baskets, BudgetView, Budgets, Errand, ErrandView, Errands, Fund,
        Keepsake, Parcel, ParcelRow, Parcels, Shopper, ShopperRow, Shoppers, cell_of,
    },
    stall::{Booth, Company, Delivery, Payment, Seller, Stall, whole},
};
use crate::*;
use bad_econ_compute::parallel::reduction::checked_sum;
use bad_econ_core::{
    bundle,
    groups::Split,
    list::{List, Listed, Listing, Packed},
    operator::{MatchedTrades, Trade},
    play::Play,
    proof::advance,
    record,
    settlement::{
        BoxedPlan, Collective, Desk, Directory, Exchange, Grouped, Invoice, Invoiced, Issue,
        Issued, Issuer, ListedRows, Matched, Order, PackedRows, Paid, Plan, Receipts, Service,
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
    tables::{Actor, ActorRow, ActorView, Actors, Contacts, FirmRow, Firms, Refusals, dealer},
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
enum Parceled {}
enum Quoted {}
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

pub struct Till<'t, 'w, 'd> {
    pub trades: MatchedTrades,
    pub booth: &'t Booth<'w>,
    pub day: &'t Play<'d>,
    pub memory: SupplierMemory,
}

struct Checkout<'t, 'w> {
    booth: &'t Booth<'w>,
    memory: SupplierMemory,
}

type SharedPayment<'t, 'd> = BoxedPlan<'t, Collective<'t, 'd, Issued<Deals>>, Paid<Deals>>;

impl<'t, 'w, 'd> Till<'t, 'w, 'd> {
    pub fn settle_all<R>(
        tills: Vec<Self>,
        inspect: impl FnOnce() -> anyhow::Result<R>,
    ) -> anyhow::Result<R> {
        Self::settle(tills, strike_deals(), inspect)
    }

    pub(super) fn dealers<R>(
        tills: Vec<Self>,
        inspect: impl FnOnce() -> anyhow::Result<R>,
    ) -> anyhow::Result<R> {
        Self::settle(tills, strike_dealers_deals(), inspect)
    }

    fn settle<R>(
        tills: Vec<Self>,
        issue: Issue<Deals, impl bad_econ_core::system::System>,
        inspect: impl FnOnce() -> anyhow::Result<R>,
    ) -> anyhow::Result<R> {
        let desks = tills
            .into_iter()
            .map(|till| Desk {
                day: till.day,
                trades: till.trades,
                first_buyer: till.booth.stall.first_buyer,
                item: Checkout {
                    booth: till.booth,
                    memory: till.memory,
                },
                service: match till.booth.handover() {
                    Handover::Shipped => Service::Individual,
                    Handover::AtTheCounter | Handover::OnSite => Service::Shared,
                },
            })
            .collect::<Vec<_>>();
        issue
            .pair(record_sales())
            .settle(desks, inspect, Self::shared, |checkout| {
                checkout.booth.shipment(checkout.memory)
            })
    }

    fn shared(group: Grouped<'_, 't, 'd, Deals, Checkout<'t, 'w>>) -> SharedPayment<'t, 'd> {
        let buyer = group.first.item.booth;
        let tally = tally_purchases(group.days);
        let wallets = move |day: &Play<'_>| match buyer.stall.side {
            Buyers::Shoppers => settle_wallets(buyer.world, day),
            Buyers::Firms => {}
        };
        match buyer.company() {
            Company::Alone => tally.then(take_home()).also(wallets).boxed(),
            Company::Crowds => {
                let deliver = |booth: &'t Booth<'w>| {
                    let savings = match Delivery::of(&booth.parameters) {
                        Delivery::Savings => Some(
                            list_deliveries()
                                .pack()
                                .then(check_savings())
                                .then(share_savings()),
                        ),
                        _ => None,
                    };
                    (
                        booth.day(),
                        divide_hauls()
                            .optionally(savings)
                            .then(list_deliveries())
                            .pack()
                            .then(deliver_baskets()),
                    )
                };
                let others = group
                    .rest
                    .iter()
                    .map(|desk| deliver(desk.item.booth))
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
    ticket: Order<Deals>,
    price: u32,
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
    mut ticket: Order<Deals>,
) -> PurchaseOrder {
    let price = pricing::posted_price(
        profiles,
        &Trader::at(actors, firms, ticket.seller()),
        parameters.traded_good(),
    );
    let used = match comptime!(Handover::of(stall.side, parameters.market)) {
        Handover::AtTheCounter => ticket.units(),
        Handover::OnSite => 0u32,
        Handover::Shipped => {
            ticket.exclude_self_delivery();
            select(
                merchant(&actors.at(Ref::<Actor>::new(ticket.buyer()))),
                0u32,
                ticket.units(),
            )
        }
    };
    let orders = orders_in(
        profiles,
        comptime!(stall.side),
        ticket.buyer(),
        ticket.units(),
    );
    PurchaseOrder {
        ticket,
        price,
        used,
        orders,
    }
}

#[system(over = Listed<Trades>)]
fn strike_deals(
    actors: Actors,
    firms: Firms,
    profiles: Profiles<Reading>,
    stall: Stall,
    terms: Config<EconomyParameters>,
    matched: Matched<Deals>,
    mut control: Control,
    mut invoices: Issuer<Deals>,
) {
    let deal = matched.direct(&mut control.words);
    let order = strike(&actors, &firms, &profiles, &stall, &terms.value, deal);
    invoices.issue(
        order.ticket,
        order.price,
        order.used,
        order.orders,
        &mut control.words,
    );
}

#[system(over = Listed<Trades>)]
fn strike_dealers_deals(
    actors: Actors,
    firms: Firms,
    profiles: Profiles<Reading>,
    dealers: Directory<dealer::firm>,
    stall: Stall,
    terms: Config<EconomyParameters>,
    matched: Matched<Deals>,
    mut control: Control,
    mut invoices: Issuer<Deals>,
) {
    let deal = matched.through(&dealers, &mut control.words);
    let order = strike(&actors, &firms, &profiles, &stall, &terms.value, deal);
    invoices.issue(
        order.ticket,
        order.price,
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
        let cell = cell_of(&stall, &shoppers, bill.account().row());
        let row = select(cell.is_some(), cell.target().row(), budgets.count());
        let mut haul = budgets.claim_row(Ref::new(row));
        haul.set_bought(bill.quantity());
        haul.set_paid(bill.amount());
        haul.set_shop(bill.shop());
        haul.set_price(bill.price());
    }
}

#[cube]
fn uses_savings(errand: &ErrandView, #[comptime] delivery: Delivery) -> bool {
    match comptime!(delivery) {
        Delivery::Individual => Code::<Fund>::load(errand.fund()).is(Fund::Savings),
        Delivery::Savings => true.runtime(),
        Delivery::Income | Delivery::Restock(_) => false.runtime(),
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum HaulStep {
    Quote,
    Divide(Delivery),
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
    fn basket(&self, seat: u32) -> Ref<Basket> {
        Ref::<Basket>::new(seat)
    }

    fn member(&self, seat: u32) -> ActorRow {
        self.actors.claim_row(self.crew.member(seat))
    }

    fn wanted(&self, seat: u32, sought: At<Errand>) -> Ticks {
        ticks(self.baskets.claim_at(self.basket(seat)).wanted(sought), 0)
    }

    fn affordable(member: &ActorView, basket: &BasketRow, sought: At<Errand>, price: u64) -> Ticks {
        let left = positive(member.cash(), basket.bill());
        let wanted = ticks(basket.wanted(sought), 0);
        minimum(wanted, narrowed(quotient(native(left), price)))
    }

    fn parcel(&self, seat: u32, basket: &BasketRow, units: u32, price: u64) {
        let home = Ref::<Parcel>::beside(self.crew.member(seat));
        let mut parcel = self.parcels.claim_row(home);
        let draw = self.wallets.purchase_draw();
        parcel.set_basket(basket.own());
        parcel.set_units(units);
        parcel.set_unit_price(narrowed(price));
        parcel.set_savings_draw(draw.savings);
        parcel.set_spending_draw(draw.spending);
    }

    fn unit_price(haul: &BudgetView) -> u64 {
        max(quotient(native(haul.paid()), native(haul.bought())), 1u64)
    }

    fn quote(&self, row: u32, haul: &BudgetView, group: &Group) {
        let price = Self::unit_price(haul);
        let sought = At::<Errand>::new(self.crew.stall.errand);
        for seat in group.split(self.crew.first(row), self.crew.past(row)) {
            let mut basket = self.baskets.claim_at(self.basket(seat));
            let member = self.member(seat).view();
            let units = Self::affordable(&member, &basket, sought, price);
            basket.set_payable(0);
            self.parcel(seat, &basket, whole(units), price);
        }
    }

    fn process_haul(
        &self,
        shopper: &ShopperRow,
        errands: &Errands,
        budgets: &Budgets,
        group: &Group,
        #[comptime] step: HaulStep,
        control: &mut [u32],
    ) {
        let row = shopper.id().row();
        let errand = self.crew.stall.errand;
        let cell = shopper.cell(At::<Errand>::new(errand));
        if cell.is_some() {
            let haul = budgets.at(cell.target());
            if !equal(haul.bought(), zero()) {
                match comptime!(step) {
                    HaulStep::Quote => self.quote(row, &haul, group),
                    HaulStep::Divide(delivery) => self.unpack(
                        row,
                        &errands.at(Ref::<Errand>::new(errand)),
                        &haul,
                        group,
                        comptime!(delivery),
                        control,
                    ),
                }
            }
        }
    }

    fn payable(
        &self,
        seat: u32,
        errand: &ErrandView,
        price: u64,
        #[comptime] delivery: Delivery,
    ) -> Ticks {
        let basket = self.baskets.claim_at(self.basket(seat));
        let member = self.member(seat).view();
        let sought = At::<Errand>::new(errand.id().row());
        let mut units = Self::affordable(&member, &basket, sought, price);
        if uses_savings(errand, delivery) && !equal(units, zero()) {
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
        #[comptime] delivery: Delivery,
        control: &mut [u32],
    ) {
        let sought = At::<Errand>::new(errand.id().row());
        let price = Self::unit_price(haul);
        let past = self.crew.past(row);
        let mut payable = 0u64;
        for seat in group.split(self.crew.first(row), past) {
            let units = match comptime!(delivery) {
                Delivery::Savings => ticks(self.baskets.claim_at(self.basket(seat)).payable(), 0),
                _ => {
                    let units = self.payable(seat, errand, price, delivery);
                    self.baskets
                        .claim_at(self.basket(seat))
                        .set_payable(whole(units));
                    units
                }
            };
            payable += native(units);
        }
        let payable = narrowed(group.sum64(payable));
        if lt(haul.wanted(), payable) || lt(haul.wanted(), haul.bought()) {
            KernelFaults::new(comptime!(FaultFlags::UNSETTLED_COMMITMENTS)).record(control);
        }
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
                payable = ticks(self.baskets.claim_at(self.basket(seat)).payable(), 0);
                unpaid = minus(self.wanted(seat, sought), payable);
            }
            let taken = plus(
                own.next_across(payable, group),
                lent.next_across(unpaid, group),
            )
            .value;
            let bill = bills.next_across(taken, group);
            if !equal(taken, zero()) {
                let mut basket = self.baskets.claim_at(self.basket(seat));
                let bill = min(native(bill), native(payable) * price);
                basket.set_bill(plus(basket.bill(), narrowed(bill)).record(control));
                self.stow(seat, errand, haul, taken);
                match comptime!(delivery) {
                    Delivery::Individual => self.deliver(
                        &self.member(seat).view(),
                        &basket,
                        errand,
                        whole(taken),
                        price,
                        self.wallets.purchase_draw(),
                        comptime!(Delivery::Individual),
                    ),
                    Delivery::Savings => {
                        let home = Ref::<Parcel>::beside(self.crew.member(seat));
                        self.parcels.claim_row(home).set_units(whole(taken));
                    }
                    Delivery::Income | Delivery::Restock(_) => {
                        self.parcel(seat, &basket, whole(taken), price)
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
        #[comptime] delivery: Delivery,
    ) {
        let savings = uses_savings(errand, delivery);
        let good = match comptime!(delivery) {
            Delivery::Restock(staple) => comptime!(staple).runtime(),
            _ => errand.good(),
        };
        if savings {
            let plan = consumption::savings_plan(&self.config, member, basket.goal());
            self.wallets
                .spend_drawn(member.id().row(), &plan, good, units, price, draw);
        } else {
            let coal = good == good_word(Good::Coal);
            let fuel = coal || good == good_word(Good::Wood);
            let heating = select(coal, basket.coal_target(), basket.wood_target());
            let restock = Restock {
                target: select(fuel, heating, basket.bread_target()),
                cycle: select(fuel, zero(), basket.bread_cycle()),
            };
            self.wallets
                .sell_drawn(member, good, &restock, units, price, draw);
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
            member.own(),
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
            let own = min(
                native(self.baskets.claim_at(self.basket(seat)).bill()),
                cash,
            );
            covered = checked_sum(covered, own, control);
            spare = checked_sum(spare, cash - own, control);
        }
        let collected = group.checked_sum64(covered, control);
        let missing = owed - min(owed, collected);
        let spare = group.checked_sum64(spare, control);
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
                own = minimum(self.baskets.claim_at(self.basket(seat)).bill(), cash);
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
                            comptime!(Delivery::Individual),
                            control,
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
#[transition(Tallied -> Parceled)]
fn divide_hauls(
    mut control: Control,
    payment: Payment,
    shopper: ShopperRow,
    homes: Homes,
    errands: Errands,
    budgets: Budgets,
    group: Group,
) {
    let step = comptime!(match payment.delivery {
        Delivery::Savings => HaulStep::Quote,
        delivery => HaulStep::Divide(delivery),
    });
    homes.process_haul(
        &shopper,
        &errands,
        &budgets,
        &group,
        comptime!(step),
        &mut control.words,
    );
}

#[system(over = Listed<Packed<Deliveries>>)]
#[transition(PackedRows<Deliveries> -> Quoted)]
fn check_savings(id: RowId, recipients: Packed<Deliveries>, homes: Homes) {
    if id.row < recipients.count() {
        let recipient = recipients.at(id.row).parcel;
        let row = recipient.row();
        let mut parcel = homes.parcels.claim(recipient);
        let mut basket = homes.baskets.claim(parcel.basket());
        let member = homes.actors.at(Ref::<Actor>::new(row));
        let plan = consumption::savings_plan(&homes.config, &member, basket.goal());
        let units = homes.wallets.savings_drawn(
            row,
            &plan,
            native(parcel.unit_price()),
            parcel.savings_draw(),
        );
        basket.set_payable(min(whole(units), parcel.units()));
        parcel.set_units(0);
    }
}

#[system(over = Shopper, lanes = Search)]
#[transition(Quoted -> Parceled)]
fn share_savings(
    mut control: Control,
    shopper: ShopperRow,
    homes: Homes,
    errands: Errands,
    budgets: Budgets,
    group: Group,
) {
    homes.process_haul(
        &shopper,
        &errands,
        &budgets,
        &group,
        comptime!(HaulStep::Divide(Delivery::Savings)),
        &mut control.words,
    );
}

#[system(over = Parcel)]
#[transition(Parceled -> ListedRows<Deliveries>)]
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
            comptime!(payment.delivery),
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
    mut seller: ActorRow,
    firms: Firms,
    mut control: Control,
    stall: Stall,
    terms: Config<EconomyParameters>,
    receipts: Receipts<Deals>,
    mut refusals: Refusals,
) {
    let sale = receipts.collect();
    let payment = MarketPayment {
        amount: sale.amount(),
    };
    payment.collect(&mut seller);
    let seat = sale.seller();
    let mut retail = firms.beside(&seller);
    if sale.units() > 0 {
        sell(
            &profiles,
            &mut seller,
            &retail,
            &terms.value,
            comptime!(Handover::of(stall.side, terms.value.market)),
            sale.units(),
            sale.used(),
            &mut control.words,
        );
    }
    let kind = profiles.at(Ref::beside(seller.id())).kind();
    if kind.bits() == terms.value.traded_good() {
        serve(&refusals, seat, sale.orders());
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
    units: u32,
    used: u32,
    control: &mut [u32],
) {
    let good = parameters.traded_good();
    let mut cells = TradeCells::of(profiles, &seller.view(), &retail.view(), good);
    let units = ticks(units, 0);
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
        let count = max(native(self.units), 1u64);
        let whole = quotient(native(cost), count);
        let delivered = narrowed(whole + u64::cast_from(whole * count != native(cost)));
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
        let claim = bill.account();
        let first = claim.row();
        let mut buyer = actors.claim_row(claim.target());
        let mut receipt = Receipt::new(bill.quantity(), bill.amount());
        let mut supplier = first;
        let mut farthest = 0u32;
        let buyer_at = profiles.at(Ref::beside(buyer.id())).location();
        for row in bill.start()..bill.end() {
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
            note_supplier(&config, &sourcings, claim, supplier, good);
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
