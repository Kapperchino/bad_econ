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
use bad_econ_core::fault::{self, reject};
use bad_econ_core::{
    bundle,
    list::{List, Listed},
    model,
    operator::{MatchedTrades, Trade},
    play::Play,
    proof::advance,
    settlement::{
        BoxedPlan, Collective, Desk, Directory, Exchange, Grouped, Invoice, Invoiced, Issue,
        Issued, Issuer, Matched, Order, Paid, Plan, Receipts, Service,
    },
    system::{Config, RowId},
    table::{At, Reading, Ref},
};
use bad_econ_domain::enterprise::FoodAccess;
use bad_econ_world::host::UnsettledCommitments;
use bad_econ_world::{
    business::{merchant, record_input_cost},
    columns::TradeCells,
    purses::{PurchaseDraw, Restock, Wallets, settle_wallets},
    stock::each_good,
    tables::{Actor, ActorRow, ActorView, Actors, Contacts, FirmRow, Firms, Refusals, dealer},
};
use bad_econ_world::{
    posting::reserve_delivery,
    trade::{Consignment, MarketPayment, Purchase},
};
use eligibility::Trader;

#[cfg(feature = "distributed-wallets")]
use bad_econ_core::groups::Ranks;
#[cfg(feature = "distributed-wallets")]
use bad_econ_world::{purses::SavingsPurchase, tables::Band};

pub struct Trades;
pub struct Deals;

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

#[calculation]
pub(super) fn orders_in(
    profiles: &Profiles<Reading>,
    #[fixed] side: Buyers,
    buyer: u32,
    units: u32,
) -> u32 {
    match const { side } {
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
                    let delivery = Delivery::of(&booth.parameters);
                    let savings = match delivery {
                        Delivery::Savings => Some(check_savings().then(share_savings())),
                        _ => None,
                    };
                    let parcels = divide_hauls().optionally(savings);
                    #[cfg(feature = "distributed-wallets")]
                    let parcels = {
                        let wallets = match delivery {
                            Delivery::Savings => Some(deliver_wallets()),
                            _ => None,
                        };
                        parcels.optionally(wallets)
                    };
                    (booth.day(), parcels.then(deliver_baskets()))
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

#[value]
struct PurchaseOrder {
    ticket: Order<Deals>,
    price: u32,
    used: u32,
    orders: u32,
}

#[calculation]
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
    let used = match const { Handover::of(stall.side, parameters.market) } {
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
        const { stall.side },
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

#[model(Listed<Trades>)]
fn strike_deals(
    actors: Actors,
    firms: Firms,
    profiles: Profiles<Reading>,
    stall: Stall,
    terms: Config<EconomyParameters>,
    matched: Matched<Deals>,
    mut invoices: Issuer<Deals>,
) {
    let deal = matched.direct();
    let order = strike(&actors, &firms, &profiles, &stall, &terms.value, deal);
    invoices.issue(order.ticket, order.price, order.used, order.orders);
}

#[model(Listed<Trades>)]
fn strike_dealers_deals(
    actors: Actors,
    firms: Firms,
    profiles: Profiles<Reading>,
    dealers: Directory<dealer::firm>,
    stall: Stall,
    terms: Config<EconomyParameters>,
    matched: Matched<Deals>,
    mut invoices: Issuer<Deals>,
) {
    let deal = matched.through(&dealers);
    let order = strike(&actors, &firms, &profiles, &stall, &terms.value, deal);
    invoices.issue(order.ticket, order.price, order.used, order.orders);
}

#[model(Listed<Deals>)]
#[transition(batch Issued<Deals> -> Tallied)]
fn tally_purchases(stall: Stall, shoppers: Shoppers, budgets: Budgets, invoices: Invoiced<Deals>) {
    let bill = invoices.collect();
    if bill.leads() {
        let cell = cell_of(&stall, &shoppers, bill.account().row());
        let row = select(cell.is_some(), cell.target().row(), budgets.count());
        let mut haul = budgets.edit(Ref::new(row));
        haul.set_bought(bill.quantity());
        haul.set_paid(bill.amount());
        haul.set_shop(bill.shop());
        haul.set_price(bill.price());
    }
}

#[calculation]
fn uses_savings(errand: &ErrandView, #[fixed] delivery: Delivery) -> bool {
    match const { delivery } {
        Delivery::Individual => Code::<Fund>::load(errand.fund).is(Fund::Savings),
        Delivery::Savings => true,
        Delivery::Income | Delivery::Restock(_) => false,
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

#[calculation]
impl Homes {
    fn basket(&self, seat: u32) -> Ref<Basket> {
        Ref::<Basket>::new(seat)
    }

    fn member(&self, seat: u32) -> ActorRow {
        self.actors.edit(self.crew.member(seat))
    }

    fn wanted(&self, seat: u32, sought: At<Errand>) -> Ticks {
        ticks(self.baskets.edit(self.basket(seat)).wanted(sought), 0)
    }

    fn affordable(member: &ActorView, basket: &BasketRow, sought: At<Errand>, price: u64) -> Ticks {
        let left = positive(member.cash, basket.bill);
        let wanted = ticks(basket.wanted[sought], 0);
        minimum(wanted, narrowed(quotient(native(left), price)))
    }

    fn parcel(&self, seat: u32, basket: &BasketRow, units: u32, price: u64) {
        let home = Ref::<Parcel>::beside(self.crew.member(seat));
        let mut parcel = self.parcels.edit(home);
        let draw = self.wallets.purchase_draw();
        parcel.set_basket(basket.own());
        parcel.set_units(units);
        parcel.set_unit_price(narrowed(price));
        parcel.set_savings_draw(draw.savings);
        parcel.set_spending_draw(draw.spending);
    }

    fn unit_price(haul: &BudgetView) -> u64 {
        max(quotient(native(haul.paid), native(haul.bought)), 1u64)
    }

    fn quote(&self, row: u32, haul: &BudgetView) {
        let price = Self::unit_price(haul);
        let sought = At::<Errand>::new(self.crew.stall.errand);
        (self.crew.first(row)..self.crew.past(row)).for_each(|seat| {
            let mut basket = self.baskets.edit(self.basket(seat));
            let member = self.member(seat).view();
            let units = Self::affordable(&member, &basket, sought, price);
            basket.set_payable(0);
            self.parcel(seat, &basket, whole(units), price);
        });
    }

    fn process_haul(
        &self,
        shopper: &ShopperRow,
        errands: &Errands,
        budgets: &Budgets,
        #[fixed] step: HaulStep,
    ) {
        let row = shopper.id().row();
        let errand = self.crew.stall.errand;
        let cell = shopper.cell[At::<Errand>::new(errand)];
        if cell.is_some() {
            let haul = budgets.at(cell.target());
            if !equal(haul.bought(), zero()) {
                match const { step } {
                    HaulStep::Quote => self.quote(row, &haul),
                    HaulStep::Divide(delivery) => self.unpack(
                        row,
                        &errands.at(Ref::<Errand>::new(errand)),
                        &haul,
                        const { delivery },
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
        #[fixed] delivery: Delivery,
    ) -> Ticks {
        let basket = self.baskets.edit(self.basket(seat));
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
        #[fixed] delivery: Delivery,
    ) {
        let sought = At::<Errand>::new(errand.id().row());
        let price = Self::unit_price(haul);
        let past = self.crew.past(row);
        let available = (self.crew.first(row)..past)
            .map(|seat| {
                let units = match const { delivery } {
                    Delivery::Savings => ticks(self.baskets.edit(self.basket(seat)).payable(), 0),
                    _ => {
                        let units = self.payable(seat, errand, price, delivery);
                        self.baskets
                            .edit(self.basket(seat))
                            .set_payable(whole(units));
                        units
                    }
                };
                native(units)
            })
            .sum::<u64>();
        let payable = narrowed(available);
        if lt(haul.wanted, payable) || lt(haul.wanted, haul.bought) {
            reject::<UnsettledCommitments>();
        }
        let covered = minimum(haul.bought, payable);
        (self.crew.first(row)..past)
            .allocate(native(covered), native(payable), |seat| {
                self.available(seat)
            })
            .allocate(
                native(minus(haul.bought, covered)),
                native(minus(haul.wanted, payable)),
                |seat, _| native(self.wanted(seat, sought)) - self.available(seat),
            )
            .allocate(native(haul.paid), native(haul.bought), |_, own, lent| {
                own + lent
            })
            .for_each(|seat, own, lent, apportioned| {
                let taken = narrowed(own + lent);
                if !equal(taken, zero()) {
                    let mut basket = self.baskets.edit(self.basket(seat));
                    let bill = min(apportioned, self.available(seat) * price);
                    basket.set_bill(bad_econ_core::fault::checked(plus(
                        basket.bill(),
                        narrowed(bill),
                    )));
                    self.stow(seat, errand, haul, taken);
                    match const { delivery } {
                        Delivery::Individual => self.deliver(
                            &self.member(seat).view(),
                            &basket,
                            errand,
                            whole(taken),
                            price,
                            self.wallets.purchase_draw(),
                            const { Delivery::Individual },
                        ),
                        Delivery::Savings => {
                            let home = Ref::<Parcel>::beside(self.crew.member(seat));
                            self.parcels.edit(home).set_units(whole(taken));
                        }
                        Delivery::Income | Delivery::Restock(_) => {
                            self.parcel(seat, &basket, whole(taken), price)
                        }
                    }
                }
            });
    }

    fn available(&self, seat: u32) -> u64 {
        self.baskets.edit(self.basket(seat)).payable() as u64
    }

    fn deliver(
        &self,
        member: &ActorView,
        basket: &BasketRow,
        errand: &ErrandView,
        units: u32,
        price: u64,
        draw: PurchaseDraw,
        #[fixed] delivery: Delivery,
    ) {
        let savings = uses_savings(errand, delivery);
        let good = match const { delivery } {
            Delivery::Restock(staple) => const { staple },
            _ => errand.good,
        };
        if savings {
            let plan = consumption::savings_plan(&self.config, member, basket.goal);
            self.wallets
                .spend_drawn(member.id().row(), &plan, good, units, price, draw);
        } else {
            let coal = good == good_word(Good::Coal);
            let fuel = coal || good == good_word(Good::Wood);
            let heating = select(coal, basket.coal_target, basket.wood_target);
            let restock = Restock {
                target: select(fuel, heating, basket.bread_target),
                cycle: select(fuel, zero(), basket.bread_cycle),
            };
            self.wallets
                .sell_drawn(member, good, &restock, units, price, draw);
        }
    }

    fn stow(&self, seat: u32, errand: &ErrandView, haul: &BudgetView, taken: Ticks) {
        let mut member = self.member(seat);
        let good = errand.good;
        let purchase = Purchase {
            good: each_good(good),
            units: taken,
        };
        purchase.collect(&mut member);
        let keepsake = Code::<Keepsake>::load(errand.keepsake);
        if keepsake.is(Keepsake::Meal) {
            member.set_food_price(ticks(haul.price, 0));
            member.set_bread_shop(ticks(haul.shop + 1, 0));
            member.set_code::<FoodAccess>(Code::<FoodAccess>::of(FoodAccess::Satisfied));
        }
        if keepsake.is(Keepsake::Materials)
            && self
                .profiles
                .at(Ref::beside(member.id()))
                .kind()
                .produces(Good::Housing)
        {
            member.set_first_input_cost(ticks(haul.price, 0));
        }
        note_supplier(&self.config, &self.sourcings, member.own(), haul.shop, good);
    }

    fn contribution(&self, seat: u32) -> u64 {
        min(
            native(self.baskets.edit(self.basket(seat)).bill()),
            native(self.member(seat).cash()),
        )
    }

    fn spare(&self, seat: u32) -> u64 {
        native(self.member(seat).cash()) - self.contribution(seat)
    }

    fn pay(&self, row: u32, owed: u64) {
        let first = self.crew.first(row);
        let past = self.crew.past(row);
        let collected = (first..past)
            .map(|seat| self.contribution(seat))
            .sum::<u64>();
        let spare = (first..past).map(|seat| self.spare(seat)).sum::<u64>();
        let missing = owed - min(owed, collected);
        if collected > owed || missing > spare {
            reject::<UnsettledCommitments>();
        }
        (first..past)
            .allocate(min(missing, spare), spare, |seat| self.spare(seat))
            .for_each(|seat, amount| {
                let cash = self.member(seat).cash();
                let own = narrowed(self.contribution(seat));
                let chip = narrowed(amount);
                let charge = advance(own, chip, cash);
                if !equal(chip, charge.share) {
                    reject::<UnsettledCommitments>();
                }
                let payment = MarketPayment {
                    amount: charge.through,
                };
                payment.pay(&mut self.member(seat));
            });
    }

    fn receive(
        &self,
        shopper: &ShopperRow,
        errands: &Errands,
        budgets: &Budgets,
        #[fixed] company: Company,
    ) {
        let row = shopper.id().row();
        let mut owed = zero();
        for errand in 0..errands.count() {
            let cell = shopper.cell[At::<Errand>::new(errand)];
            if cell.is_some() {
                let haul = budgets.at(cell.target());
                if !equal(haul.bought(), zero()) {
                    if const { company == Company::Alone } {
                        self.unpack(
                            row,
                            &errands.at(Ref::<Errand>::new(errand)),
                            &haul,
                            const { Delivery::Individual },
                        );
                    }
                    owed = bad_econ_core::fault::checked(plus(owed, haul.paid()));
                }
            }
        }
        if !equal(owed, zero()) {
            self.pay(row, native(owed));
        }
    }
    #[model]
    #[transition(Tallied -> Parceled)]
    fn divide_hauls(
        &self,
        payment: Payment,
        shopper: &Shopper,

        errands: Errands,
        budgets: Budgets,
    ) {
        let step = const {
            match payment.delivery {
                Delivery::Savings => HaulStep::Quote,
                delivery => HaulStep::Divide(delivery),
            }
        };
        self.process_haul(&shopper, &errands, &budgets, const { step });
    }

    #[model]
    #[transition(Quoted -> Parceled)]
    fn share_savings(&self, shopper: &Shopper, errands: Errands, budgets: Budgets) {
        self.process_haul(
            &shopper,
            &errands,
            &budgets,
            const { HaulStep::Divide(Delivery::Savings) },
        );
    }

    #[model]
    #[transition(Delivered -> Paid<Deals>)]
    fn pay_for_hauls(&self, shopper: &Shopper, errands: Errands, budgets: Budgets) {
        self.receive(&shopper, &errands, &budgets, const { Company::Crowds });
    }
}

#[model]
#[transition(Tallied -> Paid<Deals>)]
fn take_home(shopper: &Shopper, homes: Homes, errands: Errands, budgets: Budgets) {
    homes.receive(&shopper, &errands, &budgets, const { Company::Alone });
}

#[model]
#[transition(Parceled -> Quoted)]
fn check_savings(parcel: &mut Parcel, homes: Homes) {
    if parcel.units > 0 {
        let row = parcel.id().row();
        let mut basket = homes.baskets.edit(parcel.basket);
        let member = homes.actors.at(Ref::<Actor>::new(row));
        let plan = consumption::savings_plan(&homes.config, &member, basket.goal());
        let units =
            homes
                .wallets
                .savings_drawn(row, &plan, native(parcel.unit_price), parcel.savings_draw);
        basket.set_payable(min(whole(units), parcel.units));
        parcel.units = 0;
    }
}

#[cfg(feature = "distributed-wallets")]
#[bad_econ_core::filter(over = Parcel)]
fn pending_delivery(parcel: ParcelRow) -> bool {
    parcel.units() > 0
}

#[cfg(feature = "distributed-wallets")]
#[model]
#[filter(pending_delivery)]
#[transition(Parceled -> Parceled)]
fn deliver_wallets(parcel: &mut Parcel, homes: Homes, errands: Errands, bands: Ranks<Band>) {
    let row = parcel.id().row();
    let basket = homes.baskets.at(parcel.basket.target());
    let errand = errands.at(Ref::<Errand>::new(homes.crew.stall.errand));
    let member = homes.actors.at(Ref::<Actor>::new(row));
    let purchase = SavingsPurchase {
        plan: consumption::savings_plan(&homes.config, &member, basket.goal()),
        good: errand.good(),
        units: parcel.units,
        price: native(parcel.unit_price),
        draw: parcel.savings_draw,
    };
    let delivered = homes.wallets.try_spend_together(row, &purchase, &bands);
    query(|| {
        once(|| {
            if delivered {
                parcel.units = 0;
            }
        });
    });
}

#[model]
#[transition(Parceled -> Delivered)]
fn deliver_baskets(parcel: &mut Parcel, homes: Homes, errands: Errands, payment: Payment) {
    if parcel.units > 0 {
        let row = parcel.id().row();
        let units = parcel.units;
        let basket = homes.baskets.edit(parcel.basket);
        let errand = errands.at(Ref::<Errand>::new(homes.crew.stall.errand));
        let draw = PurchaseDraw {
            savings: parcel.savings_draw,
            spending: parcel.spending_draw,
        };
        homes.deliver(
            &homes.actors.at(Ref::<Actor>::new(row)),
            &basket,
            &errand,
            units,
            native(parcel.unit_price),
            draw,
            const { payment.delivery },
        );
        parcel.units = 0;
    }
}

#[model(Seller)]
fn record_sales(
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    seller: &mut Actor,
    firms: Firms,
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
            const { Handover::of(stall.side, terms.value.market) },
            sale.units(),
            sale.used(),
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
    );
}

#[calculation]
fn sell(
    profiles: &Profiles<Reading>,
    seller: &mut ActorRow,
    retail: &FirmRow,
    parameters: &EconomyParameters,
    #[fixed] handover: Handover,
    units: u32,
    used: u32,
) {
    let good = parameters.traded_good();
    let mut cells = TradeCells::of(profiles, &seller.view(), &retail.view(), good);
    let units = ticks(units, 0);
    match const { handover } {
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
    cells.record_sale(units);
    if used > 0 && !profiles.at(Ref::beside(seller.id())).kind().is_household() {
        seller.retail_sold_final[each_good(good)] += ticks(used, 0);
    }
}

#[value]
struct Receipt {
    units: Ticks,
    paid: Ticks,
    escrow: Ticks,
    owed: Ticks,
}

#[calculation]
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
            self.escrow = fault::checked(plus(self.escrow, times32(units, prepaid)));
            self.owed = fault::checked(plus(self.owed, times32(units, unfunded)));
        }
    }

    fn settle(
        &self,
        profiles: &Profiles<Reading>,
        buyer: &mut ActorRow,
        retail: &mut FirmRow,
        good: u32,
    ) {
        let charge = advance(self.paid, self.escrow, buyer.cash);
        let cost = charge.through;
        if !equal(charge.before, self.paid) || !equal(charge.share, self.escrow) {
            reject::<UnsettledCommitments>();
        }
        let payment = MarketPayment {
            amount: charge.before,
        };
        payment.pay(buyer);
        reserve_delivery(buyer, charge.share);
        buyer.cartage_payable += self.owed;
        let count = max(native(self.units), 1u64);
        let whole = quotient(native(cost), count);
        let delivered = narrowed(whole + ((whole * count != native(cost)) as u64));
        record_input_cost(buyer, retail, profiles, good, delivered);
    }
}

#[model(Listed<Deals>)]
#[transition(Issued<Deals> -> Paid<Deals>)]
fn receive_trades(
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    firms: Firms,
    mut rings: RingGoods,
    sourcings: Sourcings,
    terms: Config<EconomyParameters>,
    invoices: Invoiced<Deals>,
) {
    let bill = invoices.collect();
    if bill.leads() {
        let claim = bill.account();
        let first = claim.row();
        let mut buyer = actors.edit(claim.target());
        let mut receipt = Receipt::new(bill.quantity(), bill.amount());
        let mut supplier = first;
        let mut farthest = 0u32;
        let buyer_at = profiles.at(Ref::beside(buyer.id())).location();
        for row in bill.start()..bill.end() {
            let lot = bill.at(row);
            let trip = buyer_at.distance(&profiles.at(Ref::new(lot.offer)).location());
            receipt.book(&config, &mut buyer, &terms.value, &lot, trip);
            supplier = select(trip > farthest, lot.offer, supplier);
            farthest = max(farthest, trip);
        }
        if !equal(receipt.units, zero()) {
            let good = terms.value.traded_good();
            receipt.settle(&profiles, &mut buyer, &mut firms.claim_of(claim), good);
            rings.mark(first, 1u32 << (good - 1));
            note_supplier(&config, &sourcings, claim, supplier, good);
        }
    }
}

#[model(Listed<Deals>)]
#[transition(Paid<Deals> -> Paid<Deals>)]
fn remember_suppliers(
    id: RowId,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    tables: MarketTables,
    contacts: Contacts,
    terms: Config<EconomyParameters>,
    deals: Listed<Deals>,
) {
    let deals = deals.invoices();
    let good = terms.value.traded_good();
    let mut row = id.row;
    if deals.leads(row) {
        let buyer = deals.trade(row).claim;
        if !profiles.at(Ref::new(buyer)).kind().is_household() {
            let book: exchange::AddressBook = exchange::AddressBook::open(buyer, terms.value.day);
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
                        exchange::Connection::code(good, const { exchange::Connection::Supplier }),
                    );
                }
                row += 1;
            }
        }
    }
}
