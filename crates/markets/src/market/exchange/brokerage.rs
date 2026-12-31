use super::{
    desks::{BrokerLabor, commission_rate, desk_of},
    relationships::{AddressBook, Connection, knows_supplier},
    *,
};
use crate::{
    configuration::Configuration,
    market::{
        eligibility::{Marketplace, Trader},
        posting::Deals,
        purses::{Budgets, Errand, Errands, Shoppers, spendable},
        stall::{Booth, Stall},
    },
};
use anyhow::Result;
use bad_econ_core::gpu::random::mix;
use bad_econ_core::{
    list::{Invoices, List, Listed, Listing},
    model,
    operator::{
        self, Fare, Ladder, Level, Places, PriceOrder, Sharing, Stand, Supply, TradeBook,
        TradeRows, Unmet, Want,
    },
    play::Play,
    stream::StreamStore,
    system::{Config, RowId},
    table::{At, Reading, Ref},
    tally::{Columns, Fill, Post, Sheet, Sums, Tally},
};
use bad_econ_world::posting::Commission;
use bad_econ_world::{
    business::{distributor, merchant},
    columns::{INPUT_SLOTS, cost_cell},
    commerce::portfolios::portfolio_of,
    host::Control,
    tables::{
        Actor, ActorRow, Actors, Broker, BrokerRow, Brokerage, Brokers, Contacts, FirmView, Firms,
        InputCosts, Inputs, Nation, Portfolios,
    },
    towns::HomeTowns,
    world::World,
};

const FEE_LIMIT: u32 = u32::MAX / 2;
const FEE_BITS: u32 = 16;
const LOT_BITS: u32 = 8;
const CASH_SHARE: u32 = 4;
const INTRODUCTION_ROUNDS: usize = 4;
const VALUE_SHIFT: u32 = 8;

const UNITS: u32 = 0;
const ORDERS: u32 = 1;

struct Strangers;
struct Introductions;
struct Desks;
struct Services;
struct Declined;

impl List for Strangers {
    type Row = Want;
}

impl List for Introductions {
    type Row = Want;
}

impl List for Desks {
    type Row = Supply;
}

impl List for Services {
    type Row = operator::Trade;
}

impl List for Declined {
    type Row = Unmet;
}

struct Asked;
struct Waiting;

impl Sheet for Asked {}

impl Sheet for Waiting {
    const COLUMNS: usize = 2;
}

struct Fees;
struct Orders;
struct Turnover;

impl Tally for Fees {
    type By = Broker;
}

impl Tally for Orders {
    type By = Broker;
}

impl Tally for Turnover {
    type By = Broker;
}

impl<'a> Booth<'a> {
    fn brokered(&self) -> bool {
        let config = self.world.config();
        config.commercial_networks == CommercialNetworks::Enabled
            && matches!(
                self.parameters.market,
                MarketFlag::Input(InputMarket::Grain | InputMarket::Flour | InputMarket::Other)
            )
            && config.brokers() > 0
    }

    pub fn strangers(booths: &[Self], days: &[Option<Play<'_>>]) -> Vec<Option<StreamStore>> {
        let offered = || {
            booths
                .iter()
                .zip(days)
                .map(|(booth, day)| day.as_ref().filter(|_| booth.brokered()))
        };
        Play::together(offered().flatten()).run(find_strangers);
        offered()
            .map(|day| day.map(|day| day.list::<Strangers>()))
            .collect()
    }
}

pub struct IntroductionStand<'a> {
    pub booth: &'a Booth<'a>,
    pub deals: StreamStore,
    pub strangers: StreamStore,
}

fn introductions<'l>(config: &Configuration, levels: &'l [Level]) -> Ladder<'l> {
    Ladder {
        levels,
        want_bits: LOT_BITS,
        supply_bits: FEE_BITS + LOT_BITS,
        wants: Sharing::ProRata,
        supplies: Sharing::CheapestFirst,
        prices: PriceOrder::CheapestFirst,
        fare: Fare::new(config.shipment_speed, config.search_radius),
    }
}

impl<'a> IntroductionStand<'a> {
    pub fn settle_together(world: &World, stands: &'a [Self]) -> Result<()> {
        let device = &world.device;
        let days = stands.iter().map(Self::day).collect::<Vec<_>>();
        let asking = Play::together(&days);
        asking
            .run_apart(fund_introductions)
            .run_apart(count_requests)
            .run_apart(list_desks);
        let levels = [Level {
            places: Places::Stalls {
                side: world.config().map_size,
                rounds: INTRODUCTION_ROUNDS,
            },
            shortest_trip: 0,
        }];
        let sought = days
            .iter()
            .map(|day| (day.list::<Introductions>(), day.list::<Desks>()))
            .collect::<Vec<_>>();
        let asked = sought
            .iter()
            .map(|(wants, desks)| Stand {
                wants,
                supplies: vec![desks],
            })
            .collect::<Vec<_>>();
        let cleared =
            introductions(world.config(), &levels).clear_together(device, &asked, None)?;
        let claimed = sought
            .iter()
            .zip(&cleared)
            .map(|((wants, _), cleared)| cleared.claimed(wants.capacity))
            .collect::<Vec<_>>();
        days.iter().zip(&cleared).for_each(|(day, cleared)| {
            day.hand_over::<Declined>(cleared.unmet(device));
        });
        asking
            .hand_over::<Services>(TradeBook::lists(device, &claimed))
            .run(pay_brokers)
            .run(count_unserved)
            .run(post_desks);
        Ok(())
    }

    fn day(&self) -> Play<'_> {
        let day = self.booth.day();
        day.hand_over::<Deals>(self.deals.clone())
            .hand_over::<Strangers>(self.strangers.clone());
        day
    }
}

#[model(Listed<Deals>)]
fn find_strangers(
    id: RowId,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    contacts: Contacts,
    towns: HomeTowns,
    terms: Config<EconomyParameters>,
    deals: Listed<Deals>,
    mut strangers: Listing<Strangers>,
) {
    let deal = deals.at(id.row).trade();
    let buyer = deal.claim;
    let seller = deal.offer;
    let buyer_profile = profiles.at(Ref::new(buyer));
    let seller_profile = profiles.at(Ref::new(seller));
    let buyer_at = buyer_profile.location();
    let home = towns.of(buyer_at);
    let away = towns.of(seller_profile.location());
    let between_firms =
        !buyer_profile.kind().is_household() && !seller_profile.kind().is_household();
    if between_firms
        && home != away
        && !knows_supplier(&config, &contacts, buyer, seller, &terms.value)
    {
        strangers.list(Want {
            owner: id.row,
            home,
            node: 0u32,
            rank: mix(buyer_profile.sequence() ^ terms.value.market_lot)
                >> const { u32::BITS - LOT_BITS },
            access: 1u32,
            limit: const { FEE_LIMIT },
            rate: 0u32,
            x: buyer_at.x,
            y: buyer_at.y,
            amount: deal.amount,
            budget: zero(),
        });
    }
}

#[model(Listed<Strangers>)]
fn fund_introductions(
    id: RowId,
    actors: Actors,
    shoppers: Shoppers,
    budgets: Budgets,
    stall: Stall,
    deals: Listed<Deals>,
    strangers: Listed<Strangers>,
    mut introductions: Listing<Introductions>,
    mut asked: Fill<Asked>,
) {
    if strangers.holds(id.row) {
        let mut want = strangers.at(id.row);
        let deals = deals.invoices();
        let buyer = deals.trade(id.row).claim;
        let orders = deals.first(buyer + 1) - deals.first(buyer);
        let cash = actors.at(Ref::<Actor>::new(buyer)).cash();
        let cash = spendable(&stall, &shoppers, &budgets, buyer, cash);
        want.budget = divide(cash, orders * const { CASH_SHARE });
        asked.fill(0u32, ticks(want.amount.extract(LOW_WORD), 0));
        introductions.list(want);
    }
}

#[model(Nation)]
fn count_requests(errands: Errands, stall: Stall, asked: Columns<Asked>) {
    let mut errand = errands.claim_at(Ref::<Errand>::new(stall.errand));
    errand.set_requested(asked.total(0u32));
}

#[calculation]
fn requested_share(errands: &Errands, errand: u32, units: u32) -> u32 {
    let mut all = zero();
    for other in 0..errands.count() {
        all = plus(all, errands.at(Ref::<Errand>::new(other)).requested()).value;
    }
    let own = errands.at(Ref::<Errand>::new(errand)).requested();
    bounded_product_ratio(ticks(units, 0), own, maximum(all, ticks(1, 0))).extract(LOW_WORD)
}

#[calculation]
fn desk_fee(market: &Marketplace<'_>, portfolios: &Portfolios, broker: &Trader, good: u32) -> u32 {
    let posted = pricing::posted_price(market.profiles, broker, good);
    let price = select(posted > 0, posted, market.tables.opening_price(good - 1));
    let rate = commission_rate(
        portfolios
            .at(portfolio_of(market.config, broker.row()))
            .commission_rate(),
    );
    max(price * rate / const { POLICY_SCALE }, 1)
}

#[model]
fn list_desks(
    desk: &Broker,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    firms: Firms,
    tables: MarketTables,
    portfolios: Portfolios,
    errands: Errands,
    stall: Stall,
    terms: Config<EconomyParameters>,
    mut desks: Listing<Desks>,
) {
    let broker = desk.firm.row();
    let firm = Trader::at(&actors, &firms, broker);
    let labor = BrokerLabor::of(&config, &portfolios, &firm);
    let units = requested_share(
        &errands,
        stall.errand,
        labor.units(&config, &portfolios, broker, terms.value.day),
    );
    if distributor(&firm.actor)
        && firm
            .actor
            .code::<EnterpriseState>()
            .is(EnterpriseState::Operating)
        && units > 0
    {
        let fee = desk_fee(
            &Marketplace::new(&tables, &config, &profiles),
            &portfolios,
            &firm,
            terms.value.traded_good(),
        );
        let place = profiles.at(Ref::new(broker)).location();
        desks.list(Supply {
            owner: desk.id().row(),
            kind: 0u32,
            home: 0u32,
            node: 0u32,
            rank: min(fee, const { (1u32 << FEE_BITS) - 1 }) << const { LOT_BITS }
                | mix(profiles.at(Ref::new(broker)).sequence() ^ terms.value.market_lot)
                    >> const { u32::BITS - LOT_BITS },
            price: fee,
            x: place.x,
            y: place.y,
            amount: ticks(units, 0),
        });
    }
}

#[model(Listed<Declined>)]
fn count_unserved(id: RowId, declined: Listed<Declined>, mut waiting: Fill<Waiting>) {
    let units = declined.at(id.row).amount.extract(LOW_WORD);
    if units > 0 {
        waiting.fill(UNITS, ticks(units, 0));
        waiting.fill(ORDERS, ticks(1u32, 0));
    }
}

#[value]
struct Served {
    services: TradeRows,
    deals: Invoices,
}

#[calculation]
impl Served {
    fn deal(&self, row: u32) -> operator::Trade {
        self.deals.trade(self.services.trade(row).claim)
    }

    fn leads(&self, row: u32) -> bool {
        let mut leads = true;
        if row > 0 {
            leads = self.deal(row - 1).claim != self.deal(row).claim;
        }
        leads
    }

    fn holds(&self, row: u32, rows: u32, buyer: u32) -> bool {
        let mut holds = false;
        if row < rows {
            holds = self.deal(row).claim == buyer;
        }
        holds
    }
}

#[model(Listed<Services>)]
fn pay_brokers(
    id: RowId,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    firms: Firms,
    mut control: Control,
    tables: MarketTables,
    brokers: Brokers,
    contacts: Contacts,
    terms: Config<EconomyParameters>,
    deals: Listed<Deals>,
    services: Listed<Services>,
    desks: Listed<Desks>,
    mut fees: Post<Fees>,
    mut orders: Post<Orders>,
    mut turnover: Post<Turnover>,
) {
    let rows = services.capacity();
    let served = Served {
        services: services.trades(),
        deals: deals.invoices(),
    };
    query(|| {
        if served.leads(id.row) {
            let good = terms.value.traded_good();
            let buyer = served.deal(id.row).claim;
            let book = AddressBook::open(buyer, terms.value.day);
            let mut row = id.row;
            let mut owed = zero();
            let mut units = zero();
            let mut volume = zero();
            let mut value = zero();
            while served.holds(row, rows, buyer) {
                let service = served.services.trade(row);
                let ask = pricing::posted_price(
                    &profiles,
                    &Trader::at(&actors, &firms, served.deal(row).offer),
                    good,
                );
                volume = plus(volume, service.amount).value;
                value = plus(value, times(service.amount, ask).value).value;
                let mut parting = !served.holds(row + 1, rows, buyer);
                if !parting {
                    parting = served.services.trade(row + 1).offer != service.offer;
                }
                let mut repeat = false;
                if parting {
                    let broker = brokers.at(Ref::<Broker>::new(service.offer)).firm().row();
                    repeat = query(book.record(
                        &config,
                        &tables,
                        &contacts,
                        &Trade {
                            buyer,
                            peer: broker,
                            quantity: volume,
                            value,
                        },
                        Connection::code(good, const { Connection::Broker }),
                    ));
                    volume = zero();
                    value = zero();
                }
                let fee = desks.at(service.offer).price;
                once(|| {
                    let quantity = service.amount.extract(LOW_WORD);
                    let worth = native(times32(quantity, ask)) >> const { VALUE_SHIFT as u64 };
                    fees.post(service.offer, quantity, 0u32);
                    orders.post(service.offer, 1u32, repeat as u32);
                    turnover.post(service.offer, worth as u32, 0u32);
                });
                owed = plus(owed, times(service.amount, fee).value).record(&mut control.words);
                units = plus(units, service.amount).value;
                row += 1;
            }
            if !equal(owed, zero()) {
                once(|| {
                    let mut payer = actors.claim_at(Ref::<Actor>::new(buyer));
                    let seat = payer.own();
                    let cash = payer.cash();
                    if lt(cash, owed) {
                        KernelFaults::new(const { FaultFlags::UNSETTLED_COMMITMENTS })
                            .record(&mut control.words);
                    }
                    Commission { fee: owed }.charge(&mut payer);
                    charge_inputs(
                        &profiles,
                        &mut payer,
                        &firms.claim_of(seat).view(),
                        good,
                        quotient(native(owed), max(native(units), 1u64)) as u32,
                        &mut control.words,
                    );
                });
            }
        }
    });
}

#[calculation]
fn charge_inputs(
    profiles: &Profiles<Reading>,
    buyer: &mut ActorRow,
    retail: &FirmView,
    good: u32,
    fee: u32,
    control: &mut [u32],
) {
    for slot in 0..INPUT_SLOTS {
        if buyer.inputs(At::<Inputs>::new(slot)).extract(LOW_WORD) == good {
            buyer.add_input_costs(At::<InputCosts>::new(slot), ticks(fee, 0));
        }
    }
    if merchant(&buyer.view()) {
        let output = profiles.at(Ref::beside(buyer.id())).kind().bits();
        let mut cost = cost_cell(&buyer.view(), retail, output, good);
        let charged = plus(cost.get::<Ticks>(), ticks(fee, 0)).record(control);
        cost.set::<Ticks>(charged);
    }
}

#[model]
fn post_desks(
    desk: &Broker,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    firms: Firms,
    tables: MarketTables,
    portfolios: Portfolios,
    terms: Config<EconomyParameters>,
    desks: Listed<Desks>,
    fees: Sums<Fees>,
    orders: Sums<Orders>,
    turnover: Sums<Turnover>,
    waiting: Columns<Waiting>,
) {
    let slot = desk.id().row();
    let firm = desk_of(&desk);
    let mut broker = actors.claim(firm);
    let mut retail = firms.claim_of(firm);
    let trader = Trader::new(broker.view(), retail.view());
    let fee = desk_fee(
        &Marketplace::new(&tables, &config, &profiles),
        &portfolios,
        &trader,
        terms.value.traded_good(),
    );
    let units = fees.first(slot);
    let settled = orders.first(slot);
    let repeat = orders.second(slot);
    let turnover = (turnover.first(slot) as u64) << const { VALUE_SHIFT as u64 };
    let unserved_units = CheckedTicks::ceiling_ratio(waiting.total(UNITS), 1, config.brokers);
    let unserved_orders = waiting.total(ORDERS).extract(LOW_WORD);
    let requested_units = plus(ticks(units, 0), unserved_units.value).value;
    let requested_orders = settled + ceildiv(unserved_orders, config.brokers);
    if units > 0 {
        let earned = times32(units, desks.at(slot).price);
        let labor = BrokerLabor::of(&config, &portfolios, &trader);
        let admin = labor.administration(settled) as u32;
        broker.set_retail_open(positive(broker.retail_open(), ticks(admin, 0)));
        Commission { fee: earned }.earn(&mut broker);
        retail.add_brokerage(
            At::<Brokerage>::new(const { CommercialAccount::BrokerageUnits as u32 }),
            ticks(units, 0),
        );
        retail.add_brokerage(
            At::<Brokerage>::new(const { CommercialAccount::Commission as u32 }),
            earned,
        );
    }
    let mut portfolio = portfolios.claim_of(firm);
    portfolio.add_settled_orders(settled);
    portfolio.add_repeat_orders(repeat);
    let traded = plus(portfolio.turnover(), narrowed(turnover));
    let units = plus(portfolio.requested_units(), requested_units);
    let orders = plus(portfolio.requested_orders(), ticks(requested_orders, 0));
    let fees = plus(portfolio.expected_fees(), times(requested_units, fee).value);
    portfolio.set_turnover(traded.value);
    portfolio.set_requested_units(units.value);
    portfolio.set_requested_orders(orders.value);
    portfolio.set_expected_fees(fees.value);
}
