use super::{
    desks::{Broker, BrokerLabor, commission_rate},
    relationships::{AddressBook, Connection, knows_supplier, portfolio},
    *,
};
use crate::{
    configuration::Configuration,
    market::{
        posting::Deals,
        purses::{Budgets, Errand, Errands, spendable},
        stall::{Booth, Stall},
    },
};
use anyhow::Result;
use bad_econ_compute::gpu::random::mix;
use bad_econ_core::{
    list::{List, Listed, Listing},
    operator::{
        self, Fare, Ladder, Left, Level, Places, PriceOrder, Sharing, Stand, Supply, TradeBook,
        TradeRows, Want,
    },
    play::Play,
    stream::StreamStore,
    system,
    system::{Config, Group, Res, ResMut, RowId},
    table::{Ref, Unique},
    tally::{Columns, Fill, PostEach, Sheet, Sums, Tally},
};
use bad_econ_domain::commerce::{EXPECTED_FEES, REQUESTED_ORDERS, REQUESTED_UNITS, TURNOVER};
use bad_econ_world::{
    commerce::broker_actor,
    host::{Books, Control, EconomyHost},
    tables::Nation,
    towns::HomeTowns,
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
        let config = self.host.config();
        config.commercial_networks == CommercialNetworks::Enabled
            && brokered(self.parameters.market)
            && config.broker_directory.len() > 0
    }

    pub fn strangers(
        booths: &[Self],
        days: &[Option<Play<'_, EconomyHost<'a>>>],
    ) -> Vec<Option<StreamStore>> {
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
        fare: Fare {
            speed: config.shipment_speed,
            reach: config.search_radius,
        },
    }
}

impl<'a> IntroductionStand<'a> {
    pub fn settle_together(host: &EconomyHost<'_>, stands: &'a [Self]) -> Result<()> {
        let device = host.device();
        let days = stands.iter().map(Self::day).collect::<Vec<_>>();
        let asking = Play::together(&days);
        asking
            .run_apart(fund_introductions)
            .run_apart(count_requests)
            .run_apart(list_desks);
        let levels = [Level {
            places: Places::Stalls {
                side: host.config().map_size,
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
        let cleared = introductions(host.config(), &levels).clear_together(device, &asked, None)?;
        let claimed = sought
            .iter()
            .zip(&cleared)
            .map(|((wants, _), cleared)| cleared.claimed(wants.capacity))
            .collect::<Vec<_>>();
        days.iter().zip(&cleared).for_each(|(day, cleared)| {
            day.lend::<Left>(cleared.left(device));
        });
        asking
            .hand_over::<Services>(TradeBook::lists(device, &claimed))
            .run(pay_brokers)
            .run(count_unserved)
            .run(post_desks);
        Ok(())
    }

    fn day(&self) -> Play<'_, EconomyHost<'a>> {
        let day = self.booth.day();
        day.hand_over::<Deals>(self.deals.clone())
            .hand_over::<Strangers>(self.strangers.clone());
        day
    }
}

#[system(over = Listed<Deals>)]
fn find_strangers(
    id: RowId,
    books: Books,
    tables: Res<MarketTables>,
    towns: Res<HomeTowns>,
    terms: Config<EconomyParameters>,
    deals: Listed<Deals>,
    mut strangers: Listing<Strangers>,
) {
    let deal = deals.at(id.row);
    let buyer = deal.claim;
    let seller = deal.offer;
    let home = towns.get().of(&books.actors, buyer);
    let away = towns.get().of(&books.actors, seller);
    let between_firms =
        !books.actors.kind(buyer).is_household() && !books.actors.kind(seller).is_household();
    if between_firms
        && home != away
        && !knows_supplier(&books.config, tables.get(), buyer, seller, &terms.value)
    {
        strangers.list(Want {
            owner: id.row,
            home,
            node: 0u32,
            rank: mix(buyer ^ terms.value.settlement_rotation) >> comptime!(u32::BITS - LOT_BITS),
            access: 1u32,
            limit: comptime!(FEE_LIMIT),
            rate: 0u32,
            x: books.actors.x(buyer),
            y: books.actors.y(buyer),
            amount: deal.amount,
            budget: zero(),
        });
    }
}

#[system(over = Listed<Strangers>)]
fn fund_introductions(
    id: RowId,
    books: Books,
    budgets: Budgets,
    stall: Stall,
    deals: Listed<Deals>,
    strangers: Listed<Strangers>,
    mut introductions: Listing<Introductions>,
    mut asked: Fill<Asked>,
) {
    if strangers.holds(id.row) {
        let mut want = strangers.at(id.row);
        let deals = deals.trades();
        let buyer = deals.trade(id.row).claim;
        let orders = deals.first(buyer + 1) - deals.first(buyer);
        let cash = Ledger::new(&books.words, &books.config).value(Field::Cash, buyer);
        let cash = spendable(&stall, &budgets, buyer, cash);
        want.budget = divide(cash, orders * comptime!(CASH_SHARE));
        asked.fill(0u32, ticks(want.amount.extract(LOW_WORD), 0));
        introductions.list(want);
    }
}

#[system(over = Nation)]
fn count_requests(errands: Errands, stall: Stall, asked: Columns<Asked>) {
    let mut errand = errands.claim(Unique::<Errand>::assume(Ref::<Errand>::new(stall.errand)));
    errand.set_requested(asked.total(0u32).extract(LOW_WORD));
}

#[cube]
fn requested_share(errands: &Errands, errand: u32, units: u32) -> u32 {
    let mut all = 0u64;
    for other in 0..errands.count() {
        all += u64::cast_from(errands.at(Ref::<Errand>::new(other)).requested());
    }
    let own = u64::cast_from(errands.at(Ref::<Errand>::new(errand)).requested());
    u32::cast_from(u64::cast_from(units) * own / max(all, 1u64))
}

#[cube]
fn desk_fee(economy: &EconomyView<'_>, tables: &MarketTables, broker: u32, good: u32) -> u32 {
    let posted = pricing::posted_price(economy, broker, good);
    let price = select(posted > 0, posted, tables.opening_price(good - 1));
    let rate = commission_rate(economy.ledger.config, tables, broker);
    max(price * rate / comptime!(POLICY_SCALE), 1)
}

#[system(over = Broker)]
fn list_desks(
    id: RowId,
    books: Books,
    tables: Res<MarketTables>,
    errands: Errands,
    stall: Stall,
    terms: Config<EconomyParameters>,
    mut desks: Listing<Desks>,
) {
    let tables = tables.get();
    let broker = broker_actor(tables, id.row);
    let economy = EconomyView::of(&books);
    let labor = BrokerLabor::of(tables, &economy.ledger, broker);
    let units = requested_share(
        &errands,
        stall.errand,
        labor.units(&books.config, tables, broker, terms.value.day),
    );
    if pricing::distributor(&economy.ledger, broker)
        && economy
            .ledger
            .code::<EnterpriseState>(broker)
            .is(EnterpriseState::Operating)
        && units > 0
    {
        let fee = desk_fee(&economy, tables, broker, terms.value.traded_good());
        desks.list(Supply {
            owner: id.row,
            kind: 0u32,
            home: 0u32,
            node: 0u32,
            rank: min(fee, comptime!((1u32 << FEE_BITS) - 1)) << comptime!(LOT_BITS)
                | mix(broker ^ terms.value.settlement_rotation) >> comptime!(u32::BITS - LOT_BITS),
            price: fee,
            x: books.actors.x(broker),
            y: books.actors.y(broker),
            amount: ticks(units, 0),
        });
    }
}

#[system(over = Listed<Introductions>)]
fn count_unserved(id: RowId, left: Res<Left>, mut waiting: Fill<Waiting>) {
    let units = left.get().amount(id.row).extract(LOW_WORD);
    if units > 0 {
        waiting.fill(UNITS, ticks(units, 0));
        waiting.fill(ORDERS, ticks(1u32, 0));
    }
}

#[derive(CubeType)]
struct Served {
    services: TradeRows,
    deals: TradeRows,
}

#[cube]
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

#[system(over = Listed<Services>, lanes = Search)]
fn pay_brokers(
    id: RowId,
    mut books: Books,
    mut control: Control,
    mut tables: ResMut<MarketTables>,
    terms: Config<EconomyParameters>,
    deals: Listed<Deals>,
    services: Listed<Services>,
    desks: Listed<Desks>,
    mut fees: PostEach<Fees, Services>,
    mut orders: PostEach<Orders, Services>,
    mut turnover: PostEach<Turnover, Services>,
    group: Group,
) {
    let config = &books.config;
    let rows = services.capacity();
    let served = Served {
        services: services.trades(),
        deals: deals.trades(),
    };
    let speaks = group.leader();
    if served.leads(id.row) {
        let good = terms.value.traded_good();
        let buyer = served.deal(id.row).claim;
        let mut economy = EconomyView::of(&books);
        let mut contacts = AddressBook::open(config, &tables.value, buyer, terms.value.day, &group);
        let mut row = id.row;
        let mut owed = zero();
        let mut units = zero();
        let mut volume = zero();
        let mut value = zero();
        while served.holds(row, rows, buyer) {
            let service = served.services.trade(row);
            let ask = pricing::posted_price(&economy, served.deal(row).offer, good);
            volume = plus(volume, service.amount).value;
            value = plus(value, times(service.amount, ask).value).value;
            let mut parting = !served.holds(row + 1, rows, buyer);
            if !parting {
                parting = served.services.trade(row + 1).offer != service.offer;
            }
            let mut repeat = false;
            if parting {
                let broker = broker_actor(&tables.value, service.offer);
                repeat = contacts.record(
                    config,
                    &mut tables.value,
                    &Trade {
                        buyer,
                        peer: broker,
                        quantity: volume,
                        value,
                    },
                    Connection::code(good, comptime!(Connection::Broker)),
                );
                volume = zero();
                value = zero();
            }
            let fee = desks.at(service.offer).price;
            if speaks {
                let quantity = service.amount.extract(LOW_WORD);
                let worth = native(times32(quantity, ask)) >> comptime!(VALUE_SHIFT as u64);
                fees.post(row, service.offer, quantity, quantity * fee);
                orders.post(row, service.offer, 1u32, u32::cast_from(repeat));
                turnover.post(row, service.offer, u32::cast_from(worth), 0u32);
            }
            owed = plus(owed, times(service.amount, fee).value).record(&mut control.words);
            units = plus(units, service.amount).value;
            row += 1;
        }
        if speaks && !equal(owed, zero()) {
            let cash = economy.ledger.value(Field::Cash, buyer);
            if lt(cash, owed) {
                KernelFaults::new(comptime!(FaultFlags::UNSETTLED_COMMITMENTS))
                    .record(&mut control.words);
            }
            economy.ledger.set(Field::Cash, buyer, positive(cash, owed));
            charge_inputs(
                &mut economy,
                &mut control.words,
                buyer,
                good,
                u32::cast_from(native(owed) / max(native(units), 1u64)),
            );
        }
    }
}

#[cube]
fn charge_inputs(
    economy: &mut EconomyView<'_>,
    control: &mut [u32],
    buyer: u32,
    good: u32,
    fee: u32,
) {
    let config = economy.ledger.config;
    for slot in 0..INPUT_SLOTS {
        if economy
            .ledger
            .number_at(input_good_field(config, slot), buyer)
            == good
        {
            economy.ledger.increase_at(
                control,
                input_cost_field(config, slot),
                buyer,
                ticks(fee, 0),
            );
        }
    }
    if pricing::merchant(&economy.ledger, buyer) {
        let field = pricing::cost_field(config, economy.actors.kind(buyer).bits(), good);
        economy
            .ledger
            .increase_at(control, field, buyer, ticks(fee, 0));
    }
}

#[system(over = Broker)]
fn post_desks(
    id: RowId,
    mut books: Books,
    mut control: Control,
    mut tables: ResMut<MarketTables>,
    terms: Config<EconomyParameters>,
    fees: Sums<Fees>,
    orders: Sums<Orders>,
    turnover: Sums<Turnover>,
    waiting: Columns<Waiting>,
) {
    let config = &books.config;
    let slot = id.row;
    let tables = &mut tables.value;
    let broker = broker_actor(tables, slot);
    let economy = EconomyView::of(&books);
    let fee = desk_fee(&economy, tables, broker, terms.value.traded_good());
    let mut ledger = economy.ledger;
    let units = fees.first(slot);
    let earned = ticks(fees.second(slot), 0);
    let settled = orders.first(slot);
    let repeat = orders.second(slot);
    let turnover = u64::cast_from(turnover.first(slot)) << comptime!(VALUE_SHIFT as u64);
    let unserved_units = waiting.total(UNITS).extract(LOW_WORD);
    let unserved_orders = waiting.total(ORDERS).extract(LOW_WORD);
    let requested_units = units + ceildiv(unserved_units, config.brokers);
    let requested_orders = settled + ceildiv(unserved_orders, config.brokers);
    if units > 0 {
        let labor = BrokerLabor::of(tables, &ledger, broker);
        let admin = labor.administration(settled) as u32;
        let open = ledger.value(Field::RetailOpen, broker);
        ledger.set(Field::RetailOpen, broker, positive(open, ticks(admin, 0)));
        ledger.increase_at(
            &mut control.words,
            LedgerField::commercial(config, comptime!(CommercialAccount::BrokerageUnits)),
            broker,
            ticks(units, 0),
        );
        ledger.increase(&mut control.words, Field::Cash, broker, earned);
        ledger.increase(&mut control.words, Field::BusinessRevenue, broker, earned);
        ledger.increase_at(
            &mut control.words,
            LedgerField::commercial(config, comptime!(CommercialAccount::Commission)),
            broker,
            earned,
        );
    }
    let at = portfolio(config, broker);
    let history = &mut tables.commercial_mut().portfolios;
    history[at + comptime!(SETTLED_ORDERS)] += settled;
    history[at + comptime!(REPEAT_ORDERS)] += repeat;
    add_pair(
        history,
        at,
        comptime!(TURNOVER),
        ticks(turnover as u32, (turnover >> 32) as u32),
    );
    add_pair(
        history,
        at,
        comptime!(REQUESTED_UNITS),
        ticks(requested_units, 0),
    );
    add_pair(
        history,
        at,
        comptime!(REQUESTED_ORDERS),
        ticks(requested_orders, 0),
    );
    add_pair(
        history,
        at,
        comptime!(EXPECTED_FEES),
        times32(requested_units, fee),
    );
}

#[cube]
fn add_pair(history: &mut [u32], at: usize, #[comptime] offset: usize, amount: Ticks) {
    let total = plus(load_tick_pair(&*history, at, offset), amount).value;
    store_tick_pair(history, at, offset, total);
}
