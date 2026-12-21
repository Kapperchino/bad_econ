use crate::road::{
    affordable, charge, deposit, eaten, fed_minutes, freight_load, haul_capacity, haul_minutes,
    kilogram_rate, load_day_value, waiting_field, worth,
};
use anyhow::Result;
use bad_econ_compute::gpu::random::mix;
use bad_econ_core::{
    list::{List, Listed, Listing},
    operator::{
        Cleared, Fare, Ladder, PriceOrder, Sharing, Supply, Trade, TradeBook, TradeRows, Want,
    },
    parameters,
    stream::StreamStore,
    system,
    system::{Clock, RowId},
    table::Ref,
    tally::{Columns, Fill, PostEach, Sheet, Sums, Tally},
};
use bad_econ_domain::arithmetic::PRICE_LIMIT;
use bad_econ_world::{
    host::{Books, Control},
    policy::COMMUTE_LEGS,
    service::{Service, going_price},
    tables::{Actor, Carter, CarterRow, Carters},
    towns::HomeTowns,
    world::World,
    *,
};

const TURN_BITS: u32 = 16;
const BID_BITS: u32 = u32::BITS - PRICE_LIMIT.leading_zeros();
const BID_TURN_BITS: u32 = u32::BITS - BID_BITS;
const HIGHEST_FEE: u32 = u32::MAX / 2;

struct Loads;
struct Crews;
struct Neighbours;
struct Trades;

impl List for Loads {
    type Row = Want;
}

impl List for Crews {
    type Row = Supply;
}

impl List for Neighbours {
    type Row = Supply;
}

impl List for Trades {
    type Row = Trade;
}

struct Fares;

impl Tally for Fares {
    type By = Carter;
}

struct Needed;
struct Crewed;

impl Sheet for Needed {}

impl Sheet for Crewed {}

#[parameters]
struct HaulTerms {
    seed: u32,
    firms: u32,
}

pub fn haul(world: &World, seed: u32) -> Result<()> {
    match world.rows::<Carter>() {
        0 => Ok(()),
        _ => dispatch_carters(world, seed),
    }
}

fn dispatch_carters(world: &World, seed: u32) -> Result<()> {
    let device = &world.device;
    let config = world.config();
    let day = world.play().tune(HaulTerms {
        seed,
        firms: config.carting_firms(),
    });
    day.run(list_loads).run(list_carts);
    let loads = day.list::<Loads>();
    let crews = assign(world, &loads, &day.list::<Crews>())?;
    crews.keep_unmet(device, &loads);
    let neighbours = assign(world, &loads, &day.list::<Neighbours>())?;
    let booked = crews.trades.iter().chain(&neighbours.trades);
    day.hand_over::<Trades>(TradeBook::listed(device, booked, loads.capacity))
        .run(load_carts)
        .run(pay_carters);
    Ok(())
}

fn assign(world: &World, loads: &StreamStore, carts: &StreamStore) -> Result<Cleared> {
    let config = world.config();
    Ladder {
        levels: &config.towns.nationwide(),
        want_bits: u32::BITS,
        supply_bits: TURN_BITS,
        wants: Sharing::InTurn,
        supplies: Sharing::InTurn,
        prices: PriceOrder::CheapestFirst,
        fare: Fare {
            speed: config.commute_speed,
            reach: u32::MAX,
        },
    }
    .run(&world.device, loads, &[carts])
}

#[cube]
fn turn(actor: u32, seed: u32, day: u32) -> u32 {
    mix(actor ^ mix(seed ^ day)) >> comptime!(u32::BITS - TURN_BITS)
}

#[system(over = Actor)]
fn list_loads(
    client: RowId,
    books: Books,
    mut control: Control,
    tables: MarketTables,
    rings: RingGoods,
    towns: HomeTowns,
    terms: HaulTerms,
    clock: Clock,
    mut loads: Listing<Loads>,
    mut needed: Fill<Needed>,
) {
    let client = client.row;
    let economy = EconomyView::of(&books);
    let consignment = Consignment::waiting(&tables, &rings, &economy, &mut control.words, client);
    if consignment.minutes > 0 {
        let place = books.profiles.at(Ref::new(client)).location();
        loads.list(Want {
            owner: client,
            home: towns.of(place),
            node: 0u32,
            rank: consignment.rank(turn(client, terms.seed, clock.day())),
            access: 1u32,
            limit: consignment.bid,
            rate: 0u32,
            x: place.x,
            y: place.y,
            amount: ticks(consignment.minutes, 0),
            budget: ticks(0u32, comptime!(HIGHEST_FEE)),
        });
        if consignment.bid >= going_price(&books.config, comptime!(Service::Haulage)) {
            needed.fill(0u32, ticks(consignment.minutes, 0));
        }
    }
}

#[derive(CubeType)]
struct Consignment {
    minutes: u32,
    bid: u32,
}

#[cube]
impl Consignment {
    fn waiting(
        tables: &MarketTables,
        rings: &RingGoods,
        economy: &EconomyView<'_>,
        control: &mut [u32],
        client: u32,
    ) -> Consignment {
        let config = economy.ledger.config;
        let funds = plus(
            economy.ledger.value(Field::DeliveryEscrow, client),
            economy.ledger.value(Field::Cash, client),
        )
        .record(control);
        let waiting = economy.ledger.value(Field::RoadFreight, client);
        let mut effort = zero();
        let mut value = zero();
        if !equal(waiting, zero()) {
            let candidates = rings.of(client);
            for days in 1..config.ring {
                let mut goods = candidates;
                while goods != 0 {
                    let good = goods.trailing_zeros() + 1;
                    let units = economy
                        .ledger
                        .value_at(waiting_field(config, good, days), client);
                    let unit_days = times(units, days).record(control);
                    effort = plus(effort, freight_load(config, good, unit_days, control))
                        .record(control);
                    let worth = times(units, worth(tables, economy, client, good)).record(control);
                    value = plus(value, worth).record(control);
                    goods &= goods - 1;
                }
            }
        }
        let affordable = divide(funds, kilogram_rate(config, 1));
        let needed = haul_minutes(config, minimum(effort, affordable), control);
        Consignment {
            minutes: minimum(needed, ticks(u32::MAX, 0)).extract(LOW_WORD),
            bid: load_day_value(value, effort),
        }
    }

    fn rank(&self, turn: u32) -> u32 {
        (comptime!(PRICE_LIMIT) - min(self.bid, comptime!(PRICE_LIMIT))) << comptime!(BID_TURN_BITS)
            | turn >> comptime!(TURN_BITS - BID_TURN_BITS)
    }
}

#[cube]
fn crew_minutes(ledger: &Ledger<'_>, firm: u32) -> u32 {
    ledger.number(Field::CrewMinutes, firm)
}

#[cube]
fn spare_minutes(ledger: &Ledger<'_>, household: u32) -> u32 {
    select(
        ledger.number(Field::Worker, household) == NO_ACTOR,
        0u32,
        ledger.number(Field::Time, household),
    )
}

#[cube]
fn free_minutes(ledger: &Ledger<'_>, driver: u32, crewed: bool) -> u32 {
    select(
        crewed,
        crew_minutes(ledger, driver),
        spare_minutes(ledger, driver),
    )
}

#[cube]
fn carter_price(ledger: &Ledger<'_>, driver: u32, crewed: bool) -> u32 {
    select(
        crewed,
        ledger.number(Field::Price, driver),
        going_price(ledger.config, comptime!(Service::Haulage)),
    )
}

#[system(over = Carter)]
fn list_carts(
    carter: CarterRow,
    books: Books,
    towns: HomeTowns,
    terms: HaulTerms,
    clock: Clock,
    mut crews: Listing<Crews>,
    mut neighbours: Listing<Neighbours>,
) {
    let row = carter.id().row();
    let driver = carter.actor().row();
    let ledger = Ledger::new(&books.words, &books.config);
    let crewed = row < terms.firms;
    let minutes = min(
        free_minutes(&ledger, driver, crewed),
        fed_minutes(&ledger, driver),
    );
    if minutes > 0 {
        let place = books.profiles.at(Ref::new(driver)).location();
        let cart = Supply {
            owner: row,
            kind: 0u32,
            home: towns.of(place),
            node: 0u32,
            rank: turn(driver, terms.seed, clock.day()),
            price: carter_price(&ledger, driver, crewed),
            x: place.x,
            y: place.y,
            amount: ticks(minutes, 0),
        };
        if crewed {
            crews.list(cart);
        } else {
            neighbours.list(cart);
        }
    }
}

#[system(over = Actor)]
fn load_carts(
    client: RowId,
    mut books: Books,
    mut control: Control,
    rings: RingGoods,
    carters: Carters,
    terms: HaulTerms,
    clock: Clock,
    trades: Listed<Trades>,
    mut fares: PostEach<Fares, Trades>,
    mut crewed: Fill<Crewed>,
) {
    let client = client.row;
    let trades = trades.trades();
    let haul = Haul {
        client,
        goods: rings.of(client),
        firms: terms.firms,
        day: clock.day(),
        first: trades.first(client),
        last: trades.first(client + 1),
    };
    if haul.first < haul.last {
        let mut economy = EconomyView::of(&books);
        let minutes = haul.carry(
            &mut economy,
            &mut control.words,
            &carters,
            &trades,
            &mut fares,
        );
        crewed.fill(0u32, ticks(minutes, 0));
    }
}

#[derive(CubeType)]
struct Haul {
    client: u32,
    goods: u32,
    firms: u32,
    day: u32,
    first: u32,
    last: u32,
}

#[derive(CubeType)]
struct FreightPurse {
    cash: Ticks,
    escrow: Ticks,
    obligation: Ticks,
}

#[cube]
impl FreightPurse {
    fn load(ledger: &Ledger<'_>, control: &mut [u32], client: u32) -> FreightPurse {
        let escrow = ledger.value(Field::DeliveryEscrow, client);
        FreightPurse {
            cash: ledger.value(Field::Cash, client),
            escrow,
            obligation: plus(escrow, ledger.value(Field::CartagePayable, client)).record(control),
        }
    }

    fn funds(&self, control: &mut [u32]) -> Ticks {
        plus(self.cash, self.escrow).record(control)
    }

    fn pay(&mut self, control: &mut [u32], fee: Ticks, reserved: Ticks) {
        let from_escrow = minimum(fee, self.escrow);
        self.escrow = minus(self.escrow, from_escrow);
        self.cash = minus(self.cash, minus(fee, from_escrow));
        self.obligation = positive(self.obligation, reserved);
        let released = positive(self.escrow, self.obligation);
        self.escrow = minus(self.escrow, released);
        self.cash = plus(self.cash, released).record(control);
    }

    fn store(&self, ledger: &mut Ledger<'_>, client: u32) {
        ledger.set(Field::Cash, client, self.cash);
        ledger.set(Field::DeliveryEscrow, client, self.escrow);
        ledger.set(
            Field::CartagePayable,
            client,
            minus(self.obligation, self.escrow),
        );
    }
}

#[cube]
impl Haul {
    fn carry(
        &self,
        economy: &mut EconomyView<'_>,
        control: &mut [u32],
        carters: &Carters,
        trades: &TradeRows,
        fares: &mut PostEach<Fares, Trades>,
    ) -> u32 {
        let config = economy.ledger.config;
        let client = self.client;
        let mut purse = FreightPurse::load(&economy.ledger, control, client);
        let mut waiting = economy.ledger.value(Field::RoadFreight, client);
        let mut crewed_minutes = 0u32;
        for row in self.first..self.last {
            let trade = trades.trade(row);
            let crewed = trade.offer < self.firms;
            let driver = carters.at(Ref::<Carter>::new(trade.offer)).actor().row();
            let price = carter_price(&economy.ledger, driver, crewed);
            let offered = trade.amount.extract(LOW_WORD);
            let mut minutes = offered;
            let mut income = zero();
            for days in 1..config.ring {
                let mut goods = self.goods;
                while goods != 0 && minutes > 0 {
                    let good = goods.trailing_zeros() + 1;
                    let field = waiting_field(config, good, days);
                    let order = economy.ledger.value_at(field, client);
                    if !equal(order, zero()) {
                        let load = minimum(
                            order,
                            minimum(
                                haul_capacity(config, good, minutes, days),
                                affordable(
                                    config,
                                    good,
                                    purse.funds(control),
                                    days,
                                    price,
                                    control,
                                ),
                            ),
                        );
                        let fee = charge(config, good, load, days, price, control);
                        let slot = LedgerField::shipment(
                            config,
                            good - 1,
                            (self.day + days) % config.ring,
                        );
                        economy.ledger.increase_at(control, slot, client, load);
                        economy.ledger.set_at(field, client, minus(order, load));
                        waiting = minus(waiting, load);
                        let carried =
                            freight_load(config, good, times(load, days).record(control), control);
                        let used = haul_minutes(config, carried, control);
                        minutes -= min(minutes, used.extract(LOW_WORD));
                        let reserved = times(load, deposit(config, good, days)).record(control);
                        purse.pay(control, fee, reserved);
                        income = plus(income, fee).record(control);
                    }
                    goods &= goods - 1;
                }
            }
            let worked = offered - minutes;
            let driver_at = economy.profiles.at(Ref::new(driver)).location();
            let trip = driver_at.distance(&economy.profiles.at(Ref::new(client)).location());
            let travel = ceildiv(trip, config.commute_speed) * comptime!(COMMUTE_LEGS);
            fares.post(
                row,
                trade.offer,
                select(worked > 0, worked + travel, 0u32),
                income.extract(LOW_WORD),
            );
            crewed_minutes += select(crewed, worked, 0u32);
        }
        purse.store(&mut economy.ledger, client);
        economy.ledger.set(Field::RoadFreight, client, waiting);
        crewed_minutes
    }
}

#[system(over = Carter)]
fn pay_carters(
    carter: CarterRow,
    mut books: Books,
    mut control: Control,
    terms: HaulTerms,
    fares: Sums<Fares>,
    crewed_minutes: Columns<Crewed>,
    needed: Columns<Needed>,
) {
    let row = carter.id().row();
    let driver = carter.actor().row();
    let crewed = row < terms.firms;
    let mut ledger = Ledger::new(&books.words, &books.config);
    let free = free_minutes(&ledger, driver, crewed);
    let offered = min(free, fed_minutes(&ledger, driver));
    let worked = min(fares.first(row), free);
    let income = ticks(fares.second(row), 0);
    if worked > 0 {
        let fodder = good_word(Good::Fodder);
        let stock = ledger.good_value(GoodAccount::Inventory, fodder, driver);
        let fed = eaten(&ledger, driver, worked);
        ledger.use_input(&mut control.words, fodder, driver, stock, fed);
    }
    if crewed {
        let carried = crewed_minutes.total(0u32).extract(LOW_WORD);
        let stranded = needed.total(0u32).extract(LOW_WORD) - carried;
        ledger.set_number(Field::CrewMinutes, driver, free - worked);
        ledger.increase(
            &mut control.words,
            Field::Unfilled,
            driver,
            select(
                worked >= offered,
                CheckedTicks::ceiling_ratio(ticks(stranded, 0), worked, max(carried, 1)).value,
                zero(),
            ),
        );
    } else {
        let time = ledger.number(Field::Time, driver);
        ledger.set_number(Field::Time, driver, time - worked);
    }
    ledger.increase(
        &mut control.words,
        Field::CartageMinutes,
        driver,
        ticks(worked, 0),
    );
    ledger.increase(&mut control.words, Field::Cash, driver, income);
    ledger.set(Field::CartageIncome, driver, income);
}
