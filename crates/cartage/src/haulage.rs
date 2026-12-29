use crate::road::{
    affordable, deposit, eaten, fed_minutes, freight_charge, freight_load, haul_capacity,
    haul_minutes, kilogram_rate, load_day_value, worth,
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
    table::{At, Reading, Ref, Unique},
    tally::{Columns, Fill, Post, Sheet, Sums, Tally},
};
use bad_econ_domain::arithmetic::PRICE_LIMIT;
use bad_econ_world::posting::Payment as CashPayment;
use bad_econ_world::{
    host::Control,
    policy::COMMUTE_LEGS,
    service::{Service, going_price},
    stock::{each_good, use_input},
    tables::{
        Actor, ActorRow, ActorView, Actors, Carter, CarterRow, Carters, FirmView, Firms, RingSlot,
    },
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

struct Trips;
struct Fares;

impl Tally for Trips {
    type By = Carter;
}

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

pub fn haul(world: &World) -> Result<()> {
    if world.rows::<Carter>() > 0 {
        let device = &world.device;
        let day = world.play().tune(HaulTerms {
            seed: world.scenario.config().seed as u32,
            firms: world.config().carting_firms(),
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
    }
    Ok(())
}

#[track_caller]
fn assign(world: &World, loads: &StreamStore, carts: &StreamStore) -> Result<Cleared> {
    let config = world.config();
    Ladder {
        levels: &config.towns.nationwide(),
        want_bits: u32::BITS,
        supply_bits: TURN_BITS,
        wants: Sharing::InTurn,
        supplies: Sharing::InTurn,
        prices: PriceOrder::CheapestFirst,
        fare: Fare::new(config.commute_speed, u32::MAX),
    }
    .run(&world.device, loads, &[carts])
}

#[cube]
fn turn(actor: u32, seed: u32, day: u32) -> u32 {
    mix(actor ^ mix(seed ^ day)) >> comptime!(u32::BITS - TURN_BITS)
}

#[system(over = Actor)]
fn list_loads(
    client: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    firms: Firms,
    mut control: Control,
    tables: MarketTables,
    rings: RingGoods,
    towns: HomeTowns,
    terms: HaulTerms,
    clock: Clock,
    mut loads: Listing<Loads>,
    mut needed: Fill<Needed>,
) {
    let row = client.id().row();
    let consignment = Consignment::waiting(
        &tables,
        &rings,
        &config,
        &profiles,
        &client.view(),
        &firms.beside(&client).view(),
        &mut control.words,
    );
    if consignment.minutes > 0 {
        let profile = profiles.at(Ref::beside(client.id()));
        let place = profile.location();
        loads.list(Want {
            owner: row,
            home: towns.of(place),
            node: 0u32,
            rank: consignment.rank(turn(profile.sequence(), terms.seed, clock.day())),
            access: 1u32,
            limit: consignment.bid,
            rate: 0u32,
            x: place.x,
            y: place.y,
            amount: ticks(consignment.minutes, 0),
            budget: ticks(0u32, comptime!(HIGHEST_FEE)),
        });
        if consignment.bid >= going_price(&config, comptime!(Service::Haulage)) {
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
        config: &EconomyConfig,
        profiles: &Profiles<Reading>,
        client: &ActorView,
        retail: &FirmView,
        control: &mut [u32],
    ) -> Consignment {
        let funds = plus(client.delivery_escrow(), client.cash()).record(control);
        let waiting = client.road_freight();
        let mut effort = zero();
        let mut value = zero();
        if !equal(waiting, zero()) {
            let candidates = rings.of(client.id().row());
            for days in 1..config.ring {
                let mut goods = candidates;
                while goods != 0 {
                    let good = goods.trailing_zeros() + 1;
                    let units = client.awaiting_cartage(each_good(good), At::<RingSlot>::new(days));
                    let unit_days = times(units, days).record(control);
                    effort = plus(effort, freight_load(config, good, unit_days, control))
                        .record(control);
                    let worth =
                        times(units, worth(tables, profiles, client, retail, good)).record(control);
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
fn spare_minutes(household: &ActorView) -> u32 {
    select(
        household.worker().extract(LOW_WORD) == NO_ACTOR,
        0u32,
        household.time().extract(LOW_WORD),
    )
}

#[cube]
fn free_minutes(driver: &ActorView, crewed: bool) -> u32 {
    select(
        crewed,
        driver.crew_minutes().extract(LOW_WORD),
        spare_minutes(driver),
    )
}

#[cube]
fn carter_price(config: &EconomyConfig, driver: &ActorView, crewed: bool) -> u32 {
    select(
        crewed,
        driver.price().extract(LOW_WORD),
        going_price(config, comptime!(Service::Haulage)),
    )
}

#[system(over = Carter)]
fn list_carts(
    carter: CarterRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    towns: HomeTowns,
    terms: HaulTerms,
    clock: Clock,
    mut crews: Listing<Crews>,
    mut neighbours: Listing<Neighbours>,
) {
    let row = carter.id().row();
    let driver = actors.at(carter.actor().target());
    let crewed = row < terms.firms;
    let minutes = min(free_minutes(&driver, crewed), fed_minutes(&config, &driver));
    if minutes > 0 {
        let profile = profiles.at(Ref::beside(driver.id()));
        let place = profile.location();
        let cart = Supply {
            owner: row,
            kind: 0u32,
            home: towns.of(place),
            node: 0u32,
            rank: turn(profile.sequence(), terms.seed, clock.day()),
            price: carter_price(&config, &driver, crewed),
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

#[system(over = Listed<Trades>)]
fn load_carts(
    id: RowId,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    mut control: Control,
    rings: RingGoods,
    carters: Carters,
    terms: HaulTerms,
    clock: Clock,
    trades: Listed<Trades>,
    mut trips: Post<Trips>,
    mut fares: Post<Fares>,
    mut crewed: Fill<Crewed>,
) {
    let trades = trades.trades();
    if trades.leads(id.row) {
        let row = trades.trade(id.row).claim;
        let mut client = actors.claim(Unique::<Actor>::assume(Ref::<Actor>::new(row)));
        let haul = Haul {
            goods: rings.of(row),
            firms: terms.firms,
            day: clock.day(),
            first: id.row,
            trades,
        };
        let drivers = Drivers::new(&actors, &carters, &profiles);
        let minutes = haul.carry(
            &config,
            &mut client,
            &drivers,
            &mut trips,
            &mut fares,
            &mut control.words,
        );
        crewed.fill(0u32, ticks(minutes, 0));
    }
}

#[derive(CubeType)]
struct Haul {
    goods: u32,
    firms: u32,
    day: u32,
    first: u32,
    trades: TradeRows,
}

#[derive(CubeType)]
struct Drivers<'a> {
    actors: &'a Actors,
    carters: &'a Carters,
    profiles: &'a Profiles<Reading>,
}

#[cube]
impl<'a> Drivers<'a> {
    fn new(actors: &'a Actors, carters: &'a Carters, profiles: &'a Profiles<Reading>) -> Self {
        Drivers::<'a> {
            actors,
            carters,
            profiles,
        }
    }

    fn of(&self, offer: u32) -> ActorView {
        self.actors
            .at(self.carters.at(Ref::<Carter>::new(offer)).actor().target())
    }

    fn trip(&self, driver: &ActorView, client: &ActorView) -> u32 {
        let driver_at = self.profiles.at(Ref::beside(driver.id())).location();
        driver_at.distance(&self.profiles.at(Ref::beside(client.id())).location())
    }
}

#[derive(CubeType)]
struct FreightPurse {
    cash: Ticks,
    escrow: Ticks,
    obligation: Ticks,
}

#[cube]
impl FreightPurse {
    fn load(client: &ActorView, control: &mut [u32]) -> FreightPurse {
        let escrow = client.delivery_escrow();
        FreightPurse {
            cash: client.cash(),
            escrow,
            obligation: plus(escrow, client.cartage_payable()).record(control),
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

    fn store(&self, client: &mut ActorRow) {
        let opening = client.cash();
        CashPayment::of(positive(opening, self.cash)).debit(client);
        CashPayment::of(positive(self.cash, opening)).credit(client);
        CashPayment::of(minus(client.delivery_escrow(), self.escrow)).release_delivery(client);
        client.set_cartage_payable(minus(self.obligation, self.escrow));
    }
}

#[cube]
impl Haul {
    fn carry(
        &self,
        config: &EconomyConfig,
        client: &mut ActorRow,
        drivers: &Drivers<'_>,
        trips: &mut Post<Trips>,
        fares: &mut Post<Fares>,
        control: &mut [u32],
    ) -> u32 {
        let mut purse = FreightPurse::load(&client.view(), control);
        let mut waiting = client.road_freight();
        let mut crewed_minutes = 0u32;
        let mut row = self.first;
        let mut first_day = 1u32;
        while self.trades.holds(row, client.id().row()) {
            let trade = self.trades.trade(row);
            let crewed = trade.offer < self.firms;
            let driver = drivers.of(trade.offer);
            let price = carter_price(config, &driver, crewed);
            let offered = trade.amount.extract(LOW_WORD);
            let mut minutes = offered;
            let mut income = zero();
            let mut days = first_day;
            let mut pending = config.ring;
            while days < config.ring && minutes > 0 {
                let mut goods = self.goods;
                while goods != 0 && minutes > 0 {
                    let good = goods.trailing_zeros() + 1;
                    let good_at = each_good(good);
                    let waited = At::<RingSlot>::new(days);
                    let order = client.awaiting_cartage(good_at, waited);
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
                        pending = select(equal(load, order), pending, min(pending, days));
                        let slot = At::<RingSlot>::new((self.day + days) % config.ring);
                        client.add_shipments(good_at, slot, load);
                        client.set_awaiting_cartage(good_at, waited, minus(order, load));
                        waiting = minus(waiting, load);
                        let carried =
                            freight_load(config, good, times(load, days).record(control), control);
                        let fee = freight_charge(carried, price, control);
                        let used = haul_minutes(config, carried, control);
                        minutes -= min(minutes, used.extract(LOW_WORD));
                        let reserved = times(load, deposit(config, good, days)).record(control);
                        purse.pay(control, fee, reserved);
                        income = plus(income, fee).record(control);
                    }
                    goods &= goods - 1;
                }
                pending = select(goods == 0, pending, min(pending, days));
                days += 1;
            }
            first_day = min(pending, days);
            let worked = offered - minutes;
            let trip = drivers.trip(&driver, &client.view());
            let travel = ceildiv(trip, config.commute_speed) * comptime!(COMMUTE_LEGS);
            trips.post(trade.offer, select(worked > 0, worked + travel, 0u32), 0u32);
            fares.post_amount(trade.offer, income);
            crewed_minutes += select(crewed, worked, 0u32);
            row += 1;
        }
        purse.store(client);
        client.set_road_freight(waiting);
        crewed_minutes
    }
}

#[system(over = Carter)]
fn pay_carters(
    carter: CarterRow,
    config: EconomyConfig,
    actors: Actors,
    terms: HaulTerms,
    trips: Sums<Trips>,
    fares: Sums<Fares>,
    crewed_minutes: Columns<Crewed>,
    needed: Columns<Needed>,
) {
    let row = carter.id().row();
    let mut driver = actors.claim(carter.actor());
    let crewed = row < terms.firms;
    let free = free_minutes(&driver.view(), crewed);
    let offered = min(free, fed_minutes(&config, &driver.view()));
    let worked = min(trips.first(row), free);
    let income = fares.amount(row);
    if worked > 0 {
        let fodder = good_word(Good::Fodder);
        let fed = eaten(&config, &driver.view(), worked);
        use_input(&mut driver, fodder, fed);
    }
    if crewed {
        let carried = crewed_minutes.total(0u32);
        let stranded = positive(needed.total(0u32), carried);
        driver.set_crew_minutes(ticks(free - worked, 0));
        driver.add_unfilled(select(
            worked >= offered,
            bounded_product_ceiling(stranded, ticks(worked, 0), maximum(carried, ticks(1, 0))),
            zero(),
        ));
    } else {
        let time = driver.time().extract(LOW_WORD);
        driver.set_time(ticks(time - worked, 0));
    }
    driver.add_cartage_minutes(ticks(worked, 0));
    CashPayment::of(income).credit(&mut driver);
    driver.set_cartage_income(income);
}
