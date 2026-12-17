use crate::road::{
    affordable, charge, deposit, eaten, fed_minutes, freight_load, haul_capacity, haul_minutes,
    kilogram_rate, load_day_value, waiting_field, worth,
};
use anyhow::Result;
use bad_econ_compute::{
    gpu::random::mix,
    parallel::scatter::{ScatterGroups, ScatterSlots},
    system::{AsBufferArg, ITEMS, Members, Tiling},
};
use bad_econ_core::{
    operator::{Cleared, Fare, Ladder, PriceOrder, Sharing, Supply, TradeBook, TradeRows, Want},
    stream::{RecordLoad, StreamStore},
};
use bad_econ_core::{system, system::Clock, system::Config};
use bad_econ_domain::arithmetic::PRICE_LIMIT;
use bad_econ_world::{
    host::{Books, Control, EconomyHost},
    policy::COMMUTE_LEGS,
    service::{Service, going_price},
    tables::{actor, firm},
    *,
};
use burn_wgpu::CubeTensor;

const TURN_BITS: u32 = 16;
const BID_BITS: u32 = u32::BITS - PRICE_LIMIT.leading_zeros();
const BID_TURN_BITS: u32 = u32::BITS - BID_BITS;
const HIGHEST_FEE: u32 = u32::MAX / 2;
const HAUL_WORDS: u32 = 2 * TICK_WORDS as u32;

pub fn haul(host: &EconomyHost<'_>, seed: u32) -> Result<()> {
    let device = host.device();
    let config = host.config();
    let carters = config.cartage_accounts.meta.num_elements();
    match carters {
        0 => Ok(()),
        _ => {
            let clients = config.actors as usize;
            let loads = StreamStore::new::<Want>(device, "loads", clients, 0);
            host.dispatch::<_, LoadInput>(
                list_loads,
                Tiling::whole(ITEMS, clients, device.workgroup()),
                |_| LoadInputLaunch {
                    tables: config.tables(),
                    towns: config.towns.towns.buffer_arg(),
                    grid: config.towns.grid().launch(),
                    flags: loads.flags().buffer_arg(),
                    records: loads.records().buffer_arg(),
                    seed,
                },
            );
            let needed = needed(host, &loads);
            let firms = Fleet::Firms.assign(host, seed, &loads)?;
            let left = firms.wants_left(device);
            host.dispatch::<_, RemainderInput>(
                keep_remainders,
                Tiling::whole(ITEMS, clients, device.workgroup()),
                |_| RemainderInputLaunch {
                    left: left.buffer_arg(),
                    flags: loads.flags().buffer_arg(),
                    records: loads.records().buffer_arg(),
                    clients: clients as u32,
                },
            );
            let households = Fleet::Households.assign(host, seed, &loads)?;
            let trades = firms.trades.iter().chain(&households.trades);
            let shifts = match TradeBook::by_claim(device, trades, clients) {
                Some(book) => Shifts::worked(host, clients, &book),
                None => Shifts::idle(host),
            };
            shifts.pay(host, &needed);
            Ok(())
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Fleet {
    Firms,
    Households,
}

impl Fleet {
    fn assign(self, host: &EconomyHost<'_>, seed: u32, loads: &StreamStore) -> Result<Cleared> {
        let device = host.device();
        let config = host.config();
        let carters = config.cartage_accounts.meta.num_elements();
        let carts = StreamStore::new::<Supply>(device, "carts", carters, 0);
        host.dispatch::<_, CartInput>(
            list_carts,
            Tiling::whole(ITEMS, carters, device.workgroup()),
            |_| CartInputLaunch {
                drivers: config.cartage_accounts.buffer_arg(),
                firms: config.cartage_firms,
                fleet: self,
                towns: config.towns.towns.buffer_arg(),
                grid: config.towns.grid().launch(),
                flags: carts.flags().buffer_arg(),
                records: carts.records().buffer_arg(),
                seed,
            },
        );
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
        .run(device, loads, &[&carts])
    }
}

struct Shifts {
    carters: CubeTensor,
    fleet: CubeTensor,
}

impl Shifts {
    fn idle(host: &EconomyHost<'_>) -> Self {
        let carters = host.config().cartage_accounts.meta.num_elements();
        let [carters, fleet] = [carters, 1].map(|keys| ScatterGroups::none(host.device(), keys));
        Self { carters, fleet }
    }

    fn worked(host: &EconomyHost<'_>, clients: usize, book: &TradeBook) -> Self {
        let device = host.device();
        let config = host.config();
        let rows = book.trades.capacity;
        let carters = config.cartage_accounts.meta.num_elements();
        let trades = book.trades.records();
        let hauled = device.empty(rows * HAUL_WORDS as usize);
        host.dispatch::<_, HaulInput>(
            load_carts,
            Tiling::whole(ITEMS, clients, device.workgroup()),
            |_| HaulInputLaunch {
                tables: config.tables(),
                drivers: config.cartage_accounts.buffer_arg(),
                firms: config.cartage_firms,
                trades: trades.buffer_arg(),
                trade_count: rows as u32,
                hauled: hauled.buffer_arg(),
            },
        );
        let [shifts, fleet] = [carters, 1].map(|keys| ScatterGroups::new(device, rows, keys));
        host.dispatch::<_, ShareInput>(
            share_fares,
            Tiling::whole(ITEMS, rows, device.workgroup()),
            |_| ShareInputLaunch {
                drivers: config.cartage_accounts.buffer_arg(),
                firms: config.cartage_firms,
                trades: trades.buffer_arg(),
                trade_count: rows as u32,
                hauled: hauled.buffer_arg(),
                shifts: shifts.buffer.buffer_arg(),
                fleet: fleet.buffer.buffer_arg(),
            },
        );
        Self {
            carters: shifts.sums(device),
            fleet: fleet.sums(device),
        }
    }

    fn pay(&self, host: &EconomyHost<'_>, needed: &CubeTensor) {
        let device = host.device();
        let config = host.config();
        let carters = config.cartage_accounts.meta.num_elements();
        host.dispatch::<_, WageInput>(
            pay_carters,
            Tiling::whole(ITEMS, carters, device.workgroup()),
            |_| WageInputLaunch {
                drivers: config.cartage_accounts.buffer_arg(),
                firms: config.cartage_firms,
                shifts: self.carters.buffer_arg(),
                fleet: self.fleet.buffer_arg(),
                needed: needed.buffer_arg(),
            },
        );
    }
}

fn needed(host: &EconomyHost<'_>, loads: &StreamStore) -> CubeTensor {
    let device = host.device();
    let clients = loads.capacity;
    let totals = ScatterGroups::new(device, clients, 1);
    host.dispatch::<_, NeedInput>(
        total_needs,
        Tiling::whole(ITEMS, clients, device.workgroup()),
        |_| NeedInputLaunch {
            flags: loads.flags().buffer_arg(),
            records: loads.records().buffer_arg(),
            clients: clients as u32,
            totals: totals.buffer.buffer_arg(),
        },
    );
    totals.sums(device)
}

#[cube]
fn turn(actor: u32, seed: u32, day: u32) -> u32 {
    mix(actor ^ mix(seed ^ day)) >> comptime!(u32::BITS - TURN_BITS)
}

#[derive(CubeType, CubeLaunch)]
struct LoadInput {
    tables: MarketTables,
    towns: Words,
    grid: SpatialGrid,
    flags: Words,
    records: Words,
    seed: u32,
}

#[system(threads)]
#[access(reads(
    Actor::awaiting_cartage,
    Actor::cash,
    Actor::delivery_escrow,
    Actor::enterprise_model,
    Actor::first_input,
    Actor::first_input_ticks,
    Actor::grain_quote,
    Actor::output_ticks,
    Actor::price,
    Actor::road_freight,
    Actor::second_input,
    Actor::second_input_ticks,
    Firm::retail_quote
))]
fn list_loads(
    books: Books,
    mut control: Control,
    mut input: Config<LoadInput>,
    clock: Clock,
    members: Members,
) {
    let config = &books.config;
    let client = members.item;
    if client < config.actors {
        let economy = EconomyView::of(&books);
        let consignment =
            Consignment::waiting(&input.value.tables, &economy, &mut control.words, client);
        input
            .value
            .flags
            .set(client, u32::cast_from(consignment.minutes > 0));
        if consignment.minutes > 0 {
            let x = books.actors.x(client);
            let y = books.actors.y(client);
            Want::store(
                &mut input.value.records,
                config.actors,
                client,
                Want {
                    owner: client,
                    home: input.value.towns.get(input.value.grid.cell_at(x, y)),
                    node: 0u32,
                    rank: consignment.rank(turn(client, input.value.seed, clock.day())),
                    access: 1u32,
                    limit: consignment.bid,
                    rate: 0u32,
                    x,
                    y,
                    amount: ticks(consignment.minutes, 0),
                    budget: ticks(0u32, comptime!(HIGHEST_FEE)),
                },
            );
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
            let candidates = tables.ring_goods(client);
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

#[derive(CubeType, CubeLaunch)]
struct CartInput {
    drivers: Words,
    firms: u32,
    #[cube(comptime)]
    fleet: Fleet,
    towns: Words,
    grid: SpatialGrid,
    flags: Words,
    records: Words,
    seed: u32,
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
fn carter_price(ledger: &Ledger<'_>, driver: u32, crewed: bool) -> u32 {
    select(
        crewed,
        ledger.number(Field::Price, driver),
        going_price(ledger.config, comptime!(Service::Haulage)),
    )
}

#[system(threads)]
#[access(reads(
    Actor::crew_minutes,
    Actor::inventory,
    Actor::price,
    Actor::time,
    Actor::worker
))]
fn list_carts(books: Books, mut input: Config<CartInput>, clock: Clock, members: Members) {
    let row = members.item;
    let carters = input.value.drivers.len();
    if row < carters {
        let driver = input.value.drivers.get(row);
        let ledger = Ledger::new(&books.words, &books.config);
        let crewed = row < input.value.firms;
        let available = match comptime!(input.value.fleet) {
            Fleet::Firms => select(crewed, crew_minutes(&ledger, driver), 0u32),
            Fleet::Households => select(crewed, 0u32, spare_minutes(&ledger, driver)),
        };
        let minutes = min(available, fed_minutes(&ledger, driver));
        input.value.flags.set(row, u32::cast_from(minutes > 0));
        if minutes > 0 {
            let x = books.actors.x(driver);
            let y = books.actors.y(driver);
            Supply::store(
                &mut input.value.records,
                carters,
                row,
                Supply {
                    owner: row,
                    kind: 0u32,
                    home: input.value.towns.get(input.value.grid.cell_at(x, y)),
                    node: 0u32,
                    rank: turn(driver, input.value.seed, clock.day()),
                    price: carter_price(&ledger, driver, crewed),
                    x,
                    y,
                    amount: ticks(minutes, 0),
                },
            );
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct RemainderInput {
    left: Words,
    flags: Words,
    records: Words,
    clients: u32,
}

#[system(threads)]
fn keep_remainders(mut input: Config<RemainderInput>, members: Members) {
    let client = members.item;
    if client < input.value.clients && input.value.flags.get(client) != 0 {
        let left = input
            .value
            .left
            .amount(client * comptime!(TICK_WORDS as u32));
        let mut want = Want::load(&input.value.records, input.value.clients, client);
        want.amount = left;
        Want::store(&mut input.value.records, input.value.clients, client, want);
        input
            .value
            .flags
            .set(client, u32::cast_from(!equal(left, zero())));
    }
}

#[derive(CubeType, CubeLaunch)]
struct HaulInput {
    tables: MarketTables,
    drivers: Words,
    firms: u32,
    trades: Words,
    trade_count: u32,
    hauled: Words,
}

#[system(threads)]
#[access(
    reads(Actor::price),
    writes(
        Actor::awaiting_cartage,
        Actor::cartage_payable,
        Actor::cash,
        Actor::delivery_escrow,
        Actor::road_freight,
        Actor::shipments
    )
)]
fn load_carts(
    books: Books,
    mut control: Control,
    mut input: Config<HaulInput>,
    clock: Clock,
    members: Members,
) {
    let client = members.item;
    if client < books.config.actors {
        let trades = TradeRows::new(&input.value.trades, input.value.trade_count);
        let first = trades.first(client);
        let last = trades.first(client + 1);
        if first < last {
            let mut economy = EconomyView::of(&books);
            let mut haul = Haul {
                tables: input.value.tables,
                drivers: input.value.drivers,
                firms: input.value.firms,
                hauled: input.value.hauled,
                client,
                day: clock.day(),
            };
            haul.carry(&mut economy, &mut control.words, &trades, first, last);
        }
    }
}

#[derive(CubeType)]
struct Haul {
    tables: MarketTables,
    drivers: Words,
    firms: u32,
    hauled: Words,
    client: u32,
    day: u32,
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
        &mut self,
        economy: &mut EconomyView<'_>,
        control: &mut [u32],
        trades: &TradeRows,
        first: u32,
        last: u32,
    ) {
        let config = economy.ledger.config;
        let client = self.client;
        let mut purse = FreightPurse::load(&economy.ledger, control, client);
        let mut waiting = economy.ledger.value(Field::RoadFreight, client);
        let candidates = self.tables.ring_goods(client);
        for row in first..last {
            let trade = trades.trade(row);
            let driver = self.drivers.get(trade.offer);
            let price = carter_price(&economy.ledger, driver, trade.offer < self.firms);
            let offered = trade.amount.extract(LOW_WORD);
            let mut minutes = offered;
            let mut income = zero();
            for days in 1..config.ring {
                let mut goods = candidates;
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
            let at = row * comptime!(HAUL_WORDS);
            self.hauled.set_amount(at, ticks(offered - minutes, 0));
            self.hauled
                .set_amount(at + comptime!(TICK_WORDS as u32), income);
        }
        purse.store(&mut economy.ledger, client);
        economy.ledger.set(Field::RoadFreight, client, waiting);
    }
}

#[derive(CubeType, CubeLaunch)]
struct ShareInput {
    drivers: Words,
    firms: u32,
    trades: Words,
    trade_count: u32,
    hauled: Words,
    shifts: Words,
    fleet: Words,
}

#[system(threads)]
fn share_fares(books: Books, mut input: Config<ShareInput>, members: Members) {
    let row = members.item;
    if row < input.value.trade_count {
        let trade = TradeRows::new(&input.value.trades, input.value.trade_count).trade(row);
        let at = row * comptime!(HAUL_WORDS);
        let minutes = input.value.hauled.amount(at).extract(LOW_WORD);
        let income = input
            .value
            .hauled
            .amount(at + comptime!(TICK_WORDS as u32))
            .extract(LOW_WORD);
        let driver = input.value.drivers.get(trade.offer);
        let travel = ceildiv(
            books.actors.distance(driver, trade.claim),
            books.config.commute_speed,
        ) * comptime!(COMMUTE_LEGS);
        let slots = ScatterSlots::new(input.value.trade_count);
        slots.store(
            &mut input.value.shifts,
            row,
            trade.offer,
            select(minutes > 0, minutes + travel, 0u32),
            income,
        );
        slots.store(
            &mut input.value.fleet,
            row,
            0u32,
            select(trade.offer < input.value.firms, minutes, 0u32),
            0u32,
        );
    }
}

#[derive(CubeType, CubeLaunch)]
struct NeedInput {
    flags: Words,
    records: Words,
    clients: u32,
    totals: Words,
}

#[system(threads)]
fn total_needs(books: Books, mut input: Config<NeedInput>, members: Members) {
    let client = members.item;
    if client < input.value.clients {
        let mut minutes = 0u32;
        if input.value.flags.get(client) != 0 {
            let want = Want::load(&input.value.records, input.value.clients, client);
            minutes = select(
                want.limit >= going_price(&books.config, comptime!(Service::Haulage)),
                want.amount.extract(LOW_WORD),
                0u32,
            );
        }
        ScatterSlots::new(input.value.clients).store(
            &mut input.value.totals,
            client,
            0u32,
            minutes,
            0u32,
        );
    }
}

#[derive(CubeType, CubeLaunch)]
struct WageInput {
    drivers: Words,
    firms: u32,
    shifts: Words,
    fleet: Words,
    needed: Words,
}

#[system(threads)]
#[access(
    reads(Actor::worker),
    writes(
        Actor::cartage_income,
        Actor::cartage_minutes,
        Actor::cash,
        Actor::crew_minutes,
        Actor::goods_used,
        Actor::inventory,
        Actor::time,
        Actor::unfilled,
        Actor::used
    )
)]
fn pay_carters(books: Books, mut control: Control, input: Config<WageInput>, members: Members) {
    let row = members.item;
    if row < input.value.drivers.len() {
        let driver = input.value.drivers.get(row);
        let crewed = row < input.value.firms;
        let mut ledger = Ledger::new(&books.words, &books.config);
        let free = select(
            crewed,
            crew_minutes(&ledger, driver),
            spare_minutes(&ledger, driver),
        );
        let offered = min(free, fed_minutes(&ledger, driver));
        let worked = min(input.value.shifts.get(2 * row), free);
        let income = ticks(input.value.shifts.get(2 * row + 1), 0);
        if worked > 0 {
            let fodder = good_word(Good::Fodder);
            let stock = ledger.good_value(GoodAccount::Inventory, fodder, driver);
            let fed = eaten(&ledger, driver, worked);
            ledger.use_input(&mut control.words, fodder, driver, stock, fed);
        }
        if crewed {
            let stranded = input.value.needed.get(0u32) - input.value.fleet.get(0u32);
            ledger.set_number(Field::CrewMinutes, driver, free - worked);
            ledger.increase(
                &mut control.words,
                Field::Unfilled,
                driver,
                select(
                    worked >= offered,
                    CheckedTicks::ceiling_ratio(
                        ticks(stranded, 0),
                        worked,
                        max(input.value.fleet.get(0u32), 1),
                    )
                    .value,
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
}
