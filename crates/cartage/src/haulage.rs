use crate::road::{rate, waiting_field};
use anyhow::Result;
use bad_econ_compute::{
    gpu::random::mix,
    parallel::{
        Reduction,
        scatter::{Folds, ScatterGroups, ScatterSink, ScatterSlots, SinkOffsets},
    },
    system::{AsBufferArg, ITEMS, Members, Tiling},
};
use bad_econ_core::{
    operator::{
        Cleared, Fare, Ladder, PriceOrder, Sharing, Supply, TradeBook, TradeRows, Want,
        prefix_words, tick_prefix,
    },
    stream::{RecordLoad, StreamStore},
};
use bad_econ_core::{system, system::Clock, system::Config};
use bad_econ_domain::railway::CART_MINUTES_PER_UNIT_DAY;
use bad_econ_world::{
    host::{Books, Control, EconomyHost},
    policy::COMMUTE_LEGS,
    tables::actor,
    *,
};
use burn_wgpu::CubeTensor;

const TURN_BITS: u32 = 16;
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
            host.dispatch::<_, RemainderInput>(
                keep_remainders,
                Tiling::whole(ITEMS, clients, device.workgroup()),
                |_| RemainderInputLaunch {
                    left: firms.wants_left.buffer_arg(),
                    flags: loads.flags().buffer_arg(),
                    records: loads.records().buffer_arg(),
                    clients: clients as u32,
                },
            );
            let households = Fleet::Households.assign(host, seed, &loads)?;
            let trades = [&firms, &households]
                .into_iter()
                .flat_map(|cleared| &cleared.rungs)
                .map(|rung| &rung.trades)
                .collect::<Vec<_>>();
            let shifts = match TradeBook::by_claim(device, &trades, clients) {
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
            want_bits: TURN_BITS,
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
        Self {
            carters: zeroed(host, host.config().cartage_accounts.meta.num_elements()),
            fleet: zeroed(host, 1),
        }
    }

    fn worked(host: &EconomyHost<'_>, clients: usize, book: &TradeBook) -> Self {
        let device = host.device();
        let config = host.config();
        let rows = book.trades.capacity;
        let carters = config.cartage_accounts.meta.num_elements();
        let trades = book.trades.records();
        let through = device.empty(prefix_words(device, rows));
        host.dispatch::<_, MinuteInput>(
            list_minutes,
            Tiling::whole(ITEMS, rows, device.workgroup()),
            |_| MinuteInputLaunch {
                trades: trades.buffer_arg(),
                trade_count: rows as u32,
                minutes: through.buffer_arg(),
            },
        );
        tick_prefix(device, &through, rows);
        let hauled = device.empty(clients * HAUL_WORDS as usize);
        host.dispatch::<_, HaulInput>(
            load_carts,
            Tiling::whole(ITEMS, clients, device.workgroup()),
            |_| HaulInputLaunch {
                tables: config.tables(),
                trades: trades.buffer_arg(),
                trade_count: rows as u32,
                through: through.buffer_arg(),
                hauled: hauled.buffer_arg(),
            },
        );
        let shifts = groups(host, rows, carters);
        let fleet = groups(host, rows, 1);
        host.dispatch::<_, ShareInput>(
            share_fares,
            Tiling::whole(ITEMS, rows, device.workgroup()),
            |_| ShareInputLaunch {
                drivers: config.cartage_accounts.buffer_arg(),
                firms: config.cartage_firms,
                trades: trades.buffer_arg(),
                trade_count: rows as u32,
                through: through.buffer_arg(),
                hauled: hauled.buffer_arg(),
                shifts: shifts.buffer.buffer_arg(),
                fleet: fleet.buffer.buffer_arg(),
            },
        );
        Self {
            carters: summed(host, &shifts, carters),
            fleet: summed(host, &fleet, 1),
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
    let clients = loads.capacity;
    let totals = groups(host, clients, 1);
    host.dispatch::<_, NeedInput>(
        total_needs,
        Tiling::whole(ITEMS, clients, host.device().workgroup()),
        |_| NeedInputLaunch {
            flags: loads.flags().buffer_arg(),
            records: loads.records().buffer_arg(),
            clients: clients as u32,
            totals: totals.buffer.buffer_arg(),
        },
    );
    summed(host, &totals, 1)
}

fn zeroed(host: &EconomyHost<'_>, keys: usize) -> CubeTensor {
    let totals = host.device().empty(2 * keys);
    host.device().clear(&totals);
    totals
}

fn groups(host: &EconomyHost<'_>, rows: usize, keys: usize) -> ScatterGroups {
    ScatterGroups::over(
        host.device().empty(ScatterGroups::words(rows, keys)),
        rows,
        keys,
    )
}

fn summed(host: &EconomyHost<'_>, groups: &ScatterGroups, keys: usize) -> CubeTensor {
    let totals = zeroed(host, keys);
    groups.reduce(
        host.device(),
        Folds {
            first: Reduction::Sum,
            second: Reduction::Sum,
        },
        ScatterSink::Pair,
        &totals,
        SinkOffsets {
            primary: 0,
            secondary: 0,
        },
    );
    totals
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
    Actor::road_freight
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
        let minutes = waiting_minutes(&input.value.tables, &economy, &mut control.words, client);
        input.value.flags.set(client, u32::cast_from(minutes > 0));
        if minutes > 0 {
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
                    rank: mix(client ^ mix(input.value.seed ^ clock.day()))
                        >> comptime!(u32::BITS - TURN_BITS),
                    access: 1u32,
                    limit: comptime!(HIGHEST_FEE),
                    rate: 0u32,
                    x,
                    y,
                    amount: ticks(minutes, 0),
                    budget: ticks(0u32, comptime!(HIGHEST_FEE)),
                },
            );
        }
    }
}

#[cube]
fn waiting_minutes(
    tables: &MarketTables,
    economy: &EconomyView<'_>,
    control: &mut [u32],
    client: u32,
) -> u32 {
    let config = economy.ledger.config;
    let funds = plus(
        economy.ledger.value(Field::DeliveryEscrow, client),
        economy.ledger.value(Field::Cash, client),
    )
    .record(control);
    let waiting = economy.ledger.value(Field::RoadFreight, client);
    let mut effort = zero();
    if !equal(waiting, zero()) {
        let candidates = tables.ring_goods(client);
        for days in 1..config.ring {
            let mut goods = candidates;
            while goods != 0 {
                let field = waiting_field(config, goods.trailing_zeros() + 1, days);
                let minutes = times(
                    economy.ledger.value_at(field, client),
                    days * comptime!(CART_MINUTES_PER_UNIT_DAY),
                )
                .record(control);
                effort = plus(effort, minutes).record(control);
                goods &= goods - 1;
            }
        }
    }
    let affordable = times(
        divide(funds, rate(config, 1)),
        comptime!(CART_MINUTES_PER_UNIT_DAY),
    )
    .record(control);
    minimum(minimum(effort, affordable), ticks(u32::MAX, 0)).extract(LOW_WORD)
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

#[system(threads)]
#[access(reads(Actor::crew_minutes, Actor::time, Actor::worker))]
fn list_carts(books: Books, mut input: Config<CartInput>, clock: Clock, members: Members) {
    let row = members.item;
    let carters = input.value.drivers.len();
    if row < carters {
        let driver = input.value.drivers.get(row);
        let ledger = Ledger::new(&books.words, &books.config);
        let crewed = row < input.value.firms;
        let minutes = match comptime!(input.value.fleet) {
            Fleet::Firms => select(crewed, crew_minutes(&ledger, driver), 0u32),
            Fleet::Households => select(crewed, 0u32, spare_minutes(&ledger, driver)),
        };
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
                    rank: mix(driver ^ mix(input.value.seed ^ clock.day()))
                        >> comptime!(u32::BITS - TURN_BITS),
                    price: 0u32,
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
struct MinuteInput {
    trades: Words,
    trade_count: u32,
    minutes: Words,
}

#[system(threads)]
fn list_minutes(mut input: Config<MinuteInput>, members: Members) {
    let row = members.item;
    if row < input.value.trade_count {
        let trade = TradeRows::new(&input.value.trades, input.value.trade_count).trade(row);
        input
            .value
            .minutes
            .set_amount(row * comptime!(TICK_WORDS as u32), trade.amount);
    }
}

#[cube]
fn minutes_before(through: &Words, row: u32) -> Ticks {
    let mut before = zero();
    if row > 0 {
        before = through.amount((row - 1) * comptime!(TICK_WORDS as u32));
    }
    before
}

#[derive(CubeType, CubeLaunch)]
struct HaulInput {
    tables: MarketTables,
    trades: Words,
    trade_count: u32,
    through: Words,
    hauled: Words,
}

#[system(threads)]
#[access(writes(
    Actor::awaiting_cartage,
    Actor::cartage_payable,
    Actor::cash,
    Actor::delivery_escrow,
    Actor::road_freight,
    Actor::shipments
))]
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
        let offered = minus(
            minutes_before(&input.value.through, trades.first(client + 1)),
            minutes_before(&input.value.through, first),
        )
        .extract(LOW_WORD);
        if offered > 0 {
            let mut economy = EconomyView::of(&books);
            let haul = carry(
                &input.value.tables,
                &mut economy,
                &mut control.words,
                client,
                clock.day(),
                offered,
            );
            let at = client * comptime!(HAUL_WORDS);
            input.value.hauled.set_amount(at, haul.minutes);
            input
                .value
                .hauled
                .set_amount(at + comptime!(TICK_WORDS as u32), haul.fee);
        }
    }
}

#[derive(CubeType)]
struct Haul {
    minutes: Ticks,
    fee: Ticks,
}

#[cube]
fn carry(
    tables: &MarketTables,
    economy: &mut EconomyView<'_>,
    control: &mut [u32],
    client: u32,
    day: u32,
    offered: u32,
) -> Haul {
    let config = economy.ledger.config;
    let deposit = economy.ledger.value(Field::DeliveryEscrow, client);
    let cash = economy.ledger.value(Field::Cash, client);
    let mut waiting = economy.ledger.value(Field::RoadFreight, client);
    let mut funds = plus(cash, deposit).record(control);
    let mut minutes = offered;
    let mut fees = zero();
    let candidates = tables.ring_goods(client);
    for days in 1..config.ring {
        let effort = days * comptime!(CART_MINUTES_PER_UNIT_DAY);
        let rate = rate(config, days);
        let mut goods = candidates;
        while goods != 0 && minutes >= effort && !lt(funds, ticks(rate, 0)) {
            let good = goods.trailing_zeros() + 1;
            let field = waiting_field(config, good, days);
            let order = economy.ledger.value_at(field, client);
            if !equal(order, zero()) {
                let load = minimum(
                    order,
                    minimum(divide(funds, rate), ticks(minutes / effort, 0)),
                );
                let fee = times(load, rate).record(control);
                let slot = config.delivery_column(good - 1, (day + days) % config.ring);
                economy.ledger.increase_at(control, slot, client, load);
                economy.ledger.set_at(field, client, minus(order, load));
                waiting = minus(waiting, load);
                minutes -= load.extract(LOW_WORD) * effort;
                funds = minus(funds, fee);
                fees = plus(fees, fee).record(control);
            }
            goods &= goods - 1;
        }
    }
    if !equal(fees, zero()) {
        let paid = minimum(fees, deposit);
        let due = minus(fees, paid);
        let payable = economy.ledger.value(Field::CartagePayable, client);
        economy
            .ledger
            .set(Field::DeliveryEscrow, client, minus(deposit, paid));
        economy
            .ledger
            .set(Field::CartagePayable, client, minus(payable, due));
        economy.ledger.set(Field::Cash, client, minus(cash, due));
        economy.ledger.set(Field::RoadFreight, client, waiting);
    }
    Haul {
        minutes: ticks(offered - minutes, 0),
        fee: fees,
    }
}

#[derive(CubeType, CubeLaunch)]
struct ShareInput {
    drivers: Words,
    firms: u32,
    trades: Words,
    trade_count: u32,
    through: Words,
    hauled: Words,
    shifts: Words,
    fleet: Words,
}

#[system(threads)]
fn share_fares(books: Books, mut input: Config<ShareInput>, members: Members) {
    let row = members.item;
    if row < input.value.trade_count {
        let trades = TradeRows::new(&input.value.trades, input.value.trade_count);
        let trade = trades.trade(row);
        let at = trade.claim * comptime!(HAUL_WORDS);
        let worked = input.value.hauled.amount(at);
        let fee = input.value.hauled.amount(at + comptime!(TICK_WORDS as u32));
        let opening = minutes_before(&input.value.through, trades.first(trade.claim));
        let from = minimum(
            minus(minutes_before(&input.value.through, row), opening),
            worked,
        );
        let until = minimum(
            minus(
                input
                    .value
                    .through
                    .amount(row * comptime!(TICK_WORDS as u32)),
                opening,
            ),
            worked,
        );
        let mut income = zero();
        if !equal(until, from) {
            income = minus(
                bounded_product_ratio(until, fee, worked),
                bounded_product_ratio(from, fee, worked),
            );
        }
        let driver = input.value.drivers.get(trade.offer);
        let minutes = minus(until, from).extract(LOW_WORD);
        let travel = ceildiv(
            books.actors.distance(driver, trade.claim),
            books.config.commute_speed,
        ) * comptime!(COMMUTE_LEGS);
        let slots = ScatterSlots::new(0u32, input.value.trade_count);
        slots.store(
            &mut input.value.shifts,
            row,
            trade.offer,
            select(minutes > 0, minutes + travel, 0u32),
            income.extract(LOW_WORD),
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
fn total_needs(mut input: Config<NeedInput>, members: Members) {
    let client = members.item;
    if client < input.value.clients {
        let mut minutes = 0u32;
        if input.value.flags.get(client) != 0 {
            minutes = Want::load(&input.value.records, input.value.clients, client)
                .amount
                .extract(LOW_WORD);
        }
        ScatterSlots::new(0u32, input.value.clients).store(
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
        Actor::time,
        Actor::unfilled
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
        let worked = min(input.value.shifts.get(2 * row), free);
        let income = ticks(input.value.shifts.get(2 * row + 1), 0);
        if crewed {
            let stranded = input.value.needed.get(0u32) - input.value.fleet.get(0u32);
            ledger.set_number(Field::CrewMinutes, driver, free - worked);
            ledger.increase(
                &mut control.words,
                Field::Unfilled,
                driver,
                ticks(ceildiv(stranded, input.value.firms), 0),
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
