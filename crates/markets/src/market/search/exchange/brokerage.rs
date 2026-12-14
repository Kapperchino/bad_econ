use super::*;
use crate::market::posting::Postings;
use crate::market::search::quotes::SearchLanes;
use anyhow::Result;
use bad_econ_compute::{
    gpu::random::mix,
    parallel::{
        Reduction,
        scatter::{Folds, ScatterGroups, ScatterSink, ScatterSlots, SinkOffsets},
    },
    system::Tiling,
};
use bad_econ_core::{
    operator::{
        Choice, Fare, Ladder, Level, Places, PriceOrder, Sharing, Supply, TradeBook, TradeRows,
        Want, supply, want,
    },
    stream::{FieldSpan, RecordLoad, StreamStore},
};
use bad_econ_core::{system, system::Config};
use bad_econ_domain::commerce::{EXPECTED_FEES, REQUESTED_ORDERS, REQUESTED_UNITS, TURNOVER};
use bad_econ_world::{
    host::{Books, Control, EconomyHost},
    tables::{actor, firm},
};
use burn_wgpu::CubeTensor;

const FEE_LIMIT: u32 = u32::MAX / 2;
const FEE_BITS: u32 = 16;
const LOT_BITS: u32 = 8;
const CASH_SHARE: u32 = 4;
const INTRODUCTION_ROUNDS: usize = 4;
const VALUE_SHIFT: u32 = 8;

pub struct Introductions {
    wants: StreamStore,
}

impl Introductions {
    pub(crate) fn sought(
        host: &EconomyHost<'_>,
        parameters: &EconomyParameters,
        postings: &Postings<'_>,
    ) -> Option<Self> {
        let device = host.device();
        let config = host.config();
        let offered = config.commercial_networks == CommercialNetworks::Enabled
            && brokered(parameters.market)
            && config.broker_directory.len() > 0;
        offered.then(|| {
            let trades = postings.book.trades.capacity;
            let wants = StreamStore::new::<Want>(device, "introductions", trades, 0);
            host.dispatch::<_, StrangerInput>(
                find_strangers,
                Tiling::whole(ITEMS, trades, device.workgroup()),
                |_| StrangerInputLaunch {
                    tables: config.commercial_tables(),
                    towns: config.towns.towns.buffer_arg(),
                    grid: config.towns.grid().launch(),
                    buyers: postings.buyers.buffer_arg(),
                    trades: postings.book.trades.records().buffer_arg(),
                    trade_count: trades as u32,
                    first_seller: postings.sellers.first as u32,
                    flags: wants.flags().buffer_arg(),
                    records: wants.records().buffer_arg(),
                    parameters: parameters.launch(),
                },
            );
            Self { wants }
        })
    }

    pub(crate) fn settle(
        &self,
        host: &EconomyHost<'_>,
        parameters: &EconomyParameters,
        postings: &Postings<'_>,
    ) -> Result<()> {
        let device = host.device();
        let config = host.config();
        let brokers = config.broker_directory.len();
        let trades = self.wants.capacity;
        host.dispatch::<_, FundingInput>(
            fund_introductions,
            Tiling::whole(ITEMS, trades, device.workgroup()),
            |_| FundingInputLaunch {
                buyers: postings.buyers.buffer_arg(),
                trades: postings.book.trades.records().buffer_arg(),
                trade_count: trades as u32,
                flags: self.wants.flags().buffer_arg(),
                records: self.wants.records().buffer_arg(),
            },
        );
        let desks = StreamStore::new::<Supply>(device, "desks", brokers, 0);
        host.dispatch::<_, DeskInput>(
            list_desks,
            Tiling::whole(ITEMS, brokers, device.workgroup()),
            |_| DeskInputLaunch {
                tables: config.commercial_tables(),
                flags: desks.flags().buffer_arg(),
                records: desks.records().buffer_arg(),
                parameters: parameters.launch(),
            },
        );
        let cleared = Ladder {
            levels: &[Level {
                places: Places::Stalls {
                    side: config.map_size,
                    rounds: INTRODUCTION_ROUNDS,
                    choice: Choice::Nearest,
                },
                shortest_trip: 0,
            }],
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
        .run(device, &self.wants, &[&desks])?;
        let unserved = self.unserved(host, &cleared.wants_left);
        let sales = match cleared.by_claim(device, trades) {
            Some(book) => self.pay(host, parameters, postings, &desks, &book),
            None => DeskSales::none(host),
        };
        host.dispatch::<_, AccountInput>(
            post_desks,
            Tiling::whole(ITEMS, brokers, device.workgroup()),
            |_| AccountInputLaunch {
                tables: config.commercial_tables(),
                desks: desks.records().buffer_arg(),
                unserved: unserved.buffer_arg(),
                fees: sales.fees.buffer_arg(),
                orders: sales.orders.buffer_arg(),
                values: sales.values.buffer_arg(),
                parameters: parameters.launch(),
            },
        );
        Ok(())
    }

    fn unserved(&self, host: &EconomyHost<'_>, left: &CubeTensor) -> CubeTensor {
        let device = host.device();
        let rows = self.wants.capacity;
        let groups = scatter(host, rows, 1);
        host.dispatch::<_, UnservedInput>(
            count_unserved,
            Tiling::whole(ITEMS, rows, device.workgroup()),
            |_| UnservedInputLaunch {
                left: left.buffer_arg(),
                rows: rows as u32,
                totals: groups.buffer.buffer_arg(),
            },
        );
        summed(host, &groups, 1)
    }

    fn pay(
        &self,
        host: &EconomyHost<'_>,
        parameters: &EconomyParameters,
        postings: &Postings<'_>,
        desks: &StreamStore,
        book: &TradeBook,
    ) -> DeskSales {
        let device = host.device();
        let config = host.config();
        let brokers = config.broker_directory.len();
        let rows = book.trades.capacity;
        let returning = device.empty(rows);
        let trades = postings.book.trades.records();
        let services = book.trades.records();
        host.dispatch::<_, PaymentInput>(
            pay_brokers,
            Tiling::whole(ITEMS, postings.claims, device.workgroup()),
            |_| PaymentInputLaunch {
                tables: config.commercial_tables(),
                buyers: postings.buyers.buffer_arg(),
                claims: postings.claims as u32,
                trades: trades.buffer_arg(),
                trade_count: postings.book.trades.capacity as u32,
                first_seller: postings.sellers.first as u32,
                services: services.buffer_arg(),
                service_count: rows as u32,
                desks: desks.records().buffer_arg(),
                returning: returning.buffer_arg(),
                parameters: parameters.launch(),
            },
        );
        let [fees, orders, values] = [(); 3].map(|()| scatter(host, rows, brokers));
        host.dispatch::<_, ServiceInput>(
            total_services,
            Tiling::whole(ITEMS, rows, device.workgroup()),
            |_| ServiceInputLaunch {
                trades: trades.buffer_arg(),
                trade_count: postings.book.trades.capacity as u32,
                first_seller: postings.sellers.first as u32,
                services: services.buffer_arg(),
                service_count: rows as u32,
                desks: desks.records().buffer_arg(),
                returning: returning.buffer_arg(),
                fees: fees.buffer.buffer_arg(),
                orders: orders.buffer.buffer_arg(),
                values: values.buffer.buffer_arg(),
                parameters: parameters.launch(),
            },
        );
        DeskSales {
            fees: summed(host, &fees, brokers),
            orders: summed(host, &orders, brokers),
            values: summed(host, &values, brokers),
        }
    }
}

struct DeskSales {
    fees: CubeTensor,
    orders: CubeTensor,
    values: CubeTensor,
}

impl DeskSales {
    fn none(host: &EconomyHost<'_>) -> Self {
        let empty = || zeroed(host, host.config().broker_directory.len());
        Self {
            fees: empty(),
            orders: empty(),
            values: empty(),
        }
    }
}

fn zeroed(host: &EconomyHost<'_>, keys: usize) -> CubeTensor {
    let totals = host.device().empty(2 * keys);
    host.device().clear(&totals);
    totals
}

fn scatter(host: &EconomyHost<'_>, rows: usize, keys: usize) -> ScatterGroups {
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
struct StrangerInput {
    tables: MarketTables,
    towns: Words,
    grid: SpatialGrid,
    buyers: Words,
    trades: Words,
    trade_count: u32,
    first_seller: u32,
    flags: Words,
    records: Words,
    parameters: EconomyParameters,
}

#[system(threads)]
fn find_strangers(mut books: Books, mut input: Config<StrangerInput>, members: Members) {
    input.value.parameters.refresh(&mut books.config);
    let config = &books.config;
    let row = members.item;
    if row < input.value.trade_count {
        let trade = TradeRows::new(&input.value.trades, input.value.trade_count).trade(row);
        let buyer = input.value.buyers.get(trade.claim);
        let seller = input.value.first_seller + trade.offer;
        let x = books.actors.x(buyer);
        let y = books.actors.y(buyer);
        let home = input.value.towns.get(input.value.grid.cell_at(x, y));
        let away = input.value.towns.get(
            input
                .value
                .grid
                .cell_at(books.actors.x(seller), books.actors.y(seller)),
        );
        let mut stranger = false;
        if buyer >= config.first_firm && seller >= config.first_firm && home != away {
            stranger = !relationships::knows_supplier(
                config,
                &input.value.tables,
                buyer,
                seller,
                &input.value.parameters,
            );
        }
        input.value.flags.set(row, u32::cast_from(stranger));
        if stranger {
            Want::store(
                &mut input.value.records,
                input.value.trade_count,
                row,
                Want {
                    owner: row,
                    home,
                    node: 0u32,
                    rank: mix(buyer ^ input.value.parameters.settlement_rotation)
                        >> comptime!(u32::BITS - LOT_BITS),
                    access: 1u32,
                    limit: comptime!(FEE_LIMIT),
                    rate: 0u32,
                    x,
                    y,
                    amount: trade.amount,
                    budget: zero(),
                },
            );
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct FundingInput {
    buyers: Words,
    trades: Words,
    trade_count: u32,
    flags: Words,
    records: Words,
}

#[system(threads)]
#[access(reads(Actor::cash))]
fn fund_introductions(books: Books, mut input: Config<FundingInput>, members: Members) {
    let row = members.item;
    if row < input.value.trade_count && input.value.flags.get(row) != 0 {
        let trades = TradeRows::new(&input.value.trades, input.value.trade_count);
        let claim = trades.trade(row).claim;
        let orders = trades.first(claim + 1) - trades.first(claim);
        let buyer = input.value.buyers.get(claim);
        let cash = EconomyView::of(&books).ledger.value(Field::Cash, buyer);
        input.value.records.set_amount(
            comptime!(FieldSpan::of::<want::budget>().start) * input.value.trade_count
                + row * comptime!(TICK_WORDS as u32),
            divide(cash, orders * comptime!(CASH_SHARE)),
        );
    }
}

#[derive(CubeType, CubeLaunch)]
struct DeskInput {
    tables: MarketTables,
    flags: Words,
    records: Words,
    parameters: EconomyParameters,
}

#[system(threads)]
#[access(reads(
    Actor::basic_labor_minutes,
    Actor::basic_output_ticks,
    Firm::brokerage,
    Actor::enterprise_model,
    Actor::enterprise_status,
    Actor::grain_quote,
    Actor::price,
    Actor::retail_open,
    Firm::retail_quote,
    Actor::sales
))]
fn list_desks(mut books: Books, mut input: Config<DeskInput>, members: Members) {
    input.value.parameters.refresh(&mut books.config);
    let config = &books.config;
    let slot = members.item;
    if slot < config.brokers {
        let tables = &input.value.tables;
        let broker = Broker::at(config, tables, slot).actor;
        let economy = EconomyView::of(&books);
        let good = input.value.parameters.traded_good();
        let labor = quotes::desk_labor(tables, &economy.ledger, broker);
        let units = labor.quote(
            config,
            tables,
            broker,
            input.value.parameters.day,
            labor.capacity,
        );
        let posted = pricing::posted_price(&economy, broker, good);
        let price = select(posted > 0, posted, tables.opening_price(good - 1));
        let rate = relationships::commission_rate(config, tables, broker);
        let fee = max(price * rate / comptime!(POLICY_SCALE), 1);
        let serving = pricing::distributor(&economy.ledger, broker)
            && operating(&economy.ledger, broker)
            && units > 0;
        input.value.flags.set(slot, u32::cast_from(serving));
        Supply::store(
            &mut input.value.records,
            config.brokers,
            slot,
            Supply {
                owner: slot,
                kind: 0u32,
                home: 0u32,
                node: 0u32,
                rank: min(fee, comptime!((1u32 << FEE_BITS) - 1)) << comptime!(LOT_BITS)
                    | mix(broker ^ input.value.parameters.settlement_rotation)
                        >> comptime!(u32::BITS - LOT_BITS),
                price: fee,
                x: books.actors.x(broker),
                y: books.actors.y(broker),
                amount: ticks(units, 0),
            },
        );
    }
}

#[derive(CubeType, CubeLaunch)]
struct UnservedInput {
    left: Words,
    rows: u32,
    totals: Words,
}

#[system(threads)]
fn count_unserved(mut input: Config<UnservedInput>, members: Members) {
    let row = members.item;
    if row < input.value.rows {
        let units = input
            .value
            .left
            .amount(row * comptime!(TICK_WORDS as u32))
            .extract(LOW_WORD);
        ScatterSlots::new(0u32, input.value.rows).store(
            &mut input.value.totals,
            row,
            0u32,
            units,
            u32::cast_from(units > 0),
        );
    }
}

#[cube]
fn desk_fee(desks: &Words, brokers: u32, slot: u32) -> u32 {
    desks.get(comptime!(FieldSpan::of::<supply::price>().start) * brokers + slot)
}

#[derive(CubeType, CubeLaunch)]
struct PaymentInput {
    tables: MarketTables,
    buyers: Words,
    claims: u32,
    trades: Words,
    trade_count: u32,
    first_seller: u32,
    services: Words,
    service_count: u32,
    desks: Words,
    returning: Words,
    parameters: EconomyParameters,
}

#[system(threads)]
#[access(
    reads(
        Actor::enterprise_model,
        Actor::first_input,
        Actor::grain_quote,
        Actor::price,
        Firm::retail_quote,
        Actor::second_input
    ),
    writes(
        Actor::cash,
        Actor::first_input_cost,
        Actor::replacement_cost,
        Actor::second_input_cost,
        Firm::retail_cost
    )
)]
fn pay_brokers(
    mut books: Books,
    mut control: Control,
    mut input: Config<PaymentInput>,
    members: Members,
) {
    input.value.parameters.refresh(&mut books.config);
    let config = &books.config;
    let claim = members.item;
    if claim < input.value.claims {
        let good = input.value.parameters.traded_good();
        let buyer = input.value.buyers.get(claim);
        let trades = TradeRows::new(&input.value.trades, input.value.trade_count);
        let services = TradeRows::new(&input.value.services, input.value.service_count);
        let last = services.first(trades.first(claim + 1));
        let mut economy = EconomyView::of(&books);
        let mut fees = zero();
        let mut units = zero();
        for row in services.first(trades.first(claim))..last {
            let service = services.trade(row);
            let trade = trades.trade(service.claim);
            let broker = Broker::at(config, &input.value.tables, service.offer).actor;
            let ask = pricing::posted_price(&economy, input.value.first_seller + trade.offer, good);
            let repeat = Relationship::record(
                config,
                &mut input.value.tables,
                &Trade {
                    buyer,
                    day: input.value.parameters.day,
                    quantity: service.amount,
                    value: times(service.amount, ask).value,
                },
                broker,
                relationships::code(good, comptime!(Connection::Broker)),
                comptime!(SearchLanes::Single),
            );
            input.value.returning.set(row, u32::cast_from(repeat));
            let fee = desk_fee(&input.value.desks, config.brokers, service.offer);
            fees = plus(fees, times(service.amount, fee).value).record(&mut control.words);
            units = plus(units, service.amount).value;
        }
        if !equal(fees, zero()) {
            let cash = economy.ledger.value(Field::Cash, buyer);
            if lt(cash, fees) {
                KernelFaults::new(comptime!(FaultFlags::UNSETTLED_COMMITMENTS))
                    .record(&mut control.words);
            }
            economy.ledger.set(Field::Cash, buyer, positive(cash, fees));
            charge_inputs(
                &mut economy,
                &mut control.words,
                buyer,
                good,
                unit_fee(fees, units),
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

#[derive(CubeType, CubeLaunch)]
struct ServiceInput {
    trades: Words,
    trade_count: u32,
    first_seller: u32,
    services: Words,
    service_count: u32,
    desks: Words,
    returning: Words,
    fees: Words,
    orders: Words,
    values: Words,
    parameters: EconomyParameters,
}

#[system(threads)]
#[access(reads(Actor::grain_quote, Actor::price, Firm::retail_quote))]
fn total_services(mut books: Books, mut input: Config<ServiceInput>, members: Members) {
    input.value.parameters.refresh(&mut books.config);
    let row = members.item;
    if row < input.value.service_count {
        let service = TradeRows::new(&input.value.services, input.value.service_count).trade(row);
        let trade =
            TradeRows::new(&input.value.trades, input.value.trade_count).trade(service.claim);
        let units = service.amount.extract(LOW_WORD);
        let fee = desk_fee(&input.value.desks, books.config.brokers, service.offer);
        let ask = pricing::posted_price(
            &EconomyView::of(&books),
            input.value.first_seller + trade.offer,
            input.value.parameters.traded_good(),
        );
        let value = native(times32(units, ask)) >> comptime!(VALUE_SHIFT as u64);
        let slots = ScatterSlots::new(0u32, input.value.service_count);
        slots.store(
            &mut input.value.fees,
            row,
            service.offer,
            units,
            units * fee,
        );
        let repeat = input.value.returning.get(row);
        slots.store(&mut input.value.orders, row, service.offer, 1u32, repeat);
        slots.store(
            &mut input.value.values,
            row,
            service.offer,
            u32::cast_from(value),
            0u32,
        );
    }
}

#[derive(CubeType, CubeLaunch)]
struct AccountInput {
    tables: MarketTables,
    desks: Words,
    unserved: Words,
    fees: Words,
    orders: Words,
    values: Words,
    parameters: EconomyParameters,
}

#[system(threads)]
#[access(
    reads(Actor::basic_labor_minutes, Actor::basic_output_ticks, Actor::sales),
    writes(
        Actor::business_revenue,
        Actor::cash,
        Actor::retail_open,
        Firm::brokerage
    )
)]
fn post_desks(
    mut books: Books,
    mut control: Control,
    mut input: Config<AccountInput>,
    members: Members,
) {
    input.value.parameters.refresh(&mut books.config);
    let config = &books.config;
    let slot = members.item;
    if slot < config.brokers {
        let tables = &mut input.value.tables;
        let broker = Broker::at(config, tables, slot).actor;
        let mut ledger = Ledger::new(&books.words, config);
        let units = input.value.fees.get(2 * slot);
        let fees = ticks(input.value.fees.get(2 * slot + 1), 0);
        let orders = input.value.orders.get(2 * slot);
        let repeat = input.value.orders.get(2 * slot + 1);
        let turnover =
            u64::cast_from(input.value.values.get(2 * slot)) << comptime!(VALUE_SHIFT as u64);
        let requested_units = units + ceildiv(input.value.unserved.get(0u32), config.brokers);
        let requested_orders = orders + ceildiv(input.value.unserved.get(1u32), config.brokers);
        let fee = desk_fee(&input.value.desks, config.brokers, slot);
        if units > 0 {
            let labor = quotes::desk_labor(tables, &ledger, broker);
            let admin = labor.administration(labor.prior_orders, orders) as u32;
            let open = ledger.value(Field::RetailOpen, broker);
            ledger.set(Field::RetailOpen, broker, positive(open, ticks(admin, 0)));
            ledger.increase_at(
                &mut control.words,
                LedgerField::commercial(config, comptime!(CommercialAccount::BrokerageUnits)),
                broker,
                ticks(units, 0),
            );
            ledger.increase(&mut control.words, Field::Cash, broker, fees);
            ledger.increase(&mut control.words, Field::BusinessRevenue, broker, fees);
            ledger.increase_at(
                &mut control.words,
                LedgerField::commercial(config, comptime!(CommercialAccount::Commission)),
                broker,
                fees,
            );
        }
        let at = relationships::portfolio(config, broker);
        let history = &mut tables.commercial_mut().portfolios;
        history[at + comptime!(SETTLED_ORDERS)] += orders;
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
}

#[cube]
fn add_pair(history: &mut [u32], at: usize, #[comptime] offset: usize, amount: Ticks) {
    let total = plus(load_tick_pair(&*history, at, offset), amount).value;
    store_tick_pair(history, at, offset, total);
}
