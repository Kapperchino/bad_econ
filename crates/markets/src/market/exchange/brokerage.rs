use super::{
    desks::{BrokerLabor, commission_rate},
    relationships::{AddressBook, Connection, knows_supplier, portfolio},
    *,
};
use crate::{
    configuration::Configuration,
    market::{
        posting::Postings,
        purses::{Purse, Purses},
        search::quotes::SearchLanes,
    },
};
use anyhow::Result;
use bad_econ_compute::{
    gpu::random::mix,
    parallel::{
        Reduction,
        crew::{Chunk, one_crew},
        scatter::{ScatterGroups, ScatterSlots},
    },
    system::Tiling,
};
use bad_econ_core::{
    operator::{
        self, Fare, Ladder, Level, Places, PriceOrder, Sharing, Stand, Supply, TradeBook,
        TradeRows, Want, supply, want,
    },
    stream::{FieldSpan, RecordLoad, StreamStore},
};
use bad_econ_core::{system, system::Config};
use bad_econ_domain::commerce::{EXPECTED_FEES, REQUESTED_ORDERS, REQUESTED_UNITS, TURNOVER};
use bad_econ_world::{
    commerce::broker_actor,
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
}

pub(crate) struct IntroductionStand<'a> {
    pub market: usize,
    pub purses: &'a Purses,
    pub parameters: &'a EconomyParameters,
    pub postings: Postings<'a>,
    pub introductions: &'a Introductions,
}

struct Payment {
    book: TradeBook,
    returning: CubeTensor,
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

impl IntroductionStand<'_> {
    pub(crate) fn settle_together(host: &EconomyHost<'_>, stands: &[Self]) -> Result<()> {
        let device = host.device();
        let requested = device.empty(stands.len().max(1));
        stands.iter().enumerate().for_each(|(row, stand)| {
            stand.fund(host);
            stand.total_requests(host, &requested, row);
        });
        let desks = (0..stands.len())
            .map(|row| stands[row].list_desks(host, &requested, row))
            .collect::<Vec<_>>();
        let levels = [Level {
            places: Places::Stalls {
                side: host.config().map_size,
                rounds: INTRODUCTION_ROUNDS,
            },
            shortest_trip: 0,
        }];
        let sought = stands
            .iter()
            .zip(&desks)
            .map(|(stand, desks)| Stand {
                wants: &stand.introductions.wants,
                supplies: vec![desks],
            })
            .collect::<Vec<_>>();
        let cleared =
            introductions(host.config(), &levels).clear_together(device, &sought, None)?;
        let payments = stands
            .iter()
            .zip(&desks)
            .zip(&cleared)
            .map(|((stand, desks), cleared)| {
                cleared
                    .by_claim(device, stand.introductions.wants.capacity)
                    .map(|book| stand.pay(host, desks, book))
            })
            .collect::<Vec<_>>();
        let accounts = stands
            .iter()
            .zip(&desks)
            .zip(cleared.iter().zip(&payments))
            .map(|((stand, desks), (cleared, payment))| DeskAccounts {
                unserved: stand.unserved(host, &cleared.wants_left(device)),
                sales: payment.as_ref().map_or_else(
                    || DeskSales::none(host),
                    |payment| stand.total_sales(host, desks, payment),
                ),
            })
            .collect::<Vec<_>>();
        stands
            .iter()
            .zip(&desks)
            .zip(&accounts)
            .for_each(|((stand, desks), accounts)| stand.post(host, desks, accounts));
        Ok(())
    }

    fn fund(&self, host: &EconomyHost<'_>) {
        let wants = &self.introductions.wants;
        host.dispatch::<_, FundingInput>(
            fund_introductions,
            Tiling::whole(ITEMS, wants.capacity, host.device().workgroup()),
            |_| FundingInputLaunch {
                purse: self.purses.purse(self.market),
                buyers: self.postings.buyers.buffer_arg(),
                trades: self.postings.book.trades.records().buffer_arg(),
                trade_count: wants.capacity as u32,
                flags: wants.flags().buffer_arg(),
                records: wants.records().buffer_arg(),
            },
        );
    }

    fn total_requests(&self, host: &EconomyHost<'_>, requested: &CubeTensor, row: usize) {
        let wants = &self.introductions.wants;
        host.dispatch::<_, RequestInput>(total_requests, one_crew(), |_| RequestInputLaunch {
            flags: wants.flags().buffer_arg(),
            records: wants.records().buffer_arg(),
            rows: wants.capacity as u32,
            requested: requested.buffer_arg(),
            stand: row as u32,
        });
    }

    fn list_desks(
        &self,
        host: &EconomyHost<'_>,
        requested: &CubeTensor,
        row: usize,
    ) -> StreamStore {
        let device = host.device();
        let config = host.config();
        let brokers = config.broker_directory.len();
        let desks = StreamStore::new::<Supply>(device, "desks", brokers, 0);
        host.dispatch::<_, DeskInput>(
            list_desks,
            Tiling::whole(ITEMS, brokers, device.workgroup()),
            |_| DeskInputLaunch {
                tables: config.commercial_tables(),
                flags: desks.flags().buffer_arg(),
                records: desks.records().buffer_arg(),
                requested: requested.buffer_arg(),
                stand: row as u32,
                parameters: self.parameters.launch(),
            },
        );
        desks
    }

    fn post(&self, host: &EconomyHost<'_>, desks: &StreamStore, accounts: &DeskAccounts) {
        let config = host.config();
        host.dispatch::<_, AccountInput>(
            post_desks,
            Tiling::whole(
                ITEMS,
                config.broker_directory.len(),
                host.device().workgroup(),
            ),
            |_| AccountInputLaunch {
                tables: config.commercial_tables(),
                desks: desks.records().buffer_arg(),
                unserved: accounts.unserved.buffer_arg(),
                fees: accounts.sales.fees.buffer_arg(),
                orders: accounts.sales.orders.buffer_arg(),
                values: accounts.sales.values.buffer_arg(),
                parameters: self.parameters.launch(),
            },
        );
    }

    fn unserved(&self, host: &EconomyHost<'_>, left: &CubeTensor) -> CubeTensor {
        let device = host.device();
        let rows = self.introductions.wants.capacity;
        let groups = ScatterGroups::new(device, rows, 1);
        host.dispatch::<_, UnservedInput>(
            count_unserved,
            Tiling::whole(ITEMS, rows, device.workgroup()),
            |_| UnservedInputLaunch {
                left: left.buffer_arg(),
                rows: rows as u32,
                totals: groups.buffer.buffer_arg(),
            },
        );
        groups.sums(device)
    }

    fn pay(&self, host: &EconomyHost<'_>, desks: &StreamStore, book: TradeBook) -> Payment {
        let device = host.device();
        let postings = &self.postings;
        let rows = book.trades.capacity;
        let returning = device.empty(rows);
        let lanes = SearchLanes::of(device);
        host.dispatch::<_, PaymentInput>(
            pay_brokers,
            Tiling::whole(ITEMS, rows * lanes.width() as usize, device.workgroup()),
            |_| PaymentInputLaunch {
                tables: host.config().commercial_tables(),
                buyers: postings.buyers.buffer_arg(),
                trades: postings.book.trades.records().buffer_arg(),
                trade_count: postings.book.trades.capacity as u32,
                first_seller: postings.sellers.first as u32,
                services: book.trades.records().buffer_arg(),
                service_count: rows as u32,
                desks: desks.records().buffer_arg(),
                returning: returning.buffer_arg(),
                parameters: self.parameters.launch(),
                lanes,
            },
        );
        Payment { book, returning }
    }

    fn total_sales(
        &self,
        host: &EconomyHost<'_>,
        desks: &StreamStore,
        payment: &Payment,
    ) -> DeskSales {
        let device = host.device();
        let postings = &self.postings;
        let brokers = host.config().broker_directory.len();
        let rows = payment.book.trades.capacity;
        let [fees, orders, values] = [(); 3].map(|()| ScatterGroups::new(device, rows, brokers));
        host.dispatch::<_, ServiceInput>(
            total_services,
            Tiling::whole(ITEMS, rows, device.workgroup()),
            |_| ServiceInputLaunch {
                trades: postings.book.trades.records().buffer_arg(),
                trade_count: postings.book.trades.capacity as u32,
                first_seller: postings.sellers.first as u32,
                services: payment.book.trades.records().buffer_arg(),
                service_count: rows as u32,
                desks: desks.records().buffer_arg(),
                returning: payment.returning.buffer_arg(),
                fees: fees.buffer.buffer_arg(),
                orders: orders.buffer.buffer_arg(),
                values: values.buffer.buffer_arg(),
                parameters: self.parameters.launch(),
            },
        );
        DeskSales {
            fees: fees.sums(device),
            orders: orders.sums(device),
            values: values.sums(device),
        }
    }
}

struct DeskAccounts {
    unserved: CubeTensor,
    sales: DeskSales,
}

struct DeskSales {
    fees: CubeTensor,
    orders: CubeTensor,
    values: CubeTensor,
}

impl DeskSales {
    fn none(host: &EconomyHost<'_>) -> Self {
        let brokers = host.config().broker_directory.len();
        let [fees, orders, values] = [(); 3].map(|()| ScatterGroups::none(host.device(), brokers));
        Self {
            fees,
            orders,
            values,
        }
    }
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
            stranger = !knows_supplier(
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
struct RequestInput {
    flags: Words,
    records: Words,
    rows: u32,
    requested: Words,
    stand: u32,
}

#[system(threads)]
fn total_requests(mut input: Config<RequestInput>, members: Members) {
    let chunk = Chunk::of(input.value.rows, &members);
    let mut units = 0u32;
    for row in chunk.start..chunk.end {
        if input.value.flags.get(row) != 0 {
            let want = Want::load(&input.value.records, input.value.rows, row);
            units += want.amount.extract(LOW_WORD);
        }
    }
    let units = parallel::reduce::<u32>(units, comptime!(Reduction::Sum), &members);
    if members.unit == 0 {
        input.value.requested.set(input.value.stand, units);
    }
}

#[derive(CubeType, CubeLaunch)]
struct FundingInput {
    purse: Purse,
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
        let cash = input.value.purse.spendable(buyer, cash);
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
    requested: Words,
    stand: u32,
    parameters: EconomyParameters,
}

#[cube]
impl DeskInput {
    fn share(&self, units: u32) -> u32 {
        let mut all = 0u64;
        for stand in 0..self.requested.len() {
            all += u64::cast_from(self.requested.get(stand));
        }
        let own = u64::cast_from(self.requested.get(self.stand));
        u32::cast_from(u64::cast_from(units) * own / max(all, 1u64))
    }
}

#[system(threads)]
#[access(reads(
    Actor::opening_minutes,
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
        let broker = broker_actor(tables, slot);
        let economy = EconomyView::of(&books);
        let good = input.value.parameters.traded_good();
        let labor = BrokerLabor::of(tables, &economy.ledger, broker);
        let units = labor.units(config, tables, broker, input.value.parameters.day);
        let units = input.value.share(units);
        let posted = pricing::posted_price(&economy, broker, good);
        let price = select(posted > 0, posted, tables.opening_price(good - 1));
        let rate = commission_rate(config, tables, broker);
        let fee = max(price * rate / comptime!(POLICY_SCALE), 1);
        let serving = pricing::distributor(&economy.ledger, broker)
            && economy
                .ledger
                .code::<EnterpriseState>(broker)
                .is(EnterpriseState::Operating)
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
        ScatterSlots::new(input.value.rows).store(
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
    trades: Words,
    trade_count: u32,
    first_seller: u32,
    services: Words,
    service_count: u32,
    desks: Words,
    returning: Words,
    parameters: EconomyParameters,
    #[cube(comptime)]
    lanes: SearchLanes,
}

#[cube]
impl PaymentInput {
    fn service(&self, row: u32) -> operator::Trade {
        TradeRows::new(&self.services, self.service_count).trade(row)
    }

    fn trade(&self, service: &operator::Trade) -> operator::Trade {
        TradeRows::new(&self.trades, self.trade_count).trade(service.claim)
    }

    fn claim(&self, row: u32) -> u32 {
        self.trade(&self.service(row)).claim
    }

    fn leads(&self, row: u32) -> bool {
        let mut leads = row < self.service_count;
        if leads && row > 0 {
            leads = self.claim(row - 1) != self.claim(row);
        }
        leads
    }

    fn holds(&self, row: u32, claim: u32) -> bool {
        let mut holds = false;
        if row < self.service_count {
            holds = self.claim(row) == claim;
        }
        holds
    }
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
    let mut row = members.item / comptime!(input.value.lanes.width());
    let mut speaks = true;
    if comptime!(input.value.lanes == SearchLanes::Plane) {
        speaks = UNIT_POS_PLANE == 0;
    }
    if input.value.leads(row) {
        let good = input.value.parameters.traded_good();
        let day = input.value.parameters.day;
        let claim = input.value.claim(row);
        let buyer = input.value.buyers.get(claim);
        let mut economy = EconomyView::of(&books);
        let mut contacts = AddressBook::open(
            config,
            &input.value.tables,
            buyer,
            day,
            comptime!(input.value.lanes),
        );
        let mut fees = zero();
        let mut units = zero();
        let mut served = zero();
        let mut value = zero();
        let mut paying = true;
        while paying {
            let service = input.value.service(row);
            let trade = input.value.trade(&service);
            let ask = pricing::posted_price(&economy, input.value.first_seller + trade.offer, good);
            served = plus(served, service.amount).value;
            value = plus(value, times(service.amount, ask).value).value;
            paying = input.value.holds(row + 1, claim);
            let mut parting = !paying;
            if !parting {
                parting = input.value.service(row + 1).offer != service.offer;
            }
            let mut repeat = false;
            if parting {
                let broker = broker_actor(&input.value.tables, service.offer);
                repeat = contacts.record(
                    config,
                    &mut input.value.tables,
                    &Trade {
                        buyer,
                        peer: broker,
                        quantity: served,
                        value,
                    },
                    Connection::code(good, comptime!(Connection::Broker)),
                );
                served = zero();
                value = zero();
            }
            if speaks {
                input.value.returning.set(row, u32::cast_from(repeat));
            }
            let fee = desk_fee(&input.value.desks, config.brokers, service.offer);
            fees = plus(fees, times(service.amount, fee).value).record(&mut control.words);
            units = plus(units, service.amount).value;
            row += 1;
        }
        if speaks && !equal(fees, zero()) {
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
                u32::cast_from(native(fees) / max(native(units), 1u64)),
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
        let slots = ScatterSlots::new(input.value.service_count);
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
    reads(
        Actor::basic_labor_minutes,
        Actor::basic_output_ticks,
        Actor::opening_minutes,
        Actor::sales
    ),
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
        let broker = broker_actor(tables, slot);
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
            let labor = BrokerLabor::of(tables, &ledger, broker);
            let admin = labor.administration(orders) as u32;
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
        let at = portfolio(config, broker);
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
