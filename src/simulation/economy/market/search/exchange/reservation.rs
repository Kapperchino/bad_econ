use super::*;

#[derive(CubeType)]
struct PublishedHoldings {
    brokers: Shared<[u32]>,
    units: Shared<[u32]>,
    broker: u32,
    held: Reservations,
}

#[cube]
impl PublishedHoldings {
    fn new(broker: u32) -> Self {
        PublishedHoldings {
            brokers: Shared::<[u32]>::new_slice(comptime!(LIST_BATCH as usize)),
            units: Shared::<[u32]>::new_slice(comptime!(LIST_BATCH as usize)),
            broker,
            held: Reservations::none(),
        }
    }
}

#[cube]
impl BatchVisitor for PublishedHoldings {
    fn load(&mut self, config: &EconomyConfig, tables: &MarketTables, slot: u32, entry: u32) {
        self.brokers[slot as usize] = read(config, tables, entry, comptime!(Column::Matched));
        self.units[slot as usize] = read(config, tables, entry, comptime!(Column::QuantityLow));
    }

    fn consume(
        &mut self,
        _config: &EconomyConfig,
        _tables: &mut MarketTables,
        count: u32,
        _members: &Members,
    ) {
        for index in 0..count {
            self.held.add(
                &Holding {
                    broker: self.brokers[index as usize],
                    units: self.units[index as usize],
                },
                self.broker,
            );
        }
    }
}

#[cube]
pub(in crate::simulation::economy::market::search) fn reserve(
    input: &mut SearchTiles,
    members: &Members,
) {
    let config = &input.config;
    let tables = &mut input.tables;
    let broker = lane_broker(config, tables, members.item);
    let mut holdings = PublishedHoldings::new(broker);
    let published = BlockList::open(config, tables, comptime!(BrokerList::Published));
    visit_blocks::<PublishedHoldings>(
        config,
        tables,
        &published,
        &mut holdings,
        comptime!(LIST_BATCH),
        comptime!(input.parameters.scan),
        members,
    );
    if broker < config.actors {
        let units = holdings.held.units;
        let orders = holdings.held.orders;
        let row = broker_row(config, tables, broker);
        tables.commercial_mut().brokers[row + comptime!(BrokerField::Reserved as usize)] = units;
        tables.commercial_mut().brokers[row + comptime!(BrokerField::ReservedOrders as usize)] =
            orders;
        let used = ticks(units, 0);
        if !equal(used, zero()) {
            let mut ledger = Ledger::new(&input.state, config);
            let labor = BrokerLabor::load(config, tables, broker);
            let prior = broker_value(
                config,
                tables,
                broker,
                comptime!(BrokerField::SettledBefore),
            );
            let admin = labor.administration(prior, orders) as u32;
            let open = ledger.value(Field::RetailOpen, broker);
            ledger.set(Field::RetailOpen, broker, minus(open, ticks(admin, 0)));
            ledger.increase_at(
                &mut input.control,
                relationships::field(config, comptime!(CommercialAccount::BrokerageUnits)),
                broker,
                used,
            );
        }
    }
}

#[cube]
pub(in crate::simulation::economy::market::search) fn save_fallback(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    buyer: u32,
    score: Ticks,
) {
    write_wide(
        config,
        tables,
        buyer,
        score,
        comptime!(WideColumn::Fallback),
    );
}

#[cube]
pub(in crate::simulation::economy::market::search) fn fallback_score(
    config: &EconomyConfig,
    tables: &MarketTables,
    buyer: u32,
) -> Ticks {
    read_wide(config, tables, buyer, comptime!(WideColumn::Fallback))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HeldOffer {
    Save,
    Restore,
}

#[cube]
fn transfer_offer(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    buyer: u32,
    #[comptime] action: HeldOffer,
) {
    for field in 0..comptime!(OFFER_WORDS) {
        let live = firm_field(config, buyer, comptime!(Column::Venue as usize) + field);
        let held = firm_field(config, buyer, comptime!(FirmRow::HELD) + field);
        match comptime!(action) {
            HeldOffer::Save => tables.price_table[held] = tables.price_table[live],
            HeldOffer::Restore => tables.price_table[live] = tables.price_table[held],
        };
    }
}

#[cube]
fn held_value(
    config: &EconomyConfig,
    tables: &MarketTables,
    buyer: u32,
    #[comptime] field: Column,
) -> u32 {
    tables.price_table[firm_field(
        config,
        buyer,
        comptime!(FirmRow::HELD + field as usize - Column::Venue as usize),
    )]
}

#[cube]
pub(super) fn held_score(config: &EconomyConfig, tables: &MarketTables, buyer: u32) -> Ticks {
    let mut score = ticks(u32::MAX, u32::MAX);
    if held_value(config, tables, buyer, comptime!(Column::Venue)) < config.actors {
        let amount = held_value(config, tables, buyer, comptime!(Column::QuantityLow));
        let target = read_wide(config, tables, buyer, comptime!(WideColumn::PriceTarget));
        score = ticks(
            held_value(config, tables, buyer, comptime!(Column::UnitScore)),
            positive(
                target,
                congestion::expected(
                    ticks(amount, 0),
                    held_value(config, tables, buyer, comptime!(Column::Risk)),
                ),
            )
            .extract(LOW_WORD),
        );
    }
    score
}

#[cube]
pub(in crate::simulation::economy::market::search) fn queue_shortfalls(
    input: &mut SearchTiles,
    members: &Members,
) {
    let config = &input.config;
    let tables = &mut input.tables;
    let slot = members.item;
    let count = input.control[SEARCHES_WORD];
    if slot < count {
        let buyer = queued_buyer(&input.searches, config.actors, slot, JobQueue::Searches);
        if buyer >= config.first_firm {
            let broker = read(config, tables, buyer, comptime!(Column::Matched));
            let allocated = read(config, tables, buyer, comptime!(Column::QuantityLow));
            if broker < config.actors
                && allocated < read(config, tables, buyer, comptime!(Column::RequestQuantity))
            {
                if lt(
                    quoted_score(config, tables, buyer),
                    fallback_score(config, tables, buyer),
                ) {
                    transfer_offer(config, tables, buyer, comptime!(HeldOffer::Save));
                }
                write(config, tables, buyer, NO_ACTOR, comptime!(Column::Matched));
                write(config, tables, buyer, NO_ACTOR, comptime!(Column::Venue));
                write(
                    config,
                    tables,
                    buyer,
                    code_word::<DiscoveryPlan>(DiscoveryPlan::Retry),
                    comptime!(Column::DiscoveryPlan),
                );
            }
        }
    }
}

#[derive(CubeType)]
struct Holding {
    broker: u32,
    units: u32,
}

#[cube]
impl Holding {
    fn live(config: &EconomyConfig, tables: &MarketTables, buyer: u32) -> Self {
        Holding {
            broker: read(config, tables, buyer, comptime!(Column::Matched)),
            units: read(config, tables, buyer, comptime!(Column::QuantityLow)),
        }
    }

    fn kept(config: &EconomyConfig, tables: &MarketTables, buyer: u32) -> Self {
        let live = Holding::live(config, tables, buyer);
        let kept = live.broker < config.actors;
        Holding {
            broker: select(
                kept,
                live.broker,
                held_value(config, tables, buyer, comptime!(Column::Venue)),
            ),
            units: select(
                kept,
                live.units,
                held_value(config, tables, buyer, comptime!(Column::QuantityLow)),
            ),
        }
    }
}

#[derive(CubeType)]
struct Reservations {
    units: u32,
    orders: u32,
}

#[cube]
impl Reservations {
    fn none() -> Self {
        Reservations {
            units: 0,
            orders: 0,
        }
    }

    fn add(&mut self, holding: &Holding, broker: u32) {
        let own = holding.broker == broker;
        self.units += select(own, holding.units, 0);
        self.orders += u32::cast_from(own && holding.units > 0);
    }
}

#[cube]
fn fold_requests(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    control: &mut [u32],
    broker: u32,
) {
    let row = broker_row(config, tables, broker);
    let overflow =
        tables.commercial().brokers[row + comptime!(BrokerField::RequestedOverflow as usize)];
    let units = Wide {
        value: native(load_tick_pair(
            &tables.commercial().brokers,
            row,
            comptime!(BrokerField::RequestedUnitsLow as usize),
        )),
        overflow,
    };
    let fees = Wide {
        value: native(load_tick_pair(
            &tables.commercial().brokers,
            row,
            comptime!(BrokerField::RequestedFeesLow as usize),
        )),
        overflow,
    };
    let requests =
        tables.commercial().brokers[row + comptime!(BrokerField::InitialRequests as usize)];
    post_requests(config, tables, control, broker, &units, &fees, requests);
}

#[cube]
pub(super) fn post_requests(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    control: &mut [u32],
    broker: u32,
    units: &Wide,
    fees: &Wide,
    requests: u32,
) {
    let orders = ticks(requests, 0);
    let history = &mut tables.commercial_mut().portfolios;
    let at = relationships::portfolio(config, broker);
    let requested = units.onto(load_tick_pair(
        &*history,
        at,
        comptime!(crate::domain::commerce::REQUESTED_UNITS),
    ));
    let ordered = plus(
        load_tick_pair(
            &*history,
            at,
            comptime!(crate::domain::commerce::REQUESTED_ORDERS),
        ),
        orders,
    );
    let expected = fees.onto(load_tick_pair(
        &*history,
        at,
        comptime!(crate::domain::commerce::EXPECTED_FEES),
    ));
    store_tick_pair(
        history,
        at,
        comptime!(crate::domain::commerce::REQUESTED_UNITS),
        requested.value,
    );
    store_tick_pair(
        history,
        at,
        comptime!(crate::domain::commerce::REQUESTED_ORDERS),
        ordered.value,
    );
    store_tick_pair(
        history,
        at,
        comptime!(crate::domain::commerce::EXPECTED_FEES),
        expected.value,
    );
    requested.faults.record(control);
    ordered.faults.record(control);
    expected.faults.record(control);
}

#[cube]
fn retried(config: &EconomyConfig, tables: &MarketTables, buyer: u32) -> bool {
    Code::<DiscoveryPlan>::load(read(
        config,
        tables,
        buyer,
        comptime!(Column::DiscoveryPlan),
    ))
    .is(DiscoveryPlan::Retry)
}

#[derive(CubeType)]
struct RetryQueue {
    buyers: Shared<[u32]>,
    retried: Shared<[u32]>,
    queued: u32,
    #[cube(comptime)]
    scan: parallel::ScanMode,
}

#[cube]
impl RetryQueue {
    fn new(#[comptime] scan: parallel::ScanMode) -> Self {
        RetryQueue {
            buyers: Shared::<[u32]>::new_slice(comptime!(LIST_BATCH as usize)),
            retried: Shared::<[u32]>::new_slice(comptime!(LIST_BATCH as usize)),
            queued: 0,
            scan,
        }
    }
}

#[cube]
impl BatchVisitor for RetryQueue {
    fn load(&mut self, config: &EconomyConfig, tables: &MarketTables, slot: u32, entry: u32) {
        self.buyers[slot as usize] = entry;
        self.retried[slot as usize] = u32::cast_from(retried(config, tables, entry));
    }

    fn consume(
        &mut self,
        config: &EconomyConfig,
        tables: &mut MarketTables,
        count: u32,
        members: &Members,
    ) {
        let prefix = batch_prefix(
            &self.retried,
            count,
            comptime!(LIST_BATCH),
            comptime!(self.scan),
            members,
        );
        if members.group == 0 {
            let mut at = self.queued + prefix.base;
            for offset in 0..prefix.span {
                let slot = min(
                    members.unit * prefix.span + offset,
                    comptime!(LIST_BATCH) - 1,
                );
                if members.unit * prefix.span + offset < count && self.retried[slot as usize] == 1 {
                    tables.price_table[queue(config) + at as usize] = self.buyers[slot as usize];
                    at += 1;
                }
            }
        }
        self.queued += prefix.total;
    }
}

#[cube]
fn request_holdings(
    config: &EconomyConfig,
    tables: &MarketTables,
    slot: u32,
    broker: u32,
) -> Reservations {
    let requests = PriceTable::new(config).request_groups();
    let segment = requests.segment(tables, slot);
    let mut held = Reservations::none();
    for index in segment.start..segment.end {
        held.add(
            &Holding::kept(config, tables, requests.item(tables, index)),
            broker,
        );
    }
    held
}

#[cube]
pub(in crate::simulation::economy::market::search) fn retry_capacity(
    input: &mut SearchTiles,
    members: &Members,
) {
    let config = &input.config;
    let tables = &mut input.tables;
    let broker = lane_broker(config, tables, members.item);
    let table = PriceTable::new(config);
    let mut retries = RetryQueue::new(comptime!(input.parameters.scan));
    let requests = tables.price_table[table.requests()];
    visit_queue::<RetryQueue>(
        config,
        tables,
        table.request_entries(),
        requests,
        &mut retries,
        comptime!(LIST_BATCH),
        members,
    );
    if members.item == 0 {
        tables.price_table[counter(config, comptime!(Counter::Retries))] = retries.queued;
    }
    if input.parameters.matching_round == 0 && broker < config.actors {
        fold_requests(config, tables, &mut input.control, broker);
    }
    if retries.queued > 0 && broker < config.actors {
        let held = request_holdings(config, tables, members.item, broker);
        let row = broker_row(config, tables, broker);
        let labor = BrokerLabor::load(config, tables, broker);
        let used = held.units + labor.administration(labor.prior_orders, held.orders) as u32;
        tables.commercial_mut().brokers[row + comptime!(BrokerField::PriorOrders as usize)] =
            labor.prior_orders + held.orders;
        tables.commercial_mut().brokers[row + comptime!(BrokerField::Capacity as usize)] =
            labor.capacity - used;
        let available = BrokerLabor::load(config, tables, broker);
        let quoted = available.grant(0, 0, available.capacity);
        tables.commercial_mut().brokers[row + comptime!(BrokerField::QuotedUnits as usize)] =
            quoted;
        if quoted == 0 {
            mark_active(config, tables, broker, 0);
        }
    }
}

#[cube]
pub(in crate::simulation::economy::market::search) fn publish(
    input: &mut SearchTiles,
    members: &Members,
) {
    let slot = members.item;
    let count = input.control[SEARCHES_WORD];
    let mut purchased = max_word();
    let mut published = no_actor();
    let config = &input.config;
    let tables = &mut input.tables;
    if slot < count {
        let buyer = queued_buyer(&input.searches, config.actors, slot, JobQueue::Searches);
        if buyer >= config.first_firm
            && (read(config, tables, buyer, comptime!(Column::Matched)) < config.actors
                || Code::<DiscoveryPlan>::load(read(
                    config,
                    tables,
                    buyer,
                    comptime!(Column::DiscoveryPlan),
                ))
                .is(DiscoveryPlan::Retry))
        {
            let at = buyer * comptime!(ProposalLayout::WORDS as u32);
            let actors = input.actors.clone();
            let fresh = read(config, tables, buyer, comptime!(Column::Matched));
            let held = held_value(config, tables, buyer, comptime!(Column::Venue));
            let fallback = fallback_score(config, tables, buyer);
            let incumbent = held_score(config, tables, buyer);
            let mut chosen = no_actor();
            if fresh < config.actors
                && lt(
                    quoted_score(config, tables, buyer),
                    minimum(fallback, incumbent),
                )
            {
                chosen = fresh;
            } else if held < config.actors && lt(incumbent, fallback) {
                chosen = held;
                transfer_offer(config, tables, buyer, comptime!(HeldOffer::Restore));
            }
            write(config, tables, buyer, chosen, comptime!(Column::Matched));
            published = select(chosen < config.actors, buyer, NO_ACTOR);
            if chosen < config.actors {
                let seller = read(config, tables, buyer, comptime!(Column::Seller));
                MarketProposal {
                    peer: seller,
                    quantity: read_wide(config, tables, buyer, comptime!(WideColumn::Quantity)),
                    trip: actors.distance(buyer, seller),
                }
                .store(&mut input.proposals, buyer);
            }
            let seller = input
                .proposals
                .get(at + comptime!(ProposalLayout::ACTOR as u32));
            if seller != NO_ACTOR {
                let amount = ticks(
                    input
                        .proposals
                        .get(at + comptime!(ProposalLayout::QUANTITY_LOW as u32)),
                    input
                        .proposals
                        .get(at + comptime!(ProposalLayout::QUANTITY_HIGH as u32)),
                );
                record_purchase(
                    config,
                    &actors,
                    &mut input.searches,
                    &mut input.successes,
                    &mut input.control,
                    &input.parameters,
                    buyer,
                    &railway::DeliveryRequest {
                        buyer,
                        seller,
                        trip: input
                            .proposals
                            .get(at + comptime!(ProposalLayout::DISTANCE as u32)),
                        buyer_access: BuyerLocation::new(&actors, config, buyer).access,
                    },
                    amount,
                    comptime!(input.program.collection),
                );
                purchased = buyer;
            }
        }
    }
    input.append_purchase(slot, count, purchased, members);
    append_block(
        &input.config,
        &mut input.tables,
        comptime!(BrokerList::Published),
        published,
        &ListBlock {
            index: members.group,
            capacity: members.width,
            blocks: ceildiv(count, members.width),
        },
        comptime!(input.parameters.scan),
        members,
    );
}
