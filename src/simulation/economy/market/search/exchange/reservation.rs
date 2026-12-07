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
        let cells = FirmCells::of(config, entry);
        self.brokers[slot as usize] = cells.get(tables, comptime!(Column::Matched));
        self.units[slot as usize] = cells.get(tables, comptime!(Column::QuantityLow));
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
    let broker = Broker::lane(config, tables, members.item);
    let mut holdings = PublishedHoldings::new(broker.actor);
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
    if broker.actor < config.actors {
        let units = holdings.held.units;
        let orders = holdings.held.orders;
        broker.set(tables, comptime!(BrokerField::Reserved), units);
        broker.set(tables, comptime!(BrokerField::ReservedOrders), orders);
        let used = ticks(units, 0);
        if !equal(used, zero()) {
            let mut ledger = Ledger::new(&input.state, config);
            let prior = broker.get(tables, comptime!(BrokerField::SettledBefore));
            let admin = BrokerLabor::load(tables, &broker).administration(prior, orders) as u32;
            let open = ledger.value(Field::RetailOpen, broker.actor);
            ledger.set(
                Field::RetailOpen,
                broker.actor,
                minus(open, ticks(admin, 0)),
            );
            ledger.increase_at(
                &mut input.control,
                relationships::field(config, comptime!(CommercialAccount::BrokerageUnits)),
                broker.actor,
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
    FirmCells::of(config, buyer).set_wide(tables, comptime!(WideColumn::Fallback), score);
}

#[cube]
pub(in crate::simulation::economy::market::search) fn fallback_score(
    config: &EconomyConfig,
    tables: &MarketTables,
    buyer: u32,
) -> Ticks {
    FirmCells::of(config, buyer).get_wide(tables, comptime!(WideColumn::Fallback))
}

#[cube]
pub(super) fn held_score(config: &EconomyConfig, tables: &MarketTables, buyer: u32) -> Ticks {
    let cells = FirmCells::of(config, buyer);
    let mut score = ticks(u32::MAX, u32::MAX);
    if cells.held(tables, comptime!(Column::Venue)) < config.actors {
        let amount = cells.held(tables, comptime!(Column::QuantityLow));
        let target = cells.get_wide(tables, comptime!(WideColumn::PriceTarget));
        score = ticks(
            cells.held(tables, comptime!(Column::UnitScore)),
            positive(
                target,
                congestion::expected(
                    ticks(amount, 0),
                    cells.held(tables, comptime!(Column::Risk)),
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
        let cells = FirmCells::of(config, buyer);
        if buyer >= config.first_firm {
            let broker = cells.get(tables, comptime!(Column::Matched));
            let allocated = cells.get(tables, comptime!(Column::QuantityLow));
            if broker < config.actors
                && allocated < cells.get(tables, comptime!(Column::RequestQuantity))
            {
                if lt(
                    quoted_score(config, tables, buyer),
                    fallback_score(config, tables, buyer),
                ) {
                    cells.transfer(tables, comptime!(HeldOffer::Save));
                }
                cells.set(tables, comptime!(Column::Matched), NO_ACTOR);
                cells.set(tables, comptime!(Column::Venue), NO_ACTOR);
                cells.set(
                    tables,
                    comptime!(Column::DiscoveryPlan),
                    code_word::<DiscoveryPlan>(DiscoveryPlan::Retry),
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
        let cells = FirmCells::of(config, buyer);
        Holding {
            broker: cells.get(tables, comptime!(Column::Matched)),
            units: cells.get(tables, comptime!(Column::QuantityLow)),
        }
    }

    fn kept(config: &EconomyConfig, tables: &MarketTables, buyer: u32) -> Self {
        let cells = FirmCells::of(config, buyer);
        let live = Holding::live(config, tables, buyer);
        let kept = live.broker < config.actors;
        Holding {
            broker: select(
                kept,
                live.broker,
                cells.held(tables, comptime!(Column::Venue)),
            ),
            units: select(
                kept,
                live.units,
                cells.held(tables, comptime!(Column::QuantityLow)),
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
pub(super) fn post_requests(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    control: &mut [u32],
    broker: u32,
    totals: &RequestTotals,
    requests: u32,
) {
    use crate::domain::commerce::{EXPECTED_FEES, REQUESTED_ORDERS, REQUESTED_UNITS};
    let history = &mut tables.commercial_mut().portfolios;
    let at = relationships::portfolio(config, broker);
    let requested = totals
        .units
        .onto(load_tick_pair(&*history, at, comptime!(REQUESTED_UNITS)));
    let ordered = plus(
        load_tick_pair(&*history, at, comptime!(REQUESTED_ORDERS)),
        ticks(requests, 0),
    );
    let expected = totals
        .fees
        .onto(load_tick_pair(&*history, at, comptime!(EXPECTED_FEES)));
    store_tick_pair(history, at, comptime!(REQUESTED_UNITS), requested.value);
    store_tick_pair(history, at, comptime!(REQUESTED_ORDERS), ordered.value);
    store_tick_pair(history, at, comptime!(EXPECTED_FEES), expected.value);
    requested.faults.record(control);
    ordered.faults.record(control);
    expected.faults.record(control);
}

#[cube]
fn retried(config: &EconomyConfig, tables: &MarketTables, buyer: u32) -> bool {
    Code::<DiscoveryPlan>::load(
        FirmCells::of(config, buyer).get(tables, comptime!(Column::DiscoveryPlan)),
    )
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
    let broker = Broker::lane(config, tables, members.item);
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
    if input.parameters.matching_round == 0 && broker.actor < config.actors {
        let totals = RequestTotals::load(tables, &broker);
        let requests = broker.get(tables, comptime!(BrokerField::InitialRequests));
        post_requests(
            config,
            tables,
            &mut input.control,
            broker.actor,
            &totals,
            requests,
        );
    }
    if retries.queued > 0 && broker.actor < config.actors {
        let held = request_holdings(config, tables, members.item, broker.actor);
        let labor = BrokerLabor::load(tables, &broker);
        let used = held.units + labor.administration(labor.prior_orders, held.orders) as u32;
        let available = BrokerLabor {
            capacity: labor.capacity - used,
            prior_orders: labor.prior_orders + held.orders,
            minutes: labor.minutes,
            output: labor.output,
        };
        broker.set(
            tables,
            comptime!(BrokerField::PriorOrders),
            available.prior_orders,
        );
        broker.set(tables, comptime!(BrokerField::Capacity), available.capacity);
        let quoted = available.grant(0, 0, available.capacity);
        broker.set(tables, comptime!(BrokerField::QuotedUnits), quoted);
        if quoted == 0 {
            broker.set(tables, comptime!(BrokerField::Active), 0);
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
        let cells = FirmCells::of(config, buyer);
        if buyer >= config.first_firm
            && (cells.get(tables, comptime!(Column::Matched)) < config.actors
                || Code::<DiscoveryPlan>::load(cells.get(tables, comptime!(Column::DiscoveryPlan)))
                    .is(DiscoveryPlan::Retry))
        {
            let at = buyer * comptime!(ProposalLayout::WORDS as u32);
            let actors = input.actors.clone();
            let fresh = cells.get(tables, comptime!(Column::Matched));
            let held = cells.held(tables, comptime!(Column::Venue));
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
                cells.transfer(tables, comptime!(HeldOffer::Restore));
            }
            cells.set(tables, comptime!(Column::Matched), chosen);
            published = select(chosen < config.actors, buyer, NO_ACTOR);
            if chosen < config.actors {
                let seller = cells.get(tables, comptime!(Column::Seller));
                MarketProposal {
                    peer: seller,
                    quantity: cells.get_wide(tables, comptime!(WideColumn::Quantity)),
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
                    comptime!(input.program.options.collection),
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
