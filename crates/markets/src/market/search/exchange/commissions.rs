use super::*;
use crate::flags;
use crate::market::search::quotes::{SEARCH_PLANE, SearchLanes};
use crate::market::work::MarketWork;
use crate::world::World;

const PRESSURE_SCALE: u32 = 1000;

#[cube]
pub fn charge(
    config: &EconomyConfig,
    tables: &MarketTables,
    buyer: u32,
    seller: u32,
    good: u32,
    #[comptime] market: MarketFlag,
) -> Ticks {
    let cells = FirmCells::of(config, buyer);
    let mut fee = zero();
    if comptime!(
        matches!(config.commercial_networks, CommercialNetworks::Enabled) && brokered(market)
    ) && buyer >= config.first_firm
        && active_good(config, tables, good)
        && cells.get(tables, comptime!(Column::Matched)) < config.actors
        && seller == cells.get(tables, comptime!(Column::Seller))
    {
        fee = cells.get_wide(tables, comptime!(WideColumn::Charge));
    }
    fee
}

#[cube]
pub fn commercial_input(
    config: &EconomyConfig,
    tables: &MarketTables,
    parameters: &EconomyParameters,
    buyer: u32,
) -> bool {
    let mut active = false;
    if comptime!(!config.commercial_networks.is_disabled() && brokered(parameters.market))
        && buyer >= config.first_firm
    {
        active = active_good(config, tables, parameters.traded_good());
    }
    active
}

#[cube]
pub fn exhausted(
    config: &EconomyConfig,
    tables: &MarketTables,
    parameters: &EconomyParameters,
    buyer: u32,
    seller: u32,
) -> bool {
    let mut unavailable = false;
    if parameters.matching_round > 0 && commercial_input(config, tables, parameters, buyer) {
        unavailable =
            FirmCells::of(config, buyer).get(tables, comptime!(Column::FailedSeller)) == seller;
    }
    unavailable
}

#[cube]
pub fn seller_shortfall(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    buyer: u32,
    seller: u32,
    missing: Ticks,
) {
    let cells = FirmCells::of(config, buyer);
    cells.set(tables, comptime!(Column::FailedSeller), seller);
    cells.set(tables, comptime!(Column::Shortfall), 1);
    cells.set_wide(tables, comptime!(WideColumn::Shortfall), missing);
}

#[cube]
pub fn filled_quantity(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    buyer: u32,
    seller: u32,
    requested: Ticks,
) -> Ticks {
    let cells = FirmCells::of(config, buyer);
    let mut filled = requested;
    let missing = unfilled_units(config, tables, buyer, seller);
    if !equal(missing, zero()) {
        filled = positive(requested, missing);
        if cells.get(tables, comptime!(Column::Matched)) < config.actors {
            let fee = commission(
                cells.get(tables, comptime!(Column::Ask)),
                filled,
                cells.get(tables, comptime!(Column::Rate)),
            );
            cells.set_wide(tables, comptime!(WideColumn::Charge), fee);
            cells.set_wide(tables, comptime!(WideColumn::Quantity), filled);
        }
    }
    filled
}

#[cube]
pub fn unfilled_units(
    config: &EconomyConfig,
    tables: &MarketTables,
    buyer: u32,
    seller: u32,
) -> Ticks {
    let cells = FirmCells::of(config, buyer);
    let mut missing = zero();
    if cells.get(tables, comptime!(Column::Shortfall)) > 0
        && cells.get(tables, comptime!(Column::FailedSeller)) == seller
    {
        missing = cells.get_wide(tables, comptime!(WideColumn::Shortfall));
    }
    missing
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum SellerRecovery {
    Scheduled,
    Collect,
}

impl SellerRecovery {
    pub fn for_market(
        networks: CommercialNetworks,
        market: bad_econ_domain::Market,
        rounds: usize,
    ) -> Self {
        match (networks, rounds) {
            (CommercialNetworks::Enabled, 1) if applies(networks, market) => Self::Collect,
            _ => Self::Scheduled,
        }
    }

    pub fn prepare(self, world: &World, market: &MarketWork) -> anyhow::Result<usize> {
        let count = match self {
            Self::Collect => pending_seller_retries(world)?,
            Self::Scheduled => 0,
        };
        if count > 0 {
            schedule_seller_retries(world, market, count)?;
        }
        Ok(count)
    }
}

fn pending_seller_retries(world: &World) -> anyhow::Result<usize> {
    let config = &world.economy.config;
    Ok(world.device.read_range(
        &config.price_table,
        PriceTable::of(config).counter(Counter::SellerRetries),
        1,
    )?[0] as usize)
}

fn schedule_seller_retries(world: &World, market: &MarketWork, count: usize) -> anyhow::Result<()> {
    let device = &world.device;
    let config = &world.economy.config;
    world.hosted()?.dispatch::<_, RetryInput>(
        clear_retried_orders,
        Tiling::whole(ITEMS, config.actors as usize, device.workgroup()),
        |_| RetryInputLaunch {
            tables: config.tables(),
            proposals: market.work.proposals.buffer_arg(),
            scratch: market.work.scratch.buffer_arg(),
            retries: count as u32,
        },
    );
    orders::prepare_dispatch(
        device,
        &world.economy.control,
        &market.searches.dispatches,
        config.actors as usize,
    );
    Ok(())
}

#[derive(CubeType, CubeLaunch)]
struct RetryInput {
    tables: MarketTables,
    proposals: Words,
    scratch: Words,
    retries: u32,
}

#[system(threads)]
fn clear_retried_orders(
    books: Books,
    mut control: Control,
    mut input: Config<RetryInput>,
    members: Members,
) {
    let source =
        input.value.tables.price_table[counter(&books.config, comptime!(Counter::SellerSource))];
    let count = control.words[CONSTRUCTED_EVENTS_WORD];
    let slot = members.item;
    if slot < count {
        let actor = input
            .value
            .scratch
            .get(SortedOrders::new(source, books.config.actors).buyer(slot));
        input.value.proposals.set(
            actor * comptime!(ProposalLayout::WORDS as u32)
                + comptime!(ProposalLayout::ACTOR as u32),
            NO_ACTOR,
        );
    }
    if members.item == 0 {
        control.words[flags::PREPARATION_ACTORS_WORD] = input.value.retries;
    }
}

pub fn finish(
    host: &EconomyHost<'_>,
    market: &MarketWork,
    parameters: &EconomyParameters,
    recovery: SellerRecovery,
) {
    let device = host.device();
    let config = host.config();
    let lanes = match (device.capabilities.plane_width(), parameters.market) {
        (PlaneWidth::Fixed(32), MarketFlag::Input(InputMarket::Other)) => SearchLanes::Plane,
        _ => SearchLanes::Single,
    };
    let lanes_per_order = match lanes {
        SearchLanes::Plane => SEARCH_PLANE as usize,
        SearchLanes::Single => 1,
    };
    let groups = (parameters.count as usize * lanes_per_order)
        .div_ceil(device.workgroup() as usize)
        .max(1);
    host.dispatch::<_, CompletionInput>(
        complete_orders,
        Tiling::whole(
            ITEMS,
            groups * device.workgroup() as usize,
            device.workgroup(),
        )
        .persistent(device),
        |_| CompletionInputLaunch {
            tables: config.commercial_tables(),
            proposals: market.work.proposals.buffer_arg(),
            scratch: market.work.scratch.buffer_arg(),
            parameters: parameters.launch(),
            recovery,
            lanes,
        },
    );
    host.dispatch::<_, ObservationInput>(
        observe_seller_flows,
        Tiling::whole(ITEMS, parameters.count.max(1) as usize, device.workgroup())
            .persistent(device),
        |_| ObservationInputLaunch {
            tables: config.commercial_tables(),
            scratch: market.work.scratch.buffer_arg(),
            proposals: market.work.proposals.buffer_arg(),
            parameters: parameters.launch(),
            recovery,
        },
    );
    post_commissions(host, market, parameters.scan, recovery);
}

#[derive(CubeType, CubeLaunch)]
struct CompletionInput {
    tables: MarketTables,
    proposals: Words,
    scratch: Words,
    parameters: EconomyParameters,
    #[cube(comptime)]
    recovery: SellerRecovery,
    #[cube(comptime)]
    lanes: SearchLanes,
}

#[system(raw)]
#[access(
    reads(
        Actor::enterprise_model,
        Actor::first_input,
        Actor::grain_quote,
        Actor::grain_sales,
        Actor::inventory,
        Actor::pipeline,
        Actor::price,
        Firm::retail_quote,
        Actor::sales,
        Actor::second_input
    ),
    writes(
        Actor::first_input_cost,
        Actor::replacement_cost,
        Firm::retail_cost,
        Actor::second_input_cost
    )
)]
fn complete_orders(
    books: Books,
    mut control: Control,
    input: Config<CompletionInput>,
    space: &Partitioning,
) {
    let mut config = books.config;
    let mut input = input.value;
    let tables = &mut input.tables;
    input.parameters.refresh(&mut config);
    let work = comptime!(space.levels()[0].dimensions()[0]);
    let group_width = comptime!(space.levels()[0].tile(work).unwrap_or(1) as u32);
    let width = comptime!(match input.lanes {
        SearchLanes::Single => 1u32,
        SearchLanes::Plane => SEARCH_PLANE,
    });
    let groups = max(
        ceildiv(control.words[CONSTRUCTED_EVENTS_WORD] * width, group_width),
        1u32,
    );
    for group in active_walk(space, groups) {
        for unit in &group {
            let members = Members::of(space, &unit);
            if comptime!(input.recovery == SellerRecovery::Collect) && members.item == 0 {
                tables.price_table[counter(&config, comptime!(Counter::SellerSource))] =
                    input.parameters.sort_source;
            }
            let mut lead = true;
            if comptime!(input.lanes == SearchLanes::Plane) {
                lead = UNIT_POS_PLANE == 0;
            }
            let slot = members.item / width;
            let count = control.words[CONSTRUCTED_EVENTS_WORD];
            let mut clear = KernelFaults::load(&control.words).is_empty();
            if comptime!(input.lanes == SearchLanes::Plane) {
                clear = plane_all(clear);
            }
            if slot < count && clear {
                let buyer = input
                    .scratch
                    .get(SortedOrders::of(&input.parameters).buyer(slot));
                let cells = FirmCells::of(&config, buyer);
                if buyer >= config.first_firm && buyer < config.actors {
                    let status = KernelEventStatus::load(
                        &input.scratch,
                        scratch_slot(ScratchRegion::Statuses, input.parameters.count, buyer),
                    );
                    let at = buyer * comptime!(ProposalLayout::WORDS as u32);
                    let seller = input
                        .proposals
                        .get(at + comptime!(ProposalLayout::ACTOR as u32));
                    if lead && cells.get(tables, comptime!(Column::Shortfall)) != 0 {
                        let failed = cells.get(tables, comptime!(Column::FailedSeller));
                        relationships::missed(
                            &config,
                            tables,
                            buyer,
                            failed,
                            input.parameters.traded_good(),
                            input.parameters.day,
                        );
                    }
                    if status.contains(comptime!(EventStatus::Accepted)) {
                        let amount = ticks(
                            input
                                .proposals
                                .get(at + comptime!(ProposalLayout::QUANTITY_LOW as u32)),
                            input
                                .proposals
                                .get(at + comptime!(ProposalLayout::QUANTITY_HIGH as u32)),
                        );
                        let good = input.parameters.traded_good();
                        let actor_table = books.actors.clone();
                        let terms =
                            eligibility::TradeFields::new(&actor_table, &config, seller, good);
                        let mut ledger = Ledger::new(&books.words, &config);
                        let ask = ledger.number_at(terms.price, seller);
                        let value = times(amount, ask).value;
                        let trade = Trade {
                            buyer,
                            day: input.parameters.day,
                            quantity: amount,
                            value,
                        };
                        Relationship::record(
                            &config,
                            tables,
                            &trade,
                            seller,
                            relationships::code(good, comptime!(Connection::Supplier)),
                            comptime!(input.lanes),
                        );
                        let broker = cells.get(tables, comptime!(Column::Matched));
                        let mut repeat = false;
                        if broker < config.actors {
                            repeat = Relationship::record(
                                &config,
                                tables,
                                &trade,
                                broker,
                                relationships::code(good, comptime!(Connection::Broker)),
                                comptime!(input.lanes),
                            );
                        }
                        if comptime!(config.commercial_networks == CommercialNetworks::Enabled)
                            && broker < config.actors
                            && lead
                        {
                            cells.set(
                                tables,
                                comptime!(Column::Settlement),
                                select(
                                    repeat,
                                    code_word::<BrokerSettlement>(BrokerSettlement::Repeat),
                                    code_word::<BrokerSettlement>(BrokerSettlement::New),
                                ),
                            );
                            cells.set_wide(tables, comptime!(WideColumn::SettledValue), value);
                            let net = cells.get_wide(tables, comptime!(WideColumn::Charge));
                            let fee = unit_fee(net, amount);
                            if fee > 0 {
                                for slot in 0..INPUT_SLOTS {
                                    if ledger.number_at(input_good_field(&config, slot), buyer) == good {
                                        ledger.increase_at(
                                            &mut control.words,
                                            input_cost_field(&config, slot),
                                            buyer,
                                            ticks(fee, 0),
                                        );
                                    }
                                }
                                if pricing::merchant(&ledger, buyer) {
                                    let field = pricing::cost_field(
                                        &config,
                                        books.actors.clone().kind(buyer).bits(),
                                        good,
                                    );
                                    ledger.increase_at(
                                        &mut control.words,
                                        field,
                                        buyer,
                                        ticks(fee, 0),
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

const OBSERVE_RUN: u32 = 8;

#[derive(CubeType, CubeLaunch)]
struct ObservationInput {
    tables: MarketTables,
    scratch: Words,
    proposals: Words,
    parameters: EconomyParameters,
    #[cube(comptime)]
    recovery: SellerRecovery,
}

#[cube]
fn seller_retry(
    config: &EconomyConfig,
    control: &[u32],
    input: &ObservationInput,
    slot: u32,
) -> u32 {
    let tables = &input.tables;
    let mut retry = no_actor();
    if slot < control[CONSTRUCTED_EVENTS_WORD] {
        let buyer = input
            .scratch
            .get(SortedOrders::of(&input.parameters).buyer(slot));
        if buyer >= config.first_firm && buyer < config.actors {
            retry = select(
                FirmCells::of(config, buyer).get(tables, comptime!(Column::Shortfall)) != 0,
                buyer,
                NO_ACTOR,
            );
        }
    }
    retry
}

#[system(raw)]
fn observe_seller_flows(
    books: Books,
    mut control: Control,
    input: Config<ObservationInput>,
    space: &Partitioning,
) {
    let mut config = books.config;
    let mut input = input.value;
    input.parameters.refresh(&mut config);
    let work = comptime!(space.levels()[0].dimensions()[0]);
    let width = comptime!(space.levels()[0].tile(work).unwrap_or(1) as u32);
    let chunks = ceildiv(control.words[CONSTRUCTED_EVENTS_WORD], width);
    for group in active_walk(space, chunks) {
        for unit in &group {
            let members = Members::of(space, &unit);
            observe_sellers(&config, &mut control.words, &mut input, &members);
            if comptime!(input.recovery == SellerRecovery::Collect) {
                let retry = seller_retry(&config, &control.words, &input, members.item);
                append_block(
                    &config,
                    &mut input.tables,
                    comptime!(BrokerList::SellerRetries),
                    retry,
                    &ListBlock {
                        index: members.group,
                        capacity: members.width,
                        blocks: chunks,
                    },
                    comptime!(input.parameters.scan),
                    &members,
                );
            }
        }
    }
}

#[derive(CubeType)]
struct OrderFlow {
    seller: u32,
    requested: u64,
    shipped: u64,
}

#[cube]
fn order_seller(control: &[u32], input: &ObservationInput, slot: u32) -> u32 {
    let mut seller = no_actor();
    if slot < control[CONSTRUCTED_EVENTS_WORD] {
        let buyer = input
            .scratch
            .get(SortedOrders::of(&input.parameters).buyer(slot));
        seller = input.proposals.get(
            buyer * comptime!(ProposalLayout::WORDS as u32)
                + comptime!(ProposalLayout::ACTOR as u32),
        );
    }
    seller
}

#[cube]
fn order_flow(
    config: &EconomyConfig,
    control: &mut [u32],
    input: &ObservationInput,
    slot: u32,
) -> OrderFlow {
    let tables = &input.tables;
    let mut flow = OrderFlow {
        seller: no_actor(),
        requested: 0,
        shipped: 0,
    };
    if slot < control[CONSTRUCTED_EVENTS_WORD] {
        let buyer = input
            .scratch
            .get(SortedOrders::of(&input.parameters).buyer(slot));
        let at = buyer * comptime!(ProposalLayout::WORDS as u32);
        flow.seller = input
            .proposals
            .get(at + comptime!(ProposalLayout::ACTOR as u32));
        if buyer >= config.first_firm
            && buyer < config.actors
            && flow.seller < config.actors
            && (flow.seller >= config.first_firm
                || congestion::household_good(input.parameters.traded_good()))
        {
            let status = KernelEventStatus::load(
                &input.scratch,
                scratch_slot(ScratchRegion::Statuses, input.parameters.count, buyer),
            );
            let shipped = select(
                status.contains(comptime!(EventStatus::Accepted)),
                ticks(
                    input
                        .proposals
                        .get(at + comptime!(ProposalLayout::QUANTITY_LOW as u32)),
                    input
                        .proposals
                        .get(at + comptime!(ProposalLayout::QUANTITY_HIGH as u32)),
                ),
                zero(),
            );
            let requested =
                plus(shipped, unfilled_units(config, tables, buyer, flow.seller)).record(control);
            flow.requested = native(requested);
            flow.shipped = native(shipped);
        }
    }
    flow
}

#[derive(CubeType)]
struct SellerFlow {
    requested: Wide,
    shipped: Wide,
}

#[cube]
impl SellerFlow {
    fn none() -> Self {
        SellerFlow {
            requested: Wide::zero(),
            shipped: Wide::zero(),
        }
    }

    fn add(&mut self, requested: u64, shipped: u64) {
        self.requested.add(requested);
        self.shipped.add(shipped);
    }

    fn merge(&mut self, other: &SellerFlow) {
        self.requested.merge(&other.requested);
        self.shipped.merge(&other.shipped);
    }

    fn total(&self, members: &Members) -> SellerFlow {
        SellerFlow {
            requested: self.requested.total(members),
            shipped: self.shipped.total(members),
        }
    }

    fn post(
        &self,
        config: &EconomyConfig,
        control: &mut [u32],
        input: &mut ObservationInput,
        seller: u32,
    ) {
        congestion::observe(
            config,
            &mut input.tables,
            seller,
            input.parameters.traded_good(),
            input.parameters.day,
            &self.requested,
            &self.shipped,
            control,
        );
    }
}

#[cube]
fn observe_sellers(
    config: &EconomyConfig,
    control: &mut [u32],
    input: &mut ObservationInput,
    members: &Members,
) {
    let count = control[CONSTRUCTED_EVENTS_WORD];
    let width = members.width;
    let start = members.group * width;
    if start < count {
        let mut sellers = Shared::<[u32]>::new_slice(comptime!(MAX_WORKGROUP_SIZE as usize));
        let mut requested = Shared::<[u64]>::new_slice(comptime!(MAX_WORKGROUP_SIZE as usize));
        let mut shipped = Shared::<[u64]>::new_slice(comptime!(MAX_WORKGROUP_SIZE as usize));
        let lane = members.unit;
        let flow = order_flow(config, control, &*input, start + lane);
        sellers[lane as usize] = flow.seller;
        requested[lane as usize] = flow.requested;
        shipped[lane as usize] = flow.shipped;
        sync_cube();
        let before = select(
            start > 0,
            order_seller(&*control, &*input, max(start, 1) - 1),
            NO_ACTOR,
        );
        let after = order_seller(&*control, &*input, start + width);
        let last = min(count - start, width) - 1;
        let tail = sellers[last as usize];
        let inherited = sellers[0] == before && tail == before;
        let continues = start + width < count && after == tail && !inherited;
        let previous = select(lane > 0, sellers[(max(lane, 1) - 1) as usize], before);
        let mut carry = SellerFlow::none();
        if lane <= last && flow.seller != previous {
            let mut run = SellerFlow::none();
            let mut index = lane;
            while index <= last && sellers[index as usize] == flow.seller {
                run.add(requested[index as usize], shipped[index as usize]);
                index += 1;
            }
            if continues && flow.seller == tail {
                carry.merge(&run);
            } else {
                run.post(config, control, input, flow.seller);
            }
        }
        if continues {
            let mut next = start + width;
            let mut going = true;
            while going {
                #[unroll]
                for run in 0..OBSERVE_RUN {
                    let slot = next + run * width + lane;
                    let flow = order_flow(config, control, &*input, slot);
                    if slot < count && flow.seller == tail {
                        carry.add(flow.requested, flow.shipped);
                    }
                }
                next += width * comptime!(OBSERVE_RUN);
                going = next < count && order_seller(&*control, &*input, next) == tail;
            }
            let total = carry.total(members);
            if lane == 0 {
                total.post(config, control, input, tail);
            }
        }
        sync_cube();
    }
}

#[derive(CubeType)]
struct BrokerSales {
    customers: u32,
    units: u32,
    repeat: u32,
    credit: Wide,
    turnover: Wide,
    referrals: Wide,
}

#[cube]
impl BrokerSales {
    fn none() -> Self {
        BrokerSales {
            customers: 0,
            units: 0,
            repeat: 0,
            credit: Wide::zero(),
            turnover: Wide::zero(),
            referrals: Wide::zero(),
        }
    }
}

#[derive(CubeType)]
struct SalesBatch {
    matched: Shared<[u32]>,
    units: Shared<[u32]>,
    repeat: Shared<[u32]>,
    first: Shared<[u32]>,
    second: Shared<[u32]>,
    third: Shared<[u32]>,
    income: Shared<[u64]>,
    value: Shared<[u64]>,
    referral: Shared<[u64]>,
    first_share: Shared<[u64]>,
    second_share: Shared<[u64]>,
    third_share: Shared<[u64]>,
    relevant: Shared<[u32]>,
    order: Shared<[u32]>,
    broker: u32,
    low: u32,
    high: u32,
    sales: BrokerSales,
    #[cube(comptime)]
    scan: parallel::ScanMode,
}

#[cube]
impl SalesBatch {
    fn new(broker: u32, low: u32, high: u32, #[comptime] scan: parallel::ScanMode) -> Self {
        SalesBatch {
            matched: Shared::<[u32]>::new_slice(comptime!(SALES_BATCH as usize)),
            units: Shared::<[u32]>::new_slice(comptime!(SALES_BATCH as usize)),
            repeat: Shared::<[u32]>::new_slice(comptime!(SALES_BATCH as usize)),
            first: Shared::<[u32]>::new_slice(comptime!(SALES_BATCH as usize)),
            second: Shared::<[u32]>::new_slice(comptime!(SALES_BATCH as usize)),
            third: Shared::<[u32]>::new_slice(comptime!(SALES_BATCH as usize)),
            income: Shared::<[u64]>::new_slice(comptime!(SALES_BATCH as usize)),
            value: Shared::<[u64]>::new_slice(comptime!(SALES_BATCH as usize)),
            referral: Shared::<[u64]>::new_slice(comptime!(SALES_BATCH as usize)),
            first_share: Shared::<[u64]>::new_slice(comptime!(SALES_BATCH as usize)),
            second_share: Shared::<[u64]>::new_slice(comptime!(SALES_BATCH as usize)),
            third_share: Shared::<[u64]>::new_slice(comptime!(SALES_BATCH as usize)),
            relevant: Shared::<[u32]>::new_slice(comptime!(SALES_BATCH as usize)),
            order: Shared::<[u32]>::new_slice(comptime!(SALES_BATCH as usize)),
            broker,
            low,
            high,
            sales: BrokerSales::none(),
            scan,
        }
    }

    fn covers(&self, config: &EconomyConfig, tables: &MarketTables, actor: u32) -> bool {
        let slot = broker_index(config, tables, actor);
        slot >= self.low && slot < self.high
    }
}

#[cube]
impl BatchVisitor for SalesBatch {
    fn load(&mut self, config: &EconomyConfig, tables: &MarketTables, slot: u32, entry: u32) {
        let cells = FirmCells::of(config, entry);
        let at = slot as usize;
        let sale = Code::<BrokerSettlement>::load(cells.get(tables, comptime!(Column::Settlement)));
        let settled = !sale.is(BrokerSettlement::Pending);
        let net = cells.get_wide(tables, comptime!(WideColumn::Charge));
        let shares = ReferralShares::of(config, tables, entry, net);
        let matched = select(
            settled,
            cells.get(tables, comptime!(Column::Matched)),
            NO_ACTOR,
        );
        let first = select(settled, shares.parents.first, NO_ACTOR);
        let second = select(settled, shares.parents.second, NO_ACTOR);
        let third = select(settled, shares.parents.third, NO_ACTOR);
        self.matched[at] = matched;
        self.units[at] = cells
            .get_wide(tables, comptime!(WideColumn::Quantity))
            .extract(LOW_WORD);
        self.repeat[at] = u32::cast_from(sale.is(BrokerSettlement::Repeat));
        self.first[at] = first;
        self.second[at] = second;
        self.third[at] = third;
        self.income[at] = native(shares.income);
        self.value[at] = native(cells.get_wide(tables, comptime!(WideColumn::SettledValue)));
        self.referral[at] = native(minus(net, shares.income));
        self.first_share[at] = native(shares.first);
        self.second_share[at] = native(shares.second);
        self.third_share[at] = native(shares.third);
        self.relevant[at] = u32::cast_from(
            self.covers(config, tables, matched)
                || self.covers(config, tables, first)
                || self.covers(config, tables, second)
                || self.covers(config, tables, third),
        );
    }

    fn consume(
        &mut self,
        _config: &EconomyConfig,
        _tables: &mut MarketTables,
        count: u32,
        members: &Members,
    ) {
        let prefix = batch_prefix(
            &self.relevant,
            count,
            comptime!(SALES_BATCH),
            comptime!(self.scan),
            members,
        );
        let mut placed = prefix.base;
        for offset in 0..prefix.span {
            let slot = min(
                members.unit * prefix.span + offset,
                comptime!(SALES_BATCH) - 1,
            );
            if members.unit * prefix.span + offset < count && self.relevant[slot as usize] == 1 {
                self.order[placed as usize] = slot;
                placed += 1;
            }
        }
        sync_cube();
        let broker = self.broker;
        for index in 0..prefix.total {
            let at = self.order[index as usize] as usize;
            let own = self.matched[at] == broker;
            self.sales.customers += u32::cast_from(own);
            self.sales.units += select(own, self.units[at], 0);
            self.sales.repeat += u32::cast_from(own) * self.repeat[at];
            self.sales.credit.add(select(own, self.income[at], 0u64));
            self.sales
                .credit
                .add(select(self.first[at] == broker, self.first_share[at], 0u64));
            self.sales.credit.add(select(
                self.second[at] == broker,
                self.second_share[at],
                0u64,
            ));
            self.sales
                .credit
                .add(select(self.third[at] == broker, self.third_share[at], 0u64));
            self.sales.turnover.add(select(own, self.value[at], 0u64));
            self.sales
                .referrals
                .add(select(own, self.referral[at], 0u64));
        }
    }
}

#[derive(CubeType)]
struct SellerRetryBatch {
    buyers: Shared<[u32]>,
    searches: Words,
    position: u32,
}

#[cube]
impl SellerRetryBatch {
    fn new(searches: Words) -> Self {
        SellerRetryBatch {
            buyers: Shared::<[u32]>::new_slice(comptime!(LIST_BATCH as usize)),
            searches,
            position: 0,
        }
    }
}

#[cube]
impl BatchVisitor for SellerRetryBatch {
    fn load(&mut self, _config: &EconomyConfig, _tables: &MarketTables, slot: u32, entry: u32) {
        self.buyers[slot as usize] = entry;
    }

    fn consume(
        &mut self,
        config: &EconomyConfig,
        _tables: &mut MarketTables,
        count: u32,
        members: &Members,
    ) {
        let mut slot = members.unit;
        while slot < count {
            ColumnsMut::<SearchColumn>::new(&self.searches, config.actors).set(
                SearchColumn::Prepared,
                self.position + slot,
                self.buyers[slot as usize],
            );
            slot += members.width;
        }
        self.position += count;
    }
}

#[derive(CubeType, CubeLaunch)]
struct CommissionInput {
    tables: MarketTables,
    searches: Words,
    #[cube(comptime)]
    recovery: SellerRecovery,
    #[cube(comptime)]
    scan: parallel::ScanMode,
}

#[derive(CubeType)]
struct CommissionHistory {
    turnover: CheckedTicks,
    referrals: CheckedTicks,
}

#[cube]
impl CommissionHistory {
    fn of(config: &EconomyConfig, tables: &MarketTables, broker: u32, sales: &BrokerSales) -> Self {
        let history = &tables.commercial().portfolios;
        let row = relationships::portfolio(config, broker);
        CommissionHistory {
            turnover: sales.turnover.onto(load_tick_pair(
                history,
                row,
                comptime!(bad_econ_domain::commerce::TURNOVER),
            )),
            referrals: sales.referrals.onto(load_tick_pair(
                history,
                row,
                comptime!(bad_econ_domain::commerce::REFERRAL_EXPENSE),
            )),
        }
    }

    fn faults(&self, sales: &BrokerSales) -> KernelFaults {
        let mut faults = self.turnover.faults;
        faults.insert(self.referrals.faults);
        if sales.credit.overflow != 0 {
            faults.insert(KernelFaults::new(comptime!(
                FaultFlags::ARITHMETIC_OVERFLOW
            )));
        }
        faults
    }

    fn store(
        &self,
        config: &EconomyConfig,
        tables: &mut MarketTables,
        broker: u32,
        sales: &BrokerSales,
    ) {
        let history = &mut tables.commercial_mut().portfolios;
        let row = relationships::portfolio(config, broker);
        store_tick_pair(
            history,
            row,
            comptime!(bad_econ_domain::commerce::TURNOVER),
            self.turnover.value,
        );
        store_tick_pair(
            history,
            row,
            comptime!(bad_econ_domain::commerce::REFERRAL_EXPENSE),
            self.referrals.value,
        );
        history[row + comptime!(REPEAT_ORDERS)] += sales.repeat;
    }
}

#[system(threads)]
#[access(
    reads(Actor::inventory),
    writes(
        Firm::brokerage,
        Actor::business_revenue,
        Actor::cash,
        Actor::retail_open
    )
)]
fn settle_commissions(
    books: Books,
    mut control: Control,
    mut input: Config<CommissionInput>,
    members: Members,
) {
    let config = &books.config;
    if comptime!(input.value.recovery == SellerRecovery::Collect) && members.group == 0 {
        let mut retries = SellerRetryBatch::new(input.value.searches.clone());
        let pending = BlockList::open(
            config,
            &input.value.tables,
            comptime!(BrokerList::SellerRetries),
        );
        visit_blocks::<SellerRetryBatch>(
            config,
            &mut input.value.tables,
            &pending,
            &mut retries,
            comptime!(LIST_BATCH),
            comptime!(input.value.scan),
            &members,
        );
        if members.unit == 0 {
            input.value.tables.price_table[counter(config, comptime!(Counter::SellerRetries))] =
                retries.position;
        }
    }
    let broker = Broker::lane(config, &input.value.tables, members.item).actor;
    let mut batch = SalesBatch::new(
        broker,
        members.group * members.width,
        members.group * members.width + members.width,
        comptime!(input.value.scan),
    );
    let published = BlockList::open(
        config,
        &input.value.tables,
        comptime!(BrokerList::Published),
    );
    visit_blocks::<SalesBatch>(
        config,
        &mut input.value.tables,
        &published,
        &mut batch,
        comptime!(SALES_BATCH),
        comptime!(input.value.scan),
        &members,
    );
    if broker < config.actors {
        post_sales(
            &books,
            &mut control.words,
            &mut input.value.tables,
            broker,
            &batch.sales,
        );
    }
}

#[cube]
fn post_sales(
    books: &Books,
    control: &mut [u32],
    tables: &mut MarketTables,
    broker: u32,
    sales: &BrokerSales,
) {
    let config = &books.config;
    let desk = Broker::of(config, tables, broker);
    let row = desk.row;
    tables.commercial_mut().brokers[row + comptime!(BrokerField::Customers as usize)] =
        sales.customers;
    tables.commercial_mut().brokers[row + comptime!(BrokerField::SettledUnits as usize)] =
        sales.units;
    let history = CommissionHistory::of(config, tables, broker, sales);
    let reserved_units = desk.get(tables, comptime!(BrokerField::Reserved));
    let mut faults = history.faults(sales);
    faults.insert(KernelFaults::when(
        sales.units > reserved_units,
        KernelFaults::new(comptime!(FaultFlags::ARITHMETIC_OVERFLOW)),
    ));
    faults.record(control);
    if KernelFaults::load(&*control).is_empty() {
        history.store(config, tables, broker, sales);
        let fee = sales.credit.ticks();
        let mut ledger = Ledger::new(&books.words, config);
        let settled = sales.customers;
        let prior = desk.get(tables, comptime!(BrokerField::SettledBefore));
        let orders = desk.get(tables, comptime!(BrokerField::ReservedOrders));
        if orders > settled {
            let labor = BrokerLabor::load(tables, &desk);
            let refund = labor.administration(prior, orders) - labor.administration(prior, settled);
            ledger.increase(control, Field::RetailOpen, broker, ticks(refund as u32, 0));
        }
        relationships::count_customers(config, tables, broker, settled);
        let released = reserved_units - min(reserved_units, sales.units);
        if released > 0 {
            let field =
                LedgerField::commercial(config, comptime!(CommercialAccount::BrokerageUnits));
            let reserved = ledger.value_at(field, broker);
            ledger.set_at(field, broker, minus(reserved, ticks(released, 0)));
        }
        if !equal(fee, zero()) {
            ledger.increase(control, Field::Cash, broker, fee);
            ledger.increase(control, Field::BusinessRevenue, broker, fee);
            ledger.increase_at(
                control,
                LedgerField::commercial(config, comptime!(CommercialAccount::Commission)),
                broker,
                fee,
            );
        }
    }
}

pub fn post_commissions(
    host: &EconomyHost<'_>,
    market: &MarketWork,
    scan: parallel::ScanMode,
    recovery: SellerRecovery,
) {
    let config = host.config();
    let brokers = config.broker_directory.len();
    let lanes = match recovery {
        SellerRecovery::Collect => brokers.max(1),
        SellerRecovery::Scheduled => brokers,
    };
    if lanes > 0 && config.commercial_networks == CommercialNetworks::Enabled {
        host.dispatch::<_, CommissionInput>(
            settle_commissions,
            Tiling::whole(ITEMS, lanes, MAX_WORKGROUP_SIZE),
            |_| CommissionInputLaunch {
                tables: config.commercial_tables(),
                searches: market.searches.requests.buffer_arg(),
                recovery,
                scan,
            },
        );
    }
}

pub fn begin_day(host: &EconomyHost<'_>) {
    let config = host.config();
    if matches!(config.commercial_networks, CommercialNetworks::Enabled) {
        host.dispatch::<_, MarketTables>(
            open_broker_accounts,
            Tiling::whole(
                ITEMS,
                config.broker_directory.len(),
                host.device().workgroup(),
            ),
            |_| config.commercial_tables(),
        );
    }
}

#[system(threads)]
#[access(
    reads(
        Actor::basic_labor_minutes,
        Actor::basic_output_ticks,
        Actor::inventory,
        Actor::retail_margin,
        Actor::retail_open,
        Actor::wage
    ),
    writes(Firm::brokerage)
)]
fn open_broker_accounts(books: Books, mut tables: Config<MarketTables>, members: Members) {
    let tables = &mut tables.value;
    let slot = members.item;
    if slot < books.config.brokers {
        let actor = Broker::at(&books.config, tables, slot).actor;
        let mut ledger = Ledger::new(&books.words, &books.config);
        let units =
            LedgerField::commercial(&books.config, comptime!(CommercialAccount::BrokerageUnits));
        let revenue =
            LedgerField::commercial(&books.config, comptime!(CommercialAccount::Commission));
        let used = ledger.value_at(units, actor);
        let open = max(native(ledger.value(Field::RetailOpen, actor)), 1);
        let used_units = min(native(used), open);
        let pressure = if used_units <= u64::MAX / (PRESSURE_SCALE as u64) {
            u32::cast_from(used_units * (PRESSURE_SCALE as u64) / open)
        } else {
            u32::cast_from(used_units / (open / (PRESSURE_SCALE as u64)))
        };
        relationships::adjust_rate(tables, &ledger, actor, min(pressure, PRESSURE_SCALE), used);
        ledger.set_at(units, actor, zero());
        ledger.set_at(revenue, actor, zero());
    }
}
