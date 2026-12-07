use super::*;

const PRESSURE_SCALE: u32 = 1000;

#[cube]
pub(in crate::simulation::economy) fn charge(
    config: &EconomyConfig,
    tables: &MarketTables,
    buyer: u32,
    seller: u32,
    good: u32,
    #[comptime] market: MarketFlag,
) -> Ticks {
    let mut fee = zero();
    if comptime!(
        matches!(config.commercial_networks, CommercialNetworks::Enabled)
            && matches!(
                market,
                MarketFlag::Input(InputMarket::Grain | InputMarket::Flour | InputMarket::Other)
            )
    ) && buyer >= config.first_firm
        && active_good(config, tables, good)
        && read(config, tables, buyer, comptime!(Column::Matched)) < config.actors
        && seller == read(config, tables, buyer, comptime!(Column::Seller))
    {
        fee = read_wide(config, tables, buyer, comptime!(WideColumn::Charge));
    }
    fee
}

#[cube]
pub(in crate::simulation::economy) fn commercial_input(
    config: &EconomyConfig,
    tables: &MarketTables,
    parameters: &EconomyParameters,
    buyer: u32,
) -> bool {
    let mut active = false;
    if comptime!(
        !config.commercial_networks.is_disabled()
            && matches!(
                parameters.market,
                MarketFlag::Input(InputMarket::Grain | InputMarket::Flour | InputMarket::Other)
            )
    ) && buyer >= config.first_firm
    {
        active = active_good(config, tables, parameters.traded_good());
    }
    active
}

#[cube]
pub(in crate::simulation::economy) fn exhausted(
    config: &EconomyConfig,
    tables: &MarketTables,
    parameters: &EconomyParameters,
    buyer: u32,
    seller: u32,
) -> bool {
    let mut unavailable = false;
    if parameters.matching_round > 0 && commercial_input(config, tables, parameters, buyer) {
        unavailable = read(config, tables, buyer, comptime!(Column::FailedSeller)) == seller;
    }
    unavailable
}

#[cube]
pub(in crate::simulation::economy) fn seller_shortfall(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    buyer: u32,
    seller: u32,
    missing: Ticks,
) {
    write(
        config,
        tables,
        buyer,
        seller,
        comptime!(Column::FailedSeller),
    );
    write(config, tables, buyer, 1, comptime!(Column::Shortfall));
    write_wide(
        config,
        tables,
        buyer,
        missing,
        comptime!(WideColumn::Shortfall),
    );
}

#[cube]
pub(in crate::simulation::economy) fn filled_quantity(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    buyer: u32,
    seller: u32,
    requested: Ticks,
) -> Ticks {
    let mut filled = requested;
    let missing = unfilled_units(config, tables, buyer, seller);
    if !equal(missing, zero()) {
        filled = positive(requested, missing);
        if read(config, tables, buyer, comptime!(Column::Matched)) < config.actors {
            let fee = commission(
                read(config, tables, buyer, comptime!(Column::Ask)),
                filled,
                read(config, tables, buyer, comptime!(Column::Rate)),
            );
            write_wide(config, tables, buyer, fee, comptime!(WideColumn::Charge));
            write_wide(
                config,
                tables,
                buyer,
                filled,
                comptime!(WideColumn::Quantity),
            );
        }
    }
    filled
}

#[cube]
pub(in crate::simulation::economy) fn unfilled_units(
    config: &EconomyConfig,
    tables: &MarketTables,
    buyer: u32,
    seller: u32,
) -> Ticks {
    let mut missing = zero();
    if read(config, tables, buyer, comptime!(Column::Shortfall)) > 0
        && read(config, tables, buyer, comptime!(Column::FailedSeller)) == seller
    {
        missing = read_wide(config, tables, buyer, comptime!(WideColumn::Shortfall));
    }
    missing
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(in crate::simulation) enum SellerRecovery {
    Scheduled,
    Collect,
}

impl SellerRecovery {
    pub(in crate::simulation) fn for_market(
        networks: CommercialNetworks,
        market: crate::domain::Market,
        rounds: usize,
    ) -> Self {
        match (networks, rounds) {
            (CommercialNetworks::Enabled, 1) if applies(networks, market) => Self::Collect,
            _ => Self::Scheduled,
        }
    }

    pub(in crate::simulation) fn prepare(
        self,
        simulation: &mut Simulation,
    ) -> anyhow::Result<usize> {
        let count = match self {
            Self::Collect => pending_seller_retries(simulation)?,
            Self::Scheduled => 0,
        };
        if count > 0 {
            schedule_seller_retries(simulation, count);
        }
        Ok(count)
    }
}

fn pending_seller_retries(simulation: &mut Simulation) -> anyhow::Result<usize> {
    let config = &simulation.economy.config;
    Ok(simulation.device.read_range(
        &config.price_table,
        PriceTable::of(config).counter(Counter::SellerRetries),
        1,
    )?[0] as usize)
}

fn schedule_seller_retries(simulation: &Simulation, count: usize) {
    let config = &simulation.economy.config;
    let device = &simulation.device;
    PrepareSellerRetries::launch_tiled(
        device,
        Tiling::whole(ITEMS, config.actors as usize, device.workgroup),
        |_| PrepareSellerRetriesInputLaunch {
            config: config.launch(),
            tables: config.tables(),
            proposals: simulation.market.work.proposals.buffer_arg(),
            scratch: simulation.market.work.scratch.buffer_arg(),
            control: simulation.economy.control.buffer_arg(),
            retries: count as u32,
        },
    );
    orders::prepare_dispatch(
        &simulation.device,
        &simulation.economy.control,
        &simulation.market.searches.dispatches,
        config.actors as usize,
    );
}

#[derive(CubeType, CubeLaunch)]
struct PrepareSellerRetriesInput {
    config: EconomySettings,
    tables: MarketTables,
    proposals: Box<[u32]>,
    scratch: Box<[u32]>,
    control: Box<[u32]>,
    retries: u32,
}

#[derive(CubeType)]
struct PrepareSellerRetriesTiles {
    config: EconomyConfig,
    tables: MarketTables,
    proposals: Words,
    scratch: Words,
    control: Box<[u32]>,
    retries: u32,
}

#[cube]
impl PrepareSellerRetriesTiles {
    fn of(input: PrepareSellerRetriesInput) -> PrepareSellerRetriesTiles {
        PrepareSellerRetriesTiles {
            config: EconomyConfig::of(input.config),
            tables: input.tables,
            proposals: Words::buffer(&input.proposals),
            scratch: Words::buffer(&input.scratch),
            control: input.control,
            retries: input.retries,
        }
    }
}

struct PrepareSellerRetries;

#[cube]
impl Kernel for PrepareSellerRetries {
    type Input = PrepareSellerRetriesInput;

    fn execute(input: PrepareSellerRetriesInput, space: &Partitioning) {
        let mut input = PrepareSellerRetriesTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let source = input.tables.price_table
                    [counter(&input.config, comptime!(Counter::SellerSource))];
                let count = input.control[CONSTRUCTED_EVENTS_WORD];
                let slot = members.item;
                if slot < count {
                    let actor = input
                        .scratch
                        .get(SortedOrders::new(source, input.config.actors).buyer(slot) as u32);
                    input.proposals.set(
                        actor * comptime!(ProposalLayout::WORDS as u32)
                            + comptime!(ProposalLayout::ACTOR as u32),
                        NO_ACTOR,
                    );
                }
                if members.item == 0 {
                    input.control[orders::PREPARATION_ACTORS_WORD] = input.retries;
                }
            }
        }
    }
}

pub(in crate::simulation) fn finish(
    simulation: &Simulation,
    parameters: &EconomyParameters,
    recovery: SellerRecovery,
) {
    let device = &simulation.device;
    let lanes = match (device.capabilities.plane_width(), parameters.market) {
        (PlaneWidth::Fixed(32), MarketFlag::Input(InputMarket::Other)) => {
            pricing::SearchLanes::Plane
        }
        _ => pricing::SearchLanes::Single,
    };
    let lanes_per_order = match lanes {
        pricing::SearchLanes::Plane => pricing::SEARCH_PLANE as usize,
        pricing::SearchLanes::Single => 1,
    };
    let groups = (parameters.count as usize * lanes_per_order)
        .div_ceil(device.workgroup as usize)
        .max(1);
    CompleteOrders::launch_tiled(
        device,
        Tiling::whole(ITEMS, groups * device.workgroup as usize, device.workgroup),
        |_| CompleteOrdersInputLaunch {
            state: simulation.economy.state.buffer_arg(),
            actors: simulation.economy.actors.buffer_arg(),
            config: simulation.economy.config.launch(),
            tables: simulation.economy.config.commercial_tables(),
            proposals: simulation.market.work.proposals.buffer_arg(),
            scratch: simulation.market.work.scratch.buffer_arg(),
            control: simulation.economy.control.buffer_arg(),
            parameters: parameters.launch(),
            recovery,
            lanes,
        },
    );
    ObserveSellers::launch_tiled(
        device,
        Tiling::whole(ITEMS, parameters.count.max(1) as usize, device.workgroup).persistent(device),
        |_| ObserveSellersInputLaunch {
            config: simulation.economy.config.launch(),
            tables: simulation.economy.config.commercial_tables(),
            scratch: simulation.market.work.scratch.buffer_arg(),
            proposals: simulation.market.work.proposals.buffer_arg(),
            control: simulation.economy.control.buffer_arg(),
            parameters: parameters.launch(),
            recovery,
        },
    );
    post_commissions(simulation, parameters.scan, recovery);
}

#[derive(CubeType, CubeLaunch)]
struct CompleteOrdersInput {
    state: Box<[u32]>,
    actors: Box<[u32]>,
    config: EconomySettings,
    tables: MarketTables,
    proposals: Box<[u32]>,
    scratch: Box<[u32]>,
    control: Box<[u32]>,
    parameters: EconomyParameters,
    #[cube(comptime)]
    recovery: SellerRecovery,
    #[cube(comptime)]
    lanes: pricing::SearchLanes,
}

#[derive(CubeType)]
struct CompleteOrdersTiles {
    state: Words,
    actors: ActorTable,
    config: EconomyConfig,
    tables: MarketTables,
    proposals: Words,
    scratch: Words,
    control: Box<[u32]>,
    parameters: EconomyParameters,
    #[cube(comptime)]
    recovery: SellerRecovery,
    #[cube(comptime)]
    lanes: pricing::SearchLanes,
}

#[cube]
impl CompleteOrdersTiles {
    fn of(input: CompleteOrdersInput) -> CompleteOrdersTiles {
        CompleteOrdersTiles {
            state: Words::buffer(&input.state),
            actors: ActorTable::buffer(&input.actors),
            config: EconomyConfig::of(input.config),
            tables: input.tables,
            proposals: Words::buffer(&input.proposals),
            scratch: Words::buffer(&input.scratch),
            control: input.control,
            parameters: input.parameters,
            recovery: comptime!(input.recovery),
            lanes: comptime!(input.lanes),
        }
    }
}

struct CompleteOrders;

#[cube]
impl Kernel for CompleteOrders {
    type Input = CompleteOrdersInput;

    fn execute(input: CompleteOrdersInput, space: &Partitioning) {
        let mut input = CompleteOrdersTiles::of(input);
        let tables = &mut input.tables;
        input.parameters.refresh(&mut input.config);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                if comptime!(input.recovery == SellerRecovery::Collect) && members.item == 0 {
                    tables.price_table[counter(&input.config, comptime!(Counter::SellerSource))] =
                        input.parameters.sort_source;
                }
                let width = comptime!(match input.lanes {
                    pricing::SearchLanes::Single => 1u32,
                    pricing::SearchLanes::Plane => pricing::SEARCH_PLANE,
                });
                let mut lead = true;
                if comptime!(input.lanes == pricing::SearchLanes::Plane) {
                    lead = UNIT_POS_PLANE == 0;
                }
                let slot = members.item / width;
                let count = input.control[CONSTRUCTED_EVENTS_WORD];
                let mut clear = KernelFaults::load(&input.control).is_empty();
                if comptime!(input.lanes == pricing::SearchLanes::Plane) {
                    clear = plane_all(clear);
                }
                if slot < count && clear {
                    let buyer = input
                        .scratch
                        .get(SortedOrders::of(&input.parameters).buyer(slot) as u32);
                    if buyer >= input.config.first_firm && buyer < input.config.actors {
                        let status = KernelEventStatus::load(
                            &input.scratch,
                            scratch_slot(ScratchRegion::Statuses, input.parameters.count, buyer),
                        );
                        let at = buyer * comptime!(ProposalLayout::WORDS as u32);
                        let seller = input
                            .proposals
                            .get(at + comptime!(ProposalLayout::ACTOR as u32));
                        if lead
                            && read(&input.config, tables, buyer, comptime!(Column::Shortfall)) != 0
                        {
                            let failed = read(
                                &input.config,
                                tables,
                                buyer,
                                comptime!(Column::FailedSeller),
                            );
                            relationships::missed(
                                &input.config,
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
                            let actor_table = input.actors.clone();
                            let terms = household_production::TradeFields::new(
                                &actor_table,
                                &input.config,
                                seller,
                                good,
                            );
                            let mut ledger = Ledger::new(&input.state, &input.config);
                            let ask = ledger.number_at(terms.price, seller);
                            let value = times(amount, ask).value;
                            Relationship::record(
                                &input.config,
                                tables,
                                buyer,
                                seller,
                                relationships::code(good, comptime!(Connection::Supplier)),
                                input.parameters.day,
                                amount,
                                value,
                                comptime!(input.lanes),
                            );
                            let broker =
                                read(&input.config, tables, buyer, comptime!(Column::Matched));
                            let mut repeat = false;
                            if broker < input.config.actors {
                                repeat = relationships::record_broker(
                                    &input.config,
                                    tables,
                                    buyer,
                                    broker,
                                    good,
                                    input.parameters.day,
                                    amount,
                                    value,
                                    comptime!(input.lanes),
                                );
                            }
                            if comptime!(
                                input.config.commercial_networks == CommercialNetworks::Enabled
                            ) && broker < input.config.actors
                                && lead
                            {
                                write(
                                    &input.config,
                                    tables,
                                    buyer,
                                    select(
                                        repeat,
                                        code_word::<BrokerSettlement>(BrokerSettlement::Repeat),
                                        code_word::<BrokerSettlement>(BrokerSettlement::New),
                                    ),
                                    comptime!(Column::Settlement),
                                );
                                write_wide(
                                    &input.config,
                                    tables,
                                    buyer,
                                    value,
                                    comptime!(WideColumn::SettledValue),
                                );
                                let net = read_wide(
                                    &input.config,
                                    tables,
                                    buyer,
                                    comptime!(WideColumn::Charge),
                                );
                                let fee = unit_fee(net, amount);
                                if fee > 0 {
                                    for slot in 0..INPUT_SLOTS {
                                        if ledger.number_at(input_good_field(slot), buyer) == good {
                                            ledger.increase_at(
                                                &mut input.control,
                                                input_cost_field(slot),
                                                buyer,
                                                ticks(fee, 0),
                                            );
                                        }
                                    }
                                    if pricing::merchant(&ledger, buyer) {
                                        let field = pricing::cost_field(
                                            &input.config,
                                            input.actors.clone().kind(buyer).bits(),
                                            good,
                                        );
                                        ledger.increase_at(
                                            &mut input.control,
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
}

const OBSERVE_RUN: u32 = 8;

#[derive(CubeType, CubeLaunch)]
struct ObserveSellersInput {
    config: EconomySettings,
    tables: MarketTables,
    scratch: Box<[u32]>,
    proposals: Box<[u32]>,
    control: Box<[u32]>,
    parameters: EconomyParameters,
    #[cube(comptime)]
    recovery: SellerRecovery,
}

#[derive(CubeType)]
struct ObserveSellersTiles {
    config: EconomyConfig,
    tables: MarketTables,
    scratch: Words,
    proposals: Words,
    control: Box<[u32]>,
    parameters: EconomyParameters,
    #[cube(comptime)]
    recovery: SellerRecovery,
}

#[cube]
impl ObserveSellersTiles {
    fn of(input: ObserveSellersInput) -> ObserveSellersTiles {
        ObserveSellersTiles {
            config: EconomyConfig::of(input.config),
            tables: input.tables,
            scratch: Words::buffer(&input.scratch),
            proposals: Words::buffer(&input.proposals),
            control: input.control,
            parameters: input.parameters,
            recovery: comptime!(input.recovery),
        }
    }
}

#[cube]
fn seller_retry(input: &ObserveSellersTiles, slot: u32) -> u32 {
    let config = &input.config;
    let tables = &input.tables;
    let mut retry = no_actor();
    if slot < input.control[CONSTRUCTED_EVENTS_WORD] {
        let buyer = input
            .scratch
            .get(SortedOrders::of(&input.parameters).buyer(slot) as u32);
        if buyer >= config.first_firm && buyer < config.actors {
            retry = select(
                read(config, tables, buyer, comptime!(Column::Shortfall)) != 0,
                buyer,
                NO_ACTOR,
            );
        }
    }
    retry
}

struct ObserveSellers;

#[cube]
impl Kernel for ObserveSellers {
    type Input = ObserveSellersInput;

    fn execute(input: ObserveSellersInput, space: &Partitioning) {
        let mut input = ObserveSellersTiles::of(input);
        input.parameters.refresh(&mut input.config);
        let work = comptime!(space.levels()[0].dimensions()[0]);
        let width = comptime!(space.levels()[0].tile(work).unwrap_or(1) as u32);
        let chunks = ceildiv(input.control[CONSTRUCTED_EVENTS_WORD], width);
        for group in active_walk(space, chunks) {
            for unit in &group {
                let members = Members::of(space, &unit);
                observe_sellers(&mut input, &members);
                if comptime!(input.recovery == SellerRecovery::Collect) {
                    let retry = seller_retry(&input, members.item);
                    append_block(
                        &input.config,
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
}

#[derive(CubeType)]
struct OrderFlow {
    seller: u32,
    requested: u64,
    shipped: u64,
}

#[cube]
fn order_seller(input: &mut ObserveSellersTiles, slot: u32) -> u32 {
    let mut seller = no_actor();
    if slot < input.control[CONSTRUCTED_EVENTS_WORD] {
        let buyer = input
            .scratch
            .get(SortedOrders::of(&input.parameters).buyer(slot) as u32);
        seller = input.proposals.get(
            buyer * comptime!(ProposalLayout::WORDS as u32)
                + comptime!(ProposalLayout::ACTOR as u32),
        );
    }
    seller
}

#[cube]
fn order_flow(input: &mut ObserveSellersTiles, slot: u32) -> OrderFlow {
    let config = &input.config;
    let tables = &input.tables;
    let mut flow = OrderFlow {
        seller: no_actor(),
        requested: 0,
        shipped: 0,
    };
    if slot < input.control[CONSTRUCTED_EVENTS_WORD] {
        let buyer = input
            .scratch
            .get(SortedOrders::of(&input.parameters).buyer(slot) as u32);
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
            let requested = plus(shipped, unfilled_units(config, tables, buyer, flow.seller))
                .record(&mut input.control);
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

    fn post(&self, input: &mut ObserveSellersTiles, seller: u32) {
        congestion::observe(
            &input.config,
            &mut input.tables,
            seller,
            input.parameters.traded_good(),
            input.parameters.day,
            &self.requested,
            &self.shipped,
            &mut input.control,
        );
    }
}

#[cube]
fn observe_sellers(input: &mut ObserveSellersTiles, members: &Members) {
    let count = input.control[CONSTRUCTED_EVENTS_WORD];
    let width = members.width;
    let start = members.group * width;
    if start < count {
        let mut sellers = Shared::<[u32]>::new_slice(comptime!(MAX_WORKGROUP_SIZE as usize));
        let mut requested = Shared::<[u64]>::new_slice(comptime!(MAX_WORKGROUP_SIZE as usize));
        let mut shipped = Shared::<[u64]>::new_slice(comptime!(MAX_WORKGROUP_SIZE as usize));
        let lane = members.unit;
        let flow = order_flow(input, start + lane);
        sellers[lane as usize] = flow.seller;
        requested[lane as usize] = flow.requested;
        shipped[lane as usize] = flow.shipped;
        sync_cube();
        let before = select(start > 0, order_seller(input, max(start, 1) - 1), NO_ACTOR);
        let after = order_seller(input, start + width);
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
                run.post(input, flow.seller);
            }
        }
        if continues {
            let mut next = start + width;
            let mut going = true;
            while going {
                #[unroll]
                for run in 0..OBSERVE_RUN {
                    let slot = next + run * width + lane;
                    let flow = order_flow(input, slot);
                    if slot < count && flow.seller == tail {
                        carry.add(flow.requested, flow.shipped);
                    }
                }
                next += width * comptime!(OBSERVE_RUN);
                going = next < count && order_seller(input, next) == tail;
            }
            let total = carry.total(members);
            if lane == 0 {
                total.post(input, tail);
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
        let at = slot as usize;
        let sale = Code::<BrokerSettlement>::load(read(
            config,
            tables,
            entry,
            comptime!(Column::Settlement),
        ));
        let settled = !sale.is(BrokerSettlement::Pending);
        let net = read_wide(config, tables, entry, comptime!(WideColumn::Charge));
        let shares = ReferralShares::of(config, tables, entry, net);
        let matched = select(
            settled,
            read(config, tables, entry, comptime!(Column::Matched)),
            NO_ACTOR,
        );
        let first = select(settled, shares.parents.first, NO_ACTOR);
        let second = select(settled, shares.parents.second, NO_ACTOR);
        let third = select(settled, shares.parents.third, NO_ACTOR);
        self.matched[at] = matched;
        self.units[at] =
            read_wide(config, tables, entry, comptime!(WideColumn::Quantity)).extract(LOW_WORD);
        self.repeat[at] = u32::cast_from(sale.is(BrokerSettlement::Repeat));
        self.first[at] = first;
        self.second[at] = second;
        self.third[at] = third;
        self.income[at] = native(shares.income);
        self.value[at] = native(read_wide(
            config,
            tables,
            entry,
            comptime!(WideColumn::SettledValue),
        ));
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
            ColumnsMut::<SearchColumn>::new(&mut self.searches, config.actors).set(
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
struct PostCommissionsInput {
    state: Box<[u32]>,
    config: EconomySettings,
    tables: MarketTables,
    control: Box<[u32]>,
    searches: Box<[u32]>,
    #[cube(comptime)]
    recovery: SellerRecovery,
    #[cube(comptime)]
    scan: parallel::ScanMode,
}

#[derive(CubeType)]
struct PostCommissionsTiles {
    state: Words,
    config: EconomyConfig,
    tables: MarketTables,
    control: Box<[u32]>,
    searches: Words,
    #[cube(comptime)]
    recovery: SellerRecovery,
    #[cube(comptime)]
    scan: parallel::ScanMode,
}

#[cube]
impl PostCommissionsTiles {
    fn of(input: PostCommissionsInput) -> PostCommissionsTiles {
        PostCommissionsTiles {
            state: Words::buffer(&input.state),
            config: EconomyConfig::of(input.config),
            tables: input.tables,
            control: input.control,
            searches: Words::buffer(&input.searches),
            recovery: comptime!(input.recovery),
            scan: comptime!(input.scan),
        }
    }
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
                comptime!(crate::domain::commerce::TURNOVER),
            )),
            referrals: sales.referrals.onto(load_tick_pair(
                history,
                row,
                comptime!(crate::domain::commerce::REFERRAL_EXPENSE),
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
            comptime!(crate::domain::commerce::TURNOVER),
            self.turnover.value,
        );
        store_tick_pair(
            history,
            row,
            comptime!(crate::domain::commerce::REFERRAL_EXPENSE),
            self.referrals.value,
        );
        history[row + 3] = history[row + 3] + sales.repeat;
    }
}

struct PostCommissions;

#[cube]
impl Kernel for PostCommissions {
    type Input = PostCommissionsInput;

    fn execute(input: PostCommissionsInput, space: &Partitioning) {
        let mut input = PostCommissionsTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                if comptime!(input.recovery == SellerRecovery::Collect) && members.group == 0 {
                    let mut retries = SellerRetryBatch::new(input.searches.clone());
                    let pending = BlockList::open(
                        &input.config,
                        &input.tables,
                        comptime!(BrokerList::SellerRetries),
                    );
                    visit_blocks::<SellerRetryBatch>(
                        &input.config,
                        &mut input.tables,
                        &pending,
                        &mut retries,
                        comptime!(LIST_BATCH),
                        comptime!(input.scan),
                        &members,
                    );
                    if members.unit == 0 {
                        input.tables.price_table
                            [counter(&input.config, comptime!(Counter::SellerRetries))] =
                            retries.position;
                    }
                }
                let broker = lane_broker(&input.config, &input.tables, members.item);
                let mut batch = SalesBatch::new(
                    broker,
                    members.group * members.width,
                    members.group * members.width + members.width,
                    comptime!(input.scan),
                );
                let published = BlockList::open(
                    &input.config,
                    &input.tables,
                    comptime!(BrokerList::Published),
                );
                visit_blocks::<SalesBatch>(
                    &input.config,
                    &mut input.tables,
                    &published,
                    &mut batch,
                    comptime!(SALES_BATCH),
                    comptime!(input.scan),
                    &members,
                );
                if broker < input.config.actors {
                    post_sales(&mut input, broker, &batch.sales);
                }
            }
        }
    }
}

#[cube]
fn post_sales(input: &mut PostCommissionsTiles, broker: u32, sales: &BrokerSales) {
    let config = &input.config;
    let tables = &mut input.tables;
    let row = broker_row(config, tables, broker);
    tables.commercial_mut().brokers[row + comptime!(BrokerField::Customers as usize)] =
        sales.customers;
    tables.commercial_mut().brokers[row + comptime!(BrokerField::SettledUnits as usize)] =
        sales.units;
    let history = CommissionHistory::of(config, tables, broker, sales);
    history.faults(sales).record(&mut input.control);
    if KernelFaults::load(&input.control).is_empty() {
        history.store(config, tables, broker, sales);
        let fee = sales.credit.ticks();
        let mut ledger = Ledger::new(&input.state, config);
        let settled = sales.customers;
        let prior = broker_value(
            config,
            tables,
            broker,
            comptime!(BrokerField::SettledBefore),
        );
        let orders = broker_value(
            config,
            tables,
            broker,
            comptime!(BrokerField::ReservedOrders),
        );
        if orders > settled {
            let labor = BrokerLabor::load(config, tables, broker);
            let refund = labor.administration(prior, orders) - labor.administration(prior, settled);
            ledger.increase(
                &mut input.control,
                Field::RetailOpen,
                broker,
                ticks(refund as u32, 0),
            );
        }
        relationships::count_customers(config, tables, broker, settled);
        let released =
            broker_value(config, tables, broker, comptime!(BrokerField::Reserved)) - sales.units;
        if released > 0 {
            let field = relationships::field(config, comptime!(CommercialAccount::BrokerageUnits));
            let reserved = ledger.value_at(field, broker);
            ledger.set_at(field, broker, minus(reserved, ticks(released, 0)));
        }
        if !equal(fee, zero()) {
            ledger.increase(&mut input.control, Field::Cash, broker, fee);
            ledger.increase(&mut input.control, Field::BusinessRevenue, broker, fee);
            ledger.increase_at(
                &mut input.control,
                relationships::field(config, comptime!(CommercialAccount::Commission)),
                broker,
                fee,
            );
        }
    }
}

pub(super) fn post_commissions(
    simulation: &Simulation,
    scan: parallel::ScanMode,
    recovery: SellerRecovery,
) {
    let device = &simulation.device;
    let config = &simulation.economy.config;
    let brokers = config.broker_directory.actors.len();
    let lanes = match recovery {
        SellerRecovery::Collect => brokers.max(1),
        SellerRecovery::Scheduled => brokers,
    };
    if lanes > 0 && config.commercial_networks == CommercialNetworks::Enabled {
        PostCommissions::launch_tiled(
            device,
            Tiling::whole(ITEMS, lanes, MAX_WORKGROUP_SIZE),
            |_| PostCommissionsInputLaunch {
                state: simulation.economy.state.buffer_arg(),
                config: config.launch(),
                tables: config.commercial_tables(),
                control: simulation.economy.control.buffer_arg(),
                searches: simulation.market.searches.requests.buffer_arg(),
                recovery,
                scan,
            },
        );
    }
}

pub(in crate::simulation) fn begin_day(simulation: &Simulation) {
    if matches!(
        simulation.economy.config.commercial_networks,
        CommercialNetworks::Enabled
    ) {
        let device = &simulation.device;
        ClearAccounts::launch_tiled(
            device,
            Tiling::whole(
                ITEMS,
                simulation.economy.config.broker_directory.actors.len(),
                device.workgroup,
            ),
            |_| ClearAccountsInputLaunch {
                state: simulation.economy.state.buffer_arg(),
                config: simulation.economy.config.launch(),
                tables: simulation.economy.config.commercial_tables(),
            },
        );
    }
}

#[derive(CubeType, CubeLaunch)]
struct ClearAccountsInput {
    state: Box<[u32]>,
    config: EconomySettings,
    tables: MarketTables,
}

#[derive(CubeType)]
struct ClearAccountsTiles {
    state: Words,
    config: EconomyConfig,
    tables: MarketTables,
}

#[cube]
impl ClearAccountsTiles {
    fn of(input: ClearAccountsInput) -> ClearAccountsTiles {
        ClearAccountsTiles {
            state: Words::buffer(&input.state),
            config: EconomyConfig::of(input.config),
            tables: input.tables,
        }
    }
}

struct ClearAccounts;

#[cube]
impl Kernel for ClearAccounts {
    type Input = ClearAccountsInput;

    fn execute(input: ClearAccountsInput, space: &Partitioning) {
        let mut input = ClearAccountsTiles::of(input);
        let tables = &mut input.tables;
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let slot = members.item;
                if slot < input.config.brokers {
                    let actor = broker_at(&input.config, tables, slot);
                    let mut ledger = Ledger::new(&input.state, &input.config);
                    let units = relationships::field(
                        &input.config,
                        comptime!(CommercialAccount::BrokerageUnits),
                    );
                    let revenue = relationships::field(
                        &input.config,
                        comptime!(CommercialAccount::Commission),
                    );
                    let used = ledger.value_at(units, actor);
                    let open = max(native(ledger.value(Field::RetailOpen, actor)), 1);
                    let used_units = min(native(used), open);
                    let pressure = if used_units <= u64::MAX / (PRESSURE_SCALE as u64) {
                        u32::cast_from(used_units * (PRESSURE_SCALE as u64) / open)
                    } else {
                        u32::cast_from(used_units / (open / (PRESSURE_SCALE as u64)))
                    };
                    relationships::adjust_rate(
                        tables,
                        &ledger,
                        actor,
                        min(pressure, PRESSURE_SCALE),
                        used,
                    );
                    ledger.set_at(units, actor, zero());
                    ledger.set_at(revenue, actor, zero());
                }
            }
        }
    }
}
