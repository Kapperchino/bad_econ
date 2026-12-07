use super::*;
use crate::domain::codes::word_codes;
use crate::simulation::{
    Device,
    economy::buffers::DeviceEconomy,
    parallel,
    system::{Partitioning, System, Tiling, active_walk},
};
use burn_wgpu::CubeTensor;

const SMALL_BATCH: u32 = 32;

pub(in crate::simulation) fn discovery_dispatch(
    device: &Device,
    config: &Configuration,
    dispatches: &CubeTensor,
    buyers: SearchBuyers,
    width: u32,
) -> Tiling {
    PrepareDiscovery::launch_tiled(device, Tiling::whole(ITEMS, 1, 1), |_| {
        PrepareDiscoveryInputLaunch {
            config: config.launch(),
            tables: config.commercial_tables(),
            dispatches: dispatches.buffer_arg(),
            buyers,
        }
    });
    Tiling::whole(
        ITEMS,
        ((config.actors - config.first_firm) as usize) * width as usize,
        width,
    )
    .indirect(dispatches, orders::DISCOVERY_DISPATCH)
}

pub(in crate::simulation) fn allocate_grouped(
    gpu: DeviceEconomy<'_>,
    parameters: &EconomyParameters,
    buyers: SearchBuyers,
) {
    let device = gpu.device;
    let brokers = gpu.config.broker_directory.len();
    CompactRequests::launch_tiled(
        device,
        Tiling::whole(ITEMS, brokers + 1, MAX_WORKGROUP_SIZE),
        |_| CompactRequestsInputLaunch {
            config: gpu.config.launch(),
            tables: gpu.config.commercial_tables(),
            buyers,
            scan: parameters.scan,
        },
    );
    AllocateGroups::launch_tiled(
        device,
        Tiling::whole(
            ITEMS,
            (gpu.config.actors - gpu.config.first_firm).max(1) as usize * device.workgroup as usize,
            device.workgroup,
        )
        .persistent(device),
        |_| AllocateGroupsInputLaunch {
            config: gpu.config.launch(),
            tables: gpu.config.commercial_tables(),
            parameters: parameters.launch(),
            buyers,
        },
    );
}

#[derive(CubeType, CubeLaunch)]
struct PrepareDiscoveryInput {
    config: EconomySettings,
    tables: MarketTables,
    dispatches: Box<[u32]>,
    #[cube(comptime)]
    buyers: SearchBuyers,
}

#[derive(CubeType)]
struct PrepareDiscoveryTiles {
    config: EconomyConfig,
    tables: MarketTables,
    dispatches: Words,
    #[cube(comptime)]
    buyers: SearchBuyers,
}

#[cube]
impl PrepareDiscoveryTiles {
    fn of(input: PrepareDiscoveryInput) -> PrepareDiscoveryTiles {
        PrepareDiscoveryTiles {
            config: EconomyConfig::of(input.config),
            tables: input.tables,
            dispatches: Words::buffer(&input.dispatches),
            buyers: comptime!(input.buyers),
        }
    }
}

struct PrepareDiscovery;

#[cube]
impl Kernel for PrepareDiscovery {
    type Input = PrepareDiscoveryInput;

    fn execute(input: PrepareDiscoveryInput, space: &Partitioning) {
        let mut input = PrepareDiscoveryTiles::of(input);
        let tables = &input.tables;
        for group in space {
            for _unit in &group {
                let count = match comptime!(input.buyers) {
                    SearchBuyers::BrokerRetries => retries(&input.config, tables),
                    SearchBuyers::Prepared => discoveries(&input.config, tables),
                };
                orders::store_dispatch(&mut input.dispatches, orders::DISCOVERY_DISPATCH, count);
            }
        }
    }
}

#[cube]
fn request_priority(parameters: &EconomyParameters, buyer: u32) -> u32 {
    (buyer + parameters.count - parameters.settlement_rotation) % parameters.count
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct RequestQueue {
    count: Counter,
    size: BrokerField,
}

impl RequestQueue {
    const fn of(buyers: SearchBuyers) -> Self {
        match buyers {
            SearchBuyers::Prepared => Self {
                count: Counter::InitialOrders,
                size: BrokerField::InitialRequests,
            },
            SearchBuyers::BrokerRetries => Self {
                count: Counter::Retries,
                size: BrokerField::RequestCount,
            },
        }
    }
}

#[cube]
fn requested_broker(config: &EconomyConfig, tables: &MarketTables, buyer: u32) -> u32 {
    let mut broker = no_actor();
    if buyer >= config.first_firm && buyer < config.actors {
        broker = FirmCells::of(config, buyer).get(tables, comptime!(Column::Matched));
    }
    select(broker < config.actors, broker, NO_ACTOR)
}

const STASH: u32 = 1536;

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pass {
    Count = 0,
    Place = 1,
}
}

#[cube]
fn request_key(config: &EconomyConfig, tables: &MarketTables, broker: u32) -> u32 {
    let mut key = no_actor();
    if broker != NO_ACTOR {
        key = broker_index(config, tables, broker);
    }
    key
}

#[derive(CubeType)]
struct RequestCounts {
    buyers: Shared<[u32]>,
    keys: Shared<[u32]>,
    present: Shared<[u32]>,
    stash_buyers: Shared<[u32]>,
    stash_keys: Shared<[u32]>,
    stash_ranks: Shared<[u32]>,
    starts: Shared<[u32]>,
    slot: u32,
    brokers: u32,
    rank: u32,
    below: u32,
    start: u32,
    listed: u32,
    pass: u32,
    #[cube(comptime)]
    scan: parallel::ScanMode,
}

#[cube]
impl RequestCounts {
    fn new(slot: u32, brokers: u32, #[comptime] scan: parallel::ScanMode) -> Self {
        RequestCounts {
            buyers: Shared::<[u32]>::new_slice(comptime!(LIST_BATCH as usize)),
            keys: Shared::<[u32]>::new_slice(comptime!(LIST_BATCH as usize)),
            present: Shared::<[u32]>::new_slice(comptime!(LIST_BATCH as usize)),
            stash_buyers: Shared::<[u32]>::new_slice(comptime!(STASH as usize)),
            stash_keys: Shared::<[u32]>::new_slice(comptime!(STASH as usize)),
            stash_ranks: Shared::<[u32]>::new_slice(comptime!(STASH as usize)),
            starts: Shared::<[u32]>::new_slice(comptime!(MAX_WORKGROUP_SIZE as usize)),
            slot,
            brokers,
            rank: 0,
            below: 0,
            start: 0,
            listed: 0,
            pass: code_word::<Pass>(Pass::Count),
            scan,
        }
    }

    fn tally(&mut self, config: &EconomyConfig, tables: &mut MarketTables, first: u32, end: u32) {
        let groups = PriceTable::new(config).request_groups();
        let placing = Code::<Pass>::load(self.pass).is(Pass::Place);
        for index in first..end {
            let key = self.stash_keys[index as usize];
            let own = key == self.slot && self.slot < self.brokers;
            if own && placing {
                let at = (self.start + self.rank) as usize;
                tables.price_table[groups.grouped + at] = self.stash_buyers[index as usize];
                tables.price_table[groups.keys + at] = key;
            }
            if own {
                self.stash_ranks[index as usize] = self.rank;
            }
            self.rank += u32::cast_from(own);
            self.below += u32::cast_from(key < self.slot && key < self.brokers);
        }
    }

    fn place(
        &mut self,
        config: &EconomyConfig,
        tables: &mut MarketTables,
        queue: usize,
        count: u32,
        members: &Members,
    ) {
        self.pass = code_word::<Pass>(Pass::Place);
        self.start = self.below;
        self.rank = 0;
        if self.listed <= comptime!(STASH) {
            let groups = PriceTable::new(config).request_groups();
            let first = members.group * members.width;
            self.starts[members.unit as usize] = self.start;
            sync_cube();
            let mut index = members.unit;
            while index < self.listed {
                let key = self.stash_keys[index as usize];
                if key >= first && key < first + members.width && key < self.brokers {
                    let at = (self.starts[(key - first) as usize]
                        + self.stash_ranks[index as usize]) as usize;
                    tables.price_table[groups.grouped + at] = self.stash_buyers[index as usize];
                    tables.price_table[groups.keys + at] = key;
                }
                index += members.width;
            }
        } else {
            self.listed = 0;
            visit_queue::<RequestCounts>(
                config,
                tables,
                queue,
                count,
                self,
                comptime!(LIST_BATCH),
                members,
            );
        }
    }
}

#[cube]
impl BatchVisitor for RequestCounts {
    fn load(&mut self, config: &EconomyConfig, tables: &MarketTables, slot: u32, entry: u32) {
        let broker = requested_broker(config, tables, entry);
        self.buyers[slot as usize] = entry;
        self.keys[slot as usize] = request_key(config, tables, broker);
        self.present[slot as usize] = u32::cast_from(broker != NO_ACTOR);
    }

    fn consume(
        &mut self,
        config: &EconomyConfig,
        tables: &mut MarketTables,
        count: u32,
        members: &Members,
    ) {
        let prefix = batch_prefix(
            &self.present,
            count,
            comptime!(LIST_BATCH),
            comptime!(self.scan),
            members,
        );
        let base = select(
            self.listed + prefix.total <= comptime!(STASH),
            self.listed,
            0u32,
        );
        let mut at = base + prefix.base;
        for offset in 0..prefix.span {
            let slot = min(
                members.unit * prefix.span + offset,
                comptime!(LIST_BATCH) - 1,
            );
            if members.unit * prefix.span + offset < count && self.present[slot as usize] == 1 {
                self.stash_keys[at as usize] = self.keys[slot as usize];
                self.stash_buyers[at as usize] = self.buyers[slot as usize];
                at += 1;
            }
        }
        sync_cube();
        self.tally(config, tables, base, base + prefix.total);
        if members.group == 0 && Code::<Pass>::load(self.pass).is(Pass::Count) {
            let entries = PriceTable::new(config).request_entries();
            let mut index = members.unit;
            while index < prefix.total {
                tables.price_table[entries + (self.listed + index) as usize] =
                    self.stash_buyers[(base + index) as usize];
                index += members.width;
            }
        }
        self.listed += prefix.total;
    }
}

#[derive(CubeType, CubeLaunch)]
struct CompactRequestsInput {
    config: EconomySettings,
    tables: MarketTables,
    #[cube(comptime)]
    buyers: SearchBuyers,
    #[cube(comptime)]
    scan: parallel::ScanMode,
}

#[derive(CubeType)]
struct CompactRequestsTiles {
    config: EconomyConfig,
    tables: MarketTables,
    #[cube(comptime)]
    buyers: SearchBuyers,
    #[cube(comptime)]
    scan: parallel::ScanMode,
}

#[cube]
impl CompactRequestsTiles {
    fn of(input: CompactRequestsInput) -> CompactRequestsTiles {
        CompactRequestsTiles {
            config: EconomyConfig::of(input.config),
            tables: input.tables,
            buyers: comptime!(input.buyers),
            scan: comptime!(input.scan),
        }
    }
}

struct CompactRequests;

#[cube]
impl Kernel for CompactRequests {
    type Input = CompactRequestsInput;

    fn execute(input: CompactRequestsInput, space: &Partitioning) {
        let mut input = CompactRequestsTiles::of(input);
        let config = &input.config;
        let tables = &mut input.tables;
        let table = PriceTable::new(config);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let slot = members.item;
                let count = tables.price_table
                    [counter(config, comptime!(RequestQueue::of(input.buyers).count))];
                let mut requests = RequestCounts::new(slot, config.brokers, comptime!(input.scan));
                visit_queue::<RequestCounts>(
                    config,
                    tables,
                    queue(config),
                    count,
                    &mut requests,
                    comptime!(LIST_BATCH),
                    &members,
                );
                if slot <= config.brokers {
                    tables.price_table[table.request_groups().starts + slot as usize] =
                        requests.below;
                }
                if slot < config.brokers {
                    tables.commercial_mut().brokers[BrokerTable::new(config).row(slot)
                        + comptime!(RequestQueue::of(input.buyers).size as usize)] = requests.rank;
                }
                if members.item == 0 {
                    tables.price_table[table.requests()] = requests.listed;
                    if comptime!(input.buyers == SearchBuyers::BrokerRetries) {
                        tables.price_table[counter(config, comptime!(Counter::RetryRequests))] =
                            requests.listed;
                    }
                }
                requests.place(config, tables, queue(config), count, &members);
            }
        }
    }
}

#[derive(CubeType)]
struct RequestedWork {
    units: Ticks,
    fee: Ticks,
}

#[cube]
impl RequestedWork {
    fn of(config: &EconomyConfig, tables: &MarketTables, buyer: u32, broker: u32) -> Self {
        let cells = FirmCells::of(config, buyer);
        let units = cells.get_wide(tables, comptime!(WideColumn::Quantity));
        let gross = commission(
            cells.get(tables, comptime!(Column::Ask)),
            units,
            relationships::commission_rate(config, tables, broker),
        );
        let fee = select(
            cells.get(tables, comptime!(Column::Parent)) < config.actors,
            net_of_referral(gross),
            gross,
        );
        RequestedWork {
            units,
            fee: congestion::expected(fee, cells.get(tables, comptime!(Column::Risk))),
        }
    }
}

#[derive(CubeType)]
struct BrokerGrant {
    broker: Broker,
    segment: Segment,
    labor: BrokerLabor,
}

#[derive(CubeType)]
pub(super) struct RequestTotals {
    pub(super) units: Wide,
    pub(super) fees: Wide,
}

#[cube]
impl RequestTotals {
    pub(super) fn none() -> Self {
        RequestTotals {
            units: Wide::zero(),
            fees: Wide::zero(),
        }
    }

    pub(super) fn add(
        &mut self,
        config: &EconomyConfig,
        tables: &MarketTables,
        buyer: u32,
        broker: u32,
    ) {
        let work = RequestedWork::of(config, tables, buyer, broker);
        self.units.add(native(work.units));
        self.fees.add(native(work.fee));
    }

    pub(super) fn load(tables: &MarketTables, broker: &Broker) -> Self {
        let overflow = broker.get(tables, comptime!(BrokerField::RequestedOverflow));
        let brokers = &tables.commercial().brokers;
        RequestTotals {
            units: Wide {
                value: native(load_tick_pair(
                    brokers,
                    broker.row,
                    comptime!(BrokerField::RequestedUnitsLow as usize),
                )),
                overflow,
            },
            fees: Wide {
                value: native(load_tick_pair(
                    brokers,
                    broker.row,
                    comptime!(BrokerField::RequestedFeesLow as usize),
                )),
                overflow,
            },
        }
    }

    fn store(&self, tables: &mut MarketTables, broker: &Broker, members: &Members) {
        let units = self.units.total(members);
        let fees = self.fees.total(members);
        if members.unit == 0 {
            let row = broker.row;
            let brokers = &mut tables.commercial_mut().brokers;
            store_tick_pair(
                brokers,
                row,
                comptime!(BrokerField::RequestedUnitsLow as usize),
                units.ticks(),
            );
            store_tick_pair(
                brokers,
                row,
                comptime!(BrokerField::RequestedFeesLow as usize),
                fees.ticks(),
            );
            brokers[row + comptime!(BrokerField::RequestedOverflow as usize)] =
                units.overflow | fees.overflow;
        }
    }
}

#[cube]
fn allocate_tile(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    parameters: &EconomyParameters,
    grant: &BrokerGrant,
    totals: &mut RequestTotals,
    members: &Members,
) {
    let segment = &grant.segment;
    let labor = &grant.labor;
    let broker = grant.broker.actor;
    let requests = PriceTable::new(config).request_groups();
    let mut priorities = Shared::<[u32]>::new_slice(comptime!(SMALL_BATCH as usize));
    let mut amounts = Shared::<[u32]>::new_slice(comptime!(SMALL_BATCH as usize));
    let count = segment.end - segment.start;
    let mut buyer = 0u32;
    let mut priority = 0u32;
    let mut wanted = 0u32;
    if members.unit < count {
        buyer = requests.item(tables, segment.start + members.unit);
        priority = request_priority(parameters, buyer);
        wanted = FirmCells::of(config, buyer).get(tables, comptime!(Column::RequestQuantity));
        priorities[members.unit as usize] = priority;
        amounts[members.unit as usize] = wanted;
    }
    sync_cube();
    if members.unit < count {
        let mut before = 0u64;
        let mut preceding = 0u32;
        for index in 0..count {
            if priorities[index as usize] < priority {
                before += u64::cast_from(amounts[index as usize]);
                preceding += 1;
            }
        }
        totals.add(config, tables, buyer, broker);
        apply(
            config,
            tables,
            buyer,
            broker,
            labor.grant(before, preceding, wanted),
        );
    }
    sync_cube();
}

#[cube]
fn allocate_list(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    parameters: &EconomyParameters,
    grant: &BrokerGrant,
    totals: &mut RequestTotals,
    members: &Members,
) {
    let segment = &grant.segment;
    let labor = &grant.labor;
    let broker = grant.broker.actor;
    let requests = PriceTable::new(config).request_groups();
    let mut low = 0u32;
    let mut high = parameters.count;
    let mut before = 0u64;
    let mut preceding = 0u32;
    while low < high {
        let pivot = low + (high - low) / 2;
        let mut units = 0u64;
        let mut orders = 0u32;
        let mut index = segment.start + members.unit;
        while index < segment.end {
            let buyer = requests.item(tables, index);
            let selected = request_priority(parameters, buyer) <= pivot;
            units += select(
                selected,
                u64::cast_from(
                    FirmCells::of(config, buyer).get(tables, comptime!(Column::RequestQuantity)),
                ),
                0u64,
            );
            orders += u32::cast_from(selected);
            index += members.width;
        }
        let total = parallel::reduce::<u64>(units, comptime!(Reduction::Sum), members);
        let number = parallel::reduce::<u32>(orders, comptime!(Reduction::Sum), members);
        let overhead = labor.administration(labor.prior_orders, number);
        let fits = total <= u64::cast_from(labor.capacity)
            && overhead
                <= u64::cast_from(labor.capacity) - min(total, u64::cast_from(labor.capacity));
        low = select(fits, pivot + 1, low);
        high = select(fits, high, pivot);
        preceding = select(fits, number, preceding);
        before = select(fits, total, before);
        sync_cube();
    }
    let mut index = segment.start + members.unit;
    while index < segment.end {
        let buyer = requests.item(tables, index);
        let priority = request_priority(parameters, buyer);
        let wanted = FirmCells::of(config, buyer).get(tables, comptime!(Column::RequestQuantity));
        let partial = labor.grant(before, preceding, wanted);
        totals.add(config, tables, buyer, broker);
        apply(
            config,
            tables,
            buyer,
            broker,
            select(priority == low, partial, select(priority < low, wanted, 0)),
        );
        index += members.width;
    }
}

#[derive(CubeType, CubeLaunch)]
struct AllocateGroupsInput {
    config: EconomySettings,
    tables: MarketTables,
    parameters: EconomyParameters,
    #[cube(comptime)]
    buyers: SearchBuyers,
}

#[derive(CubeType)]
struct AllocateGroupsTiles {
    config: EconomyConfig,
    tables: MarketTables,
    parameters: EconomyParameters,
    #[cube(comptime)]
    buyers: SearchBuyers,
}

#[cube]
impl AllocateGroupsTiles {
    fn of(input: AllocateGroupsInput) -> AllocateGroupsTiles {
        AllocateGroupsTiles {
            config: EconomyConfig::of(input.config),
            tables: input.tables,
            parameters: input.parameters,
            buyers: comptime!(input.buyers),
        }
    }
}

struct AllocateGroups;

#[cube]
impl Kernel for AllocateGroups {
    type Input = AllocateGroupsInput;

    fn execute(input: AllocateGroupsInput, space: &Partitioning) {
        let mut input = AllocateGroupsTiles::of(input);
        input.parameters.refresh(&mut input.config);
        let config = &input.config;
        let tables = &mut input.tables;
        let parameters = &input.parameters;
        let requests = PriceTable::new(config).request_groups();
        let listed = tables.price_table[requests.starts + config.brokers as usize];
        for group in active_walk(space, listed) {
            for unit in &group {
                let members = Members::of(space, &unit);
                let slot = requests.key(tables, members.group);
                if members.group == 0 || requests.key(tables, max(members.group, 1) - 1) != slot {
                    allocate_broker(
                        config,
                        tables,
                        parameters,
                        slot,
                        comptime!(input.buyers),
                        &members,
                    );
                }
            }
            sync_cube();
        }
    }
}

#[cube]
fn allocate_broker(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    parameters: &EconomyParameters,
    slot: u32,
    #[comptime] buyers: SearchBuyers,
    members: &Members,
) {
    let broker = Broker::at(config, tables, slot);
    let labor = BrokerLabor::load(tables, &broker);
    let segment = PriceTable::new(config)
        .request_groups()
        .segment(tables, slot);
    let grant = BrokerGrant {
        broker,
        segment,
        labor,
    };
    let mut totals = RequestTotals::none();
    if grant.segment.end - grant.segment.start <= min(members.width, comptime!(SMALL_BATCH)) {
        allocate_tile(config, tables, parameters, &grant, &mut totals, members);
    } else {
        allocate_list(config, tables, parameters, &grant, &mut totals, members);
    }
    if comptime!(buyers == SearchBuyers::Prepared) {
        totals.store(tables, &grant.broker, members);
    }
}

#[cube]
fn apply(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    buyer: u32,
    broker: u32,
    accepted: u32,
) {
    let cells = FirmCells::of(config, buyer);
    let amount = ticks(accepted, 0);
    let ask = cells.get(tables, comptime!(Column::Ask));
    let rate = relationships::commission_rate(config, tables, broker);
    cells.set(tables, comptime!(Column::Rate), rate);
    let gross = commission(ask, amount, rate);
    let requested = ticks(cells.get(tables, comptime!(Column::RequestQuantity)), 0);
    let previous = unit_fee(commission(ask, requested, rate), requested);
    let unit = cells.get(tables, comptime!(Column::UnitScore));
    cells.set(
        tables,
        comptime!(Column::UnitScore),
        unit - min(unit, previous) + unit_fee(gross, amount),
    );
    cells.set_wide(tables, comptime!(WideColumn::Charge), gross);
    cells.set_wide(tables, comptime!(WideColumn::Quantity), amount);
}

#[cfg(test)]
#[test]
fn seeded_segmented_allocation_handles_wide_prefixes_and_partial_fills_on_gpu() -> anyhow::Result<()>
{
    use crate::domain::{Experiment, Market, Phase, Scenario};
    let scenario = Scenario::industrial(20_000, 42, Experiment::Baseline)?;
    let device = crate::tests::support::device(64)?;
    let first = scenario.population_rows();
    let firms = scenario.actors() - first;
    assert!(firms > 128);
    let simulation = Simulation::new(scenario, device.clone())?;
    let config = &simulation.economy.config;
    let table = PriceTable::of(config);
    let region = crate::simulation::gpu::tensor::word_slice(
        &config.price_table,
        table.first_row(),
        firms.next_multiple_of(FIRM_LANES) * FirmRow::WORDS,
    );
    let mut rows = device.read(&region)?;
    let brokers = [0usize, 1];
    let wanted = 4_000_000_000u32;
    let capacities = [wanted + 45, wanted + 47];
    for buyer in 2..firms {
        let at = |column: Column| firm_word(buyer, column as usize);
        rows[at(Column::Matched)] = config.broker_directory.actors[buyer % 2];
        rows[at(Column::Ask)] = 80;
        rows[at(Column::PriceTarget)] = wanted;
        rows[at(Column::UnitScore)] = 82;
        rows[at(Column::RequestQuantity)] = wanted;
    }
    device.write(&region, &rows);
    let mut parameters = simulation.first_round_parameters(
        Phase::ProvisionPurchase,
        Market::Input(Good::Tools),
        first + firms,
    )?;
    for (active_end, group) in [
        (firms, SearchBuyers::Prepared),
        (82, SearchBuyers::Prepared),
        (firms, SearchBuyers::BrokerRetries),
        (82, SearchBuyers::BrokerRetries),
        (63, SearchBuyers::Prepared),
        (66, SearchBuyers::Prepared),
        (63, SearchBuyers::BrokerRetries),
        (66, SearchBuyers::BrokerRetries),
    ] {
        let rotation = 69.min(active_end - 3);
        parameters.settlement_rotation = (first + rotation) as u32;
        device.write(&region, &rows);
        for broker in brokers {
            let offset = BrokerTable::of(config).row(broker as u32);
            let mut fields = [0; BrokerField::COUNT];
            fields[BrokerField::Capacity as usize] = capacities[broker];
            fields[BrokerField::LaborMinutes as usize] = 1;
            fields[BrokerField::Output as usize] = 1;
            fields[BrokerField::RequestCount as usize] = ((active_end - 1 - broker) / 2) as u32;
            device.write(
                &crate::simulation::gpu::tensor::word_slice(
                    &config.broker_table,
                    offset,
                    BrokerField::COUNT,
                ),
                &fields,
            );
        }
        let queue: Vec<_> = (2..active_end).rev().map(|i| (i + first) as u32).collect();
        device.write(
            &crate::simulation::gpu::tensor::word_slice(
                &config.price_table,
                table.queue(),
                queue.len(),
            ),
            &queue,
        );
        device.write(
            &crate::simulation::gpu::tensor::word_slice(
                &config.price_table,
                table.counter(RequestQueue::of(group).count),
                3,
            ),
            &[queue.len() as u32, 0, 0],
        );
        allocate_grouped(simulation.gpu(), &parameters, group);
        let allocated = device.read(&region)?;
        let mut remaining = capacities.map(|units| units - 15);
        for buyer in (rotation..active_end).chain(2..rotation) {
            let amount = wanted.min(remaining[buyer % 2].saturating_sub(1));
            assert_eq!(
                allocated[firm_word(buyer, Column::QuantityLow as usize)],
                amount,
                "buyer {buyer}"
            );
            remaining[buyer % 2] -= amount + u32::from(amount > 0);
        }
        assert_eq!(remaining, [0; 2]);
    }
    Ok(())
}
