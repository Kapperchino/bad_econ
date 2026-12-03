use super::*;
use crate::simulation::capabilities::Backend;
use crate::simulation::{
    Device, DeviceEconomy,
    economy::market::sorting::{self, SortKeys},
    parallel::{self, ScanHierarchy},
};
use burn_wgpu::CubeTensor;

const SMALL_BATCH: u32 = 32;

pub(in crate::simulation) struct BrokerOrders {
    scratch: CubeTensor,
    prefixes: CubeTensor,
    control: CubeTensor,
    dispatches: CubeTensor,
    amount_dispatches: CubeTensor,
}

impl BrokerOrders {
    pub(in crate::simulation) fn tensors(&self) -> [&CubeTensor; 5] {
        [
            &self.scratch,
            &self.prefixes,
            &self.control,
            &self.dispatches,
            &self.amount_dispatches,
        ]
    }

    pub(in crate::simulation) fn from_tensors(
        [scratch, prefixes, control, dispatches, amount_dispatches]: [CubeTensor; 5],
    ) -> Self {
        Self {
            scratch,
            prefixes,
            control,
            dispatches,
            amount_dispatches,
        }
    }

    pub(in crate::simulation) fn new(
        device: &Device,
        networks: CommercialNetworks,
        firms: usize,
    ) -> Self {
        let count = match networks {
            CommercialNetworks::Enabled => firms.max(1),
            _ => 1,
        };
        Self {
            scratch: device.empty(orders::scratch_words(count)),
            prefixes: device.empty(ScanHierarchy::new(0, count, device.workgroup, 2).end),
            control: device.tensor(&[0; CONTROL_WORDS + 12]),
            amount_dispatches: device.empty(
                3 * ScanHierarchy::new(0, count, device.workgroup, 2)
                    .levels
                    .len()
                    .max(1),
            ),
            dispatches: orders::SearchBuffers::dispatch_buffer(device),
        }
    }

    pub(in crate::simulation) fn discovery_dispatch(
        &self,
        device: &Device,
        config: &Configuration,
        stage: SearchStage,
    ) -> crate::simulation::system::Dispatch {
        prepare_discovery::launch(
            &device.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(1),
            config.commercial_launch(),
            self.dispatches.buffer_arg(),
            stage,
        );
        orders::dispatch(
            &self.dispatches,
            0,
            (config.actors - config.first_firm) as usize,
        )
    }

    pub(in crate::simulation) fn profile_fulfillment(
        &self,
        simulation: &Simulation,
        parameters: &EconomyParameters,
    ) -> anyhow::Result<Vec<u32>> {
        fulfilled_orders::launch(
            &simulation.device.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(simulation.device.workgroup),
            simulation.work.scratch.buffer_arg(),
            simulation.control.buffer_arg(),
            self.scratch.buffer_arg(),
            parameters.count,
            parameters.sort_source,
        );
        simulation.device.read_range(&self.scratch, 0, 2)
    }

    pub(in crate::simulation) fn allocate_grouped(
        &self,
        gpu: DeviceEconomy<'_>,
        parameters: &EconomyParameters,
        buyers: SearchBuyers,
    ) {
        let device = gpu.device;
        let groups = CubeCount::Static(
            (gpu.config.actors - gpu.config.first_firm)
                .div_ceil(device.workgroup)
                .clamp(1, 32),
            1,
            1,
        );
        let dim = CubeDim::new_1d(device.workgroup);
        for pass in [GroupLayout::Spans, GroupLayout::Buyers] {
            group_requests::launch(
                &device.client,
                groups.clone(),
                dim,
                gpu.config.commercial_launch(),
                self.scratch.buffer_arg(),
                pass,
                buyers,
            );
        }
        allocate_groups::launch(
            &device.client,
            groups,
            dim,
            gpu.config.commercial_launch(),
            self.scratch.buffer_arg(),
            parameters.launch(),
            buyers,
        );
    }

    pub(in crate::simulation) fn allocate(
        &self,
        gpu: DeviceEconomy<'_>,
        parameters: &EconomyParameters,
    ) {
        let device = gpu.device;
        let firms = (gpu.config.actors - gpu.config.first_firm) as usize;
        if firms > 0 {
            let hierarchy = ScanHierarchy::new(0, firms, device.workgroup, 2);
            let levels = hierarchy.levels.len().max(1);
            let dim = CubeDim::new_1d(device.workgroup);
            request_flags::launch(
                &device.client,
                device.count(firms.div_ceil(32)),
                dim,
                gpu.config.commercial_launch(),
                self.prefixes.buffer_arg(),
                parameters.launch(),
            );
            parallel::scan(device, &self.prefixes, 0, firms.div_ceil(32));
            encode_orders::launch(
                &device.client,
                device.count(firms.div_ceil(32)),
                dim,
                gpu.config.commercial_launch(),
                self.scratch.buffer_arg(),
                self.prefixes.buffer_arg(),
                self.control.buffer_arg(),
                parameters.launch(),
            );
            orders::prepare_dispatch(device, &self.control, &self.dispatches, firms);
            let source = sorting::sort_keys(
                device,
                &self.scratch,
                &self.control,
                &self.dispatches,
                &EconomyParameters {
                    clock: crate::simulation::economy::parameters::MarketClock::Scalars,
                    count: firms as u32,
                    sort_count: firms as u32,
                    sort_source: 0,
                    ..*parameters
                },
                SortKeys::Actors,
            );
            if !device.capabilities.metal() {
                amount_dispatches::launch(
                    &device.client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(1),
                    self.control.buffer_arg(),
                    self.amount_dispatches.buffer_arg(),
                    device.workgroup,
                    levels as u32,
                );
            }
            let dispatch = |level: usize| match device.capabilities.backend {
                Backend::Metal => CubeCount::Static(
                    hierarchy
                        .levels
                        .get(level)
                        .map_or(1, |l| l.blocks.clamp(1, 32)) as u32,
                    1,
                    1,
                ),
                _ => {
                    let handle = self.amount_dispatches.handle.clone();
                    let size = handle.size_in_used();
                    CubeCount::Dynamic(
                        handle
                            .offset_start((level * 12) as u64)
                            .offset_end(size - ((level + 1) * 12) as u64)
                            .binding(),
                    )
                }
            };
            request_amounts::launch(
                &device.client,
                dispatch(0),
                dim,
                gpu.config.commercial_launch(),
                self.scratch.buffer_arg(),
                self.prefixes.buffer_arg(),
                self.control.buffer_arg(),
                source,
            );
            for (index, level) in hierarchy.levels.iter().enumerate() {
                scan_amounts::launch(
                    &device.client,
                    dispatch(index),
                    dim,
                    self.prefixes.buffer_arg(),
                    self.control.buffer_arg(),
                    level.offset as u32,
                    level.count as u32,
                    device.workgroup.pow(index as u32),
                );
            }
            for (index, level) in hierarchy.offset_levels().iter().enumerate().rev() {
                add_amount_offsets::launch(
                    &device.client,
                    dispatch(index),
                    dim,
                    self.prefixes.buffer_arg(),
                    self.control.buffer_arg(),
                    level.offset as u32,
                    level.count as u32,
                    device.workgroup.pow(index as u32),
                );
            }
            accept_orders::launch(
                &device.client,
                dispatch(0),
                dim,
                gpu.config.commercial_launch(),
                self.scratch.buffer_arg(),
                self.prefixes.buffer_arg(),
                self.control.buffer_arg(),
                source,
            );
        }
    }
}

#[cube(launch)]
fn fulfilled_orders(
    scratch: &mut [u32],
    control: &[Atomic<u32>],
    result: &mut [u32],
    count: u32,
    source: u32,
) {
    let constructed = control[CONSTRUCTED_EVENTS_WORD].load();
    let mut slot = UNIT_POS;
    let mut accepted = 0u32;
    while slot < constructed {
        let actor = scratch[(source + count + slot) as usize];
        let status = KernelEventStatus::load(scratch, 4 * count + actor);
        accepted += u32::cast_from(status.contains(comptime!(EventStatus::Accepted)));
        slot += CUBE_DIM;
    }
    let filled = parallel::reduce::<u32>(accepted, comptime!(Reduction::Sum));
    if UNIT_POS == 0 {
        result[0usize] = constructed;
        result[1usize] = filled;
    }
}

#[cube(launch)]
fn amount_dispatches(control: &[Atomic<u32>], dispatches: &mut [u32], width: u32, levels: u32) {
    let mut count = control[CONSTRUCTED_EVENTS_WORD].load();
    for level in 0..levels {
        count = ceildiv(count, width);
        orders::store_dispatch(dispatches, (level * 3) as usize, count);
    }
}

#[cube(launch)]
fn prepare_discovery(
    config: EconomyConfig,
    dispatches: &mut [u32],
    #[comptime] stage: SearchStage,
) {
    let count = config.price_table[base(&config)
        + comptime!(match stage {
            SearchStage::DiscoverRetryBrokers => RETRY_COUNT,
            _ => DISCOVERY_COUNT,
        })]
    .load();
    orders::store_dispatch(dispatches, 0, count);
}

#[cube]
fn rotated_buyer(config: &EconomyConfig, parameters: &EconomyParameters, slot: u32) -> u32 {
    let firms = config.actors - config.first_firm;
    let start = max(parameters.settlement_rotation, config.first_firm) - config.first_firm;
    config.first_firm + (slot + start) % firms
}

#[cube(launch)]
fn request_flags(mut config: EconomyConfig, flags: &mut [u32], mut parameters: EconomyParameters) {
    parameters.refresh(&mut config);
    let word = grid_position() as u32;
    if word < ceildiv(config.actors - config.first_firm, 32) {
        let at = request_mask(&config) + word as usize;
        let mut mask = config.price_table[at].load();
        let mut large = mask;
        while mask != 0 {
            let bit = mask.trailing_zeros();
            mask &= mask - 1;
            let buyer = rotated_buyer(&config, &parameters, word * 32 + bit);
            let broker = read(&config, buyer, comptime!(Column::Matched));
            let requests = broker_value(&config, broker, comptime!(BrokerField::RequestCount));
            if requests <= comptime!(SMALL_BATCH) {
                let initial = broker_value(&config, broker, comptime!(BrokerField::RequestHead));
                let priority =
                    (buyer + parameters.count - parameters.settlement_rotation) % parameters.count;
                let mut prior = 0u64;
                let mut orders = 0u32;
                let mut peer = initial;
                while peer < config.actors {
                    let other = (peer + parameters.count - parameters.settlement_rotation)
                        % parameters.count;
                    if other < priority {
                        orders += 1;
                        prior +=
                            u64::cast_from(read(&config, peer, comptime!(Column::RequestQuantity)));
                    }
                    peer = read(&config, peer, comptime!(Column::RequestNext));
                }
                let labor = BrokerLabor::load(&config, broker);
                let accepted = labor.grant(
                    prior,
                    orders,
                    read(&config, buyer, comptime!(Column::RequestQuantity)),
                );
                apply(&config, buyer, broker, accepted);
                large &= !(1u32 << bit);
            }
        }
        config.price_table[at].store(large);
        flags[word as usize] = large.count_ones();
    }
}

#[cube(launch)]
fn encode_orders(
    mut config: EconomyConfig,
    scratch: &mut [u32],
    prefix: &[u32],
    control: &[Atomic<u32>],
    mut parameters: EconomyParameters,
) {
    parameters.refresh(&mut config);
    let word = grid_position() as u32;
    let firms = config.actors - config.first_firm;
    if word < ceildiv(firms, 32) {
        let mut mask = config.price_table[request_mask(&config) + word as usize].load();
        let end = prefix[word as usize];
        let mut pos = end - mask.count_ones();
        while mask != 0 {
            let bit = mask.trailing_zeros();
            mask &= mask - 1;
            let buyer = rotated_buyer(&config, &parameters, word * 32 + bit);
            scratch[pos as usize] =
                read(&config, buyer, comptime!(Column::Matched)) - config.first_firm;
            scratch[(firms + pos) as usize] = buyer;
            pos += 1;
        }
        if word + 1 == ceildiv(firms, 32) {
            control[CONSTRUCTED_EVENTS_WORD].store(end);
        }
    }
}

#[cube(launch)]
fn request_amounts(
    config: EconomyConfig,
    scratch: &[u32],
    sums: &mut [u32],
    control: &[Atomic<u32>],
    source: u32,
) {
    let mut slot = grid_position() as u32;
    let firms = config.actors - config.first_firm;
    let count = control[CONSTRUCTED_EVENTS_WORD].load();
    while slot < count {
        let buyer = scratch[(source + firms + slot) as usize];
        store_sum(
            sums,
            slot,
            u64::cast_from(read(&config, buyer, comptime!(Column::RequestQuantity))),
        );
        slot += grid_cubes() as u32 * CUBE_DIM;
    }
}

#[cube]
fn load_sum(sums: &[u32], index: u32) -> u64 {
    let index = 2 * index as usize;
    u64::cast_from(sums[index]) | (u64::cast_from(sums[index + 1]) << 32)
}

#[cube]
fn store_sum(sums: &mut [u32], index: u32, value: u64) {
    let index = 2 * index as usize;
    sums[index] = value as u32;
    sums[index + 1] = (value >> 32) as u32;
}

#[cube(launch)]
fn scan_amounts(sums: &mut [u32], control: &[Atomic<u32>], offset: u32, bound: u32, divisor: u32) {
    let count = ceildiv(control[CONSTRUCTED_EVENTS_WORD].load(), divisor);
    let mut block = grid_cube() as u32;
    while count > 1 && block < ceildiv(count, CUBE_DIM) {
        let slot = block * CUBE_DIM + UNIT_POS;
        let start = offset / 2;
        let mut value = 0u64;
        if slot < count {
            value = load_sum(&*sums, start + slot);
        }
        let prefix = parallel::prefix_sum::<u64>(value);
        if slot < count {
            store_sum(sums, start + slot, prefix.inclusive);
        }
        if UNIT_POS == 0 {
            store_sum(sums, start + bound + block, prefix.total);
        }
        sync_cube();
        block += grid_cubes() as u32;
    }
}

#[cube(launch)]
fn add_amount_offsets(
    sums: &mut [u32],
    control: &[Atomic<u32>],
    offset: u32,
    bound: u32,
    divisor: u32,
) {
    let count = ceildiv(control[CONSTRUCTED_EVENTS_WORD].load(), divisor);
    let mut slot = grid_position() as u32 + CUBE_DIM;
    while slot < count {
        let start = offset / 2;
        let value =
            load_sum(&*sums, start + slot) + load_sum(&*sums, start + bound + slot / CUBE_DIM - 1);
        store_sum(sums, start + slot, value);
        slot += grid_cubes() as u32 * CUBE_DIM;
    }
}

#[cube(launch)]
fn accept_orders(
    config: EconomyConfig,
    scratch: &[u32],
    sums: &[u32],
    control: &[Atomic<u32>],
    source: u32,
) {
    let mut slot = grid_position() as u32;
    while slot < control[CONSTRUCTED_EVENTS_WORD].load() {
        let key = scratch[(source + slot) as usize];
        let buyer = scratch[(source + config.actors - config.first_firm + slot) as usize];
        let broker = config.first_firm + key;
        let mut first = slot;
        if slot > 0 && scratch[(source + slot - 1) as usize] == key {
            let mut lower = 0u32;
            while lower < first {
                let mid = lower + (first - lower) / 2;
                let preceding = scratch[(source + mid) as usize] < key;
                lower = select(preceding, mid + 1, lower);
                first = select(preceding, first, mid);
            }
        }
        let mut before = 0u64;
        if first < slot {
            before = load_sum(sums, slot - 1);
            if first > 0 {
                before -= load_sum(sums, first - 1);
            }
        }
        let labor = BrokerLabor::load(&config, broker);
        let accepted = labor.grant(
            before,
            slot - first,
            read(&config, buyer, comptime!(Column::RequestQuantity)),
        );
        apply(&config, buyer, broker, accepted);
        slot += grid_cubes() as u32 * CUBE_DIM;
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum GroupLayout {
    Spans,
    Buyers,
}

#[cube(launch)]
fn group_requests(
    config: EconomyConfig,
    scratch: &mut [u32],
    #[comptime] pass: GroupLayout,
    #[comptime] buyers: SearchBuyers,
) {
    let mut slot = grid_position() as u32;
    let firms = config.actors - config.first_firm;
    let count = config.price_table[base(&config)
        + comptime!(match buyers {
            SearchBuyers::Prepared => INITIAL_COUNT,
            SearchBuyers::BrokerRetries => RETRY_COUNT,
        })]
    .load();
    while slot < count {
        let buyer = queued(&config, slot);
        let broker = read(&config, buyer, comptime!(Column::Matched));
        if broker < config.actors {
            let ordinal = read(
                &config,
                buyer,
                comptime!(match buyers {
                    SearchBuyers::Prepared => Column::Ordinal,
                    SearchBuyers::BrokerRetries => Column::RequestNext,
                }),
            );
            let start = broker_field(&config, broker, comptime!(BrokerField::RetryStart));
            match comptime!(pass) {
                GroupLayout::Spans => {
                    if ordinal == 0 {
                        let requests =
                            broker_value(&config, broker, comptime!(BrokerField::RequestCount));
                        let from = config.price_table[base(&config)
                            + comptime!(match buyers {
                                SearchBuyers::Prepared => INITIAL_REQUESTS,
                                SearchBuyers::BrokerRetries => RETRY_REQUESTS,
                            })]
                        .fetch_add(requests);
                        config.commercial().brokers[start].store(from);
                        let job = config.price_table[base(&config)
                            + comptime!(match buyers {
                                SearchBuyers::Prepared => INITIAL_BROKERS,
                                SearchBuyers::BrokerRetries => RETRY_BROKERS,
                            })]
                        .fetch_add(1);
                        scratch[(firms + job) as usize] = broker;
                    }
                }
                GroupLayout::Buyers => {
                    scratch[(config.commercial().brokers[start].load() + ordinal) as usize] = buyer;
                }
            }
        }
        slot += grid_cubes() as u32 * CUBE_DIM;
    }
}

#[cube]
fn allocate_plane(
    config: &EconomyConfig,
    scratch: &[u32],
    parameters: &EconomyParameters,
    broker: u32,
    start: u32,
    count: u32,
    labor: &BrokerLabor,
) {
    if PLANE_POS == 0 {
        let lane = UNIT_POS_PLANE;
        let rotation = parameters.settlement_rotation;
        let mut key = u32::new(u32::MAX as i64);
        if lane < count {
            key = scratch[(start + lane) as usize] - rotation;
        }
        let mut span = 2u32;
        while span / 2 < count {
            let mut step = span / 2;
            while step > 0 {
                let peer = plane_shuffle_xor(key, step);
                let ascending = (lane & span == 0) == (lane & step == 0);
                key = select(ascending, min(key, peer), max(key, peer));
                step /= 2;
            }
            span *= 2;
        }
        let buyer = key + rotation;
        let mut wanted = 0u32;
        if lane < count {
            wanted = read(config, buyer, comptime!(Column::RequestQuantity));
        }
        let low = plane_exclusive_sum(wanted & 0xffff);
        let high = plane_exclusive_sum(wanted >> 16);
        let before = (u64::cast_from(high) << 16) + u64::cast_from(low);
        if lane < count {
            apply(config, buyer, broker, labor.grant(before, lane, wanted));
        }
    }
}

#[cube]
fn allocate_tile(
    config: &EconomyConfig,
    scratch: &[u32],
    parameters: &EconomyParameters,
    broker: u32,
    start: u32,
    count: u32,
    labor: &BrokerLabor,
) {
    let mut priorities = Shared::<[u32]>::new_slice(comptime!(SMALL_BATCH as usize));
    let mut amounts = Shared::<[u32]>::new_slice(comptime!(SMALL_BATCH as usize));
    let mut buyer = 0u32;
    let mut priority = 0u32;
    let mut wanted = 0u32;
    if UNIT_POS < count {
        buyer = scratch[(start + UNIT_POS) as usize];
        priority = (buyer + parameters.count - parameters.settlement_rotation) % parameters.count;
        wanted = read(config, buyer, comptime!(Column::RequestQuantity));
        priorities[UNIT_POS as usize] = priority;
        amounts[UNIT_POS as usize] = wanted;
    }
    sync_cube();
    if UNIT_POS < count {
        let mut before = 0u64;
        let mut preceding = 0u32;
        for index in 0..count {
            if priorities[index as usize] < priority {
                before += u64::cast_from(amounts[index as usize]);
                preceding += 1;
            }
        }
        apply(
            config,
            buyer,
            broker,
            labor.grant(before, preceding, wanted),
        );
    }
    sync_cube();
}

#[cube(launch)]
fn allocate_groups(
    mut config: EconomyConfig,
    scratch: &[u32],
    mut parameters: EconomyParameters,
    #[comptime] buyers: SearchBuyers,
) {
    parameters.refresh(&mut config);
    let firms = config.actors - config.first_firm;
    let jobs = config.price_table[base(&config)
        + comptime!(match buyers {
            SearchBuyers::Prepared => INITIAL_BROKERS,
            SearchBuyers::BrokerRetries => RETRY_BROKERS,
        })]
    .load();
    let mut job = grid_cube() as u32;
    while job < jobs {
        let broker = scratch[(firms + job) as usize];
        let start = broker_value(&config, broker, comptime!(BrokerField::RetryStart));
        let count = broker_value(&config, broker, comptime!(BrokerField::RequestCount));
        let labor = BrokerLabor::load(&config, broker);
        if comptime!(parameters.scan == parallel::ScanMode::Plane)
            && count <= min(CUBE_DIM, PLANE_DIM)
        {
            allocate_plane(&config, scratch, &parameters, broker, start, count, &labor);
        } else if count <= min(CUBE_DIM, comptime!(SMALL_BATCH)) {
            allocate_tile(&config, scratch, &parameters, broker, start, count, &labor);
        } else {
            let mut low = 0u32;
            let mut high = parameters.count;
            let mut before = 0u64;
            let mut preceding = 0u32;
            if count > 1 {
                while low < high {
                    let pivot = low + (high - low) / 2;
                    let mut units = 0u64;
                    let mut orders = 0u32;
                    let mut index = UNIT_POS;
                    while index < count {
                        let buyer = scratch[(start + index) as usize];
                        let priority = (buyer + parameters.count - parameters.settlement_rotation)
                            % parameters.count;
                        if priority <= pivot {
                            units += u64::cast_from(read(
                                &config,
                                buyer,
                                comptime!(Column::RequestQuantity),
                            ));
                            orders += 1;
                        }
                        index += CUBE_DIM;
                    }
                    let total = parallel::reduce::<u64>(units, comptime!(Reduction::Sum));
                    let number = parallel::reduce::<u32>(orders, comptime!(Reduction::Sum));
                    let overhead = labor.administration(labor.prior_orders, number);
                    let fits = total <= u64::cast_from(labor.capacity)
                        && overhead
                            <= u64::cast_from(labor.capacity)
                                - min(total, u64::cast_from(labor.capacity));
                    if fits {
                        low = pivot + 1;
                        preceding = number;
                        before = total;
                    } else {
                        high = pivot;
                    }
                    sync_cube();
                }
            }
            let mut index = UNIT_POS;
            while index < count {
                let buyer = scratch[(start + index) as usize];
                let priority =
                    (buyer + parameters.count - parameters.settlement_rotation) % parameters.count;
                let wanted = read(&config, buyer, comptime!(Column::RequestQuantity));
                let partial = labor.grant(before, preceding, wanted);
                let accepted = select(
                    count == 1 || priority == low,
                    partial,
                    select(priority < low, wanted, 0),
                );
                apply(&config, buyer, broker, accepted);
                index += CUBE_DIM;
            }
        }
        job += grid_cubes() as u32;
    }
}

#[cfg(test)]
#[test]
fn seeded_segmented_allocation_handles_wide_prefixes_and_partial_fills_on_gpu() -> anyhow::Result<()>
{
    use crate::domain::{Experiment, Market, Phase, Scenario, wholesale};
    let scenario = Scenario::industrial(20_000, 42, Experiment::Baseline)?;
    let device = crate::simulation::tests::device(64)?;
    let first = scenario.population_rows();
    let firms = scenario.actors() - first;
    assert!(firms > 128);
    let simulation = Simulation::new(scenario, device.clone())?;
    let config = &simulation.config;
    let base = wholesale::TRIP_FARES
        + wholesale::fare_words(config.search_radius)
        + wholesale::quote_words(firms);
    let region = crate::simulation::gpu::tensor::word_slice(
        &config.price_table,
        base + HEADER,
        firms.next_multiple_of(FIRM_LANES) * FIRM_WORDS,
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
        rows[at(Column::Ordinal)] = ((buyer - 2) / 2) as u32;
        rows[at(Column::RequestNext)] = rows[at(Column::Ordinal)];
    }
    device.write(&region, &rows);
    let mut parameters = simulation.parameters(
        Phase::ProvisionPurchase,
        Market::Input(Good::Tools),
        0,
        first + firms,
    )?;
    let padding = crate::simulation::gpu::tensor::word_slice(
        &config.commercial_orders.prefixes,
        2 * firms - 2,
        1,
    );
    for (active_end, buyers) in [
        (firms, None),
        (82, None),
        (firms, Some(SearchBuyers::Prepared)),
        (82, Some(SearchBuyers::Prepared)),
        (firms, Some(SearchBuyers::BrokerRetries)),
        (82, Some(SearchBuyers::BrokerRetries)),
        (63, Some(SearchBuyers::Prepared)),
        (66, Some(SearchBuyers::Prepared)),
        (63, Some(SearchBuyers::BrokerRetries)),
        (66, Some(SearchBuyers::BrokerRetries)),
    ] {
        let rotation = 69.min(active_end - 3);
        parameters.settlement_rotation = (first + rotation) as u32;
        device.write(&region, &rows);
        for broker in brokers {
            let count = config.broker_directory.actors.len();
            let offset = config.broker_table.meta.num_elements() - count * BROKER_WORDS
                + broker * LIVE_WORDS;
            let mut fields = [0; BROKER_HEADER];
            fields[BrokerField::Capacity as usize] = capacities[broker];
            fields[BrokerField::LaborMinutes as usize] = 1;
            fields[BrokerField::Output as usize] = 1;
            fields[BrokerField::RequestCount as usize] = ((active_end - 1 - broker) / 2) as u32;
            device.write(
                &crate::simulation::gpu::tensor::word_slice(
                    &config.broker_table,
                    offset,
                    BROKER_HEADER,
                ),
                &fields,
            );
        }
        device.write(&padding, &[12345]);
        let mut mask = vec![0; firms.div_ceil(32)];
        for buyer in 2..active_end {
            let priority = (buyer + firms - rotation) % firms;
            mask[priority / 32] |= 1u32 << (priority % 32);
        }
        device.write(
            &crate::simulation::gpu::tensor::word_slice(
                &config.price_table,
                base + HEADER + (FIRM_WORDS + 1) * firms.next_multiple_of(256),
                mask.len(),
            ),
            &mask,
        );
        match buyers {
            None => config
                .commercial_orders
                .allocate(simulation.gpu(), &parameters),
            Some(group) => {
                let queue: Vec<_> = (2..active_end).rev().map(|i| (i + first) as u32).collect();
                device.write(
                    &crate::simulation::gpu::tensor::word_slice(
                        &config.price_table,
                        base + HEADER + FIRM_WORDS * firms.next_multiple_of(256),
                        queue.len(),
                    ),
                    &queue,
                );
                device.write(
                    &crate::simulation::gpu::tensor::word_slice(
                        &config.price_table,
                        base + match group {
                            SearchBuyers::Prepared => INITIAL_COUNT,
                            SearchBuyers::BrokerRetries => RETRY_COUNT,
                        },
                        3,
                    ),
                    &[queue.len() as u32, 0, 0],
                );
                config
                    .commercial_orders
                    .allocate_grouped(simulation.gpu(), &parameters, group);
            }
        }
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
        if active_end < firms {
            assert_eq!(device.read(&padding)?, [12345]);
        }
    }
    Ok(())
}
