use super::*;
use crate::simulation::capabilities::Backend;
use crate::simulation::economy::settlement::SortedOrders;
use crate::simulation::{
    Device, DeviceEconomy,
    economy::market::sorting::{self, SortKeys},
    parallel::{self, ScanHierarchy, bits::SetBits},
    system::{LaunchShape, System},
};
use burn_wgpu::CubeTensor;

const SMALL_BATCH: u32 = 32;
const BROKER_JOBS: ScratchRegion = ScratchRegion::Buyers;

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
        PrepareDiscovery::launch_single(
            device,
            PrepareDiscoveryInputLaunch {
                config: config.commercial_launch(),
                dispatches: self.dispatches.buffer_arg(),
                stage,
            },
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
        FulfilledOrders::launch(
            &simulation.device,
            LaunchShape::groups(&simulation.device, 1),
            FulfilledOrdersInputLaunch {
                scratch: simulation.market.work.scratch.buffer_arg(),
                control: simulation.economy.control.buffer_arg(),
                result: self.scratch.buffer_arg(),
                count: parameters.count,
                source: parameters.sort_source,
            },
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
            GroupRequests::launch(
                device,
                LaunchShape::new(groups.clone(), dim),
                GroupRequestsInputLaunch {
                    config: gpu.config.commercial_launch(),
                    scratch: self.scratch.buffer_arg(),
                    pass,
                    buyers,
                },
            );
        }
        AllocateGroups::launch(
            device,
            LaunchShape::new(groups, dim),
            AllocateGroupsInputLaunch {
                config: gpu.config.commercial_launch(),
                scratch: self.scratch.buffer_arg(),
                parameters: parameters.launch(),
                buyers,
            },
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
            RequestFlags::launch_elements(
                device,
                firms.div_ceil(32),
                RequestFlagsInputLaunch {
                    config: gpu.config.commercial_launch(),
                    flags: self.prefixes.buffer_arg(),
                    parameters: parameters.launch(),
                },
            );
            parallel::scan(device, &self.prefixes, 0, firms.div_ceil(32));
            EncodeOrders::launch_elements(
                device,
                firms.div_ceil(32),
                EncodeOrdersInputLaunch {
                    config: gpu.config.commercial_launch(),
                    scratch: self.scratch.buffer_arg(),
                    prefix: self.prefixes.buffer_arg(),
                    control: self.control.buffer_arg(),
                    parameters: parameters.launch(),
                },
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
                AmountDispatches::launch_single(
                    device,
                    AmountDispatchesInputLaunch {
                        control: self.control.buffer_arg(),
                        dispatches: self.amount_dispatches.buffer_arg(),
                        width: device.workgroup,
                        levels: levels as u32,
                    },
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
            RequestAmounts::launch(
                device,
                LaunchShape::new(dispatch(0), dim),
                RequestAmountsInputLaunch {
                    config: gpu.config.commercial_launch(),
                    scratch: self.scratch.buffer_arg(),
                    sums: self.prefixes.buffer_arg(),
                    control: self.control.buffer_arg(),
                    source,
                },
            );
            for (index, level) in hierarchy.levels.iter().enumerate() {
                ScanAmounts::launch(
                    device,
                    LaunchShape::new(dispatch(index), dim),
                    ScanAmountsInputLaunch {
                        sums: self.prefixes.buffer_arg(),
                        control: self.control.buffer_arg(),
                        offset: level.offset as u32,
                        bound: level.count as u32,
                        divisor: device.workgroup.pow(index as u32),
                    },
                );
            }
            for (index, level) in hierarchy.offset_levels().iter().enumerate().rev() {
                AddAmountOffsets::launch(
                    device,
                    LaunchShape::new(dispatch(index), dim),
                    AddAmountOffsetsInputLaunch {
                        sums: self.prefixes.buffer_arg(),
                        control: self.control.buffer_arg(),
                        offset: level.offset as u32,
                        bound: level.count as u32,
                        divisor: device.workgroup.pow(index as u32),
                    },
                );
            }
            AcceptOrders::launch(
                device,
                LaunchShape::new(dispatch(0), dim),
                AcceptOrdersInputLaunch {
                    config: gpu.config.commercial_launch(),
                    scratch: self.scratch.buffer_arg(),
                    sums: self.prefixes.buffer_arg(),
                    control: self.control.buffer_arg(),
                    source,
                },
            );
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct FulfilledOrdersInput {
    scratch: Box<[u32]>,
    control: Box<[Atomic<u32>]>,
    result: Box<[u32]>,
    count: u32,
    source: u32,
}

struct FulfilledOrders;

#[cube]
impl Kernel for FulfilledOrders {
    type Input = FulfilledOrdersInput;

    fn execute(mut input: FulfilledOrdersInput) {
        let constructed = input.control[CONSTRUCTED_EVENTS_WORD].load();
        let mut slot = UNIT_POS;
        let mut accepted = 0u32;
        while slot < constructed {
            let actor = input.scratch[SortedOrders::new(input.source, input.count).buyer(slot)];
            let status = KernelEventStatus::load(
                &mut input.scratch,
                scratch_slot(ScratchRegion::Statuses, input.count, actor),
            );
            accepted += u32::cast_from(status.contains(comptime!(EventStatus::Accepted)));
            slot += CUBE_DIM;
        }
        let filled = parallel::reduce::<u32>(accepted, comptime!(Reduction::Sum));
        if UNIT_POS == 0 {
            input.result[0usize] = constructed;
            input.result[1usize] = filled;
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct AmountDispatchesInput {
    control: Box<[Atomic<u32>]>,
    dispatches: Box<[u32]>,
    width: u32,
    levels: u32,
}

struct AmountDispatches;

#[cube]
impl Kernel for AmountDispatches {
    type Input = AmountDispatchesInput;

    fn execute(mut input: AmountDispatchesInput) {
        let mut count = input.control[CONSTRUCTED_EVENTS_WORD].load();
        for level in 0..input.levels {
            count = ceildiv(count, input.width);
            orders::store_dispatch(&mut input.dispatches, (level * 3) as usize, count);
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct PrepareDiscoveryInput {
    config: EconomyConfig,
    dispatches: Box<[u32]>,
    #[cube(comptime)]
    stage: SearchStage,
}

struct PrepareDiscovery;

#[cube]
impl Kernel for PrepareDiscovery {
    type Input = PrepareDiscoveryInput;

    fn execute(mut input: PrepareDiscoveryInput) {
        let count = input.config.price_table[counter(
            &input.config,
            comptime!(match input.stage {
                SearchStage::DiscoverRetryBrokers => Counter::Retries,
                _ => Counter::Discoveries,
            }),
        )]
        .load();
        orders::store_dispatch(&mut input.dispatches, 0, count);
    }
}

#[cube]
fn rotated_buyer(config: &EconomyConfig, parameters: &EconomyParameters, slot: u32) -> u32 {
    let firms = config.actors - config.first_firm;
    let start = max(parameters.settlement_rotation, config.first_firm) - config.first_firm;
    config.first_firm + (slot + start) % firms
}

#[derive(CubeType, CubeLaunch)]
struct RequestFlagsInput {
    config: EconomyConfig,
    flags: Box<[u32]>,
    parameters: EconomyParameters,
}

struct RequestFlags;

#[cube]
impl Kernel for RequestFlags {
    type Input = RequestFlagsInput;

    fn execute(mut input: RequestFlagsInput) {
        input.parameters.refresh(&mut input.config);
        let word = grid_position() as u32;
        if word < ceildiv(input.config.actors - input.config.first_firm, 32) {
            let at = request_mask(&input.config) + word as usize;
            let requested = input.config.price_table[at].load();
            let mut large = requested;
            let mut requests = SetBits::new(requested);
            while requests.any() {
                let bit = requests.next();
                let buyer = rotated_buyer(&input.config, &input.parameters, word * 32 + bit);
                let broker = read(&input.config, buyer, comptime!(Column::Matched));
                let requests =
                    broker_value(&input.config, broker, comptime!(BrokerField::RequestCount));
                if requests <= comptime!(SMALL_BATCH) {
                    let initial =
                        broker_value(&input.config, broker, comptime!(BrokerField::RequestHead));
                    let priority = (buyer + input.parameters.count
                        - input.parameters.settlement_rotation)
                        % input.parameters.count;
                    let mut prior = 0u64;
                    let mut orders = 0u32;
                    let mut peer = initial;
                    while peer < input.config.actors {
                        let other = (peer + input.parameters.count
                            - input.parameters.settlement_rotation)
                            % input.parameters.count;
                        if other < priority {
                            orders += 1;
                            prior += u64::cast_from(read(
                                &input.config,
                                peer,
                                comptime!(Column::RequestQuantity),
                            ));
                        }
                        peer = read(&input.config, peer, comptime!(Column::RequestNext));
                    }
                    let labor = BrokerLabor::load(&input.config, broker);
                    let accepted = labor.grant(
                        prior,
                        orders,
                        read(&input.config, buyer, comptime!(Column::RequestQuantity)),
                    );
                    apply(&input.config, buyer, broker, accepted);
                    large &= !(1u32 << bit);
                }
            }
            input.config.price_table[at].store(large);
            input.flags[word as usize] = large.count_ones();
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct EncodeOrdersInput {
    config: EconomyConfig,
    scratch: Box<[u32]>,
    prefix: Box<[u32]>,
    control: Box<[Atomic<u32>]>,
    parameters: EconomyParameters,
}

struct EncodeOrders;

#[cube]
impl Kernel for EncodeOrders {
    type Input = EncodeOrdersInput;

    fn execute(mut input: EncodeOrdersInput) {
        input.parameters.refresh(&mut input.config);
        let word = grid_position() as u32;
        let firms = input.config.actors - input.config.first_firm;
        if word < ceildiv(firms, 32) {
            let requested =
                input.config.price_table[request_mask(&input.config) + word as usize].load();
            let end = input.prefix[word as usize];
            let mut pos = end - requested.count_ones();
            let mut requests = SetBits::new(requested);
            while requests.any() {
                let bit = requests.next();
                let buyer = rotated_buyer(&input.config, &input.parameters, word * 32 + bit);
                input.scratch[scratch_slot(ScratchRegion::Peers, firms, pos) as usize] =
                    read(&input.config, buyer, comptime!(Column::Matched))
                        - input.config.first_firm;
                input.scratch[scratch_slot(ScratchRegion::Buyers, firms, pos) as usize] = buyer;
                pos += 1;
            }
            if word + 1 == ceildiv(firms, 32) {
                input.control[CONSTRUCTED_EVENTS_WORD].store(end);
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct RequestAmountsInput {
    config: EconomyConfig,
    scratch: Box<[u32]>,
    sums: Box<[u32]>,
    control: Box<[Atomic<u32>]>,
    source: u32,
}

struct RequestAmounts;

#[cube]
impl Kernel for RequestAmounts {
    type Input = RequestAmountsInput;

    fn execute(mut input: RequestAmountsInput) {
        let mut slot = grid_position() as u32;
        let firms = input.config.actors - input.config.first_firm;
        let count = input.control[CONSTRUCTED_EVENTS_WORD].load();
        while slot < count {
            let buyer = input.scratch[SortedOrders::new(input.source, firms).buyer(slot)];
            store_sum(
                &mut input.sums,
                slot,
                u64::cast_from(read(
                    &input.config,
                    buyer,
                    comptime!(Column::RequestQuantity),
                )),
            );
            slot += grid_cubes() as u32 * CUBE_DIM;
        }
    }
}

#[cube]
fn load_sum(sums: &[u32], index: u32) -> u64 {
    read_wide_words(sums, 2 * index as usize)
}

#[cube]
fn store_sum(sums: &mut [u32], index: u32, value: u64) {
    write_wide_words(sums, 2 * index as usize, value);
}

#[derive(CubeType, CubeLaunch)]
struct ScanAmountsInput {
    sums: Box<[u32]>,
    control: Box<[Atomic<u32>]>,
    offset: u32,
    bound: u32,
    divisor: u32,
}

struct ScanAmounts;

#[cube]
impl Kernel for ScanAmounts {
    type Input = ScanAmountsInput;

    fn execute(mut input: ScanAmountsInput) {
        let count = ceildiv(input.control[CONSTRUCTED_EVENTS_WORD].load(), input.divisor);
        let mut block = grid_cube() as u32;
        while count > 1 && block < ceildiv(count, CUBE_DIM) {
            let slot = block * CUBE_DIM + UNIT_POS;
            let start = input.offset / 2;
            let mut value = 0u64;
            if slot < count {
                value = load_sum(&input.sums, start + slot);
            }
            let prefix = parallel::prefix_sum::<u64>(value);
            if slot < count {
                store_sum(&mut input.sums, start + slot, prefix.inclusive);
            }
            if UNIT_POS == 0 {
                store_sum(&mut input.sums, start + input.bound + block, prefix.total);
            }
            sync_cube();
            block += grid_cubes() as u32;
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct AddAmountOffsetsInput {
    sums: Box<[u32]>,
    control: Box<[Atomic<u32>]>,
    offset: u32,
    bound: u32,
    divisor: u32,
}

struct AddAmountOffsets;

#[cube]
impl Kernel for AddAmountOffsets {
    type Input = AddAmountOffsetsInput;

    fn execute(mut input: AddAmountOffsetsInput) {
        let count = ceildiv(input.control[CONSTRUCTED_EVENTS_WORD].load(), input.divisor);
        let mut slot = grid_position() as u32 + CUBE_DIM;
        while slot < count {
            let start = input.offset / 2;
            let value = load_sum(&input.sums, start + slot)
                + load_sum(&input.sums, start + input.bound + slot / CUBE_DIM - 1);
            store_sum(&mut input.sums, start + slot, value);
            slot += grid_cubes() as u32 * CUBE_DIM;
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct AcceptOrdersInput {
    config: EconomyConfig,
    scratch: Box<[u32]>,
    sums: Box<[u32]>,
    control: Box<[Atomic<u32>]>,
    source: u32,
}

struct AcceptOrders;

#[cube]
impl Kernel for AcceptOrders {
    type Input = AcceptOrdersInput;

    fn execute(input: AcceptOrdersInput) {
        let mut slot = grid_position() as u32;
        while slot < input.control[CONSTRUCTED_EVENTS_WORD].load() {
            let sorted =
                SortedOrders::new(input.source, input.config.actors - input.config.first_firm);
            let key = input.scratch[sorted.peer(slot)];
            let buyer = input.scratch[sorted.buyer(slot)];
            let broker = input.config.first_firm + key;
            let mut first = slot;
            if slot > 0 && input.scratch[sorted.peer(slot - 1)] == key {
                let mut lower = 0u32;
                while lower < first {
                    let mid = lower + (first - lower) / 2;
                    let preceding = input.scratch[sorted.peer(mid)] < key;
                    lower = select(preceding, mid + 1, lower);
                    first = select(preceding, first, mid);
                }
            }
            let mut before = 0u64;
            if first < slot {
                before = load_sum(&input.sums, slot - 1);
                if first > 0 {
                    before -= load_sum(&input.sums, first - 1);
                }
            }
            let labor = BrokerLabor::load(&input.config, broker);
            let accepted = labor.grant(
                before,
                slot - first,
                read(&input.config, buyer, comptime!(Column::RequestQuantity)),
            );
            apply(&input.config, buyer, broker, accepted);
            slot += grid_cubes() as u32 * CUBE_DIM;
        }
    }
}

#[derive(Clone, Copy)]
struct RequestQueue {
    count: Counter,
    requests: Counter,
    brokers: Counter,
    ordinal: Column,
}

impl RequestQueue {
    const fn of(buyers: SearchBuyers) -> Self {
        match buyers {
            SearchBuyers::Prepared => Self {
                count: Counter::InitialOrders,
                requests: Counter::InitialRequests,
                brokers: Counter::InitialBrokers,
                ordinal: Column::Ordinal,
            },
            SearchBuyers::BrokerRetries => Self {
                count: Counter::Retries,
                requests: Counter::RetryRequests,
                brokers: Counter::RetryBrokers,
                ordinal: Column::RequestNext,
            },
        }
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum GroupLayout {
    Spans,
    Buyers,
}

#[derive(CubeType, CubeLaunch)]
struct GroupRequestsInput {
    config: EconomyConfig,
    scratch: Box<[u32]>,
    #[cube(comptime)]
    pass: GroupLayout,
    #[cube(comptime)]
    buyers: SearchBuyers,
}

struct GroupRequests;

#[cube]
impl Kernel for GroupRequests {
    type Input = GroupRequestsInput;

    fn execute(mut input: GroupRequestsInput) {
        let mut slot = grid_position() as u32;
        let firms = input.config.actors - input.config.first_firm;
        let count = input.config.price_table[counter(
            &input.config,
            comptime!(RequestQueue::of(input.buyers).count),
        )]
        .load();
        while slot < count {
            let buyer = queued(&input.config, slot);
            let broker = read(&input.config, buyer, comptime!(Column::Matched));
            if broker < input.config.actors {
                let ordinal = read(
                    &input.config,
                    buyer,
                    comptime!(RequestQueue::of(input.buyers).ordinal),
                );
                let start = broker_field(&input.config, broker, comptime!(BrokerField::RetryStart));
                match comptime!(input.pass) {
                    GroupLayout::Spans => {
                        if ordinal == 0 {
                            let requests = broker_value(
                                &input.config,
                                broker,
                                comptime!(BrokerField::RequestCount),
                            );
                            let from = input.config.price_table[counter(
                                &input.config,
                                comptime!(RequestQueue::of(input.buyers).requests),
                            )]
                            .fetch_add(requests);
                            input.config.commercial().brokers[start].store(from);
                            let job = input.config.price_table[counter(
                                &input.config,
                                comptime!(RequestQueue::of(input.buyers).brokers),
                            )]
                            .fetch_add(1);
                            input.scratch[scratch_slot(BROKER_JOBS, firms, job) as usize] = broker;
                        }
                    }
                    GroupLayout::Buyers => {
                        input.scratch[(input.config.commercial().brokers[start].load() + ordinal)
                            as usize] = buyer;
                    }
                }
            }
            slot += grid_cubes() as u32 * CUBE_DIM;
        }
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
        let mut key = max_word();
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

#[derive(CubeType, CubeLaunch)]
struct AllocateGroupsInput {
    config: EconomyConfig,
    scratch: Box<[u32]>,
    parameters: EconomyParameters,
    #[cube(comptime)]
    buyers: SearchBuyers,
}

struct AllocateGroups;

#[cube]
impl Kernel for AllocateGroups {
    type Input = AllocateGroupsInput;

    fn execute(mut input: AllocateGroupsInput) {
        input.parameters.refresh(&mut input.config);
        let firms = input.config.actors - input.config.first_firm;
        let jobs = input.config.price_table[counter(
            &input.config,
            comptime!(RequestQueue::of(input.buyers).brokers),
        )]
        .load();
        let mut job = grid_cube() as u32;
        while job < jobs {
            let broker = input.scratch[scratch_slot(BROKER_JOBS, firms, job) as usize];
            let start = broker_value(&input.config, broker, comptime!(BrokerField::RetryStart));
            let count = broker_value(&input.config, broker, comptime!(BrokerField::RequestCount));
            let labor = BrokerLabor::load(&input.config, broker);
            if comptime!(input.parameters.scan == parallel::ScanMode::Plane)
                && count <= min(CUBE_DIM, PLANE_DIM)
            {
                allocate_plane(
                    &input.config,
                    &input.scratch,
                    &input.parameters,
                    broker,
                    start,
                    count,
                    &labor,
                );
            } else if count <= min(CUBE_DIM, comptime!(SMALL_BATCH)) {
                allocate_tile(
                    &input.config,
                    &input.scratch,
                    &input.parameters,
                    broker,
                    start,
                    count,
                    &labor,
                );
            } else {
                let mut low = 0u32;
                let mut high = input.parameters.count;
                let mut before = 0u64;
                let mut preceding = 0u32;
                if count > 1 {
                    while low < high {
                        let pivot = low + (high - low) / 2;
                        let mut units = 0u64;
                        let mut orders = 0u32;
                        let mut index = UNIT_POS;
                        while index < count {
                            let buyer = input.scratch[(start + index) as usize];
                            let priority = (buyer + input.parameters.count
                                - input.parameters.settlement_rotation)
                                % input.parameters.count;
                            if priority <= pivot {
                                units += u64::cast_from(read(
                                    &input.config,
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
                    let buyer = input.scratch[(start + index) as usize];
                    let priority = (buyer + input.parameters.count
                        - input.parameters.settlement_rotation)
                        % input.parameters.count;
                    let wanted = read(&input.config, buyer, comptime!(Column::RequestQuantity));
                    let partial = labor.grant(before, preceding, wanted);
                    let accepted = select(
                        count == 1 || priority == low,
                        partial,
                        select(priority < low, wanted, 0),
                    );
                    apply(&input.config, buyer, broker, accepted);
                    index += CUBE_DIM;
                }
            }
            job += grid_cubes() as u32;
        }
    }
}

#[cfg(test)]
#[test]
fn seeded_segmented_allocation_handles_wide_prefixes_and_partial_fills_on_gpu() -> anyhow::Result<()>
{
    use crate::domain::{Experiment, Market, Phase, Scenario};
    let scenario = Scenario::industrial(20_000, 42, Experiment::Baseline)?;
    let device = crate::simulation::tests::device(64)?;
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
        device.write(&padding, &[12345]);
        let mut mask = vec![0; firms.div_ceil(32)];
        for buyer in 2..active_end {
            let priority = (buyer + firms - rotation) % firms;
            mask[priority / 32] |= 1u32 << (priority % 32);
        }
        device.write(
            &crate::simulation::gpu::tensor::word_slice(
                &config.price_table,
                table.request_mask(),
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
