use super::*;
use crate::simulation::capabilities::Backend;
use crate::simulation::storage::tiles::{SharedWords, SharedWordsExpand};
use crate::simulation::{
    Device, DeviceEconomy,
    economy::market::sorting::{self, SortKeys},
    parallel::{self, ScanHierarchy, bits::SetBits},
    system::{Dispatch, Partitioning, System, Tiling, active_walk},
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
        width: u32,
    ) -> Tiling {
        PrepareDiscovery::launch_tiled(device, Tiling::whole(ITEMS, 1, 1), |_| {
            PrepareDiscoveryInputLaunch {
                config: config.commercial_launch(),
                dispatches: self.dispatches.buffer_arg(),
                stage,
            }
        });
        orders::dispatch(
            &self.dispatches,
            0,
            Tiling::whole(
                ITEMS,
                ((config.actors - config.first_firm) as usize) * width as usize,
                width,
            ),
        )
    }

    pub(in crate::simulation) fn profile_fulfillment(
        &self,
        simulation: &Simulation,
        parameters: &EconomyParameters,
    ) -> anyhow::Result<Vec<u32>> {
        FulfilledOrders::launch_tiled(
            &simulation.device,
            Tiling::whole(
                ITEMS,
                simulation.device.workgroup as usize,
                simulation.device.workgroup,
            ),
            |_| FulfilledOrdersInputLaunch {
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
        let brokers = gpu.config.broker_directory.actors.len().max(1);
        CompactRequests::launch_tiled(
            device,
            Tiling::whole(ITEMS, brokers, MAX_WORKGROUP_SIZE),
            |_| CompactRequestsInputLaunch {
                config: gpu.config.commercial_launch(),
                buyers,
                scan: parameters.scan,
            },
        );
        AllocateGroups::launch_tiled(
            device,
            Tiling::whole(ITEMS, brokers * device.workgroup as usize, device.workgroup)
                .persistent(device),
            |_| AllocateGroupsInputLaunch {
                config: gpu.config.commercial_launch(),
                parameters: parameters.launch(),
                buyers,
            },
        );
    }

    pub(in crate::simulation) fn request_mask(
        &self,
        gpu: DeviceEconomy<'_>,
        parameters: &EconomyParameters,
    ) {
        let firms = (gpu.config.actors - gpu.config.first_firm) as usize;
        RequestMask::launch_tiled(
            gpu.device,
            Tiling::whole(ITEMS, firms.div_ceil(32).max(1), gpu.device.workgroup),
            |_| RequestMaskInputLaunch {
                config: gpu.config.commercial_launch(),
                parameters: parameters.launch(),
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
            RequestFlags::launch_tiled(
                device,
                Tiling::whole(ITEMS, firms.div_ceil(32), device.workgroup),
                |_| RequestFlagsInputLaunch {
                    config: gpu.config.commercial_launch(),
                    flags: self.prefixes.buffer_arg(),
                },
            );
            parallel::scan(device, &self.prefixes, 0, firms.div_ceil(32));
            EncodeOrders::launch_tiled(
                device,
                Tiling::whole(ITEMS, firms.div_ceil(32), device.workgroup),
                |_| EncodeOrdersInputLaunch {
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
                AmountDispatches::launch_tiled(device, Tiling::whole(ITEMS, 1, 1), |_| {
                    AmountDispatchesInputLaunch {
                        control: self.control.buffer_arg(),
                        dispatches: self.amount_dispatches.buffer_arg(),
                        width: device.workgroup,
                        levels: levels as u32,
                    }
                });
            }
            let dispatch = |level: usize| match device.capabilities.backend {
                Backend::Metal => Tiling::whole(
                    ITEMS,
                    hierarchy.levels.get(level).map_or(1, |l| l.blocks.max(1))
                        * device.workgroup as usize,
                    device.workgroup,
                ),
                _ => {
                    let handle = self.amount_dispatches.handle.clone();
                    let size = handle.size_in_used();
                    Tiling::whole(
                        ITEMS,
                        firms.div_ceil(device.workgroup as usize) * device.workgroup as usize,
                        device.workgroup,
                    )
                    .dispatched(Dispatch::Device(CubeCount::Dynamic(
                        handle
                            .offset_start((level * 12) as u64)
                            .offset_end(size - ((level + 1) * 12) as u64)
                            .binding(),
                    )))
                }
            };
            RequestAmounts::launch_tiled(device, dispatch(0), |_| RequestAmountsInputLaunch {
                config: gpu.config.commercial_launch(),
                scratch: self.scratch.buffer_arg(),
                sums: self.prefixes.buffer_arg(),
                control: self.control.buffer_arg(),
                source,
            });
            for (index, level) in hierarchy.levels.iter().enumerate() {
                ScanAmounts::launch_tiled(device, dispatch(index), |_| ScanAmountsInputLaunch {
                    sums: self.prefixes.buffer_arg(),
                    control: self.control.buffer_arg(),
                    offset: level.offset as u32,
                    bound: level.count as u32,
                    divisor: device.workgroup.pow(index as u32),
                });
            }
            for (index, level) in hierarchy.offset_levels().iter().enumerate().rev() {
                AddAmountOffsets::launch_tiled(device, dispatch(index), |_| {
                    AddAmountOffsetsInputLaunch {
                        sums: self.prefixes.buffer_arg(),
                        control: self.control.buffer_arg(),
                        offset: level.offset as u32,
                        bound: level.count as u32,
                        divisor: device.workgroup.pow(index as u32),
                    }
                });
            }
            AcceptOrders::launch_tiled(device, dispatch(0), |_| AcceptOrdersInputLaunch {
                config: gpu.config.commercial_launch(),
                scratch: self.scratch.buffer_arg(),
                sums: self.prefixes.buffer_arg(),
                control: self.control.buffer_arg(),
                source,
            });
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct FulfilledOrdersInput {
    scratch: Box<[u32]>,
    control: Box<[u32]>,
    result: Box<[u32]>,
    count: u32,
    source: u32,
}

#[derive(CubeType)]
struct FulfilledOrdersTiles {
    scratch: Words,
    control: Box<[u32]>,
    result: Words,
    count: u32,
    source: u32,
}

#[cube]
impl FulfilledOrdersTiles {
    fn of(input: FulfilledOrdersInput) -> FulfilledOrdersTiles {
        FulfilledOrdersTiles {
            scratch: Words::buffer(&input.scratch),
            control: input.control,
            result: Words::buffer(&input.result),
            count: input.count,
            source: input.source,
        }
    }
}

struct FulfilledOrders;

#[cube]
impl Kernel for FulfilledOrders {
    type Input = FulfilledOrdersInput;

    fn execute(input: FulfilledOrdersInput, space: &Partitioning) {
        let mut input = FulfilledOrdersTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let constructed = input.control[CONSTRUCTED_EVENTS_WORD];
                let mut slot = members.unit;
                let mut accepted = 0u32;
                while slot < constructed {
                    let actor = input
                        .scratch
                        .get(SortedOrders::new(input.source, input.count).buyer(slot) as u32);
                    let status = KernelEventStatus::load(
                        &input.scratch,
                        scratch_slot(ScratchRegion::Statuses, input.count, actor),
                    );
                    accepted += u32::cast_from(status.contains(comptime!(EventStatus::Accepted)));
                    slot += members.width;
                }
                let filled = parallel::reduce::<u32>(accepted, comptime!(Reduction::Sum), &members);
                if members.unit == 0 {
                    input.result.set(0u32, constructed);
                    input.result.set(1u32, filled);
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct AmountDispatchesInput {
    control: Box<[u32]>,
    dispatches: Box<[u32]>,
    width: u32,
    levels: u32,
}

#[derive(CubeType)]
struct AmountDispatchesTiles {
    control: Box<[u32]>,
    dispatches: Words,
    width: u32,
    levels: u32,
}

#[cube]
impl AmountDispatchesTiles {
    fn of(input: AmountDispatchesInput) -> AmountDispatchesTiles {
        AmountDispatchesTiles {
            control: input.control,
            dispatches: Words::buffer(&input.dispatches),
            width: input.width,
            levels: input.levels,
        }
    }
}

struct AmountDispatches;

#[cube]
impl Kernel for AmountDispatches {
    type Input = AmountDispatchesInput;

    fn execute(input: AmountDispatchesInput, space: &Partitioning) {
        let mut input = AmountDispatchesTiles::of(input);
        for group in space {
            for _unit in &group {
                let mut count = input.control[CONSTRUCTED_EVENTS_WORD];
                for level in 0..input.levels {
                    count = ceildiv(count, input.width);
                    orders::store_dispatch(&mut input.dispatches, (level * 3) as usize, count);
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct PrepareDiscoveryInput {
    config: EconomySettings,
    dispatches: Box<[u32]>,
    #[cube(comptime)]
    stage: SearchStage,
}

#[derive(CubeType)]
struct PrepareDiscoveryTiles {
    config: EconomyConfig,
    dispatches: Words,
    #[cube(comptime)]
    stage: SearchStage,
}

#[cube]
impl PrepareDiscoveryTiles {
    fn of(input: PrepareDiscoveryInput) -> PrepareDiscoveryTiles {
        PrepareDiscoveryTiles {
            config: EconomyConfig::of(input.config),
            dispatches: Words::buffer(&input.dispatches),
            stage: comptime!(input.stage),
        }
    }
}

struct PrepareDiscovery;

#[cube]
impl Kernel for PrepareDiscovery {
    type Input = PrepareDiscoveryInput;

    fn execute(input: PrepareDiscoveryInput, space: &Partitioning) {
        let mut input = PrepareDiscoveryTiles::of(input);
        for group in space {
            for _unit in &group {
                let count = match comptime!(input.stage) {
                    SearchStage::DiscoverRetryBrokers => retries(&input.config),
                    _ => discoveries(&input.config),
                };
                orders::store_dispatch(&mut input.dispatches, 0, count);
            }
        }
    }
}

#[cube]
fn request_priority(parameters: &EconomyParameters, buyer: u32) -> u32 {
    (buyer + parameters.count - parameters.settlement_rotation) % parameters.count
}

#[cube]
fn rotated_buyer(config: &EconomyConfig, parameters: &EconomyParameters, slot: u32) -> u32 {
    let firms = config.actors - config.first_firm;
    let start = max(parameters.settlement_rotation, config.first_firm) - config.first_firm;
    config.first_firm + (slot + start) % firms
}

#[derive(CubeType, CubeLaunch)]
struct RequestFlagsInput {
    config: EconomySettings,
    flags: Box<[u32]>,
}

#[derive(CubeType)]
struct RequestFlagsTiles {
    config: EconomyConfig,
    flags: Words,
}

#[cube]
impl RequestFlagsTiles {
    fn of(input: RequestFlagsInput) -> RequestFlagsTiles {
        RequestFlagsTiles {
            config: EconomyConfig::of(input.config),
            flags: Words::buffer(&input.flags),
        }
    }
}

struct RequestFlags;

#[cube]
impl Kernel for RequestFlags {
    type Input = RequestFlagsInput;

    fn execute(input: RequestFlagsInput, space: &Partitioning) {
        let mut input = RequestFlagsTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let word = members.item;
                if word < ceildiv(input.config.actors - input.config.first_firm, 32) {
                    let requested =
                        input.config.price_table[request_mask(&input.config) + word as usize];
                    input.flags.set(word, requested.count_ones());
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct EncodeOrdersInput {
    config: EconomySettings,
    scratch: Box<[u32]>,
    prefix: Box<[u32]>,
    control: Box<[u32]>,
    parameters: EconomyParameters,
}

#[derive(CubeType)]
struct EncodeOrdersTiles {
    config: EconomyConfig,
    scratch: Words,
    prefix: Words,
    control: Box<[u32]>,
    parameters: EconomyParameters,
}

#[cube]
impl EncodeOrdersTiles {
    fn of(input: EncodeOrdersInput) -> EncodeOrdersTiles {
        EncodeOrdersTiles {
            config: EconomyConfig::of(input.config),
            scratch: Words::buffer(&input.scratch),
            prefix: Words::buffer(&input.prefix),
            control: input.control,
            parameters: input.parameters,
        }
    }
}

struct EncodeOrders;

#[cube]
impl Kernel for EncodeOrders {
    type Input = EncodeOrdersInput;

    fn execute(input: EncodeOrdersInput, space: &Partitioning) {
        let mut input = EncodeOrdersTiles::of(input);
        input.parameters.refresh(&mut input.config);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let word = members.item;
                let firms = input.config.actors - input.config.first_firm;
                if word < ceildiv(firms, 32) {
                    let requested =
                        input.config.price_table[request_mask(&input.config) + word as usize];
                    let end = input.prefix.get(word);
                    let mut pos = end - requested.count_ones();
                    let mut requests = SetBits::new(requested);
                    while requests.any() {
                        let bit = requests.next();
                        let buyer =
                            rotated_buyer(&input.config, &input.parameters, word * 32 + bit);
                        input.scratch.set(
                            scratch_slot(ScratchRegion::Peers, firms, pos),
                            read(&input.config, buyer, comptime!(Column::Matched))
                                - input.config.first_firm,
                        );
                        input
                            .scratch
                            .set(scratch_slot(ScratchRegion::Buyers, firms, pos), buyer);
                        pos += 1;
                    }
                    if word + 1 == ceildiv(firms, 32) {
                        input.control[CONSTRUCTED_EVENTS_WORD] = end;
                    }
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct RequestAmountsInput {
    config: EconomySettings,
    scratch: Box<[u32]>,
    sums: Box<[u32]>,
    control: Box<[u32]>,
    source: u32,
}

#[derive(CubeType)]
struct RequestAmountsTiles {
    config: EconomyConfig,
    scratch: Words,
    sums: Words,
    control: Box<[u32]>,
    source: u32,
}

#[cube]
impl RequestAmountsTiles {
    fn of(input: RequestAmountsInput) -> RequestAmountsTiles {
        RequestAmountsTiles {
            config: EconomyConfig::of(input.config),
            scratch: Words::buffer(&input.scratch),
            sums: Words::buffer(&input.sums),
            control: input.control,
            source: input.source,
        }
    }
}

struct RequestAmounts;

#[cube]
impl Kernel for RequestAmounts {
    type Input = RequestAmountsInput;

    fn execute(input: RequestAmountsInput, space: &Partitioning) {
        let mut input = RequestAmountsTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let slot = members.item;
                let firms = input.config.actors - input.config.first_firm;
                let count = input.control[CONSTRUCTED_EVENTS_WORD];
                if slot < count {
                    let buyer = input
                        .scratch
                        .get(SortedOrders::new(input.source, firms).buyer(slot) as u32);
                    store_sum(
                        &mut input.sums,
                        slot,
                        u64::cast_from(read(
                            &input.config,
                            buyer,
                            comptime!(Column::RequestQuantity),
                        )),
                    );
                }
            }
        }
    }
}

#[cube]
fn load_sum(sums: &Words, index: u32) -> u64 {
    sums.wide(2 * index)
}

#[cube]
fn store_sum(sums: &mut Words, index: u32, value: u64) {
    sums.set_wide(2 * index, value);
}

#[derive(CubeType, CubeLaunch)]
struct ScanAmountsInput {
    sums: Box<[u32]>,
    control: Box<[u32]>,
    offset: u32,
    bound: u32,
    divisor: u32,
}

#[derive(CubeType)]
struct ScanAmountsTiles {
    sums: Words,
    control: Box<[u32]>,
    offset: u32,
    bound: u32,
    divisor: u32,
}

#[cube]
impl ScanAmountsTiles {
    fn of(input: ScanAmountsInput) -> ScanAmountsTiles {
        ScanAmountsTiles {
            sums: Words::buffer(&input.sums),
            control: input.control,
            offset: input.offset,
            bound: input.bound,
            divisor: input.divisor,
        }
    }
}

struct ScanAmounts;

#[cube]
impl Kernel for ScanAmounts {
    type Input = ScanAmountsInput;

    fn execute(input: ScanAmountsInput, space: &Partitioning) {
        let mut input = ScanAmountsTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let count = ceildiv(input.control[CONSTRUCTED_EVENTS_WORD], input.divisor);
                let block = members.group;
                if count > 1 && block < ceildiv(count, members.width) {
                    let slot = block * members.width + members.unit;
                    let start = input.offset / 2;
                    let mut value = 0u64;
                    if slot < count {
                        value = load_sum(&input.sums, start + slot);
                    }
                    let prefix = parallel::prefix_sum::<u64>(value, &members);
                    if slot < count {
                        store_sum(&mut input.sums, start + slot, prefix.inclusive);
                    }
                    if members.unit == 0 {
                        store_sum(&mut input.sums, start + input.bound + block, prefix.total);
                    }
                    sync_cube();
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct AddAmountOffsetsInput {
    sums: Box<[u32]>,
    control: Box<[u32]>,
    offset: u32,
    bound: u32,
    divisor: u32,
}

#[derive(CubeType)]
struct AddAmountOffsetsTiles {
    sums: Words,
    control: Box<[u32]>,
    offset: u32,
    bound: u32,
    divisor: u32,
}

#[cube]
impl AddAmountOffsetsTiles {
    fn of(input: AddAmountOffsetsInput) -> AddAmountOffsetsTiles {
        AddAmountOffsetsTiles {
            sums: Words::buffer(&input.sums),
            control: input.control,
            offset: input.offset,
            bound: input.bound,
            divisor: input.divisor,
        }
    }
}

struct AddAmountOffsets;

#[cube]
impl Kernel for AddAmountOffsets {
    type Input = AddAmountOffsetsInput;

    fn execute(input: AddAmountOffsetsInput, space: &Partitioning) {
        let mut input = AddAmountOffsetsTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let count = ceildiv(input.control[CONSTRUCTED_EVENTS_WORD], input.divisor);
                let slot = members.item + members.width;
                if slot < count {
                    let start = input.offset / 2;
                    let value = load_sum(&input.sums, start + slot)
                        + load_sum(&input.sums, start + input.bound + slot / members.width - 1);
                    store_sum(&mut input.sums, start + slot, value);
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct AcceptOrdersInput {
    config: EconomySettings,
    scratch: Box<[u32]>,
    sums: Box<[u32]>,
    control: Box<[u32]>,
    source: u32,
}

#[derive(CubeType)]
struct AcceptOrdersTiles {
    config: EconomyConfig,
    scratch: Words,
    sums: Words,
    control: Box<[u32]>,
    source: u32,
}

#[cube]
impl AcceptOrdersTiles {
    fn of(input: AcceptOrdersInput) -> AcceptOrdersTiles {
        AcceptOrdersTiles {
            config: EconomyConfig::of(input.config),
            scratch: Words::buffer(&input.scratch),
            sums: Words::buffer(&input.sums),
            control: input.control,
            source: input.source,
        }
    }
}

struct AcceptOrders;

#[cube]
impl Kernel for AcceptOrders {
    type Input = AcceptOrdersInput;

    fn execute(input: AcceptOrdersInput, space: &Partitioning) {
        let input = AcceptOrdersTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let slot = members.item;
                if slot < input.control[CONSTRUCTED_EVENTS_WORD] {
                    let sorted = SortedOrders::new(
                        input.source,
                        input.config.actors - input.config.first_firm,
                    );
                    let key = input.scratch.get(sorted.peer(slot) as u32);
                    let buyer = input.scratch.get(sorted.buyer(slot) as u32);
                    let broker = input.config.first_firm + key;
                    let mut first = slot;
                    if slot > 0 && input.scratch.get(sorted.peer(slot - 1) as u32) == key {
                        let mut lower = 0u32;
                        while lower < first {
                            let mid = lower + (first - lower) / 2;
                            let preceding = input.scratch.get(sorted.peer(mid) as u32) < key;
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
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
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
fn requested_broker(config: &EconomyConfig, buyer: u32) -> u32 {
    let mut broker = no_actor();
    if buyer >= config.first_firm && buyer < config.actors {
        broker = read(config, buyer, comptime!(Column::Matched));
    }
    select(broker < config.actors, broker, NO_ACTOR)
}

#[cube]
fn requested(config: &EconomyConfig, buyer: u32, broker: u32) -> bool {
    read(config, buyer, comptime!(Column::Matched)) == broker
}

#[derive(CubeType)]
struct RequestCounts {
    buyers: Shared<[u32]>,
    brokers: Shared<[u32]>,
    present: Shared<[u32]>,
    keys: Shared<[u32]>,
    compacted: Shared<[u32]>,
    broker: u32,
    own: u32,
    listed: u32,
    #[cube(comptime)]
    scan: parallel::ScanMode,
}

#[cube]
impl RequestCounts {
    fn new(broker: u32, #[comptime] scan: parallel::ScanMode) -> Self {
        RequestCounts {
            buyers: Shared::<[u32]>::new_slice(comptime!(LIST_BATCH as usize)),
            brokers: Shared::<[u32]>::new_slice(comptime!(LIST_BATCH as usize)),
            present: Shared::<[u32]>::new_slice(comptime!(LIST_BATCH as usize)),
            keys: Shared::<[u32]>::new_slice(comptime!(LIST_BATCH as usize)),
            compacted: Shared::<[u32]>::new_slice(comptime!(LIST_BATCH as usize)),
            broker,
            own: 0,
            listed: 0,
            scan,
        }
    }
}

#[cube]
impl BatchVisitor for RequestCounts {
    fn load(&mut self, config: &EconomyConfig, slot: u32, entry: u32) {
        let broker = requested_broker(config, entry);
        self.buyers[slot as usize] = entry;
        self.brokers[slot as usize] = broker;
        self.present[slot as usize] = u32::cast_from(broker != NO_ACTOR);
    }

    fn consume(&mut self, config: &EconomyConfig, count: u32, members: &Members) {
        let prefix = batch_prefix(
            &self.present,
            count,
            comptime!(LIST_BATCH),
            comptime!(self.scan),
            members,
        );
        let mut at = prefix.base;
        for offset in 0..prefix.span {
            let slot = min(
                members.unit * prefix.span + offset,
                comptime!(LIST_BATCH) - 1,
            );
            if members.unit * prefix.span + offset < count && self.present[slot as usize] == 1 {
                self.keys[at as usize] = self.brokers[slot as usize];
                self.compacted[at as usize] = self.buyers[slot as usize];
                at += 1;
            }
        }
        sync_cube();
        for index in 0..prefix.total {
            self.own += u32::cast_from(self.keys[index as usize] == self.broker);
        }
        if members.group == 0 {
            let entries = PriceTable::new(config).list_entries(comptime!(BrokerList::Requests));
            let mut index = members.unit;
            while index < prefix.total {
                config.price_table.store_word(
                    entries + (self.listed + index) as usize,
                    self.compacted[index as usize],
                );
                index += members.width;
            }
        }
        self.listed += prefix.total;
    }
}

#[derive(CubeType, CubeLaunch)]
struct CompactRequestsInput {
    config: EconomySettings,
    #[cube(comptime)]
    buyers: SearchBuyers,
    #[cube(comptime)]
    scan: parallel::ScanMode,
}

#[derive(CubeType)]
struct CompactRequestsTiles {
    config: EconomyConfig,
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
        let input = CompactRequestsTiles::of(input);
        let config = &input.config;
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let broker = lane_broker(config, members.item);
                let count = config.price_table
                    [counter(config, comptime!(RequestQueue::of(input.buyers).count))];
                let mut requests = RequestCounts::new(broker, comptime!(input.scan));
                visit_queue::<RequestCounts>(
                    config,
                    queue(config),
                    count,
                    &mut requests,
                    comptime!(LIST_BATCH),
                    &members,
                );
                if broker < config.actors {
                    config.commercial().brokers.store_word(
                        broker_field(
                            config,
                            broker,
                            comptime!(RequestQueue::of(input.buyers).size),
                        ),
                        requests.own,
                    );
                }
                if members.item == 0 {
                    let table = PriceTable::new(config);
                    let header = table.list(comptime!(BrokerList::Requests));
                    config
                        .price_table
                        .store_word(header + comptime!(ListHeader::CAPACITY), requests.listed);
                    config
                        .price_table
                        .store_word(header + comptime!(ListHeader::BLOCKS), 1u32);
                    config.price_table.store_word(
                        table.list_counts(comptime!(BrokerList::Requests)),
                        requests.listed,
                    );
                    if comptime!(input.buyers == SearchBuyers::BrokerRetries) {
                        config.price_table.store_word(
                            counter(config, comptime!(Counter::RetryRequests)),
                            requests.listed,
                        );
                    }
                }
            }
        }
    }
}

#[derive(CubeType)]
struct BrokerRequests {
    buyers: Shared<[u32]>,
    count: u32,
}

#[cube]
impl BrokerRequests {
    fn gather(
        config: &EconomyConfig,
        list: &BlockList,
        broker: u32,
        #[comptime] scan: parallel::ScanMode,
        members: &Members,
    ) -> BrokerRequests {
        let mut buyers = Shared::<[u32]>::new_slice(comptime!(SMALL_BATCH as usize));
        let entries = list.count(config, 0);
        let mut count = 0u32;
        let mut done = 0u32;
        while done < entries {
            let index = done + members.unit;
            let buyer = select(
                index < entries,
                list.entry(config, 0, min(index, max(entries, 1) - 1)),
                NO_ACTOR,
            );
            let own = index < entries
                && requested(
                    config,
                    select(index < entries, buyer, config.first_firm),
                    broker,
                );
            let prefix = parallel::scan_prefix(u32::cast_from(own), scan, members);
            let at = count + prefix.inclusive - 1;
            if own && at < comptime!(SMALL_BATCH) {
                buyers[at as usize] = buyer;
            }
            count += prefix.total;
            done += members.width;
        }
        sync_cube();
        BrokerRequests { buyers, count }
    }
}

#[derive(CubeType)]
struct RequestTotals {
    units: Wide,
    fees: Wide,
}

#[cube]
impl RequestTotals {
    fn none() -> Self {
        RequestTotals {
            units: Wide::zero(),
            fees: Wide::zero(),
        }
    }

    fn add(&mut self, config: &EconomyConfig, buyer: u32, broker: u32) {
        let work = RequestedWork::of(config, buyer, broker);
        self.units.add(native(work.units));
        self.fees.add(native(work.fee));
    }

    fn store(&self, config: &EconomyConfig, broker: u32, members: &Members) {
        let units = self.units.total(members);
        let fees = self.fees.total(members);
        if members.unit == 0 {
            let row = broker_row(config, broker);
            let brokers = &config.commercial().brokers;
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
            brokers.store_word(
                row + comptime!(BrokerField::RequestedOverflow as usize),
                units.overflow | fees.overflow,
            );
        }
    }
}

#[cube]
fn allocate_tile(
    config: &EconomyConfig,
    requests: &BrokerRequests,
    parameters: &EconomyParameters,
    broker: u32,
    labor: &BrokerLabor,
    totals: &mut RequestTotals,
    members: &Members,
) {
    let mut priorities = Shared::<[u32]>::new_slice(comptime!(SMALL_BATCH as usize));
    let mut amounts = Shared::<[u32]>::new_slice(comptime!(SMALL_BATCH as usize));
    let count = requests.count;
    let mut buyer = 0u32;
    let mut priority = 0u32;
    let mut wanted = 0u32;
    if members.unit < count {
        buyer = requests.buyers[members.unit as usize];
        priority = request_priority(parameters, buyer);
        wanted = read(config, buyer, comptime!(Column::RequestQuantity));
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
        totals.add(config, buyer, broker);
        apply(
            config,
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
    list: &BlockList,
    parameters: &EconomyParameters,
    broker: u32,
    labor: &BrokerLabor,
    totals: &mut RequestTotals,
    members: &Members,
) {
    let mut low = 0u32;
    let mut high = parameters.count;
    let mut before = 0u64;
    let mut preceding = 0u32;
    while low < high {
        let pivot = low + (high - low) / 2;
        let mut units = 0u64;
        let mut orders = 0u32;
        let mut index = members.unit;
        while index < list.count(config, 0) {
            let buyer = list.entry(config, 0, index);
            let selected =
                requested(config, buyer, broker) && request_priority(parameters, buyer) <= pivot;
            units += select(
                selected,
                u64::cast_from(read(config, buyer, comptime!(Column::RequestQuantity))),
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
    let mut index = members.unit;
    while index < list.count(config, 0) {
        let buyer = list.entry(config, 0, index);
        if requested(config, buyer, broker) {
            let priority = request_priority(parameters, buyer);
            let wanted = read(config, buyer, comptime!(Column::RequestQuantity));
            let partial = labor.grant(before, preceding, wanted);
            totals.add(config, buyer, broker);
            apply(
                config,
                buyer,
                broker,
                select(priority == low, partial, select(priority < low, wanted, 0)),
            );
        }
        index += members.width;
    }
}

#[derive(CubeType, CubeLaunch)]
struct AllocateGroupsInput {
    config: EconomySettings,
    parameters: EconomyParameters,
    #[cube(comptime)]
    buyers: SearchBuyers,
}

#[derive(CubeType)]
struct AllocateGroupsTiles {
    config: EconomyConfig,
    parameters: EconomyParameters,
    #[cube(comptime)]
    buyers: SearchBuyers,
}

#[cube]
impl AllocateGroupsTiles {
    fn of(input: AllocateGroupsInput) -> AllocateGroupsTiles {
        AllocateGroupsTiles {
            config: EconomyConfig::of(input.config),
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
        let parameters = &input.parameters;
        for group in active_walk(space, config.brokers) {
            for unit in &group {
                let members = Members::of(space, &unit);
                let broker = broker_at(config, members.group);
                let size = config.commercial().brokers[broker_field(
                    config,
                    broker,
                    comptime!(RequestQueue::of(input.buyers).size),
                )];
                if size > 0 {
                    allocate_broker(
                        config,
                        parameters,
                        broker,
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
    parameters: &EconomyParameters,
    broker: u32,
    #[comptime] buyers: SearchBuyers,
    members: &Members,
) {
    let list = BlockList::open(config, comptime!(BrokerList::Requests));
    let requests =
        BrokerRequests::gather(config, &list, broker, comptime!(parameters.scan), members);
    let labor = BrokerLabor::load(config, broker);
    let mut totals = RequestTotals::none();
    if requests.count <= min(members.width, comptime!(SMALL_BATCH)) {
        allocate_tile(
            config,
            &requests,
            parameters,
            broker,
            &labor,
            &mut totals,
            members,
        );
    } else {
        allocate_list(
            config,
            &list,
            parameters,
            broker,
            &labor,
            &mut totals,
            members,
        );
    }
    if comptime!(buyers == SearchBuyers::Prepared) {
        totals.store(config, broker, members);
    }
}

#[derive(CubeType, CubeLaunch)]
struct RequestMaskInput {
    config: EconomySettings,
    parameters: EconomyParameters,
}

#[derive(CubeType)]
struct RequestMaskTiles {
    config: EconomyConfig,
    parameters: EconomyParameters,
}

#[cube]
impl RequestMaskTiles {
    fn of(input: RequestMaskInput) -> RequestMaskTiles {
        RequestMaskTiles {
            config: EconomyConfig::of(input.config),
            parameters: input.parameters,
        }
    }
}

struct RequestMask;

#[cube]
impl Kernel for RequestMask {
    type Input = RequestMaskInput;

    fn execute(input: RequestMaskInput, space: &Partitioning) {
        let mut input = RequestMaskTiles::of(input);
        input.parameters.refresh(&mut input.config);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let word = members.item;
                let firms = input.config.actors - input.config.first_firm;
                if word < ceildiv(firms, 32) {
                    let mut mask = 0u32;
                    for bit in 0..32u32 {
                        let priority = word * 32 + bit;
                        let buyer = rotated_buyer(&input.config, &input.parameters, priority);
                        mask |= u32::cast_from(
                            priority < firms
                                && read(&input.config, buyer, comptime!(Column::Matched))
                                    < input.config.actors,
                        ) << bit;
                    }
                    input
                        .config
                        .price_table
                        .store_word(request_mask(&input.config) + word as usize, mask);
                }
            }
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
