use super::*;
use crate::simulation::storage::layout::{SpatialSegment, SpatialSegments};
use crate::simulation::storage::rows::WordWindow;
use crate::simulation::system::{Kernel, Partitioning, Tiling};

#[derive(CubeType, CubeLaunch)]
struct DispatchInput {
    control: Box<[Atomic<u32>]>,
    dispatches: Box<[u32]>,
    progress: Box<[Atomic<u32>]>,
    workgroup: u32,
    config: EconomySettings,
    parameters: FreightParameters,
    spatial: Box<[u32]>,
    #[cube(comptime)]
    resource_selection: ResourceSelection,
}

#[derive(CubeType)]
struct DispatchTiles {
    control: Box<[Atomic<u32>]>,
    dispatches: Words,
    progress: Box<[Atomic<u32>]>,
    workgroup: u32,
    config: EconomyConfig,
    parameters: FreightParameters,
    spatial: Words,
    #[cube(comptime)]
    resource_selection: ResourceSelection,
}

#[cube]
impl DispatchTiles {
    fn of(input: DispatchInput) -> DispatchTiles {
        DispatchTiles {
            control: input.control,
            dispatches: Words::buffer(&input.dispatches),
            progress: input.progress,
            workgroup: input.workgroup,
            config: EconomyConfig::of(input.config),
            parameters: input.parameters,
            spatial: Words::buffer(&input.spatial),
            resource_selection: comptime!(input.resource_selection),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResourceSelection {
    AllFirms,
    MarketSuppliers,
    RoutedInputs,
}

struct FreightDispatch;

#[cube]
impl Kernel for FreightDispatch {
    type Input = DispatchInput;

    fn execute(input: DispatchInput, space: &Partitioning) {
        let mut input = DispatchTiles::of(input);
        input.parameters.refresh(&input.config);
        for group in space {
            for _unit in &group {
                let active = input.control[CONSTRUCTED_EVENTS_WORD].load();
                let layout = FreightParticipants::new(
                    &input.config,
                    &input.spatial,
                    input.parameters.good,
                    active,
                    comptime!(input.resource_selection),
                );
                let resources =
                    layout.sellers + layout.carriers + input.config.railway.region_count;
                let routed = comptime!(input.resource_selection != ResourceSelection::RoutedInputs)
                    || input.control[crate::simulation::economy::market::search::INPUT_RAIL_WORD]
                        .load()
                        > 0;
                if !routed {
                    input.progress[comptime!(Wave::Initial.progress())].store(0);
                    input.progress[comptime!(Wave::Retry.progress())].store(0);
                }
                orders::store_dispatch(
                    &mut input.dispatches,
                    RESOURCE_DISPATCH,
                    select(routed, ceildiv(max(resources, 1), input.workgroup), 0),
                );
                orders::store_dispatch(
                    &mut input.dispatches,
                    INITIALIZE_DISPATCH,
                    select(
                        routed,
                        ceildiv(max(max(resources, active), 1), input.workgroup),
                        0,
                    ),
                );
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct QueueInput {
    progress: Box<[Atomic<u32>]>,
    control: Box<[Atomic<u32>]>,
    dispatches: Box<[u32]>,
    workgroup: u32,
    #[cube(comptime)]
    execution: Execution,
}

#[derive(CubeType)]
struct QueueTiles {
    progress: Box<[Atomic<u32>]>,
    control: Box<[Atomic<u32>]>,
    dispatches: Words,
    workgroup: u32,
    #[cube(comptime)]
    execution: Execution,
}

#[cube]
impl QueueTiles {
    fn of(input: QueueInput) -> QueueTiles {
        QueueTiles {
            progress: input.progress,
            control: input.control,
            dispatches: Words::buffer(&input.dispatches),
            workgroup: input.workgroup,
            execution: comptime!(input.execution),
        }
    }
}

struct FreightQueue;

#[cube]
impl Kernel for FreightQueue {
    type Input = QueueInput;

    fn execute(input: QueueInput, space: &Partitioning) {
        let mut input = QueueTiles::of(input);
        for group in space {
            for _unit in &group {
                let mut groups = 0u32;
                let enabled =
                    execution_enabled(&input.progress, &input.control, comptime!(input.execution));
                if enabled {
                    let count = input.progress[comptime!(input.execution.wave().progress())].load();
                    input.progress[CLAIM_COUNT].store(0);
                    input.progress[CLAIM_COUNT + 1].store(0);
                    input.progress[CLAIM_CURSOR].store(0);
                    groups = ceildiv(count, input.workgroup);
                }
                orders::store_dispatch(&mut input.dispatches, BOOKING_DISPATCH, groups);
                if comptime!(input.execution == Execution::Buffered(Wave::Retry)) {
                    for word in 0..3u32 {
                        let empty = select(word == 0, 0u32, 1u32);
                        let resources = input.dispatches.get(RESOURCE_DISPATCH as u32 + word);
                        input.dispatches.set(
                            RETRY_RESOURCE_DISPATCH as u32 + word,
                            select(enabled, resources, empty),
                        );
                    }
                }
            }
        }
    }
}

pub(super) struct SettleFreight;

#[derive(Clone, Copy)]
pub struct FreightLaunch<'a> {
    pub spatial: &'a CubeTensor,
    pub proposals: &'a CubeTensor,
    pub scratch: &'a CubeTensor,
    pub control: &'a CubeTensor,
    pub parameters: &'a EconomyParameters,
}

#[cfg(test)]
impl<'a> FreightLaunch<'a> {
    pub fn of(
        simulation: &'a crate::simulation::Simulation,
        parameters: &'a EconomyParameters,
    ) -> Self {
        Self {
            spatial: &simulation.economy.spatial,
            proposals: &simulation.market.work.proposals,
            scratch: &simulation.market.work.scratch,
            control: &simulation.economy.control,
            parameters,
        }
    }
}

#[cfg(test)]
pub fn launch(economy: DeviceEconomy<'_>, work: FreightLaunch<'_>, stage: Stage) {
    launch_buffered(
        economy,
        work,
        stage,
        Execution::Immediate(Wave::Initial),
        ResourceSelection::AllFirms,
    );
}

pub fn launch_buffered(
    DeviceEconomy {
        device,
        state,
        actors,
        config,
    }: DeviceEconomy<'_>,
    FreightLaunch {
        spatial,
        proposals,
        scratch,
        control,
        parameters,
    }: FreightLaunch<'_>,
    stage: Stage,
    execution: Execution,
    resource_selection: ResourceSelection,
) -> usize {
    let buffers = &config.railway.freight;
    if let Stage::Snapshot = stage {
        FreightDispatch::launch_tiled(device, Tiling::whole(ITEMS, 1, 1), |_| {
            DispatchInputLaunch {
                control: control.buffer_arg(),
                dispatches: buffers.dispatches.buffer_arg(),
                progress: buffers.progress.buffer_arg(),
                workgroup: device.workgroup,
                config: config.launch(),
                parameters: parameters.into(),
                spatial: spatial.buffer_arg(),
                resource_selection,
            }
        });
    }
    match StageRoute::from(stage) {
        StageRoute::SortClaims => claims::sort_buffered(device, buffers, control, execution),
        StageRoute::AdmitClaims => {
            admit_claims(device, buffers, control, execution);
            1
        }
        StageRoute::Queue => {
            FreightQueue::launch_tiled(device, Tiling::whole(ITEMS, 1, 1), |_| QueueInputLaunch {
                progress: buffers.progress.buffer_arg(),
                control: control.buffer_arg(),
                dispatches: buffers.dispatches.buffer_arg(),
                workgroup: device.workgroup,
                execution,
            });
            1
        }
        StageRoute::Kernel(stage) => {
            SettleFreight::launch_tiled(
                device,
                settlement_dispatch(device, config, parameters, stage, execution),
                |_| FreightSettlementInputLaunch {
                    state: state.buffer_arg(),
                    actors: actors.buffer_arg(),
                    spatial: spatial.buffer_arg(),
                    config: config.launch(),
                    proposals: proposals.buffer_arg(),
                    scratch: scratch.buffer_arg(),
                    control: control.buffer_arg(),
                    resources: buffers.resources.buffer_arg(),
                    accounts: buffers.accounts.buffer_arg(),
                    bookings: buffers.bookings.buffer_arg(),
                    queue: buffers.queue.buffer_arg(),
                    claims: buffers.claims.buffer_arg(),
                    claim_source: claims::settlement_source(buffers),
                    claim_offsets: claims::offsets_start(buffers.claim_capacity),
                    progress: buffers.progress.buffer_arg(),
                    parameters: parameters.into(),
                    stage,
                    resource_selection: match resource_selection {
                        ResourceSelection::RoutedInputs => ResourceSelection::MarketSuppliers,
                        selection => selection,
                    },
                    execution,
                },
            );
            1 + usize::from(stage == KernelStage::Snapshot)
        }
    }
}

fn settlement_dispatch(
    device: &Device,
    config: &Configuration,
    parameters: &EconomyParameters,
    stage: KernelStage,
    execution: Execution,
) -> Tiling {
    let buffers = &config.railway.freight;
    let active_groups = parameters.count.div_ceil(device.workgroup) as usize;
    let seller_bound = match parameters.good {
        good if good == Good::Bread as u32 || good == Good::Grain as u32 => {
            parameters.count as usize
        }
        _ => 0,
    };
    let resource_groups = (config.railway.firms as usize
        + config.railway.topology.region_count as usize
        + seller_bound)
        .div_ceil(device.workgroup as usize);
    let initialize_groups = resource_groups.max(active_groups);
    match (execution, stage) {
        (Execution::Buffered(_), KernelStage::EmitClaims) => orders::dispatch(
            &buffers.dispatches,
            CLAIM_ACTIVE_DISPATCH,
            Tiling::whole(
                ITEMS,
                active_groups * device.workgroup as usize,
                device.workgroup,
            ),
        ),
        (Execution::Buffered(_), KernelStage::Resolve) => orders::dispatch(
            &buffers.dispatches,
            CLAIM_RESOURCE_DISPATCH,
            Tiling::whole(
                ITEMS,
                resource_groups * device.workgroup as usize,
                device.workgroup,
            ),
        ),
        (_, KernelStage::Propose | KernelStage::EmitClaims | KernelStage::Commit) => {
            orders::dispatch(
                &buffers.dispatches,
                BOOKING_DISPATCH,
                Tiling::whole(
                    ITEMS,
                    active_groups * device.workgroup as usize,
                    device.workgroup,
                ),
            )
        }
        (
            Execution::Buffered(Wave::Retry),
            KernelStage::Reset | KernelStage::CountClaims | KernelStage::Release,
        ) => orders::dispatch(
            &buffers.dispatches,
            RETRY_RESOURCE_DISPATCH,
            Tiling::whole(
                ITEMS,
                resource_groups * device.workgroup as usize,
                device.workgroup,
            ),
        ),
        (_, KernelStage::Initialize) => orders::dispatch(
            &buffers.dispatches,
            INITIALIZE_DISPATCH,
            Tiling::whole(
                ITEMS,
                initialize_groups * device.workgroup as usize,
                device.workgroup,
            ),
        ),
        (_, KernelStage::ClaimOffsets) => Tiling::whole(
            ITEMS,
            (config.actors + config.railway.topology.region_count) as usize + 1,
            device.workgroup,
        ),
        _ => orders::dispatch(
            &buffers.dispatches,
            RESOURCE_DISPATCH,
            Tiling::whole(
                ITEMS,
                resource_groups * device.workgroup as usize,
                device.workgroup,
            ),
        ),
    }
}

#[derive(CubeType)]
struct FreightParticipants {
    indexed: bool,
    sellers: u32,
    carriers: u32,
}

#[cube]
impl FreightParticipants {
    fn new(
        config: &EconomyConfig,
        spatial: &Words,
        good: u32,
        active: u32,
        #[comptime] selection: ResourceSelection,
    ) -> Self {
        let sites = SpatialView::new(spatial, config);
        let firms = sites.firm_count();
        let home = good == comptime!(Good::Bread as u32) || good == comptime!(Good::Grain as u32);
        let suppliers = sites.seller_count();
        let indexed = comptime!(selection != ResourceSelection::AllFirms)
            && !home
            && good != comptime!(Good::Railway as u32)
            && suppliers + config.railway.company_count < firms;
        FreightParticipants {
            indexed,
            sellers: select(indexed, suppliers, firms),
            carriers: select(
                indexed,
                config.railway.company_count,
                select(home, active, 0),
            ),
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct AdmissionInput {
    workgroup: u32,
    tile: u32,
    control: Box<[Atomic<u32>]>,
    progress: Box<[Atomic<u32>]>,
    dispatches: Box<[u32]>,
    capacity: u32,
    #[cube(comptime)]
    execution: Execution,
}

#[derive(CubeType)]
struct AdmissionTiles {
    workgroup: u32,
    tile: u32,
    control: Box<[Atomic<u32>]>,
    progress: Box<[Atomic<u32>]>,
    dispatches: Words,
    capacity: u32,
    #[cube(comptime)]
    execution: Execution,
}

#[cube]
impl AdmissionTiles {
    fn of(input: AdmissionInput) -> AdmissionTiles {
        AdmissionTiles {
            workgroup: input.workgroup,
            tile: input.tile,
            control: input.control,
            progress: input.progress,
            dispatches: Words::buffer(&input.dispatches),
            capacity: input.capacity,
            execution: comptime!(input.execution),
        }
    }
}

pub(super) fn admit_claims(
    device: &Device,
    buffers: &Buffers,
    control: &CubeTensor,
    execution: Execution,
) {
    FreightAdmission::launch_tiled(device, Tiling::whole(ITEMS, 1, 1), |_| {
        AdmissionInputLaunch {
            control: control.buffer_arg(),
            progress: buffers.progress.buffer_arg(),
            dispatches: buffers.dispatches.buffer_arg(),
            capacity: buffers.claim_capacity as u32,
            workgroup: device.workgroup,
            tile: buffers.sorting.tile() as u32,
            execution,
        }
    });
}

struct FreightAdmission;

#[cube]
impl Kernel for FreightAdmission {
    type Input = AdmissionInput;

    fn execute(input: AdmissionInput, space: &Partitioning) {
        let mut input = AdmissionTiles::of(input);
        for group in space {
            for _unit in &group {
                let mut count = 0u32;
                if execution_enabled(&input.progress, &input.control, comptime!(input.execution)) {
                    let demand = AtomicBalance::at(&input.progress, CLAIM_COUNT).load();
                    count = demand.extract(LOW_WORD);
                    if comptime!(matches!(input.execution, Execution::Buffered(_)))
                        && lt(ticks(input.capacity, 0), demand)
                    {
                        input.control[crate::simulation::storage::flags::CLAIM_CAPACITY_LOW_WORD]
                            .store(count);
                        input.control[crate::simulation::storage::flags::CLAIM_CAPACITY_HIGH_WORD]
                            .store(demand.extract(HIGH_WORD));
                        input.control[crate::simulation::storage::flags::FAULT_WORD]
                            .fetch_or(comptime!(FaultFlags::CLAIM_CAPACITY.bits()));
                        AtomicBalance::at(&input.progress, CLAIM_COUNT).store(zero());
                        count = 0;
                    }
                }
                orders::store_dispatch(
                    &mut input.dispatches,
                    BLOCK_SORT_DISPATCH,
                    ceildiv(count, input.tile),
                );
                orders::store_dispatch(
                    &mut input.dispatches,
                    MERGE_SORT_DISPATCH,
                    ceildiv(count, input.workgroup),
                );
                if comptime!(matches!(input.execution, Execution::Buffered(_))) {
                    for word in 0..3u32 {
                        let empty = select(word == 0, 0u32, 1u32);
                        let mut active = empty;
                        let mut resources = empty;
                        if count > 0 {
                            active = input.dispatches.get(BOOKING_DISPATCH as u32 + word);
                            resources = input.dispatches.get(RESOURCE_DISPATCH as u32 + word);
                        }
                        input
                            .dispatches
                            .set(CLAIM_ACTIVE_DISPATCH as u32 + word, active);
                        input
                            .dispatches
                            .set(CLAIM_RESOURCE_DISPATCH as u32 + word, resources);
                    }
                }
            }
        }
    }
}

#[cube]
impl FreightSettlementTiles {
    pub(super) fn resource(&self, index: u32) -> u32 {
        let actors = &self.actors;
        let segments = SpatialSegments::new(
            self.config.spatial_side * self.config.spatial_side,
            self.config.actors,
        );
        let active = self.parameters.active(&self.control);
        let layout = FreightParticipants::new(
            &self.config,
            &self.spatial,
            self.parameters.good,
            active,
            comptime!(self.resource_selection),
        );
        let mut resource = u32::new(comptime!(i64::from(u32::MAX)));
        if index < layout.sellers {
            let members = select(
                layout.indexed,
                segments.members(SpatialSegment::Sellers),
                segments.members(SpatialSegment::Firms),
            );
            resource = WordWindow::at(&self.spatial, members).get(index);
        } else if index < layout.sellers + layout.carriers {
            let slot = index - layout.sellers;
            if layout.indexed {
                resource = self.config.railway.company(slot, CompanyRecord::FIRM);
            } else {
                let sorted = SortedOrders::new(self.parameters.sort_source, self.parameters.count);
                let seller = self.scratch.get(sorted.peer(slot));
                let mut first = true;
                if slot > 0 {
                    first = self.scratch.get(sorted.peer(slot - 1)) != seller;
                }
                if first && actors.kind(seller).is_household() {
                    resource = seller;
                }
            }
        } else {
            resource = self.config.actors + index - layout.sellers - layout.carriers;
        }
        resource
    }
}
