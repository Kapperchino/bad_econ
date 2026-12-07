use super::owners::used_share_chunks;
use super::*;
use crate::simulation::storage::layout::{SpatialSegment, SpatialSegments};
use crate::simulation::storage::rows::WordWindow;
use crate::simulation::storage::tiles::{SharedWords, SharedWordsExpand};
use crate::simulation::system::{Kernel, Partitioning, Tiling};

#[derive(CubeType, CubeLaunch)]
struct DispatchInput {
    control: Box<[u32]>,
    dispatches: Box<[u32]>,
    progress: Box<[u32]>,
    workgroup: u32,
    config: EconomySettings,
    parameters: FreightParameters,
    spatial: Box<[u32]>,
    #[cube(comptime)]
    resource_selection: ResourceSelection,
}

#[derive(CubeType)]
struct DispatchTiles {
    control: Box<[u32]>,
    dispatches: Words,
    progress: Box<[u32]>,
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
                let active = input.control[CONSTRUCTED_EVENTS_WORD];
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
                        > 0;
                if !routed {
                    input.progress[comptime!(Wave::Initial.progress())] = 0;
                    input.progress[comptime!(Wave::Retry.progress())] = 0;
                }
                orders::store_dispatch(
                    &mut input.dispatches,
                    RESOURCE_DISPATCH,
                    select(routed, ceildiv(max(resources, 1), input.workgroup), 0),
                );
                let initialized = select(
                    routed,
                    ceildiv(max(max(resources, active), 1), input.workgroup),
                    0,
                );
                orders::store_dispatch(&mut input.dispatches, INITIALIZE_DISPATCH, initialized);
                orders::store_dispatch(&mut input.dispatches, RETRY_RESOURCE_DISPATCH, 0);
                ledger_dispatch(&input.progress, QUEUE_SCATTER_DISPATCH, max(initialized, 1));
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct QueueInput {
    progress: Box<[u32]>,
    control: Box<[u32]>,
    workgroup: u32,
    chunks: u32,
    #[cube(comptime)]
    execution: Execution,
}

struct FreightQueue;

#[cube]
impl Kernel for FreightQueue {
    type Input = QueueInput;

    fn execute(input: QueueInput, space: &Partitioning) {
        for group in space {
            for _unit in &group {
                queue_bookings(
                    &input.progress,
                    &input.control,
                    input.workgroup,
                    input.chunks,
                    comptime!(input.execution),
                );
            }
        }
    }
}

#[cube]
fn ledger_dispatch(progress: &[u32], #[comptime] slot: usize, groups: u32) {
    let base = comptime!((LEDGER_DISPATCH + slot) as u32);
    progress.store_word(
        (base + comptime!(orders::DispatchGroups::X as u32)) as usize,
        min(groups, 65535),
    );
    progress.store_word(
        (base + comptime!(orders::DispatchGroups::Y as u32)) as usize,
        ceildiv(max(groups, 1), 65535),
    );
    progress.store_word(
        (base + comptime!(orders::DispatchGroups::Z as u32)) as usize,
        1u32,
    );
}

#[cube]
fn ledger_word(progress: &[u32], #[comptime] slot: usize, word: u32) -> u32 {
    progress[(comptime!((LEDGER_DISPATCH + slot) as u32) + word) as usize]
}

#[cube]
fn copy_ledger_dispatch(progress: &[u32], #[comptime] source: usize, #[comptime] target: usize) {
    for word in 0..3u32 {
        progress.store_word(
            (comptime!((LEDGER_DISPATCH + target) as u32) + word) as usize,
            ledger_word(progress, source, word),
        );
    }
}

#[cube]
fn empty_ledger_dispatch(progress: &[u32], #[comptime] target: usize) {
    for word in 0..3u32 {
        progress.store_word(
            (comptime!((LEDGER_DISPATCH + target) as u32) + word) as usize,
            select(word == 0, 0u32, 1u32),
        );
    }
}

#[cube]
pub(super) fn queue_bookings(
    progress: &[u32],
    control: &[u32],
    workgroup: u32,
    chunks: u32,
    #[comptime] execution: Execution,
) {
    let mut groups = 0u32;
    let mut shares = 0u32;
    let enabled = execution_enabled(progress, control, execution);
    if enabled {
        let count = progress[comptime!(execution.wave().progress())];
        progress.store_word(CLAIM_COUNT, 0);
        progress.store_word(CLAIM_COUNT + 1, 0);
        progress.store_word(CLAIM_CURSOR, 0);
        groups = ceildiv(count, workgroup);
        shares = used_share_chunks(count, chunks);
    }
    ledger_dispatch(progress, BOOKING_DISPATCH, groups);
    ledger_dispatch(progress, CLAIM_TOTAL_DISPATCH, max(groups, 1));
    ledger_dispatch(progress, SHARE_DISPATCH, shares);
    if comptime!(execution == Execution::Buffered(Wave::Retry)) {
        if enabled {
            copy_ledger_dispatch(progress, RESOURCE_DISPATCH, RETRY_RESOURCE_DISPATCH);
        } else {
            empty_ledger_dispatch(progress, RETRY_RESOURCE_DISPATCH);
        }
    }
}

#[cube]
pub(super) fn admit_bookings(
    progress: &[u32],
    control: &[u32],
    terms: &AdmissionTerms,
    #[comptime] execution: Execution,
) {
    let mut count = 0u32;
    if execution_enabled(progress, control, execution) {
        let demand = WordBalance::at(progress, CLAIM_COUNT).load();
        count = demand.extract(LOW_WORD);
        if comptime!(matches!(execution, Execution::Buffered(_)))
            && lt(ticks(terms.capacity, 0), demand)
        {
            control.store_word(
                crate::simulation::storage::flags::CLAIM_CAPACITY_LOW_WORD,
                count,
            );
            control.store_word(
                crate::simulation::storage::flags::CLAIM_CAPACITY_HIGH_WORD,
                demand.extract(HIGH_WORD),
            );
            KernelFaults::new(comptime!(FaultFlags::CLAIM_CAPACITY)).record(control);
            WordBalance::at(progress, CLAIM_COUNT).store(zero());
            count = 0;
        }
    }
    ledger_dispatch(progress, BLOCK_SORT_DISPATCH, ceildiv(count, terms.tile));
    ledger_dispatch(
        progress,
        MERGE_SORT_DISPATCH,
        ceildiv(count, terms.workgroup),
    );
    if comptime!(matches!(execution, Execution::Buffered(_))) {
        if count > 0 {
            copy_ledger_dispatch(progress, BOOKING_DISPATCH, CLAIM_ACTIVE_DISPATCH);
            copy_ledger_dispatch(progress, RESOURCE_DISPATCH, CLAIM_RESOURCE_DISPATCH);
        } else {
            empty_ledger_dispatch(progress, CLAIM_ACTIVE_DISPATCH);
            empty_ledger_dispatch(progress, CLAIM_RESOURCE_DISPATCH);
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct AdmissionTerms {
    pub(super) capacity: u32,
    pub(super) tile: u32,
    pub(super) workgroup: u32,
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
                progress: buffers.ledger.buffer_arg(),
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
                progress: buffers.ledger.buffer_arg(),
                control: control.buffer_arg(),
                workgroup: device.workgroup,
                chunks: buffers.share_chunks as u32,
                execution,
            });
            1
        }
        StageRoute::Kernel(stage) => {
            let fusion = DispatchFusion::of(execution, ClaimStorage::new(config));
            let launches = std::iter::once(&stage)
                .chain(stage.followups())
                .map(|&kernel| {
                    SettleFreight::launch_tiled(
                        device,
                        settlement_dispatch(device, config, parameters, kernel, execution, fusion),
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
                            progress: buffers.ledger.buffer_arg(),
                            share_start: buffers.share_start() as u32,
                            share_chunks: buffers.share_chunks as u32,
                            terms: buffers.admission_terms(device),
                            parameters: parameters.into(),
                            stage: kernel,
                            fusion,
                            resource_selection: match resource_selection {
                                ResourceSelection::RoutedInputs => {
                                    ResourceSelection::MarketSuppliers
                                }
                                selection => selection,
                            },
                            execution,
                        },
                    )
                })
                .count();
            launches + usize::from(stage == KernelStage::Snapshot)
        }
    }
}

fn settlement_dispatch(
    device: &Device,
    config: &Configuration,
    parameters: &EconomyParameters,
    stage: KernelStage,
    execution: Execution,
    fusion: DispatchFusion,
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
    let share_keys = (config.railway.topology.region_count + config.railway.topology.company_count)
        .max(1) as usize;
    let key_groups = share_keys.div_ceil(device.workgroup as usize);
    match (execution, stage, fusion) {
        (_, KernelStage::ClaimTotal, DispatchFusion::Fused) => orders::dispatch(
            &buffers.ledger,
            LEDGER_DISPATCH + CLAIM_TOTAL_DISPATCH,
            Tiling::whole(
                ITEMS,
                active_groups * device.workgroup as usize,
                device.workgroup,
            ),
        ),
        (
            Execution::Buffered(_),
            KernelStage::Propose | KernelStage::Commit,
            DispatchFusion::Fused,
        ) => orders::dispatch(
            &buffers.ledger,
            LEDGER_DISPATCH + SHARE_DISPATCH,
            Tiling::whole(
                ITEMS,
                buffers.share_chunks * device.workgroup as usize,
                device.workgroup,
            ),
        ),
        (_, KernelStage::Propose | KernelStage::Commit, _) => Tiling::whole(
            ITEMS,
            buffers.share_chunks * device.workgroup as usize,
            device.workgroup,
        ),
        (_, KernelStage::Fold(_), _) => Tiling::whole(
            ITEMS,
            (key_groups + buffers.share_chunks) * device.workgroup as usize,
            device.workgroup,
        ),
        (_, KernelStage::Queue, DispatchFusion::Fused) => orders::dispatch(
            &buffers.ledger,
            LEDGER_DISPATCH + QUEUE_SCATTER_DISPATCH,
            Tiling::whole(
                ITEMS,
                initialize_groups * device.workgroup as usize,
                device.workgroup,
            ),
        ),
        (_, KernelStage::Queue, DispatchFusion::Deferred) => orders::dispatch(
            &buffers.dispatches,
            INITIALIZE_DISPATCH,
            Tiling::whole(
                ITEMS,
                initialize_groups * device.workgroup as usize,
                device.workgroup,
            ),
        ),
        (Execution::Buffered(_), KernelStage::EmitClaims, _) => orders::dispatch(
            &buffers.dispatches,
            CLAIM_ACTIVE_DISPATCH,
            Tiling::whole(
                ITEMS,
                active_groups * device.workgroup as usize,
                device.workgroup,
            ),
        ),
        (Execution::Buffered(_), KernelStage::Resolve, _) => orders::dispatch(
            &buffers.dispatches,
            CLAIM_RESOURCE_DISPATCH,
            Tiling::whole(
                ITEMS,
                resource_groups * device.workgroup as usize,
                device.workgroup,
            ),
        ),
        (_, KernelStage::EmitClaims | KernelStage::ClaimTotal, _) => orders::dispatch(
            &buffers.dispatches,
            BOOKING_DISPATCH,
            Tiling::whole(
                ITEMS,
                active_groups * device.workgroup as usize,
                device.workgroup,
            ),
        ),
        (Execution::Buffered(Wave::Retry), KernelStage::CountClaims | KernelStage::Release, _) => {
            orders::dispatch(
                &buffers.dispatches,
                RETRY_RESOURCE_DISPATCH,
                Tiling::whole(
                    ITEMS,
                    resource_groups * device.workgroup as usize,
                    device.workgroup,
                ),
            )
        }
        (_, KernelStage::Initialize, _) => orders::dispatch(
            &buffers.dispatches,
            INITIALIZE_DISPATCH,
            Tiling::whole(
                ITEMS,
                initialize_groups * device.workgroup as usize,
                device.workgroup,
            ),
        ),
        (_, KernelStage::ClaimOffsets, _) => Tiling::whole(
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
pub(super) struct FreightParticipants {
    indexed: bool,
    pub(super) sellers: u32,
    pub(super) carriers: u32,
}

#[cube]
impl FreightParticipants {
    pub(super) fn new(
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
    control: Box<[u32]>,
    progress: Box<[u32]>,
    terms: AdmissionTerms,
    #[cube(comptime)]
    execution: Execution,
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
            progress: buffers.ledger.buffer_arg(),
            terms: buffers.admission_terms(device),
            execution,
        }
    });
}

struct FreightAdmission;

#[cube]
impl Kernel for FreightAdmission {
    type Input = AdmissionInput;

    fn execute(input: AdmissionInput, space: &Partitioning) {
        for group in space {
            for _unit in &group {
                admit_bookings(
                    &input.progress,
                    &input.control,
                    &input.terms,
                    comptime!(input.execution),
                );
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
