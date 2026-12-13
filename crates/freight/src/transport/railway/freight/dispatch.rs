use super::booking::{choose_freight_carriers, commit_freight_bookings};
use super::capacity::{
    open_freight_bookings, release_freight_capacity, settle_freight_accounts,
    snapshot_freight_budgets,
};
use super::claims::{
    count_freight_claims, emit_freight_claims, resolve_freight_claims, total_freight_claims,
};
use super::compaction::queue_freight_bookings;
use super::owners::{fold_freight_claims, fold_freight_commits, used_share_chunks};
use super::storage;
use super::*;
use crate::spatial::{SpatialSegment, SpatialSegments};
use bad_econ_compute::storage::rows::WordWindow;
use bad_econ_compute::system::Tiling;
use bad_econ_core::{system, system::Config};
use bad_econ_world::host::{Books, Control, EconomyHost};

#[derive(CubeType, CubeLaunch)]
struct DispatchPlan {
    progress: Box<[u32]>,
    workgroup: u32,
    parameters: FreightParameters,
    spatial: Words,
    #[cube(comptime)]
    resource_selection: ResourceSelection,
}

pub use crate::transport::ResourceSelection;

#[system(threads)]
fn plan_freight_dispatches(books: Books, control: Control, plan: Config<DispatchPlan>) {
    let mut input = plan.value;
    input.parameters.refresh(&books.config);
    let active = control.words[CONSTRUCTED_EVENTS_WORD];
    let layout = FreightParticipants::new(
        &books.config,
        &input.spatial,
        input.parameters.good,
        active,
        comptime!(input.resource_selection),
    );
    let resources = layout.sellers + layout.carriers + books.config.transport.rail.region_count;
    let routed = comptime!(input.resource_selection != ResourceSelection::RoutedInputs)
        || control.words[crate::flags::NETWORK_BOOKING_WORD] > 0;
    if !routed {
        input.progress[comptime!(Wave::Initial.progress())] = 0;
        input.progress[comptime!(Wave::Retry.progress())] = 0;
    }
    set_dispatch(
        &mut input.progress,
        DispatchSlot::Resource,
        select(routed, ceildiv(max(resources, 1), input.workgroup), 0),
    );
    let initialized = select(
        routed,
        ceildiv(max(max(resources, active), 1), input.workgroup),
        0,
    );
    set_dispatch(&mut input.progress, DispatchSlot::Initialize, initialized);
    set_dispatch(&mut input.progress, DispatchSlot::RetryResource, 0u32);
    set_dispatch(
        &mut input.progress,
        DispatchSlot::QueueScatter,
        max(initialized, 1),
    );
}

#[derive(CubeType, CubeLaunch)]
struct QueuePlan {
    progress: Box<[u32]>,
    workgroup: u32,
    chunks: u32,
    #[cube(comptime)]
    execution: Execution,
}

#[system(threads)]
fn plan_booking_dispatches(control: Control, plan: Config<QueuePlan>) {
    let mut input = plan.value;
    queue_bookings(
        &mut input.progress,
        &control.words,
        input.workgroup,
        input.chunks,
        comptime!(input.execution),
    );
}

#[cube]
fn set_dispatch(progress: &mut [u32], #[comptime] slot: DispatchSlot, groups: u32) {
    let base = comptime!(slot.progress_word() as u32);
    progress[(base + comptime!(crate::dispatch::DispatchGroups::X as u32)) as usize] =
        min(groups, 65535);
    progress[(base + comptime!(crate::dispatch::DispatchGroups::Y as u32)) as usize] =
        ceildiv(max(groups, 1), 65535);
    progress[(base + comptime!(crate::dispatch::DispatchGroups::Z as u32)) as usize] = 1u32;
}

#[cube]
fn copy_dispatch(
    progress: &mut [u32],
    #[comptime] source: DispatchSlot,
    #[comptime] target: DispatchSlot,
) {
    for word in 0..comptime!(DispatchSlot::WORDS as u32) {
        progress[(comptime!(target.progress_word() as u32) + word) as usize] =
            progress[(comptime!(source.progress_word() as u32) + word) as usize];
    }
}

#[cube]
fn clear_dispatch(progress: &mut [u32], #[comptime] target: DispatchSlot) {
    for word in 0..comptime!(DispatchSlot::WORDS as u32) {
        progress[(comptime!(target.progress_word() as u32) + word) as usize] =
            select(word == 0, 0u32, 1u32);
    }
}

#[cube]
pub fn queue_bookings(
    progress: &mut [u32],
    control: &[u32],
    workgroup: u32,
    chunks: u32,
    #[comptime] execution: Execution,
) {
    let mut groups = 0u32;
    let mut shares = 0u32;
    let enabled = execution_enabled(&*progress, control, execution);
    if enabled {
        let count = progress[comptime!(execution.wave().progress())];
        progress[CLAIM_COUNT] = 0;
        progress[CLAIM_COUNT + 1] = 0;
        progress[CLAIM_CURSOR] = 0;
        groups = ceildiv(count, workgroup);
        shares = used_share_chunks(count, chunks);
    }
    set_dispatch(progress, DispatchSlot::Booking, groups);
    set_dispatch(progress, DispatchSlot::ClaimTotal, max(groups, 1));
    set_dispatch(progress, DispatchSlot::ShareChunks, shares);
    if comptime!(execution == Execution::Buffered(Wave::Retry)) {
        if enabled {
            copy_dispatch(
                progress,
                DispatchSlot::Resource,
                DispatchSlot::RetryResource,
            );
        } else {
            clear_dispatch(progress, DispatchSlot::RetryResource);
        }
    }
}

#[cube]
pub fn admit_bookings(
    progress: &mut [u32],
    control: &mut [u32],
    terms: &AdmissionTerms,
    #[comptime] execution: Execution,
) {
    let mut count = 0u32;
    if execution_enabled(&*progress, &*control, execution) {
        let demand = load_tick_pair(&*progress, CLAIM_COUNT, 0usize);
        count = demand.extract(LOW_WORD);
        if comptime!(matches!(execution, Execution::Buffered(_)))
            && lt(ticks(terms.capacity, 0), demand)
        {
            control[crate::flags::CLAIM_CAPACITY_LOW_WORD] = count;
            control[crate::flags::CLAIM_CAPACITY_HIGH_WORD] = demand.extract(HIGH_WORD);
            KernelFaults::new(comptime!(FaultFlags::CLAIM_CAPACITY)).record(control);
            WordBalance::at(progress, CLAIM_COUNT).store(zero());
            count = 0;
        }
    }
    set_dispatch(
        progress,
        DispatchSlot::BlockSort,
        ceildiv(count, terms.tile),
    );
    set_dispatch(
        progress,
        DispatchSlot::MergeSort,
        ceildiv(count, terms.workgroup),
    );
    if comptime!(matches!(execution, Execution::Buffered(_))) {
        if count > 0 {
            copy_dispatch(progress, DispatchSlot::Booking, DispatchSlot::ClaimActive);
            copy_dispatch(
                progress,
                DispatchSlot::Resource,
                DispatchSlot::ClaimResource,
            );
        } else {
            clear_dispatch(progress, DispatchSlot::ClaimActive);
            clear_dispatch(progress, DispatchSlot::ClaimResource);
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub struct AdmissionTerms {
    pub(super) capacity: u32,
    pub(super) tile: u32,
    pub(super) workgroup: u32,
}

#[derive(Clone, Copy)]
pub struct FreightLaunch<'a> {
    pub spatial: &'a CubeTensor,
    pub proposals: &'a CubeTensor,
    pub scratch: &'a CubeTensor,
    pub parameters: &'a EconomyParameters,
}

#[cfg(any(test, feature = "testing"))]
pub fn launch(host: &EconomyHost<'_>, work: FreightLaunch<'_>, stage: Stage) {
    launch_buffered(
        host,
        work,
        stage,
        Execution::Immediate(Wave::Initial),
        ResourceSelection::AllFirms,
    );
}

pub fn launch_buffered(
    host: &EconomyHost<'_>,
    work: FreightLaunch<'_>,
    stage: Stage,
    execution: Execution,
    resource_selection: ResourceSelection,
) {
    let device = host.device();
    let config = host.config();
    let buffers = &config.transport.rail.freight;
    if let Stage::Snapshot = stage {
        host.dispatch::<_, DispatchPlan>(
            plan_freight_dispatches,
            Tiling::whole(ITEMS, 1, 1),
            |_| DispatchPlanLaunch {
                progress: buffers.progress.buffer_arg(),
                workgroup: device.workgroup(),
                parameters: work.parameters.into(),
                spatial: work.spatial.buffer_arg(),
                resource_selection,
            },
        );
    }
    match StageRoute::from(stage) {
        StageRoute::SortClaims => claims::sort_buffered(host, buffers, execution),
        StageRoute::AdmitClaims => admit_claims(host, buffers, execution),
        StageRoute::Queue => host.dispatch::<_, QueuePlan>(
            plan_booking_dispatches,
            Tiling::whole(ITEMS, 1, 1),
            |_| QueuePlanLaunch {
                progress: buffers.progress.buffer_arg(),
                workgroup: device.workgroup(),
                chunks: buffers.share_chunks as u32,
                execution,
            },
        ),
        StageRoute::Kernel(stage) => {
            let settlement = SettlementLaunch {
                host,
                work,
                execution,
                fusion: DispatchFusion::of(execution, ClaimStorage::new(config)),
                resource_selection: match resource_selection {
                    ResourceSelection::RoutedInputs => ResourceSelection::MarketSuppliers,
                    selection => selection,
                },
            };
            std::iter::once(&stage)
                .chain(stage.followups())
                .for_each(|&kernel| settlement.launch(kernel));
        }
    }
}

struct SettlementLaunch<'a> {
    host: &'a EconomyHost<'a>,
    work: FreightLaunch<'a>,
    execution: Execution,
    fusion: DispatchFusion,
    resource_selection: ResourceSelection,
}

impl SettlementLaunch<'_> {
    fn launch(&self, stage: KernelStage) {
        match stage {
            KernelStage::Snapshot => self.run(stage, snapshot_freight_budgets),
            KernelStage::Initialize => self.run(stage, open_freight_bookings),
            KernelStage::Queue => self.run(stage, queue_freight_bookings),
            KernelStage::Propose => self.run(stage, choose_freight_carriers),
            KernelStage::Fold(SharePhase::Claims) => self.run(stage, fold_freight_claims),
            KernelStage::CountClaims => self.run(stage, count_freight_claims),
            KernelStage::ClaimTotal => self.run(stage, total_freight_claims),
            KernelStage::EmitClaims => self.run(stage, emit_freight_claims),
            KernelStage::Resolve => self.run(stage, resolve_freight_claims),
            KernelStage::Commit => self.run(stage, commit_freight_bookings),
            KernelStage::Fold(SharePhase::Commit) => self.run(stage, fold_freight_commits),
            KernelStage::Release => self.run(stage, release_freight_capacity),
            KernelStage::Accounts => self.run(stage, settle_freight_accounts),
        }
    }

    fn run<S: bad_econ_core::system::System>(&self, stage: KernelStage, system: S) {
        let device = self.host.device();
        let config = self.host.config();
        let buffers = &config.transport.rail.freight;
        let parameters = self.work.parameters;
        self.host.dispatch::<_, FreightMarket>(
            system,
            settlement_dispatch(
                device,
                config,
                parameters,
                stage,
                self.execution,
                self.fusion,
            ),
            |_| FreightMarketLaunch {
                spatial: self.work.spatial.buffer_arg(),
                proposals: self.work.proposals.buffer_arg(),
                scratch: self.work.scratch.buffer_arg(),
                resources: buffers.resources.buffer_arg(),
                accounts: buffers.accounts.buffer_arg(),
                bookings: buffers.bookings.buffer_arg(),
                queue: buffers.queue.buffer_arg(),
                claims: buffers.claims.buffer_arg(),
                claim_source: claims::settlement_source(buffers),
                claim_capacity: buffers.claim_capacity as u32,
                progress: buffers.progress.buffer_arg(),
                share_start: storage::share_start(buffers) as u32,
                share_chunks: buffers.share_chunks as u32,
                terms: storage::admission_terms(buffers, device),
                parameters: parameters.into(),
                fusion: self.fusion,
                resource_selection: self.resource_selection,
                execution: self.execution,
            },
        );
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
    let buffers = &config.transport.rail.freight;
    let active_groups = parameters.count.div_ceil(device.workgroup()) as usize;
    let seller_bound = match parameters.good {
        good if good == Good::Bread as u32 || good == Good::Grain as u32 => {
            parameters.count as usize
        }
        _ => 0,
    };
    let resource_groups = (config.transport.rail.firms as usize
        + config.transport.rail.topology.region_count as usize
        + seller_bound)
        .div_ceil(device.workgroup() as usize);
    let initialize_groups = resource_groups.max(active_groups);
    let share_keys = (config.transport.rail.topology.region_count
        + config.transport.rail.topology.company_count)
        .max(1) as usize;
    let key_groups = share_keys.div_ceil(device.workgroup() as usize);
    match (execution, stage, fusion) {
        (_, KernelStage::ClaimTotal, DispatchFusion::Fused) => Tiling::whole(
            ITEMS,
            active_groups * device.workgroup() as usize,
            device.workgroup(),
        )
        .indirect(&buffers.dispatches, DispatchSlot::ClaimTotal.word()),
        (
            Execution::Buffered(_),
            KernelStage::Propose | KernelStage::Commit,
            DispatchFusion::Fused,
        ) => Tiling::whole(
            ITEMS,
            buffers.share_chunks * device.workgroup() as usize,
            device.workgroup(),
        )
        .indirect(&buffers.dispatches, DispatchSlot::ShareChunks.word()),
        (_, KernelStage::Propose | KernelStage::Commit, _) => Tiling::whole(
            ITEMS,
            buffers.share_chunks * device.workgroup() as usize,
            device.workgroup(),
        ),
        (_, KernelStage::Fold(_), _) => Tiling::whole(
            ITEMS,
            (key_groups + buffers.share_chunks) * device.workgroup() as usize,
            device.workgroup(),
        ),
        (_, KernelStage::Queue, DispatchFusion::Fused) => Tiling::whole(
            ITEMS,
            initialize_groups * device.workgroup() as usize,
            device.workgroup(),
        )
        .indirect(&buffers.dispatches, DispatchSlot::QueueScatter.word()),
        (_, KernelStage::Queue, DispatchFusion::Deferred) => Tiling::whole(
            ITEMS,
            initialize_groups * device.workgroup() as usize,
            device.workgroup(),
        )
        .indirect(&buffers.dispatches, DispatchSlot::Initialize.word()),
        (Execution::Buffered(_), KernelStage::EmitClaims, _) => Tiling::whole(
            ITEMS,
            active_groups * device.workgroup() as usize,
            device.workgroup(),
        )
        .indirect(&buffers.dispatches, DispatchSlot::ClaimActive.word()),
        (Execution::Buffered(_), KernelStage::Resolve, _) => Tiling::whole(
            ITEMS,
            resource_groups * device.workgroup() as usize,
            device.workgroup(),
        )
        .indirect(&buffers.dispatches, DispatchSlot::ClaimResource.word()),
        (_, KernelStage::EmitClaims | KernelStage::ClaimTotal, _) => Tiling::whole(
            ITEMS,
            active_groups * device.workgroup() as usize,
            device.workgroup(),
        )
        .indirect(&buffers.dispatches, DispatchSlot::Booking.word()),
        (Execution::Buffered(Wave::Retry), KernelStage::CountClaims | KernelStage::Release, _) => {
            Tiling::whole(
                ITEMS,
                resource_groups * device.workgroup() as usize,
                device.workgroup(),
            )
            .indirect(&buffers.dispatches, DispatchSlot::RetryResource.word())
        }
        (_, KernelStage::Initialize, _) => Tiling::whole(
            ITEMS,
            initialize_groups * device.workgroup() as usize,
            device.workgroup(),
        )
        .indirect(&buffers.dispatches, DispatchSlot::Initialize.word()),
        _ => Tiling::whole(
            ITEMS,
            resource_groups * device.workgroup() as usize,
            device.workgroup(),
        )
        .indirect(&buffers.dispatches, DispatchSlot::Resource.word()),
    }
}

#[derive(CubeType)]
pub struct FreightParticipants {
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
            && suppliers + config.transport.rail.company_count < firms;
        FreightParticipants {
            indexed,
            sellers: select(indexed, suppliers, firms),
            carriers: select(
                indexed,
                config.transport.rail.company_count,
                select(home, active, 0),
            ),
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct ClaimAdmission {
    progress: Box<[u32]>,
    terms: AdmissionTerms,
    #[cube(comptime)]
    execution: Execution,
}

#[system(threads)]
fn admit_freight_claims(mut control: Control, admission: Config<ClaimAdmission>) {
    let mut input = admission.value;
    admit_bookings(
        &mut input.progress,
        &mut control.words,
        &input.terms,
        comptime!(input.execution),
    );
}

pub fn admit_claims(host: &EconomyHost<'_>, buffers: &FreightBuffers, execution: Execution) {
    host.dispatch::<_, ClaimAdmission>(admit_freight_claims, Tiling::whole(ITEMS, 1, 1), |_| {
        ClaimAdmissionLaunch {
            progress: buffers.progress.buffer_arg(),
            terms: storage::admission_terms(buffers, host.device()),
            execution,
        }
    });
}

#[derive(CubeType)]
pub struct ResourceIndex<'a> {
    actors: ActorTable,
    spatial: Words,
    config: &'a EconomyConfig,
    scratch: Words,
    control: Box<[u32]>,
    parameters: &'a FreightParameters,
    #[cube(comptime)]
    resource_selection: ResourceSelection,
}

#[cube]
impl<'a> ResourceIndex<'a> {
    pub(super) fn of(input: &'a FreightSettlement) -> Self {
        ResourceIndex::<'a> {
            actors: input.books.actors.clone(),
            spatial: input.market.spatial.clone(),
            config: &input.books.config,
            scratch: input.market.scratch.clone(),
            control: input.control.words.clone(),
            parameters: &input.market.parameters,
            resource_selection: comptime!(input.market.resource_selection),
        }
    }

    pub(super) fn resource(&self, index: u32) -> u32 {
        let actors = &self.actors;
        let segments = SpatialSegments::new(
            self.config.spatial_side * self.config.spatial_side,
            self.config.actors,
        );
        let active = self.parameters.active(&self.control);
        let layout = FreightParticipants::new(
            self.config,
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
                resource =
                    rail_network::company(&self.config.transport.rail, slot, CompanyRecord::FIRM);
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
