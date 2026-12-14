use super::booking::{choose_freight_carriers, commit_freight_bookings, deliver_consignments};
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
    indexing: OrderIndexing,
}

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
        comptime!(input.indexing),
    );
    let resources = layout.sellers + layout.carriers + books.config.transport.rail.region_count;
    set_dispatch(
        &mut input.progress,
        DispatchSlot::Resource,
        ceildiv(max(resources, 1), input.workgroup),
    );
    let initialized = ceildiv(max(max(resources, active), 1), input.workgroup);
    set_dispatch(&mut input.progress, DispatchSlot::Initialize, initialized);
    set_dispatch(&mut input.progress, DispatchSlot::RetryResource, 0u32);
    set_dispatch(&mut input.progress, DispatchSlot::QueueScatter, initialized);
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
    pub indexing: OrderIndexing,
    pub scratch: &'a CubeTensor,
    pub parameters: &'a EconomyParameters,
}

#[cfg(any(test, feature = "testing"))]
pub fn launch(host: &EconomyHost<'_>, work: FreightLaunch<'_>, stage: Stage) {
    launch_buffered(host, work, stage, Execution::Immediate(Wave::Initial));
}

pub fn launch_buffered(
    host: &EconomyHost<'_>,
    work: FreightLaunch<'_>,
    stage: Stage,
    execution: Execution,
) {
    let device = host.device();
    let config = host.config();
    let buffers = &config.transport.rail.freight;
    match stage {
        Stage::Snapshot => host.dispatch::<_, DispatchPlan>(
            plan_freight_dispatches,
            Tiling::whole(ITEMS, 1, 1),
            |_| DispatchPlanLaunch {
                progress: buffers.progress.buffer_arg(),
                workgroup: device.workgroup(),
                parameters: work.parameters.into(),
                spatial: work.spatial.buffer_arg(),
                indexing: work.indexing,
            },
        ),
        Stage::SortClaims => claims::sort_buffered(host, buffers, execution),
        Stage::AdmitClaims => admit_claims(host, buffers, execution),
        Stage::Queue => host.dispatch::<_, QueuePlan>(
            plan_booking_dispatches,
            Tiling::whole(ITEMS, 1, 1),
            |_| QueuePlanLaunch {
                progress: buffers.progress.buffer_arg(),
                workgroup: device.workgroup(),
                chunks: buffers.share_chunks as u32,
                execution,
            },
        ),
        _ => (),
    }
    let settlement = SettlementLaunch {
        host,
        work,
        execution,
        fusion: DispatchFusion::of(execution, ClaimStorage::new(config)),
    };
    stage
        .kernels()
        .iter()
        .for_each(|&kernel| settlement.launch(kernel));
}

struct SettlementLaunch<'a> {
    host: &'a EconomyHost<'a>,
    work: FreightLaunch<'a>,
    execution: Execution,
    fusion: DispatchFusion,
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
            KernelStage::Deliver => self.run(stage, deliver_consignments),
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
                self.work.indexing,
            ),
            |_| FreightMarketLaunch {
                spatial: self.work.spatial.buffer_arg(),
                proposals: self.work.proposals.buffer_arg(),
                indexing: self.work.indexing,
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
    indexing: OrderIndexing,
) -> Tiling {
    let buffers = &config.transport.rail.freight;
    let workgroup = device.workgroup();
    let grouped = |groups: usize| Tiling::whole(ITEMS, groups * workgroup as usize, workgroup);
    let planned = |groups: usize, slot: DispatchSlot| {
        grouped(groups).indirect(&buffers.dispatches, slot.word())
    };
    let active_groups = parameters.count.div_ceil(workgroup) as usize;
    let seller_bound = match (indexing, parameters.good) {
        (OrderIndexing::Consignments, _) => parameters.count as usize,
        (_, good) if good == Good::Bread as u32 || good == Good::Grain as u32 => {
            parameters.count as usize
        }
        _ => 0,
    };
    let resource_groups = (config.transport.rail.firms as usize
        + config.transport.rail.topology.region_count as usize
        + seller_bound)
        .div_ceil(workgroup as usize);
    let initialize_groups = resource_groups.max(active_groups);
    let share_keys = (config.transport.rail.topology.region_count
        + config.transport.rail.topology.company_count)
        .max(1) as usize;
    let key_groups = share_keys.div_ceil(workgroup as usize);
    match (execution, stage, fusion) {
        (_, KernelStage::Deliver, _) => grouped(active_groups),
        (_, KernelStage::ClaimTotal, DispatchFusion::Fused) => {
            planned(active_groups, DispatchSlot::ClaimTotal)
        }
        (
            Execution::Buffered(_),
            KernelStage::Propose | KernelStage::Commit,
            DispatchFusion::Fused,
        ) => planned(buffers.share_chunks, DispatchSlot::ShareChunks),
        (_, KernelStage::Propose | KernelStage::Commit, _) => grouped(buffers.share_chunks),
        (_, KernelStage::Fold(_), _) => grouped(key_groups + buffers.share_chunks),
        (_, KernelStage::Queue, DispatchFusion::Fused) => {
            planned(initialize_groups, DispatchSlot::QueueScatter)
        }
        (_, KernelStage::Initialize | KernelStage::Queue, _) => {
            planned(initialize_groups, DispatchSlot::Initialize)
        }
        (Execution::Buffered(_), KernelStage::EmitClaims, _) => {
            planned(active_groups, DispatchSlot::ClaimActive)
        }
        (Execution::Buffered(_), KernelStage::Resolve, _) => {
            planned(resource_groups, DispatchSlot::ClaimResource)
        }
        (_, KernelStage::EmitClaims | KernelStage::ClaimTotal, _) => {
            planned(active_groups, DispatchSlot::Booking)
        }
        (Execution::Buffered(Wave::Retry), KernelStage::CountClaims | KernelStage::Release, _) => {
            planned(resource_groups, DispatchSlot::RetryResource)
        }
        _ => planned(resource_groups, DispatchSlot::Resource),
    }
}

#[derive(CubeType)]
pub struct FreightParticipants {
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
        #[comptime] indexing: OrderIndexing,
    ) -> Self {
        let home = comptime!(indexing == OrderIndexing::Consignments)
            || good == comptime!(Good::Bread as u32)
            || good == comptime!(Good::Grain as u32);
        FreightParticipants {
            sellers: SpatialView::new(spatial, config).firm_count(),
            carriers: select(home, active, 0),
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
    indexing: OrderIndexing,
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
            indexing: comptime!(input.market.indexing),
        }
    }

    pub(super) fn resource(&self, index: u32) -> u32 {
        let actors = &self.actors;
        let active = self.parameters.active(&self.control);
        let layout = FreightParticipants::new(
            self.config,
            &self.spatial,
            self.parameters.good,
            active,
            comptime!(self.indexing),
        );
        let mut resource = u32::new(comptime!(i64::from(u32::MAX)));
        if index < layout.sellers {
            resource = SpatialView::new(&self.spatial, self.config).firm(index);
        } else if index < layout.sellers + layout.carriers {
            let slot = index - layout.sellers;
            let sorted = SortedOrders::new(self.parameters.sort_source, self.parameters.count);
            let seller = self.scratch.get(sorted.peer(slot));
            let mut first = true;
            if slot > 0 {
                first = self.scratch.get(sorted.peer(slot - 1)) != seller;
            }
            if first && actors.kind(seller).is_household() {
                resource = seller;
            }
        } else {
            resource = self.config.actors + index - layout.sellers - layout.carriers;
        }
        resource
    }
}
