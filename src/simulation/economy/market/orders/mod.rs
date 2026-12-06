use super::sorting::preceding;
use crate::domain::codes::word_codes;
use crate::simulation::capabilities::Backend;
use crate::simulation::parallel::scatter::{ScatterGroups, scatter_words};
use crate::simulation::storage::tiles::{SharedWords, SharedWordsExpand};
use crate::simulation::{
    economy::{
        configuration::{EconomyConfig, Feature},
        parameters::*,
    },
    parallel::{
        self,
        search::{Midpoint, SortedProbe, SortedProbeExpand, partition_point},
    },
    storage::{
        codes::{code_word, max_word},
        flags::*,
        layout::{ProposalLayout, proposal_word},
        rows::word_layout,
        scratch::{SortedOrders, block_slot, tail_slot},
        spatial::SpatialView,
        tiles::Words,
        words::ceildiv,
    },
    system::{AsBufferArg, Dispatch, ITEMS, Kernel, Members, Partitioning, System, Tiling},
};
use crate::{
    domain::{ActorRows, SupplierCacheLayout},
    simulation::Device,
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

#[cfg(test)]
mod tests;

pub(in crate::simulation) use crate::simulation::storage::scratch::{
    ScratchRegion, alternate_source, scratch_slot, scratch_words,
};

pub(in crate::simulation) use crate::simulation::storage::flags::{
    BREAD_FILLED_WORD, EMPTY_ORDERS_WORD, FEEDBACK_EVENTS_WORD, FEEDBACK_LATCHED_FAULTS_WORD,
    FEEDBACK_SOURCE_WORD, LATCH_WORD, PREPARATION_ACTORS_WORD, RANGE_SLOTS_WORD, SEARCHES_WORD,
    WIDE_ORDERS_WORD,
};
const MAX_RANGE_SPACING: u32 = 32;
const RANGE_ORIGIN: u32 = 40;
pub(in crate::simulation) const RANGE_JOIN_LIMIT: usize = 1 << 16;
const HISTOGRAM_LEVELS: usize = 6;
word_layout!(
    pub(in crate::simulation) struct DispatchGroups {
        x: u32 => X,
        y: u32 => Y,
        z: u32 => Z,
    }
);
word_layout!(
    pub(in crate::simulation) struct DispatchLayout {
        search: DispatchGroups => SEARCH,
        sort: DispatchGroups => SORT,
        range: DispatchGroups => RANGE,
        histograms: [DispatchGroups; HISTOGRAM_LEVELS] => HISTOGRAMS,
        queue: DispatchGroups => QUEUE,
        search_compact: DispatchGroups => SEARCH_COMPACT,
        preparation: DispatchGroups => PREPARATION,
    }
);
pub(in crate::simulation) const SEARCH_DISPATCH: usize = DispatchLayout::SEARCH;
pub(in crate::simulation) const SORT_DISPATCH: usize = DispatchLayout::SORT;
pub(in crate::simulation) const RANGE_DISPATCH: usize = DispatchLayout::RANGE;
pub(in crate::simulation) const HISTOGRAM_DISPATCH: usize = DispatchLayout::HISTOGRAMS;
pub(in crate::simulation) const QUEUE_DISPATCH: usize = DispatchLayout::QUEUE;
pub(in crate::simulation) const SEARCH_COMPACT_DISPATCH: usize = DispatchLayout::SEARCH_COMPACT;
pub(in crate::simulation) const PREPARATION_DISPATCH: usize = DispatchLayout::PREPARATION;
pub(in crate::simulation) const COMPACTION_BLOCK: u32 = 256;

pub(in crate::simulation) const SEARCH_REQUEST_FIELDS: usize = 18;

#[cfg(test)]
pub(in crate::simulation::economy) const SEARCH_CONTROL_WORDS: usize = SEARCHES_WORD + 1;

#[cfg(test)]
pub(in crate::simulation::economy) fn search_control<const N: usize>(
    words: [(usize, u32); N],
) -> Vec<u32> {
    words.into_iter().fold(
        vec![0; SEARCH_CONTROL_WORDS],
        |mut control, (word, value)| {
            control[word] = value;
            control
        },
    )
}

word_codes! {
    #[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
    pub(in crate::simulation) enum FeedbackSource {
        Constructed = 0,
        Searches = 1,
        UnfilledCheckout = 2,
        ObserveStaples = 3,
    }
}

#[cube]
pub(in crate::simulation) fn wide_orders(control: &[u32]) -> u32 {
    control[WIDE_ORDERS_WORD] | control[EMPTY_ORDERS_WORD]
}

#[cube]
pub(in crate::simulation) fn faults_clear(control: &[u32]) -> bool {
    (control[LATCH_WORD] | KernelFaults::load(control).bits()) == 0
}

pub(in crate::simulation) struct SearchBuffers {
    pub requests: CubeTensor,
    pub successes: CubeTensor,
    pub dispatches: CubeTensor,
}

impl SearchBuffers {
    pub fn new(device: &Device, rows: &ActorRows) -> Self {
        Self {
            requests: device.empty(Self::request_words(rows)),
            successes: device.empty(Self::success_words(rows)),
            dispatches: Self::dispatch_buffer(device),
        }
    }

    pub fn resized(&self, device: &Device, rows: &ActorRows) -> Self {
        Self {
            requests: device.resize_scratch(&self.requests, Self::request_words(rows)),
            successes: device.resize_scratch(&self.successes, Self::success_words(rows)),
            dispatches: self.dispatches.clone(),
        }
    }

    fn request_words(rows: &ActorRows) -> usize {
        rows.len() * (SEARCH_REQUEST_FIELDS + SupplierCacheLayout::new(rows).extra_words)
    }

    fn success_words(rows: &ActorRows) -> usize {
        let actors = rows.len();
        let first_firm = rows.firm_indices().next().unwrap_or(actors);
        filtered_counts_offset(actors) + actors + 2 * (actors - first_firm)
    }

    pub(in crate::simulation) fn dispatch_buffer(device: &Device) -> CubeTensor {
        device
            .client
            .memory_dedicated_allocation((DispatchLayout::WORDS * size_of::<u32>()) as u64, |_| {
                device.empty(DispatchLayout::WORDS)
            })
    }
}

pub(in crate::simulation) fn search_counts_offset(actors: usize) -> usize {
    actors.div_ceil(32)
}

pub(in crate::simulation) fn search_blocks(actors: usize) -> usize {
    actors.div_ceil(COMPACTION_BLOCK as usize)
}

pub(in crate::simulation) const PREFIX_BUYERS: u32 = 8192;

pub(in crate::simulation) fn success_regions_offset(actors: usize) -> usize {
    search_counts_offset(actors) + 2 * search_blocks(actors) + 512
}

pub(in crate::simulation) fn success_samples_offset(actors: usize) -> usize {
    success_regions_offset(actors) + actors
}

pub(in crate::simulation) fn sample_items(actors: usize) -> usize {
    actors.min(PREFIX_BUYERS as usize)
}

pub(in crate::simulation) fn success_filters_offset(actors: usize) -> usize {
    success_samples_offset(actors) + ScatterGroups::words(sample_items(actors), actors)
}

pub(in crate::simulation) fn filtered_counts_offset(actors: usize) -> usize {
    success_filters_offset(actors) + ScatterGroups::words(actors, actors)
}

#[cube]
fn success_regions(actors: u32) -> u32 {
    ceildiv(actors, 32) + 2 * ceildiv(actors, COMPACTION_BLOCK) + 512
}

#[cube]
pub(in crate::simulation) fn success_flag(actors: u32, position: u32) -> u32 {
    success_regions(actors) + position
}

#[cube]
pub(in crate::simulation) fn success_samples(actors: u32) -> u32 {
    success_regions(actors) + actors
}

#[cube]
pub(in crate::simulation) fn success_filters(actors: u32) -> u32 {
    success_samples(actors) + scatter_words(min(actors, comptime!(PREFIX_BUYERS)), actors)
}

#[cube]
pub(in crate::simulation) fn filtered_count(actors: u32, peer: u32) -> u32 {
    success_filters(actors) + scatter_words(actors, actors) + peer
}

pub(in crate::simulation) fn dispatch(
    control: &CubeTensor,
    offset: usize,
    tiling: Tiling,
) -> Tiling {
    match Backend::of(&control.device) {
        Backend::Metal => tiling.dispatched(Dispatch::Bounded {
            counts: control.buffer_arg(),
            offset: u32::try_from(offset).expect("dispatch offset exceeds GPU indexing capacity"),
        }),
        _ => {
            let handle = control.handle.clone();
            let size = handle.size_in_used();
            tiling.dispatched(Dispatch::Device(cubecl::CubeCount::Dynamic(
                handle
                    .offset_start((offset * 4) as u64)
                    .offset_end(size - ((offset + 3) * 4) as u64)
                    .binding(),
            )))
        }
    }
}

#[cube]
pub(in crate::simulation) fn job_count(control: &[u32], #[comptime] word: usize) -> u32 {
    select(control[LATCH_WORD] == 0, control[word], 0)
}

#[derive(Clone, Copy)]
pub(in crate::simulation) enum PreparationWorkgroup {
    Native,
    #[cfg(test)]
    Wide,
}

impl PreparationWorkgroup {
    pub(in crate::simulation) fn width(self, device: &Device) -> u32 {
        match self {
            Self::Native => device.workgroup,
            #[cfg(test)]
            Self::Wide => 256,
        }
    }
}

pub(in crate::simulation) fn prepare_dispatch(
    device: &Device,
    control: &CubeTensor,
    dispatches: &CubeTensor,
    capacity: usize,
) {
    prepare_dispatch_for(
        device,
        control,
        dispatches,
        capacity,
        PreparationWorkgroup::Native,
    );
}

pub(in crate::simulation) fn prepare_dispatch_for(
    device: &Device,
    control: &CubeTensor,
    dispatches: &CubeTensor,
    capacity: usize,
    preparation: PreparationWorkgroup,
) {
    let shape = DispatchShape::new(device, capacity, preparation);
    DispatchPreparation::launch_tiled(device, Tiling::whole(ITEMS, 1, 1), |_| {
        DispatchInputLaunch {
            control: control.buffer_arg(),
            dispatches: dispatches.buffer_arg(),
            workgroup: shape.workgroup,
            histogram_span: shape.histogram_span,
            preparation_resets: preparation_resets(capacity),
            preparation_workgroup: shape.preparation_workgroup,
        }
    });
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(in crate::simulation) struct DispatchShape {
    pub workgroup: u32,
    pub histogram_span: u32,
    pub preparation_workgroup: u32,
}

impl DispatchShape {
    pub(in crate::simulation) fn new(
        device: &Device,
        capacity: usize,
        preparation: PreparationWorkgroup,
    ) -> Self {
        Self {
            workgroup: device.workgroup,
            histogram_span: device.workgroup
                * parallel::ActiveScanTile::new(
                    device,
                    16 * capacity.div_ceil(device.workgroup as usize),
                )
                .items(),
            preparation_workgroup: preparation.width(device),
        }
    }
}

pub(in crate::simulation) fn preparation_resets(capacity: usize) -> u32 {
    (search_counts_offset(capacity) + search_blocks(capacity)) as u32
}

#[derive(CubeType, CubeLaunch)]
struct DispatchInput {
    control: Box<[u32]>,
    dispatches: Box<[u32]>,
    #[cube(comptime)]
    workgroup: u32,
    #[cube(comptime)]
    histogram_span: u32,
    preparation_resets: u32,
    #[cube(comptime)]
    preparation_workgroup: u32,
}

#[derive(CubeType)]
pub(in crate::simulation) struct DispatchTiles {
    pub(in crate::simulation) control: Box<[u32]>,
    dispatches: Words,
    #[cube(comptime)]
    workgroup: u32,
    #[cube(comptime)]
    histogram_span: u32,
    preparation_resets: u32,
    #[cube(comptime)]
    preparation_workgroup: u32,
}

#[cube]
impl DispatchTiles {
    pub(in crate::simulation) fn shaped(
        control: Box<[u32]>,
        dispatches: Words,
        preparation_resets: u32,
        #[comptime] shape: DispatchShape,
    ) -> DispatchTiles {
        DispatchTiles {
            control,
            dispatches,
            workgroup: comptime!(shape.workgroup),
            histogram_span: comptime!(shape.histogram_span),
            preparation_resets,
            preparation_workgroup: comptime!(shape.preparation_workgroup),
        }
    }

    fn of(input: DispatchInput) -> DispatchTiles {
        DispatchTiles {
            control: input.control,
            dispatches: Words::buffer(&input.dispatches),
            workgroup: comptime!(input.workgroup),
            histogram_span: comptime!(input.histogram_span),
            preparation_resets: input.preparation_resets,
            preparation_workgroup: comptime!(input.preparation_workgroup),
        }
    }
}

struct DispatchPreparation;

#[cube]
impl Kernel for DispatchPreparation {
    type Input = DispatchInput;

    fn execute(input: DispatchInput, space: &Partitioning) {
        let mut input = DispatchTiles::of(input);
        for group in space {
            for _unit in &group {
                input.store_dispatches();
            }
        }
    }
}

pub(in crate::simulation) fn prepare_folded_dispatch(
    device: &Device,
    control: &CubeTensor,
    dispatches: &CubeTensor,
    capacity: usize,
    scratch: &CubeTensor,
    count: u32,
) {
    FoldedDispatch::launch_tiled(
        device,
        Tiling::whole(ITEMS, device.workgroup as usize, device.workgroup),
        |_| FoldedDispatchInputLaunch {
            control: control.buffer_arg(),
            dispatches: dispatches.buffer_arg(),
            scratch: scratch.buffer_arg(),
            count,
            workgroup: device.workgroup,
            histogram_span: device.workgroup
                * parallel::ActiveScanTile::new(
                    device,
                    16 * capacity.div_ceil(device.workgroup as usize),
                )
                .items(),
            preparation_resets: (search_counts_offset(capacity) + search_blocks(capacity)) as u32,
            preparation_workgroup: device.workgroup,
        },
    );
}

#[derive(CubeType, CubeLaunch)]
struct FoldedDispatchInput {
    control: Box<[u32]>,
    dispatches: Box<[u32]>,
    scratch: Box<[u32]>,
    count: u32,
    #[cube(comptime)]
    workgroup: u32,
    #[cube(comptime)]
    histogram_span: u32,
    preparation_resets: u32,
    #[cube(comptime)]
    preparation_workgroup: u32,
}

struct FoldedDispatch;

#[cube]
impl Kernel for FoldedDispatch {
    type Input = FoldedDispatchInput;

    fn execute(input: FoldedDispatchInput, space: &Partitioning) {
        let mut scratch = Words::buffer(&input.scratch);
        let count = input.count;
        let mut tiles = DispatchTiles {
            control: input.control,
            dispatches: Words::buffer(&input.dispatches),
            workgroup: comptime!(input.workgroup),
            histogram_span: comptime!(input.histogram_span),
            preparation_resets: input.preparation_resets,
            preparation_workgroup: comptime!(input.preparation_workgroup),
        };
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let jobs = job_count(&tiles.control, RANGE_SLOTS_WORD);
                crate::simulation::economy::settlement::fold_evidence(
                    &mut scratch,
                    &tiles.control,
                    count,
                    jobs,
                    &members,
                );
                sync_cube();
                if members.unit == 0 {
                    tiles.store_dispatches();
                }
            }
        }
    }
}

#[cube]
impl DispatchTiles {
    fn publish_ranges(&self, total: u32, latch: u32) {
        if latch == 0 {
            self.control.store_word(RANGE_SLOTS_WORD, total);
        }
    }

    pub(in crate::simulation) fn store_dispatches(&mut self) {
        let control = &self.control;
        let dispatches = &mut self.dispatches;
        let workgroup = comptime!(self.workgroup);
        control.store_word(LATCH_WORD, KernelFaults::load(control).bits());
        let searches = control[SEARCHES_WORD];
        let order_groups = ceildiv(control[CONSTRUCTED_EVENTS_WORD], workgroup);
        let ranges = control[RANGE_SLOTS_WORD];
        store_dispatch(dispatches, SEARCH_DISPATCH, searches);
        store_dispatch(dispatches, SORT_DISPATCH, order_groups);
        store_dispatch(dispatches, RANGE_DISPATCH, ceildiv(ranges, workgroup));
        store_histogram_dispatches(
            dispatches,
            16 * order_groups,
            comptime!(self.histogram_span),
        );
        store_dispatch(dispatches, QUEUE_DISPATCH, ranges);
        store_dispatch(
            dispatches,
            SEARCH_COMPACT_DISPATCH,
            ceildiv(searches, workgroup),
        );
        let mut preparation_actors = 0u32;
        if control.len() > PREPARATION_ACTORS_WORD {
            preparation_actors = control[PREPARATION_ACTORS_WORD];
        }
        store_dispatch(
            dispatches,
            PREPARATION_DISPATCH,
            ceildiv(
                max(preparation_actors, self.preparation_resets),
                comptime!(self.preparation_workgroup),
            ),
        );
    }
}

#[cube]
pub(super) fn store_histogram_dispatches(
    dispatches: &mut Words,
    mut count: u32,
    #[comptime] span: u32,
) {
    for level in 0..HISTOGRAM_LEVELS {
        count = ceildiv(count, span);
        store_dispatch(
            dispatches,
            HISTOGRAM_DISPATCH + level * DispatchGroups::WORDS,
            count,
        );
    }
}

#[cube]
pub(in crate::simulation) fn store_dispatch(dispatches: &mut Words, offset: usize, groups: u32) {
    let base = offset as u32;
    dispatches.set(
        base + comptime!(DispatchGroups::X as u32),
        min(groups, 65535),
    );
    dispatches.set(
        base + comptime!(DispatchGroups::Y as u32),
        ceildiv(max(groups, 1), 65535),
    );
    dispatches.set(base + comptime!(DispatchGroups::Z as u32), 1);
}

#[cube]
pub(in crate::simulation) fn active(control: &[u32], parameters: &EconomyParameters) -> u32 {
    active_count(
        control,
        comptime!(parameters.discovery),
        parameters.sort_count,
    )
}

#[cube]
pub(in crate::simulation::economy) fn active_count(
    control: &[u32],
    #[comptime] discovery: Discovery,
    _sort_count: u32,
) -> u32 {
    match comptime!(discovery) {
        Discovery::Indexed => control[CONSTRUCTED_EVENTS_WORD],
        #[cfg(test)]
        _ => _sort_count,
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum PeerBound {
    First,
    PastLast,
}

#[derive(CubeType)]
struct SortedPeers<'a> {
    scratch: &'a Words,
    orders: SortedOrders,
    peer: u32,
    #[cube(comptime)]
    bound: PeerBound,
}

#[cube]
impl<'a> SortedProbe for SortedPeers<'a> {
    fn precedes(&self, index: u32) -> bool {
        let other = self.scratch.get(self.orders.peer(index));
        match comptime!(self.bound) {
            PeerBound::First => other < self.peer,
            PeerBound::PastLast => other == self.peer,
        }
    }
}

#[cube]
fn peer_bound<'a>(
    scratch: &'a Words,
    orders: SortedOrders,
    peer: u32,
    start: u32,
    end: u32,
    #[comptime] bound: PeerBound,
) -> u32 {
    let probe = SortedPeers::<'a> {
        scratch,
        orders,
        peer,
        bound,
    };
    partition_point::<SortedPeers<'a>>(&probe, start, end, comptime!(Midpoint::Offset))
}

#[derive(CubeType)]
pub(in crate::simulation::economy) struct OrderRanges<'a> {
    scratch: &'a mut Words,
    control: &'a [u32],
    parameters: &'a EconomyParameters,
}

#[cube]
impl<'a> OrderRanges<'a> {
    pub(in crate::simulation::economy) fn new(
        scratch: &'a mut Words,
        control: &'a [u32],
        parameters: &'a EconomyParameters,
    ) -> Self {
        OrderRanges::<'a> {
            scratch,
            control,
            parameters,
        }
    }

    fn peer(&self, order: u32) -> u32 {
        self.scratch
            .get(SortedOrders::of(self.parameters).peer(order))
    }

    fn after_peer(&self, start: u32, active: u32, peer: u32) -> u32 {
        peer_bound(
            &*self.scratch,
            SortedOrders::of(self.parameters),
            peer,
            start + 1,
            active,
            PeerBound::PastLast,
        )
    }

    fn store(&mut self, slot: u32, start: u32, length: u32) {
        let count = self.parameters.count;
        self.scratch
            .set(scratch_slot(ScratchRegion::RangeStarts, count, slot), start);
        self.scratch.set(
            scratch_slot(ScratchRegion::RangeLengths, count, slot),
            length,
        );
    }

    fn supplier_run(&self, spatial: &Words, config: &EconomyConfig, member: u32) -> RangeRun {
        let sellers = SpatialView::new(spatial, config);
        let orders = active(self.control, self.parameters);
        let mut run = RangeRun::empty();
        if orders > 0 && member < sellers.seller_count() {
            let peer = sellers.seller(member);
            let start = peer_bound(
                &*self.scratch,
                SortedOrders::of(self.parameters),
                peer,
                0u32,
                orders,
                PeerBound::First,
            );
            if start < orders && self.peer(start) == peer {
                run.slots = 1;
                run.start = start;
                run.peer = peer;
                run.after = self.after_peer(start, orders, peer);
            }
        }
        run
    }

    fn order_run(
        &self,
        config: &EconomyConfig,
        id: u32,
        #[comptime] table: RangeTable,
    ) -> RangeRun {
        let parameters = self.parameters;
        let active = active(self.control, parameters);
        let mut first = false;
        if id < active {
            first = id == 0;
            if id > 0 {
                first = self.peer(id - 1) != self.peer(id);
            }
        }
        let mut run = RangeRun::empty();
        if first {
            run.start = id;
            run.peer = self.peer(id);
            run.after = self.after_peer(id, active, run.peer);
            run.slots = min(run.after - id, MAX_RANGE_SPACING);
            if comptime!(
                table == RangeTable::Queue
                    || matches!(
                        parameters.market,
                        MarketFlag::Consumer(_) | MarketFlag::Payroll
                    )
                    || parameters.market == MarketFlag::Labor
                        && config.bargaining.enabled == Feature::Disabled
            ) {
                run.slots = 1;
            }
        }
        run
    }

    fn range_run(
        &self,
        spatial: &Words,
        config: &EconomyConfig,
        item: u32,
        #[comptime] table: RangeTable,
    ) -> RangeRun {
        match comptime!(table) {
            RangeTable::Suppliers => self.supplier_run(spatial, config, item),
            _ => self.order_run(config, item, table),
        }
    }

    pub(in crate::simulation::economy) fn count_ranges(
        &mut self,
        spatial: &Words,
        config: &EconomyConfig,
        item: u32,
        #[comptime] table: RangeTable,
        members: &Members,
    ) {
        let run = self.range_run(spatial, config, item, table);
        if members.item == 0 {
            self.scratch.set(
                tail_slot(config.actors, RANGE_ORIGIN),
                self.control[RANGE_SLOTS_WORD],
            );
        }
        let total =
            parallel::reduce::<u32>(run.slots, comptime!(parallel::Reduction::Sum), members);
        if members.unit == 0 {
            self.scratch.set(
                block_slot(0u32, self.parameters.count, members.group),
                total,
            );
        }
    }

    pub(in crate::simulation::economy) fn join_ranges(
        &mut self,
        spatial: &Words,
        config: &EconomyConfig,
        item: u32,
        #[comptime] table: RangeTable,
        members: &Members,
    ) {
        let groups = ceildiv(self.range_items(spatial, config, table), members.width);
        if members.group < groups {
            let count = self.parameters.count;
            let run = self.range_run(spatial, config, item, table);
            let mut before = 0u32;
            let mut block = members.unit;
            while block < members.group {
                before += self.scratch.get(block_slot(0u32, count, block));
                block += members.width;
            }
            let origin = self.scratch.get(tail_slot(config.actors, RANGE_ORIGIN));
            let base = origin
                + parallel::scan_prefix(before, comptime!(self.parameters.scan), members).total;
            let prefix = parallel::scan_prefix(run.slots, comptime!(self.parameters.scan), members);
            self.place_run(&run, base + prefix.inclusive - run.slots, table);
            let writer = members.unit == 0 && members.group + 1 == groups;
            if writer {
                self.control
                    .store_word(RANGE_SLOTS_WORD, base + prefix.total);
            }
        }
    }

    pub(in crate::simulation::economy) fn joined_total(
        &self,
        spatial: &Words,
        config: &EconomyConfig,
        #[comptime] table: RangeTable,
        members: &Members,
    ) -> u32 {
        let count = self.parameters.count;
        let groups = ceildiv(self.range_items(spatial, config, table), members.width);
        let mut sum = 0u32;
        let mut block = members.unit;
        while block < groups {
            sum += self.scratch.get(block_slot(0u32, count, block));
            block += members.width;
        }
        self.scratch.get(tail_slot(config.actors, RANGE_ORIGIN))
            + parallel::scan_prefix(sum, comptime!(self.parameters.scan), members).total
    }

    fn range_items(
        &self,
        spatial: &Words,
        config: &EconomyConfig,
        #[comptime] table: RangeTable,
    ) -> u32 {
        match comptime!(table) {
            RangeTable::Suppliers => SpatialView::new(spatial, config).seller_count(),
            _ => active(self.control, self.parameters),
        }
    }

    fn place_run(&mut self, run: &RangeRun, slot: u32, #[comptime] table: RangeTable) {
        let count = self.parameters.count;
        if run.slots > 0 {
            self.store(slot, run.start, run.after - run.start);
            let starts = scratch_slot(ScratchRegion::RangeStarts, count, slot);
            for gap in 1..run.slots {
                self.scratch.set(starts + gap, u32::MAX);
            }
            if comptime!(table != RangeTable::Queue) {
                self.scratch.set(
                    scratch_slot(ScratchRegion::FILL_CURSORS, count, run.peer),
                    run.after,
                );
            }
        }
    }

    pub(in crate::simulation::economy) fn scan_ranges(
        &mut self,
        spatial: &Words,
        config: &EconomyConfig,
        #[comptime] table: RangeTable,
        members: &Members,
    ) {
        let items = self.range_items(spatial, config, table);
        let origin = self.control[RANGE_SLOTS_WORD];
        let total = parallel::scan_blocks(
            &mut self.scratch,
            block_slot(0u32, self.parameters.count, 0u32),
            ceildiv(items, members.width),
            origin,
            members,
        );
        if members.unit == 0 {
            self.control.store_word(RANGE_SLOTS_WORD, total);
        }
    }

    pub(in crate::simulation::economy) fn fill_ranges(
        &mut self,
        spatial: &Words,
        config: &EconomyConfig,
        item: u32,
        #[comptime] table: RangeTable,
        members: &Members,
    ) {
        let run = self.range_run(spatial, config, item, table);
        let base = self
            .scratch
            .get(block_slot(0u32, self.parameters.count, members.group));
        let prefix = parallel::scan_prefix(run.slots, comptime!(self.parameters.scan), members);
        self.place_run(&run, base + prefix.inclusive - run.slots, table);
    }
}

#[derive(CubeType, CubeLaunch)]
pub(in crate::simulation) struct RangeBoundaryInput {
    pub config: crate::simulation::economy::configuration::EconomySettings,
    pub spatial: Box<[u32]>,
    pub scratch: Box<[u32]>,
    pub control: Box<[u32]>,
    pub dispatches: Box<[u32]>,
    pub parameters: EconomyParameters,
    pub preparation_resets: u32,
    #[cube(comptime)]
    pub shape: DispatchShape,
}

pub(in crate::simulation) struct RangeBoundary;

#[cube]
impl Kernel for RangeBoundary {
    type Input = RangeBoundaryInput;

    fn execute(input: RangeBoundaryInput, space: &Partitioning) {
        let mut config = EconomyConfig::of(input.config);
        let mut parameters = input.parameters;
        parameters.refresh(&mut config);
        let spatial = Words::buffer(&input.spatial);
        let mut scratch = Words::buffer(&input.scratch);
        let mut tiles = DispatchTiles::shaped(
            input.control,
            Words::buffer(&input.dispatches),
            input.preparation_resets,
            comptime!(input.shape),
        );
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let latch = parallel::reduce::<u32>(
                    tiles.control[LATCH_WORD],
                    comptime!(parallel::Reduction::Maximum),
                    &members,
                );
                if latch == 0 {
                    OrderRanges::new(&mut scratch, &tiles.control, &parameters).join_ranges(
                        &spatial,
                        &config,
                        members.item,
                        comptime!(RangeTable::Suppliers),
                        &members,
                    );
                }
                if members.group == 0 {
                    let total = OrderRanges::new(&mut scratch, &tiles.control, &parameters)
                        .joined_total(
                            &spatial,
                            &config,
                            comptime!(RangeTable::Suppliers),
                            &members,
                        );
                    if members.unit == 0 {
                        tiles.publish_ranges(total, latch);
                        tiles.store_dispatches();
                    }
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(in crate::simulation::economy) enum RangeTable {
    Suppliers,
    Orders,
    Queue,
}

#[derive(CubeType, Clone, Copy)]
struct RangeRun {
    slots: u32,
    start: u32,
    after: u32,
    peer: u32,
}

#[cube]
impl RangeRun {
    fn empty() -> RangeRun {
        RangeRun {
            slots: 0u32,
            start: 0u32,
            after: 0u32,
            peer: 0u32,
        }
    }
}

#[cube]
pub(in crate::simulation) fn compact_proposal(
    peer: u32,
    scratch: &mut Words,
    parameters: &EconomyParameters,
    id: u32,
    members: &Members,
) {
    let count = parameters.count;
    let mut present = 0u32;
    if id < count {
        present = u32::cast_from(peer != u32::MAX);
        KernelEventStatus::new(comptime!(EventStatus::Inactive))
            .store(scratch, scratch_slot(ScratchRegion::Statuses, count, id));
        scratch.set(
            scratch_slot(ScratchRegion::RangeStarts, count, id),
            u32::MAX,
        );
    }
    let prefix = parallel::scan_prefix(present, comptime!(parameters.scan), members);
    if id < count {
        scratch.set(
            scratch_slot(ScratchRegion::RangeLengths, count, id),
            prefix.inclusive,
        );
    }
    if members.unit == 0 {
        scratch.set(
            scratch_slot(ScratchRegion::Totals, count, members.group),
            prefix.total,
        );
    }
}

#[cube]
pub(in crate::simulation) fn compact_fill(
    proposals: &mut Words,
    scratch: &mut Words,
    control: &[u32],
    parameters: &EconomyParameters,
    id: u32,
    members: &Members,
) {
    let count = parameters.count;
    let block = members.group;
    if id == 0 {
        let blocks = ceildiv(count, members.width);
        control.store_word(
            CONSTRUCTED_EVENTS_WORD,
            scratch.get(scratch_slot(ScratchRegion::Totals, count, blocks - 1)),
        );
    }
    if id < count {
        let actor = (id + parameters.settlement_rotation) % count;
        let peer = proposals.get(proposal_word(actor, ProposalLayout::ACTOR));
        if peer != u32::MAX {
            let mut slot = scratch.get(scratch_slot(ScratchRegion::RangeLengths, count, id)) - 1;
            if block > 0 {
                slot += scratch.get(scratch_slot(ScratchRegion::Totals, count, block - 1));
            }
            scratch.set(scratch_slot(ScratchRegion::Peers, count, slot), peer);
            scratch.set(scratch_slot(ScratchRegion::Buyers, count, slot), actor);
        }
    }
}

#[cube]
pub(in crate::simulation) fn radix_local(
    scratch: &mut Words,
    control: &[u32],
    parameters: &EconomyParameters,
    id: u32,
    members: &Members,
) {
    let size = RadixPassSize::new(control, parameters, members);
    radix_local_digits(scratch, &size, parameters, id, 0, 4u32, 16u32, members);
}

#[cube]
fn radix_key(key: u32, base: u32) -> u32 {
    select(key == u32::MAX, key, key - base)
}

#[derive(CubeType)]
pub(in crate::simulation) struct RadixPassSize {
    active: u32,
    pub blocks: u32,
}

#[cube]
impl RadixPassSize {
    pub fn new(control: &[u32], parameters: &EconomyParameters, members: &Members) -> Self {
        let active = active(control, parameters);
        RadixPassSize {
            active,
            blocks: ceildiv(active, members.width),
        }
    }
}

#[cube]
pub(in crate::simulation) fn radix_local_digits(
    scratch: &mut Words,
    size: &RadixPassSize,
    parameters: &EconomyParameters,
    id: u32,
    key_base: u32,
    #[comptime] bits: u32,
    histogram_bins: u32,
    members: &Members,
) {
    let count = parameters.count;
    let active_count = size.active;
    let block = id / members.width;
    let blocks = size.blocks;
    let lane = members.unit as usize;
    let source = parameters.sort_source;
    let shift = parameters.sort_width;
    if block * members.width < active_count {
        let mut keys = Shared::<[u32]>::new_slice(256usize);
        let mut items = Shared::<[u32]>::new_slice(256usize);
        let mut starts = Shared::<[u32]>::new_slice((1u32 << bits) as usize);
        let mut ends = Shared::<[u32]>::new_slice((1u32 << bits) as usize);
        if members.unit < (1u32 << bits) {
            starts[lane] = 0;
            ends[lane] = 0;
        }
        let orders = SortedOrders::new(source, count);
        let mut key = max_word();
        let mut item = 0u32;
        if id < active_count {
            key = scratch.get(orders.peer(id));
            item = scratch.get(orders.buyer(id));
        }
        #[unroll]
        for pair in 0..(bits + 1) / 2 {
            let mask = select(2 * pair + 1 < bits, 3u32, 1u32);
            let digit = (radix_key(key, key_base) >> (shift + 2 * pair)) & mask;
            let encoded = select(digit < 3, 1u32 << (9 * digit), 0u32);
            let prefix = parallel::scan_prefix(encoded, comptime!(parameters.scan), members);
            let preceding = prefix.total & ((1u32 << (9 * digit)) - 1);
            let base = (preceding & 511) + ((preceding >> 9) & 511) + (preceding >> 18);
            let counted = (prefix.inclusive & 511)
                + ((prefix.inclusive >> 9) & 511)
                + (prefix.inclusive >> 18);
            let inclusive = select(
                digit < 3,
                (prefix.inclusive >> (9 * digit)) & 511,
                members.unit + 1 - counted,
            );
            let target = base + inclusive - 1;
            keys[target as usize] = key;
            items[target as usize] = item;
            sync_cube();
            key = keys[lane];
            item = items[lane];
            sync_cube();
        }
        let digit = (radix_key(key, key_base) >> shift) & ((1u32 << bits) - 1);
        let length = min(members.width, active_count - block * members.width);
        let previous =
            (radix_key(keys[preceding(members.unit)], key_base) >> shift) & ((1u32 << bits) - 1);
        let next = (radix_key(
            keys[min(members.unit + 1, members.width - 1) as usize],
            key_base,
        ) >> shift)
            & ((1u32 << bits) - 1);
        if id < active_count && (members.unit == 0 || previous != digit) {
            starts[digit as usize] = members.unit;
        }
        if id < active_count && (members.unit + 1 == length || next != digit) {
            ends[digit as usize] = members.unit + 1;
        }
        sync_cube();
        if id < active_count {
            scratch.set(orders.peer(id), key);
            scratch.set(orders.buyer(id), item);
            scratch.set(
                scratch_slot(ScratchRegion::RangeLengths, count, id),
                members.unit - starts[digit as usize],
            );
        }
        if members.unit < histogram_bins {
            scratch.set(
                scratch_slot(ScratchRegion::Totals, count, members.unit * blocks + block),
                ends[lane] - starts[lane],
            );
        }
    }
}

#[cube]
pub(in crate::simulation) fn radix_scatter(
    scratch: &mut Words,
    control: &[u32],
    parameters: &EconomyParameters,
    id: u32,
    members: &Members,
) {
    let size = RadixPassSize::new(control, parameters, members);
    radix_scatter_digits(
        scratch,
        &size,
        parameters,
        id,
        0,
        comptime!(parallel::HistogramScan::Complete),
        4u32,
        members.width,
        16 * ceildiv(parameters.count, members.width),
        members,
    );
}

#[cube]
pub(in crate::simulation) fn radix_scatter_digits(
    scratch: &mut Words,
    size: &RadixPassSize,
    parameters: &EconomyParameters,
    id: u32,
    key_base: u32,
    #[comptime] output: parallel::HistogramScan,
    #[comptime] bits: u32,
    histogram_span: u32,
    histogram_bound: u32,
    members: &Members,
) {
    let count = parameters.count;
    if id < size.active {
        let blocks = size.blocks;
        let source = SortedOrders::of(parameters);
        let destination = SortedOrders::new(alternate_source(parameters.sort_source, count), count);
        let key = scratch.get(source.peer(id));
        let digit = (radix_key(key, key_base) >> parameters.sort_width) & ((1u32 << bits) - 1);
        let histogram = digit * blocks + id / members.width;
        let mut target = scratch.get(scratch_slot(ScratchRegion::RangeLengths, count, id));
        if histogram > 0 {
            target += scratch.get(scratch_slot(ScratchRegion::Totals, count, histogram - 1));
        }
        target += radix_histogram_offset(
            scratch,
            count,
            histogram,
            output,
            histogram_span,
            histogram_bound,
        );
        scratch.set(destination.peer(target), key);
        scratch.set(destination.buyer(target), scratch.get(source.buyer(id)));
    }
}

#[cube]
fn radix_histogram_offset(
    scratch: &mut Words,
    count: u32,
    histogram: u32,
    #[comptime] output: parallel::HistogramScan,
    histogram_span: u32,
    histogram_bound: u32,
) -> u32 {
    match comptime!(output) {
        parallel::HistogramScan::Complete => 0u32,
        parallel::HistogramScan::BlockLocal => {
            let tile = (max(histogram, 1) - 1) / histogram_span;
            let mut offset = 0u32;
            if tile > 0 {
                offset = scratch.get(scratch_slot(
                    ScratchRegion::Totals,
                    count,
                    histogram_bound + tile - 1,
                ));
            }
            offset
        }
    }
}

#[cfg(test)]
pub(in crate::simulation) fn feedback_boundary(
    device: &Device,
    control: &CubeTensor,
    feedback: &CubeTensor,
    source: FeedbackSource,
) {
    FeedbackBoundary::launch_tiled(device, Tiling::whole(ITEMS, 1, 1), |_| {
        FeedbackInputLaunch {
            control: control.buffer_arg(),
            feedback: feedback.buffer_arg(),
            source,
        }
    });
}

#[cfg(test)]
#[derive(CubeType, CubeLaunch)]
struct FeedbackInput {
    control: Box<[u32]>,
    feedback: Box<[u32]>,
    #[cube(comptime)]
    source: FeedbackSource,
}

#[cfg(test)]
struct FeedbackBoundary;

#[cfg(test)]
#[cube]
impl Kernel for FeedbackBoundary {
    type Input = FeedbackInput;

    fn execute(input: FeedbackInput, _space: &Partitioning) {
        FeedbackContext::boundary(&Words::buffer(&input.control), comptime!(input.source))
            .store(&input.feedback);
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(in crate::simulation) enum FeedbackOrigin {
    Header,
    Boundary(FeedbackSource),
}

#[derive(CubeType, Clone, Copy)]
pub(in crate::simulation) struct FeedbackContext {
    pub source: u32,
    pub events: u32,
    pub latched: u32,
}

#[cube]
impl FeedbackContext {
    pub(in crate::simulation) fn of(
        feedback: &[u32],
        control: &Words,
        #[comptime] origin: FeedbackOrigin,
    ) -> FeedbackContext {
        match comptime!(origin) {
            FeedbackOrigin::Header => FeedbackContext::header(feedback),
            FeedbackOrigin::Boundary(source) => FeedbackContext::boundary(control, source),
        }
    }

    fn header(feedback: &[u32]) -> FeedbackContext {
        FeedbackContext {
            source: feedback[FEEDBACK_SOURCE_WORD],
            events: feedback[FEEDBACK_EVENTS_WORD],
            latched: feedback[FEEDBACK_LATCHED_FAULTS_WORD],
        }
    }

    fn boundary(control: &Words, #[comptime] source: FeedbackSource) -> FeedbackContext {
        let code = match comptime!(source) {
            FeedbackSource::Constructed => code_word::<FeedbackSource>(FeedbackSource::Constructed),
            FeedbackSource::ObserveStaples => {
                code_word::<FeedbackSource>(FeedbackSource::ObserveStaples)
            }
            FeedbackSource::UnfilledCheckout => select(
                control.get(comptime!(BREAD_FILLED_WORD as u32)) == 0,
                code_word::<FeedbackSource>(FeedbackSource::Constructed),
                code_word::<FeedbackSource>(FeedbackSource::ObserveStaples),
            ),
            FeedbackSource::Searches => select(
                (control.get(comptime!(WIDE_ORDERS_WORD as u32))
                    | control.get(comptime!(EMPTY_ORDERS_WORD as u32)))
                    == 0,
                code_word::<FeedbackSource>(FeedbackSource::Searches),
                code_word::<FeedbackSource>(FeedbackSource::Constructed),
            ),
        };
        FeedbackContext {
            source: code,
            events: select(
                code == code_word::<FeedbackSource>(FeedbackSource::Searches),
                control.get(comptime!(SEARCHES_WORD as u32)),
                control.get(comptime!(CONSTRUCTED_EVENTS_WORD as u32)),
            ),
            latched: KernelFaults::gather(control).bits(),
        }
    }

    pub(in crate::simulation) fn store(&self, feedback: &[u32]) {
        feedback.store_word(FEEDBACK_LATCHED_FAULTS_WORD, self.latched);
        feedback.store_word(FEEDBACK_SOURCE_WORD, self.source);
        feedback.store_word(FEEDBACK_EVENTS_WORD, self.events);
    }
}
