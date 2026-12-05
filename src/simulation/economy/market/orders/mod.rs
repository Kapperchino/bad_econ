use super::sorting::preceding;
use crate::domain::codes::word_codes;
use crate::simulation::capabilities::Backend;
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
        scratch::SortedOrders,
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
    BREAD_FILLED_WORD, FEEDBACK_EVENTS_WORD, FEEDBACK_LATCHED_FAULTS_WORD, FEEDBACK_SOURCE_WORD,
    LATCH_WORD, PREPARATION_ACTORS_WORD, RANGE_SLOTS_WORD, SEARCHES_WORD, WIDE_ORDERS_WORD,
};
const MAX_RANGE_SPACING: u32 = 32;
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
pub(in crate::simulation) fn faults_clear(control: &[Atomic<u32>]) -> bool {
    (control[LATCH_WORD].load() | control[FAULT_WORD].load()) == 0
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

pub(in crate::simulation) fn filtered_counts_offset(actors: usize) -> usize {
    search_counts_offset(actors) + 2 * search_blocks(actors) + 512
}

#[cube]
pub(in crate::simulation) fn filtered_count(actors: u32, peer: u32) -> u32 {
    ceildiv(actors, 32) + 2 * ceildiv(actors, COMPACTION_BLOCK) + 512 + peer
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
pub(in crate::simulation) fn job_count(control: &[Atomic<u32>], #[comptime] word: usize) -> u32 {
    select(control[LATCH_WORD].load() == 0, control[word].load(), 0)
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
    DispatchPreparation::launch_tiled(device, Tiling::whole(ITEMS, 1, 1), |_| {
        DispatchInputLaunch {
            control: control.buffer_arg(),
            dispatches: dispatches.buffer_arg(),
            workgroup: device.workgroup,
            histogram_span: device.workgroup
                * parallel::ActiveScanTile::new(
                    device,
                    16 * capacity.div_ceil(device.workgroup as usize),
                )
                .items(),
            preparation_resets: (search_counts_offset(capacity) + search_blocks(capacity)) as u32,
            preparation_workgroup: preparation.width(device),
        }
    });
}

#[derive(CubeType, CubeLaunch)]
struct DispatchInput {
    control: Box<[Atomic<u32>]>,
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
struct DispatchTiles {
    control: Box<[Atomic<u32>]>,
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
                let control = &input.control;
                let dispatches = &mut input.dispatches;
                let workgroup = comptime!(input.workgroup);
                control[LATCH_WORD].store(control[FAULT_WORD].load());
                let searches = control[SEARCHES_WORD].load();
                let order_groups = ceildiv(control[CONSTRUCTED_EVENTS_WORD].load(), workgroup);
                let ranges = control[RANGE_SLOTS_WORD].load();
                store_dispatch(dispatches, SEARCH_DISPATCH, searches);
                store_dispatch(dispatches, SORT_DISPATCH, order_groups);
                store_dispatch(dispatches, RANGE_DISPATCH, ceildiv(ranges, workgroup));
                store_histogram_dispatches(
                    dispatches,
                    16 * order_groups,
                    comptime!(input.histogram_span),
                );
                store_dispatch(dispatches, QUEUE_DISPATCH, ranges);
                store_dispatch(
                    dispatches,
                    SEARCH_COMPACT_DISPATCH,
                    ceildiv(searches, workgroup),
                );
                let mut preparation_actors = 0u32;
                if control.len() > PREPARATION_ACTORS_WORD {
                    preparation_actors = control[PREPARATION_ACTORS_WORD].load();
                }
                store_dispatch(
                    dispatches,
                    PREPARATION_DISPATCH,
                    ceildiv(
                        max(preparation_actors, input.preparation_resets),
                        comptime!(input.preparation_workgroup),
                    ),
                );
            }
        }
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
pub(in crate::simulation) fn active(
    control: &[Atomic<u32>],
    parameters: &EconomyParameters,
) -> u32 {
    active_count(
        control,
        comptime!(parameters.discovery),
        parameters.sort_count,
    )
}

#[cube]
pub(in crate::simulation::economy) fn active_count(
    control: &[Atomic<u32>],
    #[comptime] discovery: Discovery,
    _sort_count: u32,
) -> u32 {
    match comptime!(discovery) {
        Discovery::Indexed => control[CONSTRUCTED_EVENTS_WORD].load(),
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
    control: &'a [Atomic<u32>],
    parameters: &'a EconomyParameters,
}

#[cube]
impl<'a> OrderRanges<'a> {
    pub(in crate::simulation::economy) fn new(
        scratch: &'a mut Words,
        control: &'a [Atomic<u32>],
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

    pub(in crate::simulation::economy) fn record_supplier(
        &mut self,
        spatial: &Words,
        config: &EconomyConfig,
        member: u32,
    ) {
        let sellers = SpatialView::new(spatial, config);
        let orders = active(self.control, self.parameters);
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
                let after = self.after_peer(start, orders, peer);
                let slot = self.control[RANGE_SLOTS_WORD].fetch_add(1);
                self.store(slot, start, after - start);
                self.scratch.set(
                    scratch_slot(ScratchRegion::FILL_CURSORS, self.parameters.count, peer),
                    after,
                );
            }
        }
    }

    pub(in crate::simulation::economy) fn record_order(
        &mut self,
        config: &EconomyConfig,
        id: u32,
        members: &Members,
    ) {
        let parameters = self.parameters;
        let count = parameters.count;
        let active = active(self.control, parameters);
        let mut first = false;
        if id < active {
            first = id == 0;
            if id > 0 {
                first = self.peer(id - 1) != self.peer(id);
            }
        }
        let mut slots = 0u32;
        let mut length = 0u32;
        if first {
            let peer = self.peer(id);
            let after = self.after_peer(id, active, peer);
            length = after - id;
            self.scratch.set(
                scratch_slot(ScratchRegion::FILL_CURSORS, count, peer),
                after,
            );
            slots = min(length, MAX_RANGE_SPACING);
            if comptime!(
                matches!(
                    parameters.market,
                    MarketFlag::Consumer(_) | MarketFlag::Payroll
                ) || parameters.market == MarketFlag::Labor
                    && config.bargaining.enabled == Feature::Disabled
            ) {
                slots = 1;
            }
        }
        let prefix = parallel::scan_prefix(slots, comptime!(parameters.scan), members);
        let mut base = Shared::<u32>::new();
        if members.unit == 0 && prefix.total > 0 {
            *base = self.control[RANGE_SLOTS_WORD].fetch_add(prefix.total);
        }
        sync_cube();
        if first {
            let slot = *base + prefix.inclusive - slots;
            self.store(slot, id, length);
            let starts = scratch_slot(ScratchRegion::RangeStarts, count, slot);
            for gap in 1..slots {
                self.scratch.set(starts + gap, u32::MAX);
            }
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
    control: &[Atomic<u32>],
    parameters: &EconomyParameters,
    id: u32,
    members: &Members,
) {
    let count = parameters.count;
    let block = members.group;
    if id == 0 {
        let blocks = ceildiv(count, members.width);
        control[CONSTRUCTED_EVENTS_WORD].store(scratch.get(scratch_slot(
            ScratchRegion::Totals,
            count,
            blocks - 1,
        )));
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
    control: &[Atomic<u32>],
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
    pub fn new(control: &[Atomic<u32>], parameters: &EconomyParameters, members: &Members) -> Self {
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
    control: &[Atomic<u32>],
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

#[derive(CubeType, CubeLaunch)]
struct FeedbackInput {
    control: Box<[Atomic<u32>]>,
    feedback: Box<[Atomic<u32>]>,
    #[cube(comptime)]
    source: FeedbackSource,
}

struct FeedbackBoundary;

#[cube]
impl Kernel for FeedbackBoundary {
    type Input = FeedbackInput;

    fn execute(input: FeedbackInput, _space: &Partitioning) {
        let control = &input.control;
        let feedback = &input.feedback;
        let source = match comptime!(input.source) {
            FeedbackSource::Constructed => code_word::<FeedbackSource>(FeedbackSource::Constructed),
            FeedbackSource::ObserveStaples => {
                code_word::<FeedbackSource>(FeedbackSource::ObserveStaples)
            }
            FeedbackSource::UnfilledCheckout => select(
                control[BREAD_FILLED_WORD].load() == 0,
                code_word::<FeedbackSource>(FeedbackSource::Constructed),
                code_word::<FeedbackSource>(FeedbackSource::ObserveStaples),
            ),
            FeedbackSource::Searches => select(
                control[WIDE_ORDERS_WORD].load() == 0,
                code_word::<FeedbackSource>(FeedbackSource::Searches),
                code_word::<FeedbackSource>(FeedbackSource::Constructed),
            ),
        };
        feedback[FEEDBACK_LATCHED_FAULTS_WORD].store(control[FAULT_WORD].load());
        feedback[FEEDBACK_SOURCE_WORD].store(source);
        let count = select(
            source == code_word::<FeedbackSource>(FeedbackSource::Searches),
            control[SEARCHES_WORD].load(),
            control[CONSTRUCTED_EVENTS_WORD].load(),
        );
        feedback[FEEDBACK_EVENTS_WORD].store(count);
    }
}
