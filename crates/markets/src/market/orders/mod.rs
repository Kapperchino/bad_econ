#[cfg(any(test, feature = "testing"))]
pub mod testing;
use super::sorting::preceding;
use crate::market::search::SearchColumn;
use crate::{
    bargaining::WageSetting,
    configuration::EconomyConfig,
    flags::*,
    parameters::*,
    scratch::{
        ScratchRegion, SortedOrders, TailSlot, alternate_source, block_slot, scratch_slot,
        tail_slot,
    },
};
use bad_econ_compute::Device;
use bad_econ_compute::gpu::device::MAX_WORKGROUP_SIZE;
use bad_econ_compute::{
    parallel::{
        self,
        search::{SortedProbe, SortedProbeExpand, partition_point},
    },
    storage::{codes::max_word, flags::*, rows::word_layout, tiles::Words, words::ceildiv},
    system::{AsBufferArg, ITEMS, Members, Tiling},
};
use bad_econ_core::{system, system::Config};
use bad_econ_domain::ActorRows;
pub use bad_econ_world::dispatch::{DispatchGroups, active};
use bad_econ_world::host::{Control, ControlHost, EconomyHost};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

const MAX_RANGE_SPACING: u32 = 32;
pub const RANGE_JOIN_LIMIT: usize = 1 << 16;
const HISTOGRAM_LEVELS: usize = 6;
word_layout!(
    pub(crate) struct DispatchLayout {
        search: DispatchGroups => SEARCH,
        sort: DispatchGroups => SORT,
        range: DispatchGroups => RANGE,
        histograms: [DispatchGroups; HISTOGRAM_LEVELS] => HISTOGRAMS,
        queue: DispatchGroups => QUEUE,
        search_compact: DispatchGroups => SEARCH_COMPACT,
        preparation: DispatchGroups => PREPARATION,
    }
);
pub const SEARCH_DISPATCH: usize = DispatchLayout::SEARCH;
pub const SORT_DISPATCH: usize = DispatchLayout::SORT;
pub const RANGE_DISPATCH: usize = DispatchLayout::RANGE;
pub const HISTOGRAM_DISPATCH: usize = DispatchLayout::HISTOGRAMS;
pub const QUEUE_DISPATCH: usize = DispatchLayout::QUEUE;
pub const SEARCH_COMPACT_DISPATCH: usize = DispatchLayout::SEARCH_COMPACT;
pub const PREPARATION_DISPATCH: usize = DispatchLayout::PREPARATION;
pub const COMPACTION_BLOCK: u32 = 256;

#[cube]
pub(crate) fn faults_clear(control: &[u32]) -> bool {
    (control[LATCH_WORD] | KernelFaults::load(control).bits()) == 0
}

pub struct SearchBuffers {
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
        rows.len() * SearchColumn::COUNT
    }

    fn success_words(rows: &ActorRows) -> usize {
        success_regions_offset(rows.len()) + rows.len()
    }

    pub fn dispatch_buffer(device: &Device) -> CubeTensor {
        device
            .client
            .memory_dedicated_allocation((DispatchLayout::WORDS * size_of::<u32>()) as u64, |_| {
                device.empty(DispatchLayout::WORDS)
            })
    }
}

const SUCCESS_WORD_BITS: u32 = 32;
const SUCCESS_REGION_PADDING: u32 = 512;

pub fn search_counts_offset(actors: usize) -> usize {
    actors.div_ceil(SUCCESS_WORD_BITS as usize)
}

pub fn search_blocks(actors: usize) -> usize {
    actors.div_ceil(COMPACTION_BLOCK as usize)
}

pub fn success_regions_offset(actors: usize) -> usize {
    search_counts_offset(actors) + 2 * search_blocks(actors) + SUCCESS_REGION_PADDING as usize
}

#[cube]
fn success_regions(actors: u32) -> u32 {
    ceildiv(actors, SUCCESS_WORD_BITS)
        + 2 * ceildiv(actors, COMPACTION_BLOCK)
        + SUCCESS_REGION_PADDING
}

#[cube]
pub fn success_flag(actors: u32, position: u32) -> u32 {
    success_regions(actors) + position
}

#[cube]
pub(crate) fn job_count(control: &[u32], #[comptime] word: usize) -> u32 {
    select(control[LATCH_WORD] == 0, control[word], 0)
}

pub fn prepare_dispatch(
    device: &Device,
    control: &CubeTensor,
    dispatches: &CubeTensor,
    capacity: usize,
) {
    ControlHost::new(device, control).dispatch::<_, DispatchInput>(
        publish_dispatches,
        Tiling::whole(ITEMS, 1, 1),
        |_| DispatchInputLaunch {
            dispatches: dispatches.buffer_arg(),
            preparation_resets: preparation_resets(capacity),
            shape: DispatchShape::new(device, capacity),
        },
    );
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub struct DispatchShape {
    pub workgroup: u32,
    pub histogram_span: u32,
}

impl DispatchShape {
    pub fn new(device: &Device, capacity: usize) -> Self {
        Self {
            workgroup: device.workgroup(),
            histogram_span: device.workgroup()
                * parallel::ActiveScanTile::new(
                    device,
                    16 * capacity.div_ceil(device.workgroup() as usize),
                )
                .items(),
        }
    }
}

pub fn preparation_resets(capacity: usize) -> u32 {
    (search_counts_offset(capacity) + search_blocks(capacity)) as u32
}

#[derive(CubeType, CubeLaunch)]
struct DispatchInput {
    dispatches: Words,
    preparation_resets: u32,
    #[cube(comptime)]
    shape: DispatchShape,
}

#[derive(CubeType)]
pub(crate) struct DispatchTiles {
    pub(crate) control: Box<[u32]>,
    dispatches: Words,
    #[cube(comptime)]
    workgroup: u32,
    #[cube(comptime)]
    histogram_span: u32,
    preparation_resets: u32,
}

#[cube]
impl DispatchTiles {
    pub(crate) fn shaped(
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
        }
    }
}

#[system(threads)]
fn publish_dispatches(control: Control, input: Config<DispatchInput>) {
    DispatchTiles::shaped(
        control.words,
        input.value.dispatches,
        input.value.preparation_resets,
        comptime!(input.value.shape),
    )
    .store_dispatches();
}

pub fn prepare_folded_dispatch(
    host: &EconomyHost<'_>,
    dispatches: &CubeTensor,
    capacity: usize,
    scratch: &CubeTensor,
    count: u32,
) {
    host.dispatch::<_, FoldedDispatchInput>(
        fold_dispatch_evidence,
        Tiling::whole(ITEMS, MAX_WORKGROUP_SIZE as usize, MAX_WORKGROUP_SIZE),
        |_| FoldedDispatchInputLaunch {
            dispatches: dispatches.buffer_arg(),
            scratch: scratch.buffer_arg(),
            count,
            preparation_resets: preparation_resets(capacity),
            shape: DispatchShape::new(host.device(), capacity),
        },
    );
}

#[derive(CubeType, CubeLaunch)]
struct FoldedDispatchInput {
    dispatches: Words,
    scratch: Words,
    count: u32,
    preparation_resets: u32,
    #[cube(comptime)]
    shape: DispatchShape,
}

#[system(threads)]
fn fold_dispatch_evidence(control: Control, input: Config<FoldedDispatchInput>, members: Members) {
    let mut scratch = input.value.scratch;
    let mut tiles = DispatchTiles::shaped(
        control.words,
        input.value.dispatches,
        input.value.preparation_resets,
        comptime!(input.value.shape),
    );
    let jobs = job_count(&tiles.control, RANGE_SLOTS_WORD);
    crate::settlement::batch::fold_evidence(
        &mut scratch,
        &mut tiles.control,
        input.value.count,
        jobs,
        &members,
    );
    sync_cube();
    if members.unit == 0 {
        tiles.store_dispatches();
    }
}

#[cube]
impl DispatchTiles {
    pub(crate) fn store_dispatches(&mut self) {
        let control: &mut [u32] = &mut self.control;
        let dispatches = &mut self.dispatches;
        let workgroup = comptime!(self.workgroup);
        control[LATCH_WORD] = KernelFaults::load(&*control).bits();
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
            ceildiv(max(preparation_actors, self.preparation_resets), workgroup),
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
pub(crate) fn store_dispatch(dispatches: &mut Words, offset: usize, groups: u32) {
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

#[derive(CubeType)]
struct SortedPeers<'a> {
    scratch: &'a Words,
    orders: SortedOrders,
    peer: u32,
}

#[cube]
impl<'a> SortedProbe for SortedPeers<'a> {
    fn precedes(&self, index: u32) -> bool {
        self.scratch.get(self.orders.peer(index)) == self.peer
    }
}

#[cube]
fn peers_end<'a>(scratch: &'a Words, orders: SortedOrders, peer: u32, start: u32, end: u32) -> u32 {
    let probe = SortedPeers::<'a> {
        scratch,
        orders,
        peer,
    };
    partition_point::<SortedPeers<'a>>(&probe, start, end)
}

#[derive(CubeType)]
pub struct OrderRanges<'a> {
    scratch: &'a mut Words,
    parameters: &'a EconomyParameters,
}

#[cube]
impl<'a> OrderRanges<'a> {
    pub fn new(scratch: &'a mut Words, parameters: &'a EconomyParameters) -> Self {
        OrderRanges::<'a> {
            scratch,
            parameters,
        }
    }

    fn peer(&self, order: u32) -> u32 {
        self.scratch
            .get(SortedOrders::of(self.parameters).peer(order))
    }

    fn after_peer(&self, start: u32, active: u32, peer: u32) -> u32 {
        peers_end(
            &*self.scratch,
            SortedOrders::of(self.parameters),
            peer,
            start + 1,
            active,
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

    fn order_run(&self, control: &[u32], config: &EconomyConfig, id: u32) -> RangeRun {
        let parameters = self.parameters;
        let active = active(control);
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
                matches!(
                    parameters.market,
                    MarketFlag::Consumer(_) | MarketFlag::Payroll
                ) || parameters.market == MarketFlag::Labor
                    && config.bargaining.wages == WageSetting::Posted
            ) {
                run.slots = 1;
            }
        }
        run
    }

    pub fn count_ranges(
        &mut self,
        control: &[u32],
        config: &EconomyConfig,
        item: u32,
        members: &Members,
    ) {
        let run = self.order_run(control, config, item);
        if members.item == 0 {
            self.scratch.set(
                tail_slot(config.actors, TailSlot::Ranges),
                control[RANGE_SLOTS_WORD],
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

    pub fn join_ranges(
        &mut self,
        control: &mut [u32],
        config: &EconomyConfig,
        item: u32,
        members: &Members,
    ) {
        let groups = ceildiv(active(&*control), members.width);
        if members.group < groups {
            let count = self.parameters.count;
            let run = self.order_run(&*control, config, item);
            let mut before = 0u32;
            let mut block = members.unit;
            while block < members.group {
                before += self.scratch.get(block_slot(0u32, count, block));
                block += members.width;
            }
            let origin = self.scratch.get(tail_slot(config.actors, TailSlot::Ranges));
            let base = origin
                + parallel::scan_prefix(before, comptime!(self.parameters.scan), members).total;
            let prefix = parallel::scan_prefix(run.slots, comptime!(self.parameters.scan), members);
            self.place_run(&run, base + prefix.inclusive - run.slots);
            let writer = members.unit == 0 && members.group + 1 == groups;
            if writer {
                control[RANGE_SLOTS_WORD] = base + prefix.total;
            }
        }
    }

    fn place_run(&mut self, run: &RangeRun, slot: u32) {
        let count = self.parameters.count;
        if run.slots > 0 {
            self.store(slot, run.start, run.after - run.start);
            let starts = scratch_slot(ScratchRegion::RangeStarts, count, slot);
            for gap in 1..run.slots {
                self.scratch.set(starts + gap, u32::MAX);
            }
            self.scratch.set(
                scratch_slot(ScratchRegion::FillCursors, count, run.peer),
                run.after,
            );
        }
    }

    #[allow(
        clippy::needless_borrow,
        reason = "cubecl expands a &mut field argument through into(), which cannot move the reference"
    )]
    pub fn scan_ranges(&mut self, control: &mut [u32], members: &Members) {
        let items = active(&*control);
        let origin = control[RANGE_SLOTS_WORD];
        let total = parallel::scan_blocks(
            &mut self.scratch,
            block_slot(0u32, self.parameters.count, 0u32),
            ceildiv(items, members.width),
            origin,
            members,
        );
        if members.unit == 0 {
            control[RANGE_SLOTS_WORD] = total;
        }
    }

    pub fn fill_ranges(
        &mut self,
        control: &[u32],
        config: &EconomyConfig,
        item: u32,
        members: &Members,
    ) {
        let run = self.order_run(control, config, item);
        let base = self
            .scratch
            .get(block_slot(0u32, self.parameters.count, members.group));
        let prefix = parallel::scan_prefix(run.slots, comptime!(self.parameters.scan), members);
        self.place_run(&run, base + prefix.inclusive - run.slots);
    }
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
fn radix_key(key: u32, base: u32) -> u32 {
    select(key == u32::MAX, key, key - base)
}

#[derive(CubeType)]
pub(crate) struct RadixPassSize {
    active: u32,
    pub blocks: u32,
}

#[cube]
impl RadixPassSize {
    pub fn new(control: &[u32], members: &Members) -> Self {
        let active = active(control);
        RadixPassSize {
            active,
            blocks: ceildiv(active, members.width),
        }
    }
}

#[cube]
pub(crate) fn radix_local_digits(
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
        for pair in 0..bits.div_ceil(2) {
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
pub(crate) fn radix_scatter_digits(
    scratch: &mut Words,
    size: &RadixPassSize,
    parameters: &EconomyParameters,
    id: u32,
    key_base: u32,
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
        target +=
            radix_histogram_offset(scratch, count, histogram, histogram_span, histogram_bound);
        scratch.set(destination.peer(target), key);
        scratch.set(destination.buyer(target), scratch.get(source.buyer(id)));
    }
}

#[cube]
fn radix_histogram_offset(
    scratch: &mut Words,
    count: u32,
    histogram: u32,
    histogram_span: u32,
    histogram_bound: u32,
) -> u32 {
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
