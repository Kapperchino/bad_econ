use super::orders::{self, ScratchRegion, scratch_slot};
use crate::domain::{Good, Market};
use crate::simulation::parallel::bits::{next_power_of_two, pack_pair, pair_high, pair_low};
use crate::simulation::parallel::search::{
    Midpoint, SortedProbe, SortedProbeExpand, partition_point,
};
use crate::simulation::{
    Device,
    economy::{
        configuration::Feature,
        market::search::INPUT_BUYERS_FIELD,
        parameters::{Discovery, EconomyParameters},
    },
    parallel,
    storage::{
        flags::{CONSTRUCTED_EVENTS_WORD, EventStatus, KernelEventStatus},
        layout::{ProposalLayout, proposal_word},
        rows::Columns,
        tiles::Words,
        words::ceildiv,
    },
    system::{AsBufferArg, ITEMS, Kernel, Members, Partitioning, System, Tiling},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::simulation) enum SortKeys {
    Actors,
    Firms { households: u32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Radix {
    Nibble,
    Byte,
}

impl Radix {
    fn for_count(count: u32) -> Self {
        match count {
            65_536.. => Self::Byte,
            _ => Self::Nibble,
        }
    }

    fn bits(self) -> u32 {
        match self {
            Self::Nibble => 4,
            Self::Byte => 8,
        }
    }

    fn layout(self, device: &Device) -> parallel::HistogramLayout {
        parallel::HistogramLayout {
            bins: 1u32 << self.bits(),
            source_workgroup: match self {
                Self::Nibble => device.workgroup,
                _ => 256,
            },
        }
    }
}

impl SortKeys {
    pub fn for_market(market: Market, households: u32, home_mode: Feature) -> Self {
        match market {
            Market::Labor => Self::Firms { households },
            Market::Input(Good::Grain) | Market::Consumer(Good::Grain)
                if home_mode == Feature::Enabled =>
            {
                Self::Actors
            }
            Market::Input(Good::Bread)
            | Market::Consumer(Good::Bread)
            | Market::Household
            | Market::Payroll
            | Market::Distribution => Self::Actors,
            Market::Input(_) | Market::Consumer(_) => Self::Firms { households },
        }
    }

    fn base(self) -> u32 {
        match self {
            Self::Actors => 0,
            Self::Firms { households } => households,
        }
    }

    fn span(self, count: u32) -> u32 {
        count.saturating_sub(self.base())
    }
}

#[derive(Clone, Copy)]
struct SortPlan {
    count: u32,
    source: u32,
    keys: SortKeys,
    radix: Radix,
}

impl SortPlan {
    fn with_radix(parameters: &EconomyParameters, keys: SortKeys, radix: Radix) -> Self {
        Self {
            count: parameters.count,
            source: parameters.sort_source,
            keys,
            radix,
        }
    }

    fn output(self) -> u32 {
        match (self.keys.span(self.count).max(1).ilog2() + 1).div_ceil(self.radix.bits()) % 2 {
            0 => self.source,
            _ => orders::alternate_source(self.source, self.count),
        }
    }
}

pub(in crate::simulation) const INPUT_TILE: usize = 2048;

#[cube]
pub(in crate::simulation::economy) fn preceding(slot: u32) -> usize {
    (max(slot, 1) - 1) as usize
}

pub(in crate::simulation) fn sort_input_tile(
    device: &Device,
    searches: &CubeTensor,
    proposals: &CubeTensor,
    scratch: &CubeTensor,
    control: &CubeTensor,
    clock: &CubeTensor,
    actors: u32,
) {
    InputTile::launch_tiled(device, Tiling::whole(ITEMS, 128, 128), |_| {
        InputTileInputLaunch {
            searches: searches.buffer_arg(),
            proposals: proposals.buffer_arg(),
            scratch: scratch.buffer_arg(),
            control: control.buffer_arg(),
            clock: clock.buffer_arg(),
            count: actors,
        }
    });
}

#[cube]
trait TileOrders {
    fn key(&self, scratch: &mut Words, slot: u32) -> u64;
    fn emit(&self, scratch: &mut Words, keys: &Shared<[u64]>, slot: u32, orders: u32);
}

#[cube]
fn sort_tile<T: TileOrders>(
    tile: &T,
    scratch: &mut Words,
    orders: u32,
    #[comptime] capacity: usize,
    members: &Members,
) {
    let length = next_power_of_two(orders);
    let mut keys = Shared::<[u64]>::new_slice(capacity);
    let mut slot = members.unit;
    while slot < length {
        let mut key = u64::cast_from(-1i64);
        if slot < orders {
            key = tile.key(scratch, slot);
        }
        keys[slot as usize] = key;
        slot += members.width;
    }
    sync_cube();
    sort_pairs(&mut keys, length, members);
    let mut slot = members.unit;
    while slot < orders {
        tile.emit(scratch, &keys, slot, orders);
        slot += members.width;
    }
}

#[derive(CubeType)]
struct InputTileOrders<'a> {
    searches: &'a Words,
    proposals: &'a Words,
    rotation: u32,
    count: u32,
}

#[cube]
impl<'a> InputTileOrders<'a> {
    fn new(searches: &'a Words, proposals: &'a Words, clock: &Words, count: u32) -> Self {
        InputTileOrders::<'a> {
            searches,
            proposals,
            rotation: clock.get(comptime!(
                crate::simulation::economy::market::ROTATION_CLOCK_WORD as u32
            )),
            count,
        }
    }
}

#[cube]
impl<'a> TileOrders for InputTileOrders<'a> {
    fn key(&self, scratch: &mut Words, slot: u32) -> u64 {
        let count = self.count;
        let rotation = self.rotation;
        let actor = Columns::<u32>::new(self.searches, count).get(INPUT_BUYERS_FIELD, slot);
        let peer = self
            .proposals
            .get(proposal_word(actor, ProposalLayout::ACTOR));
        KernelEventStatus::new(comptime!(EventStatus::Inactive))
            .store(scratch, scratch_slot(ScratchRegion::Statuses, count, actor));
        let priority = select(
            actor >= rotation,
            actor - rotation,
            actor + count - rotation,
        );
        pack_pair(peer, priority)
    }

    fn emit(&self, scratch: &mut Words, keys: &Shared<[u64]>, slot: u32, orders: u32) {
        let count = self.count;
        let key = keys[slot as usize];
        let peer = pair_high(key);
        let rotated = pair_low(key) + self.rotation;
        let previous = keys[preceding(slot)];
        let first = slot == 0 || pair_high(previous) != peer;
        scratch.set(scratch_slot(ScratchRegion::Peers, count, slot), peer);
        scratch.set(
            scratch_slot(ScratchRegion::Buyers, count, slot),
            select(rotated < count, rotated, rotated - count),
        );
        scratch.set(
            scratch_slot(ScratchRegion::RangeStarts, count, slot),
            select(first, slot, u32::MAX),
        );
        if first {
            scratch.set(
                scratch_slot(ScratchRegion::RangeLengths, count, slot),
                seller_range_length(keys, slot, orders, peer),
            );
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct InputTileInput {
    searches: Box<[u32]>,
    proposals: Box<[u32]>,
    scratch: Box<[u32]>,
    control: Box<[Atomic<u32>]>,
    clock: Box<[u32]>,
    count: u32,
}

#[derive(CubeType)]
struct InputTileTiles {
    searches: Words,
    proposals: Words,
    scratch: Words,
    control: Box<[Atomic<u32>]>,
    clock: Words,
    count: u32,
}

#[cube]
impl InputTileTiles {
    fn of(input: InputTileInput) -> InputTileTiles {
        InputTileTiles {
            searches: Words::buffer(&input.searches),
            proposals: Words::buffer(&input.proposals),
            scratch: Words::buffer(&input.scratch),
            control: input.control,
            clock: Words::buffer(&input.clock),
            count: input.count,
        }
    }
}

struct InputTile;

#[cube]
impl Kernel for InputTile {
    type Input = InputTileInput;

    fn execute(input: InputTileInput, space: &Partitioning) {
        let mut input = InputTileTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let orders = input.control[CONSTRUCTED_EVENTS_WORD].load();
                let tile = InputTileOrders::new(
                    &input.searches,
                    &input.proposals,
                    &input.clock,
                    input.count,
                );
                sort_tile::<InputTileOrders<'_>>(
                    &tile,
                    &mut input.scratch,
                    orders,
                    INPUT_TILE,
                    &members,
                );
                if members.unit == 0 {
                    input.control[orders::RANGE_SLOTS_WORD].store(orders);
                }
            }
        }
    }
}

pub(in crate::simulation) const CHECKOUT_TILE: usize = 4096;

pub(in crate::simulation) fn sort_checkout(
    device: &Device,
    scratch: &CubeTensor,
    control: &CubeTensor,
    count: u32,
) {
    CheckoutTile::launch_tiled(device, Tiling::whole(ITEMS, 256, 256), |_| {
        CheckoutTileInputLaunch {
            scratch: scratch.buffer_arg(),
            control: control.buffer_arg(),
            count,
        }
    });
}

#[derive(CubeType)]
struct CheckoutTileOrders {
    count: u32,
}

#[cube]
impl TileOrders for CheckoutTileOrders {
    fn key(&self, scratch: &mut Words, slot: u32) -> u64 {
        pack_pair(
            scratch.get(scratch_slot(ScratchRegion::Peers, self.count, slot)),
            slot,
        )
    }

    fn emit(&self, scratch: &mut Words, keys: &Shared<[u64]>, slot: u32, _orders: u32) {
        let count = self.count;
        let key = keys[slot as usize];
        scratch.set(
            scratch_slot(ScratchRegion::AlternatePeers, count, slot),
            pair_high(key),
        );
        scratch.set(
            scratch_slot(ScratchRegion::AlternateBuyers, count, slot),
            scratch.get(scratch_slot(ScratchRegion::Buyers, count, pair_low(key))),
        );
    }
}

#[derive(CubeType, CubeLaunch)]
struct CheckoutTileInput {
    scratch: Box<[u32]>,
    control: Box<[Atomic<u32>]>,
    count: u32,
}

#[derive(CubeType)]
struct CheckoutTileTiles {
    scratch: Words,
    control: Box<[Atomic<u32>]>,
    count: u32,
}

#[cube]
impl CheckoutTileTiles {
    fn of(input: CheckoutTileInput) -> CheckoutTileTiles {
        CheckoutTileTiles {
            scratch: Words::buffer(&input.scratch),
            control: input.control,
            count: input.count,
        }
    }
}

struct CheckoutTile;

#[cube]
impl Kernel for CheckoutTile {
    type Input = CheckoutTileInput;

    fn execute(input: CheckoutTileInput, space: &Partitioning) {
        let mut input = CheckoutTileTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let orders = input.control[CONSTRUCTED_EVENTS_WORD].load();
                let tile = CheckoutTileOrders { count: input.count };
                sort_tile::<CheckoutTileOrders>(
                    &tile,
                    &mut input.scratch,
                    orders,
                    CHECKOUT_TILE,
                    &members,
                );
            }
        }
    }
}

#[derive(CubeType)]
struct SellerKeys<'a> {
    keys: &'a Shared<[u64]>,
    seller: u32,
}

#[cube]
impl<'a> SortedProbe for SellerKeys<'a> {
    fn precedes(&self, index: u32) -> bool {
        pair_high(self.keys[index as usize]) == self.seller
    }
}

#[cube]
pub(in crate::simulation::economy) fn seller_range_length<'a>(
    keys: &'a Shared<[u64]>,
    start: u32,
    orders: u32,
    seller: u32,
) -> u32 {
    let probe = SellerKeys::<'a> { keys, seller };
    partition_point::<SellerKeys<'a>>(&probe, start + 1, orders, comptime!(Midpoint::Offset))
        - start
}

#[cube]
pub(in crate::simulation::economy) fn sort_pairs(
    keys: &mut Shared<[u64]>,
    length: u32,
    members: &Members,
) {
    let hardware = comptime::hardware_properties().comptime();
    let shuffle = comptime!(
        cfg!(all(target_os = "macos", target_arch = "aarch64"))
            && hardware.plane_size_min == 32
            && hardware.plane_size_max == 32
    );
    let mut width = 2u32;
    if comptime!(shuffle) {
        let mut i = members.unit;
        while i < length {
            let mut key = keys[i as usize];
            let mut span = 2u32;
            while span <= min(32, length) {
                key = merge_lanes(key, i, span, span / 2);
                span *= 2;
            }
            keys[i as usize] = key;
            i += members.width;
        }
        sync_cube();
        width = 64;
    }
    while width <= length {
        let mut step = width / 2;
        while step >= comptime!(if shuffle { 32u32 } else { 1u32 }) {
            let mut pair = members.unit;
            while pair < length / 2 {
                let left = 2 * pair - (pair & (step - 1));
                let right = left + step;
                let a = keys[left as usize];
                let b = keys[right as usize];
                let ascending = left & width == 0;
                keys[left as usize] = select(ascending, min(a, b), max(a, b));
                keys[right as usize] = select(ascending, max(a, b), min(a, b));
                pair += members.width;
            }
            sync_cube();
            step /= 2;
        }
        if comptime!(shuffle) {
            let mut i = members.unit;
            while i < length {
                keys[i as usize] = merge_lanes(keys[i as usize], i, width, 16);
                i += members.width;
            }
            sync_cube();
        }
        width *= 2;
    }
}

#[cube]
fn merge_lanes(key: u64, lane: u32, width: u32, stride: u32) -> u64 {
    let mut key = key;
    let mut step = stride;
    while step > 0 {
        let high = plane_shuffle_xor(pair_high(key), step);
        let low = plane_shuffle_xor(pair_low(key), step);
        let other = pack_pair(high, low);
        let lower = (lane & width == 0) == (lane & step == 0);
        key = select(lower, min(key, other), max(key, other));
        step /= 2;
    }
    key
}

pub(in crate::simulation) fn sort_keys(
    device: &Device,
    scratch: &CubeTensor,
    control: &CubeTensor,
    dispatches: &CubeTensor,
    parameters: &EconomyParameters,
    keys: SortKeys,
) -> u32 {
    sort_radix(
        device,
        scratch,
        control,
        dispatches,
        parameters,
        keys,
        Radix::for_count(parameters.count),
    )
}

fn sort_radix(
    device: &Device,
    scratch: &CubeTensor,
    control: &CubeTensor,
    dispatches: &CubeTensor,
    parameters: &EconomyParameters,
    keys: SortKeys,
    radix: Radix,
) -> u32 {
    encode_keys(
        device,
        scratch,
        control,
        dispatches,
        parameters,
        parallel::HistogramScan::BlockLocal,
        keys,
        radix,
    );
    SortPlan::with_radix(parameters, keys, radix).output()
}

fn encode_keys(
    device: &Device,
    scratch: &CubeTensor,
    control: &CubeTensor,
    dispatches: &CubeTensor,
    parameters: &EconomyParameters,
    histogram: parallel::HistogramScan,
    keys: SortKeys,
    radix: Radix,
) {
    let mut parameters = *parameters;
    let count = parameters.count as usize;
    let capacity = match (parameters.discovery, parameters.sort_count) {
        (Discovery::Indexed, 1..) => parameters.sort_count as usize,
        _ => count,
    };
    let key_span = keys.span(parameters.count).max(1);
    let key_bits = key_span.ilog2() + 1;
    for shift in (0..key_bits).step_by(radix.bits() as usize) {
        let bits = match radix {
            Radix::Byte => radix.bits().min(key_bits - shift),
            _ => radix.bits(),
        };
        let full_bins = 1u32 << bits;
        let bins = match radix {
            Radix::Byte => {
                full_bins.min(full_bins.min(key_span.div_ceil(1u32 << shift)).div_ceil(16) * 16)
            }
            _ => full_bins,
        };
        let layout = parallel::HistogramLayout {
            bins,
            source_workgroup: radix.layout(device).source_workgroup,
        };
        let histogram_count =
            layout.bins as usize * capacity.div_ceil(layout.source_workgroup as usize);
        let histogram_items = parallel::ActiveScanTile::new(device, histogram_count).items();
        let histogram_span = device.workgroup * histogram_items;
        if radix != Radix::Nibble && (shift == 0 || bins != (1u32 << radix.bits())) {
            prepare_sort_dispatch(device, control, dispatches, layout, histogram_span);
        }
        parameters.sort_width = shift;
        let launch = |stage| {
            let groups = capacity.div_ceil(layout.source_workgroup as usize);
            RadixSort::launch_tiled(
                device,
                orders::dispatch(
                    dispatches,
                    orders::SORT_DISPATCH,
                    Tiling::whole(
                        ITEMS,
                        groups * layout.source_workgroup as usize,
                        layout.source_workgroup,
                    ),
                ),
                |_| SortInputLaunch {
                    scratch: scratch.buffer_arg(),
                    control: control.buffer_arg(),
                    parameters: parameters.launch(),
                    stage,
                    histogram,
                    digit_bits: bits,
                    histogram_span,
                    histogram_bound: histogram_count as u32,
                    histogram_bins: bins,
                    key_base: keys.base(),
                },
            );
        };
        launch(SortStage::Local);
        match radix {
            Radix::Nibble => parallel::scan_active(
                device,
                scratch,
                orders::ScratchRegion::Totals.start(count),
                histogram_count,
                control,
                dispatches,
                histogram,
            ),
            _ => parallel::scan_histogram(
                device,
                scratch,
                orders::ScratchRegion::Totals.start(count),
                histogram_count,
                control,
                dispatches,
                histogram,
                layout,
            ),
        }
        launch(SortStage::Scatter);
        parameters.sort_source = orders::alternate_source(parameters.sort_source, parameters.count);
    }
    if radix != Radix::Nibble {
        let native = Radix::Nibble.layout(device);
        let bound = native.bins as usize * count.div_ceil(native.source_workgroup as usize);
        let span = device.workgroup * parallel::ActiveScanTile::new(device, bound).items();
        prepare_sort_dispatch(device, control, dispatches, native, span);
    }
}

#[derive(CubeType, CubeLaunch)]
struct SortDispatchInput {
    control: Box<[Atomic<u32>]>,
    dispatches: Box<[u32]>,
    bins: u32,
    #[cube(comptime)]
    source_workgroup: u32,
    #[cube(comptime)]
    histogram_span: u32,
}

#[derive(CubeType)]
struct SortDispatchTiles {
    control: Box<[Atomic<u32>]>,
    dispatches: Words,
    bins: u32,
    #[cube(comptime)]
    source_workgroup: u32,
    #[cube(comptime)]
    histogram_span: u32,
}

#[cube]
impl SortDispatchTiles {
    fn of(input: SortDispatchInput) -> SortDispatchTiles {
        SortDispatchTiles {
            control: input.control,
            dispatches: Words::buffer(&input.dispatches),
            bins: input.bins,
            source_workgroup: comptime!(input.source_workgroup),
            histogram_span: comptime!(input.histogram_span),
        }
    }
}

struct SortDispatch;

#[cube]
impl Kernel for SortDispatch {
    type Input = SortDispatchInput;

    fn execute(input: SortDispatchInput, space: &Partitioning) {
        let mut input = SortDispatchTiles::of(input);
        for group in space {
            for _unit in &group {
                let active = input.control[CONSTRUCTED_EVENTS_WORD].load();
                let groups = ceildiv(active, comptime!(input.source_workgroup));
                orders::store_dispatch(
                    &mut input.dispatches,
                    comptime!(orders::SORT_DISPATCH),
                    groups,
                );
                orders::store_histogram_dispatches(
                    &mut input.dispatches,
                    input.bins * groups,
                    comptime!(input.histogram_span),
                );
            }
        }
    }
}

fn prepare_sort_dispatch(
    device: &Device,
    control: &CubeTensor,
    dispatches: &CubeTensor,
    layout: parallel::HistogramLayout,
    histogram_span: u32,
) {
    SortDispatch::launch_tiled(device, Tiling::whole(ITEMS, 1, 1), |_| {
        SortDispatchInputLaunch {
            control: control.buffer_arg(),
            dispatches: dispatches.buffer_arg(),
            bins: layout.bins,
            source_workgroup: layout.source_workgroup,
            histogram_span,
        }
    });
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum SortStage {
    Local,
    Scatter,
}

#[derive(CubeType, CubeLaunch)]
struct SortInput {
    scratch: Box<[u32]>,
    control: Box<[Atomic<u32>]>,
    parameters: EconomyParameters,
    #[cube(comptime)]
    stage: SortStage,
    #[cube(comptime)]
    histogram: parallel::HistogramScan,
    #[cube(comptime)]
    digit_bits: u32,
    #[cube(comptime)]
    histogram_span: u32,
    histogram_bound: u32,
    histogram_bins: u32,
    key_base: u32,
}

#[derive(CubeType)]
struct SortTiles {
    scratch: Words,
    control: Box<[Atomic<u32>]>,
    parameters: EconomyParameters,
    #[cube(comptime)]
    stage: SortStage,
    #[cube(comptime)]
    histogram: parallel::HistogramScan,
    #[cube(comptime)]
    digit_bits: u32,
    #[cube(comptime)]
    histogram_span: u32,
    histogram_bound: u32,
    histogram_bins: u32,
    key_base: u32,
}

#[cube]
impl SortTiles {
    fn of(input: SortInput) -> SortTiles {
        SortTiles {
            scratch: Words::buffer(&input.scratch),
            control: input.control,
            parameters: input.parameters,
            stage: comptime!(input.stage),
            histogram: comptime!(input.histogram),
            digit_bits: comptime!(input.digit_bits),
            histogram_span: comptime!(input.histogram_span),
            histogram_bound: input.histogram_bound,
            histogram_bins: input.histogram_bins,
            key_base: input.key_base,
        }
    }
}

struct RadixSort;

#[cube]
impl Kernel for RadixSort {
    type Input = SortInput;

    fn execute(input: SortInput, space: &Partitioning) {
        let mut input = SortTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                if orders::faults_clear(&input.control) {
                    let size =
                        orders::RadixPassSize::new(&input.control, &input.parameters, &members);
                    input.sort(members.item, &size, &members);
                }
            }
        }
    }
}

#[cube]
impl SortTiles {
    fn sort(&mut self, id: u32, size: &orders::RadixPassSize, members: &Members) {
        match comptime!(self.stage) {
            SortStage::Local => orders::radix_local_digits(
                &mut self.scratch,
                size,
                &self.parameters,
                id,
                self.key_base,
                comptime!(self.digit_bits),
                self.histogram_bins,
                members,
            ),
            SortStage::Scatter => orders::radix_scatter_digits(
                &mut self.scratch,
                size,
                &self.parameters,
                id,
                self.key_base,
                comptime!(self.histogram),
                comptime!(self.digit_bits),
                comptime!(self.histogram_span),
                self.histogram_bound,
                members,
            ),
        }
    }
}
