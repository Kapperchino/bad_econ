use super::super::routing::RouteWalk;
use super::booking::{BookingQueue, Bookings, ReadyBooking};
use super::capacity::{AccountTable, ResourceTable};
use super::compaction::Staging;
use super::dispatch::ResourceIndex;
use super::owners::ShareTable;
use super::*;
use crate::simulation::economy::railway::freight::owners::ShareTotal;
use crate::simulation::parallel::{
    bits::pack_pair,
    search::{SortedProbe, SortedProbeExpand, partition_point},
    sort::{BitonicStep, BitonicStepExpand, MergePasses, MergeRun, bitonic_network},
};
use crate::simulation::storage::rows::{RecordView, RecordViewMut};
use crate::simulation::system::{Kernel, Partitioning, Tiling};

#[cfg(test)]
mod tests;

const SORT_TILE: usize = 2048;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SortMethod {
    Merge,
    Block2048,
}

impl SortMethod {
    pub(super) fn tile(self) -> usize {
        match self {
            Self::Merge => 1,
            Self::Block2048 => SORT_TILE,
        }
    }

    pub(super) fn for_device(self, device: &Device) -> Self {
        let hardware = &device.client.properties().hardware;
        match (
            hardware.max_shared_memory_size >= self.tile() * 12,
            hardware.max_units_per_cube >= 256,
            hardware.max_cube_dim.0 >= 256,
        ) {
            (true, true, true) => self,
            _ => Self::Merge,
        }
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) enum ClaimPass {
    Count,
    Emit,
}

#[derive(CubeType)]
struct Claim {
    resource: u32,
    priority: u32,
    buyer: u32,
    amount: Ticks,
}

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
struct ClaimTable {
    start: u32,
}

#[cube]
impl ClaimTable {
    fn at(start: u32) -> ClaimTable {
        ClaimTable { start }
    }

    fn emitted(capacity: u32) -> ClaimTable {
        ClaimTable::at(capacity * FREIGHT_CLAIM_WORDS as u32)
    }

    fn merged(capacity: u32, source: u32) -> ClaimTable {
        ClaimTable::at(capacity * (2 * FREIGHT_CLAIM_WORDS as u32 + 1) - source)
    }

    fn word(&self, position: u32) -> u32 {
        self.start + position
    }
}

#[cube]
impl Claim {
    fn load(words: &Words, index: u32) -> Self {
        let record = RecordView::at(words, index as usize * ClaimWords::WORDS);
        Claim {
            resource: record.number(ClaimWords::RESOURCE),
            priority: record.number(ClaimWords::PRIORITY),
            buyer: record.number(ClaimWords::BUYER),
            amount: record.amount(ClaimWords::AMOUNT),
        }
    }

    fn store(&self, words: &mut Words, index: u32) {
        let mut record = RecordViewMut::at(words, index as usize * ClaimWords::WORDS);
        record.set_number(ClaimWords::RESOURCE, self.resource);
        record.set_number(ClaimWords::PRIORITY, self.priority);
        record.set_number(ClaimWords::BUYER, self.buyer);
        record.set_amount(ClaimWords::AMOUNT, self.amount);
    }

    fn before(&self, other: &Self) -> bool {
        self.resource < other.resource
            || self.resource == other.resource && self.priority < other.priority
    }
}

#[cube]
pub(super) fn demand(words: &[u32], index: usize, overflow: usize) -> Ticks {
    let amount = load_tick_pair(words, index, 0usize);
    select(words[overflow] == 0, amount, ticks(u32::MAX, u32::MAX))
}

#[cube]
pub(super) fn saturated_sum(left: Ticks, right: Ticks) -> Ticks {
    let sum = plus(left, right);
    select(sum.faults.is_empty(), sum.value, ticks(u32::MAX, u32::MAX))
}

#[derive(CubeType)]
struct ClaimTile {
    keys: Shared<[u64]>,
    indices: Shared<[u32]>,
    extent: u32,
}

#[cube]
impl BitonicStep for ClaimTile {
    fn exchange(&mut self, width: u32, stride: u32, members: &Members) {
        let mut slot = members.unit;
        while slot < self.extent {
            let other = slot ^ stride;
            if other > slot {
                let key = self.keys[slot as usize];
                let index = self.indices[slot as usize];
                let other_key = self.keys[other as usize];
                let other_index = self.indices[other as usize];
                let smaller = other_key < key || other_key == key && other_index < index;
                let larger = key < other_key || other_key == key && index < other_index;
                let preferred = select(slot & width == 0, smaller, larger);
                self.keys[slot as usize] = select(preferred, other_key, key);
                self.indices[slot as usize] = select(preferred, other_index, index);
                self.keys[other as usize] = select(preferred, key, other_key);
                self.indices[other as usize] = select(preferred, index, other_index);
            }
            slot += members.width;
        }
    }
}

#[derive(CubeType)]
struct ClaimOrder<'a> {
    claims: &'a Words,
    source: ClaimTable,
    claim: Claim,
    left: bool,
}

#[cube]
impl<'a> SortedProbe for ClaimOrder<'a> {
    fn precedes(&self, index: u32) -> bool {
        let other = Claim::load(self.claims, self.claims.get(self.source.word(index)));
        select(
            self.left,
            other.before(&self.claim),
            !self.claim.before(&other),
        )
    }
}

#[cube]
fn claim_rank<'a>(claims: &'a Words, source: ClaimTable, claim: Claim, run: &MergeRun) -> u32 {
    let order = ClaimOrder::<'a> {
        claims,
        source,
        claim,
        left: run.first,
    };
    partition_point::<ClaimOrder<'a>>(&order, run.start, run.stop)
}

#[derive(CubeType)]
struct ClaimsBefore<'a> {
    claims: &'a Words,
    source: ClaimTable,
    resource: u32,
}

#[cube]
impl<'a> SortedProbe for ClaimsBefore<'a> {
    fn precedes(&self, index: u32) -> bool {
        let claim = Claim::load(self.claims, self.claims.get(self.source.word(index)));
        claim.resource < self.resource
    }
}

#[cube]
fn first_claim_at<'a>(claims: &'a Words, source: ClaimTable, resource: u32, count: u32) -> u32 {
    let probe = ClaimsBefore::<'a> {
        claims,
        source,
        resource,
    };
    partition_point::<ClaimsBefore<'a>>(&probe, 0u32, count)
}

#[derive(CubeType, CubeLaunch)]
struct SortInput {
    control: Box<[u32]>,
    #[cube(comptime)]
    execution: Execution,
    claims: Words,
    progress: Box<[u32]>,
    capacity: u32,
    source: u32,
    width: u32,
}

struct ClaimSort;

fn claim_passes(buffers: &Buffers) -> MergePasses {
    let capacity = buffers.claim_capacity;
    MergePasses::new(
        buffers.sorting.tile(),
        capacity,
        capacity * FREIGHT_CLAIM_WORDS,
        capacity * (2 * FREIGHT_CLAIM_WORDS + 1),
    )
}

pub(super) fn settlement_source(buffers: &Buffers) -> u32 {
    claim_passes(buffers).output() as u32
}

pub(super) fn sort_buffered(
    device: &Device,
    buffers: &Buffers,
    control: &CubeTensor,
    execution: Execution,
) {
    match buffers.claim_capacity {
        0 => (),
        _ => {
            admit_immediate(device, buffers, control, execution);
            sort_blocks(device, buffers, control, execution);
            merge_passes(device, buffers, control, execution);
        }
    }
}

fn admit_immediate(device: &Device, buffers: &Buffers, control: &CubeTensor, execution: Execution) {
    match execution {
        Execution::Immediate(_) => admit_claims(device, buffers, control, execution),
        Execution::Buffered(_) => (),
    }
}

fn sort_blocks(device: &Device, buffers: &Buffers, control: &CubeTensor, execution: Execution) {
    let tile = buffers.sorting.tile();
    match buffers.sorting {
        SortMethod::Block2048 => {
            ClaimBlocks::launch_tiled(
                device,
                Tiling::whole(ITEMS, buffers.claim_capacity.div_ceil(tile) * 256, 256)
                    .indirect(&buffers.dispatches, DispatchSlot::BlockSort.word()),
                |_| BlockInputLaunch {
                    claims: buffers.claims.buffer_arg(),
                    progress: buffers.progress.buffer_arg(),
                    capacity: buffers.claim_capacity as u32,
                    tile,
                    control: control.buffer_arg(),
                    execution,
                },
            );
        }
        SortMethod::Merge => (),
    }
}

fn merge_passes(device: &Device, buffers: &Buffers, control: &CubeTensor, execution: Execution) {
    claim_passes(buffers).for_each(|pass| {
        ClaimSort::launch_tiled(
            device,
            Tiling::whole(
                ITEMS,
                buffers.claim_capacity.div_ceil(device.workgroup() as usize)
                    * device.workgroup() as usize,
                device.workgroup(),
            )
            .indirect(&buffers.dispatches, DispatchSlot::MergeSort.word()),
            |_| SortInputLaunch {
                claims: buffers.claims.buffer_arg(),
                progress: buffers.progress.buffer_arg(),
                capacity: buffers.claim_capacity as u32,
                source: pass.source as u32,
                width: pass.width as u32,
                control: control.buffer_arg(),
                execution,
            },
        );
    })
}

#[derive(CubeType, CubeLaunch)]
struct BlockInput {
    control: Box<[u32]>,
    #[cube(comptime)]
    execution: Execution,
    claims: Words,
    progress: Box<[u32]>,
    capacity: u32,
    #[cube(comptime)]
    tile: usize,
}

struct ClaimBlocks;

#[cube]
impl Kernel for ClaimBlocks {
    type Input = BlockInput;

    fn execute(mut input: BlockInput, space: &Partitioning) {
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let count = input.progress[CLAIM_COUNT];
                let start = members.group * comptime!(input.tile as u32);
                if start < count
                    && execution_enabled(
                        &input.progress,
                        &input.control,
                        comptime!(input.execution),
                    )
                {
                    let mut extent = 1u32;
                    while extent < min(count - start, comptime!(input.tile as u32)) {
                        extent *= 2;
                    }
                    let source = ClaimTable::emitted(input.capacity);
                    let mut keys = Shared::<[u64]>::new_slice(comptime!(input.tile));
                    let mut indices = Shared::<[u32]>::new_slice(comptime!(input.tile));
                    let mut slot = members.unit;
                    while slot < extent {
                        let position = start + slot;
                        let mut key = u64::new(-1);
                        let mut index = u32::new(comptime!(i64::from(u32::MAX)));
                        if position < count {
                            index = input.claims.get(source.word(position));
                            let claim = Claim::load(&input.claims, index);
                            key = pack_pair(claim.resource, claim.priority);
                        }
                        keys[slot as usize] = key;
                        indices[slot as usize] = index;
                        slot += members.width;
                    }
                    sync_cube();
                    let mut tile = ClaimTile {
                        keys,
                        indices,
                        extent,
                    };
                    bitonic_network::<ClaimTile>(&mut tile, extent, &members);
                    let mut slot = members.unit;
                    while slot < min(count - start, comptime!(input.tile as u32)) {
                        input
                            .claims
                            .set(source.word(start + slot), tile.indices[slot as usize]);
                        slot += members.width;
                    }
                }
            }
        }
    }
}

#[cube]
impl Kernel for ClaimSort {
    type Input = SortInput;

    fn execute(mut input: SortInput, space: &Partitioning) {
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let invocation = members.item;
                let count = input.progress[CLAIM_COUNT];
                if invocation < count
                    && execution_enabled(
                        &input.progress,
                        &input.control,
                        comptime!(input.execution),
                    )
                {
                    let source = ClaimTable::at(input.source);
                    let index = input.claims.get(source.word(invocation));
                    let claim = Claim::load(&input.claims, index);
                    let run = MergeRun::new(invocation, input.width, count);
                    let low = claim_rank(&input.claims, source, claim, &run);
                    input.claims.set(
                        ClaimTable::merged(input.capacity, input.source).word(run.target(low)),
                        index,
                    );
                }
            }
        }
    }
}

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PrefixState { Available = 0, Exceeded = 1 }
}

#[derive(CubeType)]
pub(super) struct ClaimLog {
    claims: Words,
    progress: Box<[u32]>,
    source: u32,
    capacity: u32,
}

#[cube]
impl ClaimLog {
    pub(super) fn of(input: &FreightSettlementInput) -> ClaimLog {
        ClaimLog {
            claims: input.claims.clone(),
            progress: input.progress.clone(),
            source: input.claim_source,
            capacity: input.claim_capacity,
        }
    }

    fn place(
        &mut self,
        claim: Claim,
        emitted: bool,
        index: u32,
        #[comptime] pass: ClaimPass,
    ) -> u32 {
        if comptime!(pass == ClaimPass::Emit) && emitted {
            claim.store(&mut self.claims, index);
            self.claims
                .set(ClaimTable::emitted(self.capacity).word(index), index);
        }
        index + u32::cast_from(emitted)
    }

    fn first(&self, resource: u32) -> u32 {
        first_claim_at(
            &self.claims,
            ClaimTable::at(self.source),
            resource,
            self.progress[CLAIM_COUNT],
        )
    }

    fn at(&self, position: u32) -> Claim {
        let index = self.claims.get(ClaimTable::at(self.source).word(position));
        Claim::load(&self.claims, index)
    }

    fn publish(&mut self, count: u64, members: &Members) {
        let total = parallel::reduce::<u64>(count, comptime!(Reduction::Sum), members);
        let slot = CLAIM_TALLIES + members.group as usize * TICK_WORDS;
        if members.unit == 0 && slot + 1 < self.progress.len() {
            self.progress[slot] = u32::cast_from(total);
            self.progress[slot + 1] = u32::cast_from(total >> 32);
        }
    }
}

#[derive(CubeType)]
pub(super) struct ClaimCount<'a> {
    config: &'a EconomyConfig,
    index: ResourceIndex<'a>,
    resources: ResourceTable,
    log: ClaimLog,
}

#[cube]
impl<'a> ClaimCount<'a> {
    pub(super) fn new(input: &'a FreightSettlementInput) -> Self {
        ClaimCount::<'a> {
            config: &input.config,
            index: ResourceIndex::of(input),
            resources: ResourceTable::of(input),
            log: ClaimLog::of(input),
        }
    }

    pub(super) fn run(&mut self, invocation: u32, members: &Members) {
        let id = self.index.resource(invocation);
        let resources = self.config.actors + self.config.railway.region_count;
        let mut count = 0u64;
        if id < resources {
            count = u64::cast_from(select(
                self.resources.contested(id),
                self.resources.claims(id),
                0,
            ));
        }
        self.log.publish(count, members);
    }
}

#[derive(CubeType)]
pub(super) struct Resolution<'a> {
    config: &'a EconomyConfig,
    index: ResourceIndex<'a>,
    resources: ResourceTable,
    accounts: AccountTable,
    log: ClaimLog,
}

#[cube]
impl<'a> Resolution<'a> {
    pub(super) fn new(input: &'a FreightSettlementInput) -> Self {
        Resolution::<'a> {
            config: &input.config,
            index: ResourceIndex::of(input),
            resources: ResourceTable::of(input),
            accounts: AccountTable::of(input),
            log: ClaimLog::of(input),
        }
    }

    pub(super) fn run(&mut self, invocation: u32) {
        let id = self.index.resource(invocation);
        let resources = self.config.actors + self.config.railway.region_count;
        if id < resources {
            self.resolve(id);
        }
    }

    fn resolve(&mut self, resource: u32) {
        if self.resources.contested(resource) {
            let start = self.log.first(resource);
            let end = self.log.first(resource + 1);
            let mut remaining = self.resources.budget(resource);
            let mut state = code_word::<PrefixState>(PrefixState::Available);
            for position in start..end {
                let claim = self.log.at(position);
                state = select(
                    lt(remaining, claim.amount),
                    code_word::<PrefixState>(PrefixState::Exceeded),
                    state,
                );
                if state == code_word::<PrefixState>(PrefixState::Available) {
                    remaining = minus(remaining, claim.amount);
                } else {
                    self.accounts.deny(claim.buyer);
                }
            }
        }
    }
}

#[derive(CubeType)]
pub(super) struct ClaimEmission<'a> {
    config: &'a EconomyConfig,
    parameters: &'a FreightParameters,
    control: Box<[u32]>,
    spatial: Words,
    progress: Box<[u32]>,
    queue: BookingQueue,
    bookings: Bookings,
    resources: ResourceTable,
    shares: ShareTable,
    staging: Staging,
    log: ClaimLog,
    #[cube(comptime)]
    fusion: DispatchFusion,
    #[cube(comptime)]
    resource_selection: ResourceSelection,
}

#[cube]
impl<'a> ClaimEmission<'a> {
    pub(super) fn new(input: &'a FreightSettlementInput) -> Self {
        ClaimEmission::<'a> {
            config: &input.config,
            parameters: &input.parameters,
            control: input.control.clone(),
            spatial: input.spatial.clone(),
            progress: input.progress.clone(),
            queue: BookingQueue::of(input),
            bookings: Bookings::of(input),
            resources: ResourceTable::of(input),
            shares: ShareTable::of(input),
            staging: Staging::of(input),
            log: ClaimLog::of(input),
            fusion: comptime!(input.fusion),
            resource_selection: comptime!(input.resource_selection),
        }
    }

    pub(super) fn tally(&mut self, invocation: u32, members: &Members) {
        let shared = self.shares.shared(self.queue.active(), members) > 0;
        if shared && self.counted() {
            self.total(members);
        }
        if shared {
            self.count(invocation, members);
        }
    }

    fn counted(&self) -> bool {
        match comptime!(self.fusion) {
            DispatchFusion::Deferred => true.runtime(),
            DispatchFusion::Fused => self.queue.active() > 0,
        }
    }

    fn total(&mut self, members: &Members) {
        if members.group == 0 {
            let active = self.parameters.active(&self.control);
            let layout = FreightParticipants::new(
                self.config,
                &self.spatial,
                self.parameters.good,
                active,
                comptime!(self.resource_selection),
            );
            let resources = layout.sellers + layout.carriers + self.config.railway.region_count;
            let groups = ceildiv(max(resources, 1), members.width);
            let mut total = 0u64;
            let mut group = members.unit;
            while group < groups {
                let slot = CLAIM_TALLIES + group as usize * TICK_WORDS;
                total += u64::cast_from(self.progress[slot])
                    | (u64::cast_from(self.progress[slot + 1]) << 32);
                group += members.width;
            }
            let total = parallel::reduce::<u64>(total, comptime!(Reduction::Sum), members);
            if members.unit == 0 {
                let mut claims = ShareTotal::empty();
                claims.add(ticks(u32::cast_from(total), u32::cast_from(total >> 32)));
                WordBalance::at(&mut self.progress, CLAIM_COUNT).accrue(&claims, &mut self.control);
            }
        }
    }

    fn emissions(&mut self, invocation: u32) -> u32 {
        let mut emitted = 0u32;
        if invocation < self.queue.active() {
            let priority = self.queue.priority(invocation);
            let buyer = self.queue.buyer(priority);
            if self.bookings.records.state(buyer).is(BookingState::Ready) {
                let booking = self
                    .bookings
                    .ready(self.config, &mut self.control, buyer, priority);
                emitted = self.walk(&booking, 0u32, comptime!(ClaimPass::Count));
            }
        }
        emitted
    }

    fn count(&mut self, invocation: u32, members: &Members) {
        if members.item == 0 {
            self.staging
                .set_tail(TailSlot::Claims, self.progress[CLAIM_CURSOR]);
        }
        let emitted = self.emissions(invocation);
        let total = self.staging.group_sum(emitted, members);
        if members.unit == 0 {
            self.staging.set_emission(members.group, total);
        }
    }

    pub(super) fn emit(&mut self, invocation: u32, members: &Members) {
        let mut before = 0u32;
        let mut block = members.unit;
        while block < members.group {
            before += self.staging.emission(block);
            block += members.width;
        }
        let origin = self.staging.tail(TailSlot::Claims);
        let base = origin + self.staging.group_sum(before, members);
        let emitted = self.emissions(invocation);
        let prefix = parallel::scan_prefix(emitted, comptime!(self.parameters.scan), members);
        if emitted > 0 {
            let priority = self.queue.priority(invocation);
            let buyer = self.queue.buyer(priority);
            let booking = self
                .bookings
                .ready(self.config, &mut self.control, buyer, priority);
            self.walk(
                &booking,
                base + prefix.inclusive - emitted,
                comptime!(ClaimPass::Emit),
            );
        }
        let last = ceildiv(self.queue.active(), members.width);
        if members.unit == 0 && members.group + 1 == last {
            self.progress[CLAIM_CURSOR] = base + prefix.total;
        }
    }

    fn walk(&mut self, booking: &ReadyBooking, start: u32, #[comptime] pass: ClaimPass) -> u32 {
        let seller = self.seller_claim(booking);
        let mut index = self.place(seller, start, pass);
        let mut walk = RouteWalk::new(&booking.path);
        let mut record = walk.next_region(&self.config.railway);
        while record < self.config.railway.region_count {
            let region = self.region_claim(booking, record);
            index = self.place(region, index, pass);
            record = walk.next_region(&self.config.railway);
        }
        index - start
    }

    fn place(&mut self, claim: Claim, index: u32, #[comptime] pass: ClaimPass) -> u32 {
        let emitted = !equal(claim.amount, zero()) && self.resources.contested(claim.resource);
        self.log.place(claim, emitted, index, pass)
    }

    fn seller_claim(&mut self, booking: &ReadyBooking) -> Claim {
        let cost = times(booking.quantity, booking.path.fee).record(&mut self.control);
        Claim {
            resource: booking.seller,
            priority: booking.priority,
            buyer: booking.buyer,
            amount: positive(cost, booking.deposit),
        }
    }

    fn region_claim(&self, booking: &ReadyBooking, record: u32) -> Claim {
        Claim {
            resource: self.config.actors + record,
            priority: booking.priority,
            buyer: booking.buyer,
            amount: booking.quantity,
        }
    }
}
