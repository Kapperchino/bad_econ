use super::booking::ReadyBooking;
use super::*;
use crate::simulation::parallel::{
    bits::pack_pair,
    search::{SortedProbe, SortedProbeExpand},
    sort::{
        BitonicStep, BitonicStepExpand, MergePasses, MergeRun, bitonic_network,
        branching_partition_point,
    },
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
    branching_partition_point::<ClaimOrder<'a>>(&order, run.start, run.stop)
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
    branching_partition_point::<ClaimsBefore<'a>>(&probe, 0u32, count)
}

#[derive(CubeType, CubeLaunch)]
struct SortInput {
    control: Box<[u32]>,
    #[cube(comptime)]
    execution: Execution,
    claims: Box<[u32]>,
    progress: Box<[u32]>,
    capacity: u32,
    source: u32,
    width: u32,
}

#[derive(CubeType)]
struct SortTiles {
    control: Box<[u32]>,
    #[cube(comptime)]
    execution: Execution,
    claims: Words,
    progress: Box<[u32]>,
    capacity: u32,
    source: u32,
    width: u32,
}

#[cube]
impl SortTiles {
    fn of(input: SortInput) -> SortTiles {
        SortTiles {
            control: input.control,
            execution: comptime!(input.execution),
            claims: Words::buffer(&input.claims),
            progress: input.progress,
            capacity: input.capacity,
            source: input.source,
            width: input.width,
        }
    }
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

pub(super) fn offsets_start(capacity: usize) -> u32 {
    (capacity * (FREIGHT_CLAIM_WORDS + crate::domain::railway::FREIGHT_CLAIM_SORT_WORDS)) as u32
}

pub(super) fn sort_buffered(
    device: &Device,
    buffers: &Buffers,
    control: &CubeTensor,
    execution: Execution,
) -> usize {
    match buffers.claim_capacity {
        0 => 0,
        _ => {
            admit_immediate(device, buffers, control, execution)
                + sort_blocks(device, buffers, control, execution)
                + merge_passes(device, buffers, control, execution)
        }
    }
}

fn admit_immediate(
    device: &Device,
    buffers: &Buffers,
    control: &CubeTensor,
    execution: Execution,
) -> usize {
    match execution {
        Execution::Immediate(_) => {
            admit_claims(device, buffers, control, execution);
            1
        }
        Execution::Buffered(_) => 0,
    }
}

fn sort_blocks(
    device: &Device,
    buffers: &Buffers,
    control: &CubeTensor,
    execution: Execution,
) -> usize {
    let tile = buffers.sorting.tile();
    match buffers.sorting {
        SortMethod::Block2048 => {
            ClaimBlocks::launch_tiled(
                device,
                orders::dispatch(
                    &buffers.dispatches,
                    BLOCK_SORT_DISPATCH,
                    Tiling::whole(ITEMS, buffers.claim_capacity.div_ceil(tile) * 256, 256),
                ),
                |_| BlockInputLaunch {
                    claims: buffers.claims.buffer_arg(),
                    progress: buffers.progress.buffer_arg(),
                    capacity: buffers.claim_capacity as u32,
                    tile,
                    control: control.buffer_arg(),
                    execution,
                },
            );
            1
        }
        SortMethod::Merge => 0,
    }
}

fn merge_passes(
    device: &Device,
    buffers: &Buffers,
    control: &CubeTensor,
    execution: Execution,
) -> usize {
    claim_passes(buffers).fold(0, |launches, pass| {
        ClaimSort::launch_tiled(
            device,
            orders::dispatch(
                &buffers.dispatches,
                MERGE_SORT_DISPATCH,
                Tiling::whole(
                    ITEMS,
                    buffers.claim_capacity.div_ceil(device.workgroup as usize)
                        * device.workgroup as usize,
                    device.workgroup,
                ),
            ),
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
        launches + 1
    })
}

#[derive(CubeType, CubeLaunch)]
struct BlockInput {
    control: Box<[u32]>,
    #[cube(comptime)]
    execution: Execution,
    claims: Box<[u32]>,
    progress: Box<[u32]>,
    capacity: u32,
    #[cube(comptime)]
    tile: usize,
}

#[derive(CubeType)]
struct BlockTiles {
    control: Box<[u32]>,
    #[cube(comptime)]
    execution: Execution,
    claims: Words,
    progress: Box<[u32]>,
    capacity: u32,
    #[cube(comptime)]
    tile: usize,
}

#[cube]
impl BlockTiles {
    fn of(input: BlockInput) -> BlockTiles {
        BlockTiles {
            control: input.control,
            execution: comptime!(input.execution),
            claims: Words::buffer(&input.claims),
            progress: input.progress,
            capacity: input.capacity,
            tile: comptime!(input.tile),
        }
    }
}

struct ClaimBlocks;

#[cube]
impl Kernel for ClaimBlocks {
    type Input = BlockInput;

    fn execute(input: BlockInput, space: &Partitioning) {
        let mut input = BlockTiles::of(input);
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

    fn execute(input: SortInput, space: &Partitioning) {
        let mut input = SortTiles::of(input);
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

#[cube]
impl FreightSettlementTiles {
    pub(super) fn contested(&self, resource: u32) -> bool {
        let base = resource as usize * RESOURCE_WORDS;
        self.resources[base + ResourceWords::REQUEST_OVERFLOW] != 0
            || lt(
                self.budget(resource),
                load_tick_pair(&self.resources, base, comptime!(ResourceWords::REQUESTED)),
            )
    }

    fn emits(&self, claim: &Claim) -> bool {
        !equal(claim.amount, zero()) && self.contested(claim.resource)
    }

    fn emit_claim(&mut self, claim: Claim, index: u32) -> u32 {
        let emitted = self.emits(&claim);
        if emitted {
            claim.store(&mut self.claims, index);
            let capacity = self.claim_offsets
                / (FREIGHT_CLAIM_WORDS as u32
                    + crate::domain::railway::FREIGHT_CLAIM_SORT_WORDS as u32);
            self.claims
                .set(ClaimTable::emitted(capacity).word(index), index);
        }
        index + u32::cast_from(emitted)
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

    pub(super) fn claim_emissions(&mut self, booking: &ReadyBooking) -> u32 {
        let seller = self.seller_claim(booking);
        let mut emitted = u32::cast_from(self.emits(&seller));
        let mut cursor = RegionCursor::new(&booking.path);
        let mut record = cursor.next(&self.config);
        while record < self.config.railway.region_count {
            let region = self.region_claim(booking, record);
            emitted += u32::cast_from(self.emits(&region));
            record = cursor.next(&self.config);
        }
        emitted
    }

    pub(super) fn emit_claims(&mut self, booking: &ReadyBooking, start: u32) {
        let seller = self.seller_claim(booking);
        let mut index = self.emit_claim(seller, start);
        let mut cursor = RegionCursor::new(&booking.path);
        let mut record = cursor.next(&self.config);
        while record < self.config.railway.region_count {
            let region = self.region_claim(booking, record);
            index = self.emit_claim(region, index);
            record = cursor.next(&self.config);
        }
    }

    fn first_claim(&self, resource: u32) -> u32 {
        first_claim_at(
            &self.claims,
            ClaimTable::at(self.claim_source),
            resource,
            self.progress[CLAIM_COUNT],
        )
    }

    pub(super) fn store_claim_offset(&mut self, resource: u32) {
        if resource <= self.config.actors + self.config.railway.region_count {
            self.claims.set(
                ClaimTable::at(self.claim_offsets).word(resource),
                self.first_claim(resource),
            );
        }
    }

    pub(super) fn resolve_claims(&mut self, resource: u32) {
        if self.contested(resource) {
            let start = self.first_claim(resource);
            let end = self.first_claim(resource + 1);
            let mut remaining = self.budget(resource);
            let mut state = code_word::<PrefixState>(PrefixState::Available);
            for position in start..end {
                let index = self
                    .claims
                    .get(ClaimTable::at(self.claim_source).word(position));
                let claim = Claim::load(&self.claims, index);
                state = select(
                    lt(remaining, claim.amount),
                    code_word::<PrefixState>(PrefixState::Exceeded),
                    state,
                );
                if state == code_word::<PrefixState>(PrefixState::Available) {
                    remaining = minus(remaining, claim.amount);
                } else {
                    let denied = claim.buyer as usize * ACCOUNT_WORDS + AccountWords::DENIED;
                    self.accounts[denied] = self.accounts[denied] | 1;
                }
            }
        }
    }
}
