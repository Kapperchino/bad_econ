use super::*;
use burn_wgpu::CubeTensor;

pub fn assemble_successes(
    host: &EconomyHost<'_>,
    successes: &CubeTensor,
    count: usize,
    actors: u32,
) {
    host.dispatch::<_, AssemblyInput>(
        pack_successes,
        Tiling::whole(
            ITEMS,
            orders::search_blocks(count) * orders::COMPACTION_BLOCK as usize,
            orders::COMPACTION_BLOCK,
        ),
        |_| AssemblyInputLaunch {
            successes: successes.buffer_arg(),
            count: count as u32,
            actors,
        },
    );
}

#[derive(CubeType, Clone, Copy)]
struct SettlementRotation {
    rotation: u32,
    count: u32,
}

#[cube]
impl SettlementRotation {
    fn new(rotation: u32, count: u32) -> SettlementRotation {
        SettlementRotation { rotation, count }
    }

    fn position(&self, actor: u32) -> u32 {
        (actor + self.count - self.rotation) % self.count
    }
}

#[derive(CubeType)]
struct SuccessBitmap<'a> {
    words: &'a [u32],
    masks: u32,
    actors: u32,
}

#[cube]
impl<'a> SuccessBitmap<'a> {
    fn new(words: &'a [u32], count: u32, actors: u32) -> Self {
        SuccessBitmap::<'a> {
            words,
            masks: ceildiv(count, 32),
            actors,
        }
    }

    fn mask_words(&self) -> u32 {
        self.masks
    }

    fn flagged(&self, position: u32) -> bool {
        self.words[orders::success_flag(self.actors, position) as usize] != 0
    }

    fn word(&self, word: u32) -> u32 {
        self.words[word as usize]
    }

    fn block_total(&self, block: u32) -> u32 {
        self.words[(self.masks + block) as usize]
    }

    fn total(&self, blocks: u32) -> u32 {
        match blocks {
            0 => 0u32,
            _ => self.block_total(blocks - 1),
        }
    }
}

#[cube]
fn order_position(requests: &Words, parameters: &EconomyParameters, actor: u32) -> u32 {
    match comptime!(parameters.market) {
        MarketFlag::Household => {
            Columns::<SearchColumn>::new(requests, parameters.count)
                .get(SearchColumn::Priority, actor)
                - 1
        }
        _ => SettlementRotation::new(parameters.settlement_rotation, parameters.count)
            .position(actor),
    }
}

#[cube]
pub fn mark_order(
    actors: u32,
    requests: &Words,
    successes: &mut [u32],
    parameters: &EconomyParameters,
    actor: u32,
    kept: u32,
) {
    let position = order_position(requests, parameters, actor);
    successes[orders::success_flag(actors, position) as usize] = kept;
}

#[derive(CubeType)]
pub(super) struct CompactedOrder {
    pub(super) actor: u32,
    pub(super) peer: u32,
}

#[cube]
pub(super) fn compact(
    proposals: &Words,
    searches: &Words,
    successes: &[u32],
    scratch: &mut Words,
    control: &mut [u32],
    parameters: &EconomyParameters,
    job: u32,
) -> CompactedOrder {
    let count = parameters.count;
    let bitmap = SuccessBitmap::new(successes, count, count);
    let blocks = ceildiv(count, orders::COMPACTION_BLOCK);
    let mut order = CompactedOrder {
        actor: no_actor(),
        peer: no_actor(),
    };
    if job == 0 {
        control[CONSTRUCTED_EVENTS_WORD] = bitmap.total(blocks);
    }
    if job < control[SEARCHES_WORD] {
        order.actor = Columns::<SearchColumn>::new(searches, count).get(SearchColumn::Jobs, job);
        order.peer = proposals.get(proposal_word(order.actor, ProposalLayout::ACTOR));
        if order.peer != NO_ACTOR {
            KernelEventStatus::new(comptime!(EventStatus::Inactive)).store(
                scratch,
                scratch_slot(ScratchRegion::Statuses, count, order.actor),
            );
            let position = order_position(searches, parameters, order.actor);
            let block = position / orders::COMPACTION_BLOCK;
            let word = position / 32;
            let kept = bitmap.word(word);
            let bit = 1u32 << (position % 32);
            if kept & bit != 0 {
                let mut slot = 0u32;
                if block > 0 {
                    slot = bitmap.block_total(block - 1);
                }
                for preceding in block * (orders::COMPACTION_BLOCK / 32)..word {
                    slot += bitmap.word(preceding).count_ones();
                }
                slot += (kept & (bit - 1)).count_ones();
                let mut regions = ColumnsMut::<ScratchRegion>::new(scratch, count);
                regions.set(ScratchRegion::Peers, slot, order.peer);
                regions.set(ScratchRegion::Buyers, slot, order.actor);
            }
        }
    }
    order
}

#[derive(CubeType, CubeLaunch)]
struct AssemblyInput {
    successes: Box<[u32]>,
    count: u32,
    actors: u32,
}

#[system(threads)]
fn pack_successes(input: Config<AssemblyInput>, members: Members) {
    let mut input = input.value;
    let masks = SuccessBitmap::new(&input.successes, input.count, input.actors).mask_words();
    let position = members.item;
    let mut bits = Shared::<[u32]>::new_slice(comptime!(orders::COMPACTION_BLOCK as usize));
    let mut counts =
        Shared::<[u32]>::new_slice(comptime!((orders::COMPACTION_BLOCK / 32) as usize));
    let mut flag = 0u32;
    if position < input.count {
        flag = u32::cast_from(
            SuccessBitmap::new(&input.successes, input.count, input.actors).flagged(position),
        );
    }
    bits[members.unit as usize] = flag << (members.unit % 32);
    sync_cube();
    if members.unit.is_multiple_of(32) {
        let mut mask = 0u32;
        #[unroll]
        for bit in 0..32u32 {
            mask |= bits[(members.unit + bit) as usize];
        }
        let word = position / 32;
        if word < masks {
            input.successes[word as usize] = mask;
        }
        counts[(members.unit / 32) as usize] = mask.count_ones();
    }
    sync_cube();
    if members.unit == 0 && members.group < ceildiv(input.count, orders::COMPACTION_BLOCK) {
        let mut total = 0u32;
        #[unroll]
        for word in 0..comptime!(orders::COMPACTION_BLOCK / 32) {
            total += counts[word as usize];
        }
        input.successes[(masks + members.group) as usize] = total;
    }
}
