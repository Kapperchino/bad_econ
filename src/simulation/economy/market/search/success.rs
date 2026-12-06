use super::*;
use crate::simulation::Device;
use crate::simulation::storage::tiles::{SharedWords, SharedWordsExpand};
use crate::simulation::system::{AsBufferArg, ITEMS, Kernel, Partitioning, System, Tiling};
use burn_wgpu::CubeTensor;

pub(in crate::simulation) fn assemble_successes(
    device: &Device,
    successes: &CubeTensor,
    count: usize,
    actors: u32,
) {
    AssembleSuccesses::launch_tiled(
        device,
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
pub(super) struct SettlementRotation {
    rotation: u32,
    count: u32,
}

#[cube]
impl SettlementRotation {
    pub(super) fn new(rotation: u32, count: u32) -> SettlementRotation {
        SettlementRotation { rotation, count }
    }

    pub(super) fn position(&self, actor: u32) -> u32 {
        (actor + self.count - self.rotation) % self.count
    }

    pub(super) fn actor(&self, position: u32) -> u32 {
        (position + self.rotation) % self.count
    }

    pub(super) fn wrapped_actor(&self, position: u32) -> u32 {
        let rotated = position + self.rotation;
        select(rotated < self.count, rotated, rotated - self.count)
    }
}

#[derive(CubeType)]
pub(super) struct SuccessBitmap<'a> {
    words: &'a [u32],
    masks: u32,
    actors: u32,
}

#[cube]
impl<'a> SuccessBitmap<'a> {
    pub(super) fn new(words: &'a [u32], count: u32, actors: u32) -> Self {
        SuccessBitmap::<'a> {
            words,
            masks: ceildiv(count, 32),
            actors,
        }
    }

    pub(super) fn mask_words(&self) -> u32 {
        self.masks
    }

    pub(super) fn mark(&self, position: u32) {
        self.keep(position, 1);
    }

    pub(super) fn keep(&self, position: u32, kept: u32) {
        self.words
            .store_word(orders::success_flag(self.actors, position) as usize, kept);
    }

    pub(super) fn marked(&self, word: u32, count: u32) -> u32 {
        let mut mask = 0u32;
        #[unroll]
        for bit in 0..32u32 {
            let position = word * 32 + bit;
            let stored =
                self.words[orders::success_flag(self.actors, min(position, count - 1)) as usize];
            mask |= u32::cast_from(position < count && stored != 0) << bit;
        }
        mask
    }

    fn flagged(&self, position: u32) -> bool {
        self.words[orders::success_flag(self.actors, position) as usize] != 0
    }

    pub(super) fn word(&self, word: u32) -> u32 {
        self.words[word as usize]
    }

    pub(super) fn flag(&self, position: u32) -> u32 {
        self.words[(position / 32) as usize] & (1u32 << (position % 32))
    }

    pub(super) fn block_total(&self, block: u32) -> u32 {
        self.words[(self.masks + block) as usize]
    }
}

#[derive(CubeType, CubeLaunch)]
struct AssemblyInput {
    successes: Box<[u32]>,
    count: u32,
    actors: u32,
}

struct AssembleSuccesses;

#[cube]
impl Kernel for AssembleSuccesses {
    type Input = AssemblyInput;

    fn execute(input: AssemblyInput, space: &Partitioning) {
        let bitmap = SuccessBitmap::new(&input.successes, input.count, input.actors);
        let masks = bitmap.mask_words();
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let position = members.item;
                let mut bits =
                    Shared::<[u32]>::new_slice(comptime!(orders::COMPACTION_BLOCK as usize));
                let mut counts =
                    Shared::<[u32]>::new_slice(comptime!((orders::COMPACTION_BLOCK / 32) as usize));
                let mut flag = 0u32;
                if position < input.count {
                    flag = u32::cast_from(bitmap.flagged(position));
                }
                bits[members.unit as usize] = flag << (members.unit % 32);
                sync_cube();
                if members.unit % 32 == 0 {
                    let mut mask = 0u32;
                    #[unroll]
                    for bit in 0..32u32 {
                        mask |= bits[(members.unit + bit) as usize];
                    }
                    let word = position / 32;
                    if word < masks {
                        input.successes.store_word(word as usize, mask);
                    }
                    counts[(members.unit / 32) as usize] = mask.count_ones();
                }
                sync_cube();
                if members.unit == 0
                    && members.group < ceildiv(input.count, orders::COMPACTION_BLOCK)
                {
                    let mut total = 0u32;
                    #[unroll]
                    for word in 0..comptime!(orders::COMPACTION_BLOCK / 32) {
                        total += counts[word as usize];
                    }
                    input
                        .successes
                        .store_word((masks + members.group) as usize, total);
                }
            }
        }
    }
}
