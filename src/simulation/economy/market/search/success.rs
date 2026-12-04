use super::*;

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
    words: &'a [Atomic<u32>],
    masks: u32,
}

#[cube]
impl<'a> SuccessBitmap<'a> {
    pub(super) fn new(words: &'a [Atomic<u32>], count: u32) -> Self {
        SuccessBitmap::<'a> {
            words,
            masks: ceildiv(count, 32),
        }
    }

    pub(super) fn mask_words(&self) -> u32 {
        self.masks
    }

    pub(super) fn mark(&self, position: u32) {
        self.words[(position / 32) as usize].fetch_or(1u32 << (position % 32));
        self.words[(self.masks + position / orders::COMPACTION_BLOCK) as usize].fetch_add(1);
    }

    pub(super) fn word(&self, word: u32) -> u32 {
        self.words[word as usize].load()
    }

    pub(super) fn flag(&self, position: u32) -> u32 {
        self.words[(position / 32) as usize].load() & (1u32 << (position % 32))
    }

    pub(super) fn store_word(&self, word: u32, mask: u32) {
        self.words[word as usize].store(mask);
    }

    pub(super) fn block_total(&self, block: u32) -> u32 {
        self.words[(self.masks + block) as usize].load()
    }

    pub(super) fn store_block_total(&self, block: u32, total: u32) {
        self.words[(self.masks + block) as usize].store(total);
    }
}
