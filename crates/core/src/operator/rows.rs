use crate::{
    Ticks,
    stream::{Counts, DISPATCH_GROUPS, FieldSpan, Layout, StreamStore},
};
use bad_econ_compute::system::FrameArg;
use bad_econ_compute::{
    storage::{tiles::Words, words::ceildiv},
    system::AsBufferArg,
};
use cubecl::prelude::*;
use std::sync::Arc;

#[derive(CubeType, CubeLaunch, FrameArg, Clone)]
#[expand(derive(Clone))]
pub(super) struct Records {
    words: Words,
    capacity: u32,
    #[cube(comptime)]
    layout: Layout,
}

impl RecordsLaunch {
    pub fn of(store: &StreamStore) -> Self {
        Self {
            words: store.records().buffer_arg(),
            capacity: store.capacity as u32,
            layout: store.layout,
        }
    }
}

#[cube]
impl Records {
    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    fn at(&self, row: u32, #[comptime] field: FieldSpan) -> u32 {
        match comptime!(self.layout) {
            Layout::Columns | Layout::Packed { .. } => {
                comptime!(field.start) * self.capacity + row * comptime!(field.words)
            }
            Layout::Interleaved { record_words } => {
                row * comptime!(record_words) + comptime!(field.start)
            }
        }
    }

    pub fn word(&self, row: u32, #[comptime] field: FieldSpan) -> u32 {
        self.words.get(self.at(row, field))
    }

    pub fn word_at(&self, row: u32, #[comptime] field: FieldSpan, #[comptime] word: u32) -> u32 {
        self.words.get(self.at(row, field) + word)
    }

    pub fn amount(&self, row: u32, #[comptime] field: FieldSpan) -> Ticks {
        self.words.amount(self.at(row, field))
    }

    pub fn set_amount(&mut self, row: u32, #[comptime] field: FieldSpan, value: Ticks) {
        let at = self.at(row, field);
        self.words.set_amount(at, value);
    }

    pub fn copy(
        &mut self,
        row: u32,
        source: &Records,
        from: u32,
        #[comptime] fields: Arc<[FieldSpan]>,
    ) {
        #[unroll]
        for at in 0..comptime!(fields.len()) {
            let field = comptime!(fields[at]);
            #[unroll]
            for word in 0..comptime!(field.words) {
                let value = source.word_at(from, field, word);
                let target = self.at(row, field) + word;
                self.words.set(target, value);
            }
        }
    }
}

#[derive(CubeType, CubeLaunch, FrameArg, Clone)]
#[expand(derive(Clone))]
pub(super) struct RowCount {
    counts: Words,
    at: u32,
}

impl RowCountLaunch {
    pub fn of(counts: &Counts, store: &StreamStore) -> Self {
        Self {
            counts: counts.words.buffer_arg(),
            at: Counts::count_word(store.slot) as u32,
        }
    }
}

#[cube]
impl RowCount {
    pub fn get(&self) -> u32 {
        self.counts.get(self.at)
    }

    pub fn publish(&mut self, count: u32, span: u32) {
        let groups = ceildiv(count, span);
        self.counts.set(self.at, count);
        self.counts
            .set(self.at + 1, min(groups, comptime!(DISPATCH_GROUPS)));
        self.counts
            .set(self.at + 2, ceildiv(groups, comptime!(DISPATCH_GROUPS)));
        self.counts.set(self.at + 3, u32::cast_from(count > 0));
    }
}
