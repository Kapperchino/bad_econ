use crate::model::prelude::*;
use crate::{
    Ticks,
    stream::{Counts, DISPATCH_GROUPS, FieldSpan, Layout, StreamStore},
};
use bad_econ_compute::system::FrameArg;
use bad_econ_compute::{
    Device,
    storage::{tiles::Words, words::ceildiv},
    system::{AsBufferArg, Config, Members, Tiling, dispatch},
};
use std::sync::Arc;

#[value(settings)]
#[derive(FrameArg, Clone)]
pub(super) struct Records {
    words: Words,
    capacity: u32,
    #[fixed]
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

#[calculation]
impl Records {
    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    fn at(&self, row: u32, #[fixed] field: FieldSpan) -> u32 {
        match const { self.layout } {
            Layout::Columns | Layout::Packed { .. } => {
                self.capacity * const { field.start } + row * const { field.words }
            }
            Layout::Interleaved { record_words } => {
                row * const { record_words } + const { field.start }
            }
        }
    }

    pub fn word(&self, row: u32, #[fixed] field: FieldSpan) -> u32 {
        self.words.get(self.at(row, field))
    }

    pub fn word_at(&self, row: u32, #[fixed] field: FieldSpan, #[fixed] word: u32) -> u32 {
        self.words.get(self.at(row, field) + word)
    }

    pub fn amount(&self, row: u32, #[fixed] field: FieldSpan) -> Ticks {
        self.words.amount(self.at(row, field))
    }

    pub fn set_amount(&mut self, row: u32, #[fixed] field: FieldSpan, value: Ticks) {
        let at = self.at(row, field);
        self.words.set_amount(at, value);
    }

    pub fn copy(
        &mut self,
        row: u32,
        source: &Records,
        from: u32,
        #[fixed] fields: Arc<[FieldSpan]>,
    ) {
        for at in const { 0..const { fields.len() } } {
            let field = const { fields[at] };
            for word in const { 0..const { field.words } } {
                let value = source.word_at(from, field, word);
                let target = self.at(row, field) + word;
                self.words.set(target, value);
            }
        }
    }
}

#[value(settings)]
#[derive(FrameArg, Clone)]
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

#[calculation]
impl RowCount {
    pub fn get(&self) -> u32 {
        self.counts.get(self.at)
    }

    pub fn publish(&mut self, count: u32, span: u32) {
        let groups = ceildiv(count, span);
        self.counts.set(self.at, count);
        self.counts
            .set(self.at + 1, min(groups, const { DISPATCH_GROUPS }));
        self.counts
            .set(self.at + 2, ceildiv(groups, const { DISPATCH_GROUPS }));
        self.counts.set(self.at + 3, (count > 0) as u32);
    }
}

#[value(settings)]
struct TileDispatch {
    rows: RowCount,
    tiles: RowCount,
    span: u32,
}

#[crate::system(threads)]
fn count_tiles(input: Config<TileDispatch>, members: Members) {
    let mut plan = input.value;
    if members.item == 0u32 {
        plan.tiles.publish(plan.rows.get(), plan.span);
    }
}

pub(crate) fn tiled_rows(
    device: &Device,
    counts: &Counts,
    store: &StreamStore,
    lanes: u32,
) -> Tiling {
    let tiles = Counts::unset(device, 1);
    dispatch(
        device,
        count_tiles,
        Tiling::items(1),
        TileDispatchLaunch {
            rows: RowCountLaunch::of(counts, store),
            tiles: RowCountLaunch {
                counts: tiles.words.buffer_arg(),
                at: 0,
            },
            span: device.workgroup() / lanes,
        },
    );
    Tiling::whole(store.capacity * lanes as usize, device.workgroup())
        .sharing(store.capacity)
        .indirect(&tiles.words, Counts::dispatch_word(0))
}
