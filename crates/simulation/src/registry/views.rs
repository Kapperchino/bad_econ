use bad_econ_compute::storage::{
    layout::{LOW_WORD, TICK_WORDS},
    tiles::Words,
    words::{Ticks, ticks},
};
use bad_econ_domain::{BASE_FIELDS, Field};
use bad_econ_economy::{layout::ActorLayout, shape::StoredShape};
use cubecl::prelude::*;

#[derive(CubeType, Clone)]
pub(super) struct WordSpan {
    words: Words,
    start: u32,
}

#[cube]
impl WordSpan {
    pub fn at(words: &Words, start: u32) -> WordSpan {
        WordSpan {
            words: words.clone(),
            start,
        }
    }

    pub fn get(&self, index: u32) -> u32 {
        self.words.get(self.start + index)
    }
}

#[derive(CubeType, Clone)]
pub(super) struct ActorColumns {
    words: Words,
    stride: u32,
}

#[cube]
impl ActorColumns {
    pub fn new(words: Words, stride: u32) -> ActorColumns {
        ActorColumns { words, stride }
    }

    fn column(&self, #[comptime] field: usize, actor: u32) -> u32 {
        self.words
            .get(comptime!(field as u32) * self.stride + actor)
    }

    pub fn x(&self, actor: u32) -> u32 {
        self.column(comptime!(ActorLayout::X), actor)
    }

    pub fn y(&self, actor: u32) -> u32 {
        self.column(comptime!(ActorLayout::Y), actor)
    }
}

#[derive(CubeType, Clone)]
pub(super) struct StateWords {
    words: Words,
    stride: u32,
}

#[cube]
impl StateWords {
    pub fn new(words: Words, stride: u32) -> StateWords {
        StateWords { words, stride }
    }

    fn word(&self, #[comptime] field: Field, actor: u32) -> u32 {
        (comptime!(field as u32) * self.stride + actor) * comptime!(TICK_WORDS as u32)
    }

    pub fn value(&self, #[comptime] field: Field, actor: u32) -> Ticks {
        self.words.amount(self.word(field, actor))
    }

    pub fn number(&self, #[comptime] field: Field, actor: u32) -> u32 {
        self.value(field, actor).extract(LOW_WORD)
    }

    pub fn set(&mut self, #[comptime] field: Field, actor: u32, value: Ticks) {
        let word = self.word(field, actor);
        self.words.set_amount(word, value);
    }

    pub fn set_number(&mut self, #[comptime] field: Field, actor: u32, value: u32) {
        self.set(field, actor, ticks(value, 0));
    }
}

#[derive(CubeType, CubeLaunch, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub(super) struct SelectionShape {
    pub rows: u32,
    pub delivering: u32,
    pub ledger: StoredShape,
}

#[derive(CubeType)]
struct SelectedCell {
    column: u32,
    actor: u32,
}

#[derive(CubeType, Clone)]
pub(super) struct SelectedWords {
    indices: Words,
    shape: SelectionShape,
}

#[cube]
impl SelectedWords {
    pub fn new(indices: Words, shape: SelectionShape) -> SelectedWords {
        SelectedWords { indices, shape }
    }

    fn cell(&self, id: u32) -> SelectedCell {
        let columns = comptime!(BASE_FIELDS as u32);
        let rows = self.shape.rows;
        let delivery = self.shape.delivering > 0 && id >= rows * columns;
        let offset = id - select(delivery, rows * columns, 0u32);
        let width = select(delivery, self.shape.delivering, rows);
        SelectedCell {
            column: select(delivery, columns, 0u32) + offset / width,
            actor: self
                .indices
                .get(select(delivery, rows, 0u32) + offset % width),
        }
    }

    pub fn load(&self, state: &Words, id: u32) -> Ticks {
        let cell = self.cell(id);
        self.shape
            .ledger
            .logical(cell.column)
            .load(state, cell.actor)
    }

    pub fn store(&self, state: &mut Words, id: u32, value: Ticks) {
        let cell = self.cell(id);
        self.shape
            .ledger
            .logical(cell.column)
            .store(state, cell.actor, value);
    }
}
