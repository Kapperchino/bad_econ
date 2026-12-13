use bad_econ_compute::storage::{
    layout::{LOW_WORD, TICK_WORDS},
    tiles::Words,
    words::{Ticks, ticks},
};
use bad_econ_compute::system::WORD;
use bad_econ_domain::Field;
use bad_econ_economy::{layout::ActorLayout, shape::StoredShape};
use cubecl::prelude::*;
use cubecl::tile::Tile;

#[derive(CubeType, Clone)]
pub(super) struct WordSpan {
    words: Words,
    start: u32,
}

#[cube]
impl WordSpan {
    pub fn at(tile: &Tile, start: u32) -> WordSpan {
        WordSpan {
            words: Words::of(tile, WORD),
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

#[derive(CubeType, Clone)]
pub(super) struct SelectedWords {
    indices: Words,
    rows: u32,
    shape: StoredShape,
}

#[cube]
impl SelectedWords {
    pub fn new(indices: Words, rows: u32, shape: StoredShape) -> SelectedWords {
        SelectedWords {
            indices,
            rows,
            shape,
        }
    }

    pub fn load(&self, state: &Words, id: u32) -> Ticks {
        self.shape
            .logical(id / self.rows)
            .load(state, self.indices.get(id % self.rows))
    }

    pub fn store(&self, state: &mut Words, id: u32, value: Ticks) {
        self.shape
            .logical(id / self.rows)
            .store(state, self.indices.get(id % self.rows), value);
    }
}
