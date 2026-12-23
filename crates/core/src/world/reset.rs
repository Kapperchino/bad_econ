use super::{TableStore, World};
use crate::{
    system,
    table::{ColumnSpan, cell_word},
};
use bad_econ_compute::{
    storage::tiles::Words,
    system::{AsBufferArg, Config, Members, Tiling, dispatch},
};
use cubecl::prelude::*;
use std::{ops::Range, sync::Arc};

#[derive(CubeType, CubeLaunch)]
struct ResetInput {
    words: Words,
    base: u32,
    stride: u32,
    first: u32,
    rows: u32,
    #[cube(comptime)]
    spans: Arc<[ColumnSpan]>,
}

#[system(threads)]
fn reset_columns(input: Config<ResetInput>, members: Members) {
    let mut input = input.value;
    if members.item < input.rows {
        let row = input.first + members.item;
        #[unroll]
        for at in 0..comptime!(input.spans.len()) {
            let span = comptime!(input.spans[at]);
            for key in 0..comptime!(span.keys()) {
                let cell = cell_word(span, input.base, input.stride, row, key);
                #[unroll]
                for word in 0..comptime!(span.words) {
                    input.words.set(cell + word, 0);
                }
            }
        }
    }
}

impl World {
    pub(super) fn clear_rows(
        &self,
        table: &TableStore,
        spans: Arc<[ColumnSpan]>,
        rows: Range<usize>,
    ) {
        dispatch(
            &self.device,
            reset_columns,
            Tiling::items(rows.len()),
            ResetInputLaunch {
                words: table.buffer.buffer_arg(),
                base: table.base as u32,
                stride: table.stride as u32,
                first: rows.start as u32,
                rows: rows.len() as u32,
                spans,
            },
        );
    }

    pub fn reset(&self) {
        let due = self
            .policies
            .resets
            .iter()
            .filter(|reset| self.moment.day.is_multiple_of(reset.days))
            .map(|reset| reset.column)
            .collect::<Vec<_>>();
        self.wrote(&due.iter().copied().collect());
        self.tables.values().for_each(|table| {
            let spans = due
                .iter()
                .filter(|&&column| table.layout.lists(column))
                .map(|&column| table.layout.span(column))
                .collect::<Arc<[_]>>();
            if !spans.is_empty() {
                self.clear_rows(table, spans, 0..table.rows);
            }
        });
    }
}
