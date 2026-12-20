use super::{TableStore, store::PastSource};
use crate::{
    system,
    table::{ColumnId, ColumnSpan, PastInput, PastInputLaunch, TableLayout},
};
use bad_econ_compute::{
    Device,
    storage::tiles::Words,
    system::{AsBufferArg, BoundArgument, Config, Echoing, Members, Tiling, dispatch},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Kept {
    source: ColumnSpan,
    target: u32,
}

#[derive(CubeType, CubeLaunch)]
struct KeepInput {
    table: Words,
    past: Words,
    base: u32,
    stride: u32,
    rows: u32,
    #[cube(comptime)]
    columns: Arc<[Kept]>,
}

#[system(threads)]
fn keep_columns(input: Config<KeepInput>, members: Members) {
    let mut input = input.value;
    let row = members.item;
    if row < input.rows {
        #[unroll]
        for at in 0..comptime!(input.columns.len()) {
            let kept = comptime!(input.columns[at]);
            let words = comptime!(kept.source.words);
            for key in 0..comptime!(kept.source.keys()) {
                let source = input.base
                    + (comptime!(kept.source.start) + key * words) * input.stride
                    + row * words;
                let target = (comptime!(kept.target) + key * words) * input.rows + row * words;
                #[unroll]
                for word in 0..words {
                    input
                        .past
                        .set(target + word, input.table.get(source + word));
                }
            }
        }
    }
}

#[derive(Clone)]
pub(super) struct Past {
    pub table: &'static str,
    pub columns: TableLayout,
    pub echoing: Echoing,
}

impl Past {
    fn ids(&self) -> Vec<ColumnId> {
        self.columns
            .spans()
            .iter()
            .map(|span| span.column)
            .collect()
    }

    pub fn open(&self, device: &Device, table: &TableStore) -> Vec<BoundArgument> {
        let layout = self.columns.packed();
        let rows = table.rows.max(1);
        let words = layout.row_words() * rows;
        let open = table
            .derived
            .open_past(device, self.ids(), words, self.echoing);
        match open.source {
            PastSource::Table => Self::keep(device, table, &layout, &open.past),
            PastSource::Echo => {}
        }
        let bound = |label: &str, words: &CubeTensor| {
            BoundArgument::new::<PastInput>(
                label,
                PastInputLaunch {
                    words: words.buffer_arg(),
                    stride: rows as u32,
                    layout: layout.clone(),
                },
            )
        };
        std::iter::once(bound(self.table, &open.past))
            .chain(
                open.next
                    .iter()
                    .map(|next| bound(&PastInput::next(self.table), next)),
            )
            .collect()
    }

    pub fn close(&self, table: &TableStore) {
        table.derived.echoed(&self.ids());
    }

    fn keep(device: &Device, table: &TableStore, layout: &TableLayout, past: &CubeTensor) {
        let rows = table.rows.max(1);
        let columns = layout
            .spans()
            .iter()
            .map(|span| Kept {
                source: table.layout.span(span.column),
                target: span.start,
            })
            .collect();
        dispatch(
            device,
            keep_columns,
            Tiling::items(rows),
            KeepInputLaunch {
                table: table.buffer.buffer_arg(),
                past: past.buffer_arg(),
                base: table.base as u32,
                stride: table.stride as u32,
                rows: rows as u32,
                columns,
            },
        );
    }
}
