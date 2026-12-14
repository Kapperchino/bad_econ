use super::World;
use crate::{
    policy::PolicyPlan,
    system,
    table::{ColumnSpan, TableSchema},
};
use bad_econ_compute::{
    storage::tiles::Words,
    system::{AsBufferArg, Config, ITEMS, Members, Tiling, dispatch},
};
use cubecl::prelude::*;
use std::sync::Arc;

#[derive(CubeType, CubeLaunch)]
struct ResetInput {
    words: Words,
    base: u32,
    stride: u32,
    rows: u32,
    #[cube(comptime)]
    spans: Arc<[ColumnSpan]>,
}

#[system(threads)]
fn reset_columns(input: Config<ResetInput>, members: Members) {
    let mut input = input.value;
    let row = members.item;
    if row < input.rows {
        #[unroll]
        for at in 0..comptime!(input.spans.len()) {
            let span = comptime!(input.spans[at]);
            for key in 0..comptime!(span.outer * span.inner) {
                #[unroll]
                for word in 0..comptime!(span.words) {
                    let start = comptime!(span.start) + key * comptime!(span.words);
                    input.words.set(
                        input.base + start * input.stride + row * comptime!(span.words) + word,
                        0,
                    );
                }
            }
        }
    }
}

impl PolicyPlan {
    pub fn of<'a>(schemas: impl IntoIterator<Item = &'a TableSchema>) -> Self {
        let mut plan = Self::default();
        schemas
            .into_iter()
            .flat_map(|schema| &schema.columns)
            .for_each(|column| {
                column
                    .policies
                    .iter()
                    .for_each(|policy| policy.apply(column.id, &mut plan))
            });
        plan
    }
}

impl World {
    pub fn reset(&self) {
        self.tables.iter().for_each(|(&name, table)| {
            let spans = self
                .policies
                .resets
                .iter()
                .filter(|reset| {
                    reset.column.table == name && self.moment.day.is_multiple_of(reset.days)
                })
                .map(|reset| table.layout.span(reset.column))
                .collect::<Arc<[_]>>();
            if !spans.is_empty() {
                dispatch::<_, ResetInput>(
                    &self.device,
                    reset_columns,
                    Tiling::whole(ITEMS, table.rows, self.device.workgroup()),
                    |_| ResetInputLaunch {
                        words: table.buffer.buffer_arg(),
                        base: table.base as u32,
                        stride: table.stride as u32,
                        rows: table.rows as u32,
                        spans,
                    },
                );
            }
        });
    }
}
