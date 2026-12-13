use super::World;
use crate::{
    kernel::{Arguments, BoundArgument, Stage, SystemBody, SystemHandle},
    policy::PolicyPlan,
    table::{ColumnSpan, TableInput, TableInputLaunch, TableLayout, TableSchema},
};
use bad_econ_compute::{
    storage::tiles::Words,
    system::{ITEMS, MembersExpand, Tiling},
};
use cubecl::prelude::*;
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ResetColumns {
    table: &'static str,
    spans: Arc<[ColumnSpan]>,
}

#[cube]
fn reset_row(
    words: &mut Words,
    table: &TableInput,
    row: u32,
    #[comptime] spans: Arc<[ColumnSpan]>,
) {
    if row < table.rows {
        #[unroll]
        for at in 0..comptime!(spans.len()) {
            let span = comptime!(spans[at]);
            for key in 0..comptime!(span.outer * span.inner) {
                #[unroll]
                for word in 0..comptime!(span.words) {
                    words.set(
                        table.base
                            + (comptime!(span.start) + key * comptime!(span.words)) * table.stride
                            + row * comptime!(span.words)
                            + word,
                        0,
                    );
                }
            }
        }
    }
}

impl SystemBody for ResetColumns {
    fn expand(&self, scope: &Scope, arguments: &Arguments, members: &MembersExpand) {
        let table = arguments.read::<TableInput>(self.table);
        reset_row::expand(
            scope,
            &mut arguments.write::<Words>(table.storage.owner),
            &table,
            members.item,
            self.spans.clone(),
        );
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
                Stage::new([SystemHandle::new(ResetColumns { table: name, spans })])
                    .bind(table.words_argument())
                    .bind(BoundArgument::new::<TableInput>(
                        name,
                        TableInputLaunch {
                            storage: table.storage,
                            base: table.base as u32,
                            stride: table.stride as u32,
                            rows: table.rows as u32,
                            layout: TableLayout::new([]),
                        },
                    ))
                    .launch(
                        &self.device,
                        Tiling::whole(ITEMS, table.rows, self.device.workgroup()),
                    );
            }
        });
    }
}
