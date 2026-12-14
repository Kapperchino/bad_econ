use super::{TableStore, World};
use crate::{
    system,
    table::{ColumnId, Mirror, TableName},
};
use anyhow::{Context, Result};
use bad_econ_compute::{
    storage::{
        layout::{TICK_WORDS, decode},
        tiles::Words,
        words::{plus, ticks},
    },
    system::{AsBufferArg, Config, ITEMS, Members, Tiling, dispatch},
};
use cubecl::prelude::*;
use std::ops::Range;

pub(super) const FIRST_IDENTITY: u64 = 1;

#[derive(CubeType, CubeLaunch)]
struct StampInput {
    words: Words,
    column: u32,
    first: u32,
    rows: u32,
    next_low: u32,
    next_high: u32,
}

#[system(threads)]
fn stamp_rows(input: Config<StampInput>, members: Members) {
    let mut input = input.value;
    if members.item < input.rows {
        let identity = plus(
            ticks(input.next_low, input.next_high),
            ticks(members.item, 0),
        )
        .value;
        input.words.set_amount(
            input.column + (input.first + members.item) * comptime!(TICK_WORDS as u32),
            identity,
        );
    }
}

impl World {
    pub(super) fn identity_column(&self, name: &str) -> Option<ColumnId> {
        self.table(name)
            .schema
            .columns
            .iter()
            .find(|column| column.identity == crate::table::Identity::Assigned)
            .map(|column| column.id)
    }

    fn next_identity(&self, name: &str) -> u64 {
        self.identities.get(name).copied().unwrap_or(FIRST_IDENTITY)
    }

    pub(super) fn stamp(&mut self, name: &'static str, rows: Range<usize>) {
        self.identity_column(name).iter().for_each(|&column| {
            let next = self.next_identity(name);
            let table = self.table(name);
            dispatch::<_, StampInput>(
                &self.device,
                stamp_rows,
                Tiling::whole(ITEMS, rows.len(), self.device.workgroup()),
                |_| StampInputLaunch {
                    words: table.buffer.buffer_arg(),
                    column: (table.base + table.layout.span(column).start as usize * table.stride)
                        as u32,
                    first: rows.start as u32,
                    rows: rows.len() as u32,
                    next_low: next as u32,
                    next_high: (next >> u32::BITS) as u32,
                },
            );
            self.identities.insert(name, next + rows.len() as u64);
        });
    }

    pub(super) fn stamp_unidentified(&mut self) {
        let unidentified = self
            .tables
            .iter()
            .filter(|(name, _)| !self.identities.contains_key(*name))
            .map(|(&name, table)| (name, table.rows))
            .collect::<Vec<_>>();
        unidentified
            .into_iter()
            .for_each(|(name, rows)| self.stamp(name, 0..rows));
    }

    pub(super) fn identified(&mut self, name: &'static str, mirror: &Mirror) -> Mirror {
        let mut mirror = mirror.clone();
        self.identity_column(name).iter().for_each(|&column| {
            let start = mirror.layout.span(column).start as usize * mirror.stride;
            let mut next = self.next_identity(name);
            let mut last = 0;
            mirror.words[start..start + mirror.rows * TICK_WORDS]
                .chunks_exact_mut(TICK_WORDS)
                .for_each(|words| {
                    let supplied = u64::from(words[0]) | u64::from(words[1]) << u32::BITS;
                    let identity = match supplied {
                        0 => next,
                        _ => supplied,
                    };
                    assert!(
                        identity > last,
                        "{name} rows must be uploaded in the order of their identities"
                    );
                    last = identity;
                    next = next.max(identity + 1);
                    words.copy_from_slice(&[identity as u32, (identity >> u32::BITS) as u32]);
                });
            self.identities.insert(name, next);
        });
        mirror
    }

    fn identities_of(&self, table: &TableStore, column: ColumnId) -> Result<Vec<u64>> {
        let start = table.base + table.layout.span(column).start as usize * table.stride;
        Ok(decode(&self.device.read_range(
            &table.buffer,
            start,
            table.rows * TICK_WORDS,
        )?))
    }

    pub fn find<T: TableName>(&self, identity: u64) -> Result<Option<usize>> {
        let column = self
            .identity_column(T::NAME)
            .with_context(|| format!("{} has no #[identity] column", T::NAME))?;
        Ok(self
            .identities_of(self.table(T::NAME), column)?
            .binary_search(&identity)
            .ok())
    }
}
