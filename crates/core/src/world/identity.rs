use super::{TableStore, World};
use crate::{
    system,
    table::{Column, ColumnId, Identity, Mirror, TableName},
};
use anyhow::{Context, Result};
use bad_econ_compute::{
    storage::{
        layout::{TICK_WORDS, decode},
        tiles::Words,
        words::{Ticks, plus, ticks},
    },
    system::{AsBufferArg, Config, Members, Tiling, dispatch},
};
use cubecl::prelude::*;
use std::{collections::BTreeSet, ops::Range};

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
            .find(|column| column.identity == Identity::Assigned)
            .map(|column| column.id)
    }

    fn next_identity(&self, name: &str) -> u64 {
        self.identities.get(name).copied().unwrap_or(FIRST_IDENTITY)
    }

    pub(super) fn stamp(&mut self, name: &'static str, rows: Range<usize>) {
        self.identity_column(name).iter().for_each(|&column| {
            let next = self.next_identity(name);
            let table = self.table(name);
            dispatch(&self.device, stamp_rows, Tiling::items(rows.len()), {
                StampInputLaunch {
                    words: table.buffer.buffer_arg(),
                    column: table.strip(column, 0).start as u32,
                    first: rows.start as u32,
                    rows: rows.len() as u32,
                    next_low: next as u32,
                    next_high: (next >> u32::BITS) as u32,
                }
            });
            self.wrote(&BTreeSet::from([column]));
            self.identities.insert(name, next + rows.len() as u64);
        });
    }

    pub(super) fn stamp_unidentified(&mut self) {
        let unidentified = self
            .kept()
            .map(|table| table.schema.name)
            .filter(|name| !self.identities.contains_key(name))
            .collect::<Vec<_>>();
        unidentified
            .into_iter()
            .for_each(|name| self.stamp(name, 0..self.table(name).rows));
    }

    pub(super) fn identified(&mut self, name: &'static str, mirror: &Mirror) -> Mirror {
        let mut mirror = mirror.clone();
        self.identity_column(name).iter().for_each(|&column| {
            let mut next = self.next_identity(name);
            let mut last = 0;
            mirror
                .strip_mut(column, 0)
                .chunks_exact_mut(TICK_WORDS)
                .for_each(|words| {
                    let identity = match Ticks::decode(words) {
                        0 => next,
                        supplied => supplied,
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
        let cells = table.strip(column, 0);
        let words = self
            .device
            .read_range(&table.buffer, cells.start, cells.len())?;
        Ok(decode(&words))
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
