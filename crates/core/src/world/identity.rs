use super::World;
use crate::{
    system,
    table::{Column, ColumnId, Identity, Mirror, TableName},
};
use anyhow::{Context, Result};
use bad_econ_compute::{
    parallel::search::{SortedProbe, SortedProbeExpand, partition_point},
    storage::{
        layout::TICK_WORDS,
        tiles::Words,
        words::{Ticks, equal, lt, plus, ticks},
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

#[derive(CubeType)]
struct Earlier {
    words: Words,
    column: u32,
    target: Ticks,
}

#[cube]
impl Earlier {
    fn at(&self, row: u32) -> Ticks {
        self.words
            .amount(self.column + row * comptime!(TICK_WORDS as u32))
    }
}

#[cube]
impl SortedProbe for Earlier {
    fn precedes(&self, row: u32) -> bool {
        lt(self.at(row), self.target)
    }
}

#[derive(CubeType, CubeLaunch)]
struct LookupInput {
    words: Words,
    column: u32,
    rows: u32,
    requested: Words,
    results: Words,
}

#[system(threads)]
fn locate_identities(input: Config<LookupInput>, members: Members) {
    let mut input = input.value;
    let at = members.item;
    if at < input.results.len() {
        let target = input.requested.amount(at * comptime!(TICK_WORDS as u32));
        let probe = Earlier {
            words: input.words.clone(),
            column: input.column,
            target,
        };
        let row = partition_point::<Earlier>(&probe, 0u32, input.rows);
        let mut result = u32::MAX.runtime();
        if row < input.rows && equal(probe.at(min(row, input.rows - 1)), target) {
            result = row;
        }
        input.results.set(at, result);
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

    pub fn find_many<T: TableName>(&self, ids: &[u64]) -> Result<Vec<Option<usize>>> {
        let column = self
            .identity_column(T::NAME)
            .with_context(|| format!("{} has no #[identity] column", T::NAME))?;
        let table = self.table(T::NAME);
        match (ids.len(), table.rows) {
            (0, _) | (_, 0) => Ok(vec![None; ids.len()]),
            (count, rows) => {
                let words = ids
                    .iter()
                    .flat_map(|&id| [id as u32, (id >> 32) as u32])
                    .collect::<Vec<_>>();
                let requested = self.device.tensor(&words);
                let results = self.device.empty(count);
                dispatch(
                    &self.device,
                    locate_identities,
                    Tiling::items(count),
                    LookupInputLaunch {
                        words: table.buffer.buffer_arg(),
                        column: table.strip(column, 0).start as u32,
                        rows: rows as u32,
                        requested: requested.buffer_arg(),
                        results: results.buffer_arg(),
                    },
                );
                Ok(self
                    .device
                    .read(&results)?
                    .into_iter()
                    .map(|row| (row != u32::MAX).then_some(row as usize))
                    .collect())
            }
        }
    }

    pub fn find<T: TableName>(&self, identity: u64) -> Result<Option<usize>> {
        Ok(self.find_many::<T>(&[identity])?.pop().flatten())
    }
}
