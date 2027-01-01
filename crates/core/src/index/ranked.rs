use super::{ColumnMarker, Domain, IndexId, IndexStore, OrderPlace, SortColumns, TableStore};
use crate::{
    model::query::{Order, Ranking},
    system,
    table::ColumnId,
};
use bad_econ_compute::{
    Device,
    storage::tiles::Words,
    system::{AsBufferArg, Config, Members, RankOrder, Tiling, dispatch},
};
use cubecl::prelude::*;
use std::marker::PhantomData;

pub struct Lowest<C, Gate, const K: usize>(PhantomData<(C, Gate)>);
pub struct Highest<C, Gate, const K: usize>(PhantomData<(C, Gate)>);
pub struct Unfiltered;
pub struct Nonzero<F>(PhantomData<F>);

pub trait Eligibility<T> {
    const COLUMN: Option<ColumnId>;
}

impl<T> Eligibility<T> for Unfiltered {
    const COLUMN: Option<ColumnId> = None;
}

trait Flag {}
impl Flag for bool {}
impl Flag for u32 {}

impl<T, F: ColumnMarker<Table = T>> Eligibility<T> for Nonzero<F>
where
    F::Value: Flag,
{
    const COLUMN: Option<ColumnId> = Some(F::ID);
}

pub trait RankedColumns: SortColumns {
    const LIMIT: u32;
    const ORDER: Order;

    fn prefix_size(count: usize) -> usize {
        assert!((1..=Self::LIMIT as usize).contains(&count));
        count
    }
}

macro_rules! ranked {
    ($order:ident, $direction:ident) => {
        impl<C: ColumnMarker<Value = u32>, G: Eligibility<C::Table> + 'static, const K: usize>
            RankedColumns for $order<C, G, K>
        {
            const LIMIT: u32 = K as u32;
            const ORDER: Order = Order::$direction;
        }

        impl<C: ColumnMarker<Value = u32>, G: Eligibility<C::Table> + 'static, const K: usize>
            SortColumns for $order<C, G, K>
        {
            type Table = C::Table;

            fn order() -> IndexId {
                assert!((1..=8).contains(&K));
                IndexId {
                    column: C::ID,
                    domain: Domain::Ranked {
                        order: RankOrder::$order,
                        limit: K as u32,
                        gate: G::COLUMN,
                    },
                }
            }
        }
    };
}

ranked!(Lowest, Ascending);
ranked!(Highest, Descending);

const FANOUT: usize = 32;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum Layer {
    Rows,
    Children,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum Pass {
    Build,
    Repair,
}

#[derive(CubeType, CubeLaunch)]
struct Tournament {
    source: Words,
    tree: Words,
    keys: u32,
    gate: u32,
    start: u32,
    end: u32,
    items: u32,
    nodes: u32,
    #[cube(comptime)]
    limit: u32,
    #[cube(comptime)]
    order: RankOrder,
    #[cube(comptime)]
    layer: Layer,
    #[cube(comptime)]
    pass: Pass,
}

#[cube]
impl Tournament {
    fn admitted(&self, row: u32) -> bool {
        let mut eligible = true;
        if self.gate != u32::MAX {
            eligible = self.source.get(self.gate + row) != 0;
        }
        eligible
    }

    fn improves(&self, key: u32, row: u32, previous: u32, other: u32) -> bool {
        let better = match comptime!(self.order) {
            RankOrder::Lowest => key < previous,
            RankOrder::Highest => key > previous,
        };
        other == u32::MAX || better || (key == previous && row < other)
    }

    fn changed(&self, node: u32, at: u32) -> bool {
        let k = comptime!(self.limit);
        let mut dirty = false;
        match comptime!(self.layer) {
            Layer::Rows => {
                for slot in 0u32..k {
                    let row = self.tree.get(at + slot);
                    if row != u32::MAX {
                        dirty |= !self.admitted(row)
                            || self.source.get(self.keys + row) != self.tree.get(at + k + slot);
                    }
                }
                let last = self.tree.get(at + k - 1);
                let worst = self.tree.get(at + 2 * k - 1);
                let mut row = node;
                while row < self.items && !dirty {
                    let key = self.source.get(self.keys + row);
                    if self.admitted(row) && self.improves(key, row, worst, last) {
                        let mut known = false;
                        for slot in 0u32..k {
                            known |= self.tree.get(at + slot) == row;
                        }
                        dirty = !known;
                    }
                    row += self.nodes;
                }
            }
            Layer::Children => {
                let mut child = node;
                while child < self.items && !dirty {
                    dirty = self.tree.get(self.start + child * (2 * k + 1) + 2 * k) != 0;
                    child += self.nodes;
                }
            }
        }
        dirty
    }

    fn refresh(&mut self, node: u32, at: u32) {
        let k = comptime!(self.limit);
        let mut ranking = match comptime!(self.order) {
            RankOrder::Lowest => {
                Ranking::new(comptime!(self.limit as usize), comptime!(Order::Ascending))
            }
            RankOrder::Highest => {
                Ranking::new(comptime!(self.limit as usize), comptime!(Order::Descending))
            }
        };
        let mut next = node;
        while next < self.items {
            match comptime!(self.layer) {
                Layer::Rows => {
                    if self.admitted(next) {
                        ranking.insert(next, self.source.get(self.keys + next));
                    }
                }
                Layer::Children => {
                    let base = self.start + next * (2 * k + 1);
                    for slot in 0u32..k {
                        let row = self.tree.get(base + slot);
                        if row != u32::MAX {
                            ranking.insert(row, self.tree.get(base + k + slot));
                        }
                    }
                }
            }
            next += self.nodes;
        }
        let mut changed = comptime!(self.pass == Pass::Build).runtime();
        let mut count = 0u32;
        for slot in 0u32..k {
            let choice = ranking.entry(slot);
            if comptime!(self.pass == Pass::Repair) {
                changed |= choice.index != self.tree.get(at + slot)
                    || choice.key != self.tree.get(at + k + slot);
            }
            self.tree.set(at + slot, choice.index);
            self.tree.set(at + k + slot, choice.key);
            count += u32::cast_from(choice.index != u32::MAX);
        }
        self.tree.set(at + 2 * k, u32::cast_from(changed));
        if self.nodes == 1 {
            self.tree.set(0u32, count);
        }
    }
}

#[system(threads)]
fn rank_blocks(input: Config<Tournament>, members: Members) {
    let mut stage = input.value;
    let node = members.item;
    if node < stage.nodes {
        let at = stage.end + node * comptime!(2 * stage.limit + 1);
        let dirty = match comptime!(stage.pass) {
            Pass::Build => true.runtime(),
            Pass::Repair => stage.changed(node, at),
        };
        if dirty {
            stage.refresh(node, at);
        } else {
            stage.tree.set(at + comptime!(2 * stage.limit), 0u32);
        }
    }
}

pub(super) struct Selection {
    pub column: ColumnId,
    pub order: RankOrder,
    pub limit: u32,
    pub gate: Option<ColumnId>,
}

impl Selection {
    pub fn build(
        &self,
        device: &Device,
        table: &TableStore,
        previous: Option<IndexStore>,
    ) -> IndexStore {
        let levels = std::iter::successors(Some(table.rows.max(1).div_ceil(FANOUT)), |&n| {
            (n > 1).then(|| n.div_ceil(FANOUT))
        })
        .collect::<Vec<_>>();
        let stride = 2 * self.limit as usize + 1;
        let size = 1 + stride * levels.iter().sum::<usize>();
        let (tree, pass) =
            match previous.filter(|old| old.retained == super::Retained::Ranked(table.rows)) {
                Some(old) => (old.order, Pass::Repair),
                None => (device.empty(size), Pass::Build),
            };
        let mut start = 0;
        let mut end = 1;
        let mut items = table.rows;
        for nodes in levels {
            dispatch(
                device,
                rank_blocks,
                Tiling::items(nodes),
                TournamentLaunch {
                    source: table.buffer.buffer_arg(),
                    tree: tree.buffer_arg(),
                    keys: table.strip(self.column, 0).start as u32,
                    gate: self
                        .gate
                        .map_or(u32::MAX, |column| table.strip(column, 0).start as u32),
                    start: start as u32,
                    end: end as u32,
                    items: items as u32,
                    nodes: nodes as u32,
                    limit: self.limit,
                    order: self.order,
                    layer: match start {
                        0 => Layer::Rows,
                        _ => Layer::Children,
                    },
                    pass,
                },
            );
            items = nodes;
            start = end;
            end += stride * nodes;
        }
        IndexStore {
            order: tree,
            ranges: device.blank(),
            retained: super::Retained::Ranked(table.rows),
            place: OrderPlace {
                first: start as u32,
                total: 0,
            },
            domain: 1,
        }
    }
}
