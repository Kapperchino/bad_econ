use super::*;
use crate::{
    fault::{ArithmeticOverflow, FaultId, Faults},
    gift::add_limbs,
};

pub(super) const TOTALS: &str = "changes/totals";

#[derive(CubeType)]
pub struct RunningSum {
    pub words: ComptimeOption<Words>,
}

impl SystemParam for RunningSum {
    fn resources() -> Vec<ResourceTouch> {
        vec![ResourceTouch {
            bindings: 1,
            ..ResourceTouch::standing(TOTALS, Sharing::Commute)
        }]
    }

    fn stand_ins() -> StandIns {
        StandIns::Known(Vec::new())
    }

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        RunningSumExpand {
            words: match unit.arguments.find::<Words>(TOTALS) {
                Some(words) => ComptimeOptionExpand::Some(words.clone()),
                None => ComptimeOptionExpand::None,
            },
        }
    }
}

#[cube]
impl RunningSum {
    pub fn count(words: &Words, row: u32) -> u32 {
        words.get(row)
    }

    pub fn total(words: &Words, row: u32, faults: &mut Faults) -> u64 {
        let at = row * 3;
        faults.raise(
            comptime!(FaultId::of::<ArithmeticOverflow>()),
            words.get(at + 2) != 0,
        );
        u64::cast_from(words.get(at)) | (u64::cast_from(words.get(at + 1)) << 32)
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct Contributions {
    cache: AtomicWords,
    first: u32,
    predicate: u32,
    previous: u32,
    owner: u32,
    #[cube(comptime)]
    width: u32,
}

#[derive(CubeType)]
pub(super) struct GroupChanges {
    pub previous: u32,
    pub removed: bool,
    pub changed: bool,
}

#[cube]
impl Contributions {
    fn value(&self, table: &Words, row: u32) -> u64 {
        let mut amount = 0u64;
        if self.predicate == u32::MAX || table.get(self.predicate + row) != 0 {
            amount = match comptime!(self.width) {
                0 => 1u64,
                1 => u64::cast_from(table.get(self.first + row)),
                _ => table.wide(self.first + 2 * row),
            };
        }
        amount
    }

    fn remember(&self, row: u32, owner: u32, amount: u64) {
        let at = self.previous + row * comptime!(self.width + 1);
        let group = select(amount == 0, u32::MAX, owner);
        self.cache[at as usize].store(group);
        if comptime!(self.width > 0) {
            self.cache[(at + 1) as usize].store(u32::cast_from(amount));
        }
        if comptime!(self.width == 2) {
            self.cache[(at + 2) as usize].store(u32::cast_from(amount >> 32));
        }
    }

    fn remembered(&self, at: u32, owner: u32) -> u64 {
        match comptime!(self.width) {
            0 => select(owner == u32::MAX, 0u64, 1u64),
            1 => u64::cast_from(self.cache[(at + 1) as usize].load()),
            _ => {
                u64::cast_from(self.cache[(at + 1) as usize].load())
                    | (u64::cast_from(self.cache[(at + 2) as usize].load()) << 32)
            }
        }
    }

    fn apply(&self, owner: u32, before: u64, after: u64) {
        if comptime!(self.width == 0) {
            self.cache[owner as usize].fetch_add(u32::cast_from(after) - u32::cast_from(before));
        } else {
            let difference = after - before;
            add_limbs(
                &self.cache,
                owner * 3,
                u32::cast_from(difference),
                u32::cast_from(difference >> 32),
                select(after < before, u32::MAX, 0u32),
            );
        }
    }

    pub(super) fn update(&self, table: &Words, row: u32, owner: u32, owners: u32) -> GroupChanges {
        let at = self.previous + row * comptime!(self.width + 1);
        let prior = self.cache[at as usize].load();
        let old = self.remembered(at, prior);
        let amount = self.value(table, row);
        let removed = owner != prior && prior < owners && old != 0;
        if removed {
            self.apply(prior, old, 0u64);
        }
        let before = select(prior == owner, old, 0u64);
        let changed = owner < owners && amount != before;
        if changed {
            self.apply(owner, before, amount);
        }
        if amount != old || (amount != 0 && owner != prior) {
            self.remember(row, owner, amount);
        }
        GroupChanges {
            previous: prior,
            removed,
            changed,
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct Opening {
    contributions: Contributions,
    source: Words,
    output: Words,
    start: u32,
    rows: u32,
    owners: u32,
}

#[system(threads)]
fn remember_totals(input: Config<Opening>, members: Members) {
    let data = input.value;
    let row = members.item;
    if row < data.rows {
        let amount = data.contributions.value(&data.source, row);
        let owner = data.source.get(data.contributions.owner + row);
        data.contributions.remember(row, owner, amount);
    }
    if row < data.owners {
        if comptime!(data.contributions.width == 0) {
            data.contributions.cache[row as usize].store(data.output.get(data.start + row));
        } else {
            let total = data.output.wide(data.start + row * 2);
            data.contributions.cache[(row * 3) as usize].store(u32::cast_from(total));
            data.contributions.cache[(row * 3 + 1) as usize].store(u32::cast_from(total >> 32));
            data.contributions.cache[(row * 3 + 2) as usize].store(0u32);
        }
    }
}

#[derive(Clone)]
pub(super) struct Sum {
    pub owner: ColumnId,
    pub value: Option<ColumnId>,
    pub predicate: Option<ColumnId>,
    pub output: ColumnId,
}

impl Sum {
    fn width(&self, world: &World) -> u32 {
        self.value.map_or(0, |value| {
            world.table(self.owner.table).layout.span(value).words
        })
    }

    fn totals(&self, world: &World) -> usize {
        let groups = world.table(self.output.table).rows;
        match self.value {
            None => groups,
            Some(_) => groups * 3,
        }
    }

    fn words(&self, world: &World) -> usize {
        let rows = world.table(self.owner.table).rows;
        self.totals(world) + rows * (1 + self.width(world) as usize)
    }

    pub fn worthwhile(&self, world: &World) -> bool {
        let owners = world.table(self.output.table);
        let source = world.table(self.owner.table);
        owners.rows > 0
            && self.value.is_none_or(|value| {
                source
                    .schema
                    .column(value)
                    .is_some_and(|field| field.measure != crate::table::Measure::Reading)
            })
            && source
                .schema
                .column(self.owner)
                .and_then(|field| field.link)
                .is_some_and(|link| link.bias == 0 && link.target == self.output.table)
            && [
                self.value,
                Some(self.owner),
                self.predicate,
                Some(self.output),
            ]
            .into_iter()
            .flatten()
            .all(|column| world.tables.partition(column).is_none())
            && source.rows / owners.rows >= world.device.workgroup() as usize
            && owners.layout.span(self.output).words == 1 + u32::from(self.value.is_some())
            && self.width(world) <= 2
            && self.words(world) <= u32::MAX as usize
    }

    fn log(&self, filter: &FilterTouch, world: &World) -> std::sync::Arc<Log> {
        let id = Journal {
            column: self.owner,
            watcher: filter.name,
        };
        world.table(self.owner.table).derived.journal(id, world)
    }

    pub fn reset(&self, filter: &FilterTouch, world: &World) {
        *self.log(filter, world).totals.lock().expect("sum cache") = None;
    }

    pub fn observe(&self, filter: &FilterTouch, world: &World) {
        if self.worthwhile(world) {
            self.log(filter, world)
                .totals
                .lock()
                .expect("sum cache")
                .get_or_insert_with(|| {
                    let source = world.table(self.owner.table);
                    let owners = world.table(self.output.table);
                    let cache = world.device.empty(self.words(world));
                    dispatch(
                        &world.device,
                        remember_totals,
                        Tiling::whole(source.rows, world.device.workgroup()),
                        OpeningLaunch {
                            contributions: self.contributions(world, &cache),
                            source: source.buffer.buffer_arg(),
                            output: owners.buffer.buffer_arg(),
                            start: owners.strip(self.output, 0).start as u32,
                            rows: source.rows as u32,
                            owners: owners.rows as u32,
                        },
                    );
                    cache
                });
        }
    }

    pub fn contributions(&self, world: &World, cache: &Buffer) -> ContributionsLaunch {
        let table = world.table(self.owner.table);
        ContributionsLaunch {
            cache: cache.buffer_arg(),
            first: self
                .value
                .map_or(0, |value| table.strip(value, 0).start as u32),
            owner: table.strip(self.owner, 0).start as u32,
            predicate: self
                .predicate
                .map_or(u32::MAX, |flag| table.strip(flag, 0).start as u32),
            previous: self.totals(world) as u32,
            width: self.width(world),
        }
    }

    pub fn bind(
        &self,
        filter: &FilterTouch,
        world: &World,
        configs: &mut Vec<BoundArgument>,
    ) -> Option<Buffer> {
        let cache = self
            .log(filter, world)
            .totals
            .lock()
            .expect("sum cache")
            .clone()?;
        configs.push(BoundArgument::new::<Words>(TOTALS, cache.buffer_arg()));
        Some(cache)
    }
}
