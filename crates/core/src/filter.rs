mod changes;
use crate::{
    pipeline::{CompiledPipeline, Pipeline},
    stream::{Counts, Emitting, FieldSpan, Record, RecordLoad, StreamStore, Words},
    system::{FilterTouch, Reach, Sharing, System},
    table::{Column, ColumnId, ColumnLoad, Ref, TableName},
    world::{StreamSet, World},
};
use bad_econ_compute::kernel::prelude::*;
use bad_econ_compute::system::{AsBufferArg, BoundArgument, Standings, SystemSpec, Tiling, Unit};
pub use changes::{Changes, Dependency, Notify, RunningSum};
pub(crate) use changes::{Log, Observers};
use std::{any::TypeId, sync::Arc};

#[derive(KernelType)]
pub struct Active<T: TableName> {
    pub row: Ref<T>,
}

#[device_fn]
impl<T: TableName> Active<T> {
    pub fn new(row: u32) -> Active<T> {
        Active::<T> {
            row: Ref::<T>::new(row),
        }
    }
}

#[device_fn]
impl<T: TableName> RecordLoad for Active<T> {
    fn load(words: &Words, _capacity: u32, row: u32) -> Active<T> {
        Active::<T> {
            row: Ref::<T>::load(words, row),
        }
    }

    fn store(words: &mut Words, _capacity: u32, row: u32, value: Active<T>) {
        Ref::<T>::store(words, row, value.row);
    }
}

impl<T: TableName> Record for Active<T> {
    const NAME: &'static str = T::NAME;
    const WORDS: usize = 1;
    type Host = u32;

    fn fields() -> Vec<FieldSpan> {
        vec![FieldSpan { start: 0, words: 1 }]
    }

    fn decode(words: &[u32], _capacity: usize, row: usize) -> u32 {
        Ref::<T>::decode(&words[row..])
    }

    fn encode(hosts: &[u32], capacity: usize) -> Vec<u32> {
        let mut words = hosts.to_vec();
        words.resize(capacity, 0);
        words
    }
}

pub fn rule_input(input: &crate::system::StandIn) -> bool {
    input.supplied()
        || input.is::<crate::table::TableInput>()
        || input.is::<Words>()
        || input.is::<crate::fault::Faults>()
        || input.is::<crate::index::IndexInput>()
}

pub enum FilterPlan {
    Changed(Changes),
    Cached(fn() -> CompiledPipeline),
    Counted {
        rule: &'static str,
        work: usize,
        column: ColumnId,
        build: fn() -> CompiledPipeline,
    },
    Prepared(fn() -> CompiledPipeline),
}

impl FilterPlan {
    pub(crate) fn of(filter: &FilterTouch) -> &Self {
        filter
            .plan
            .downcast_ref::<Self>()
            .unwrap_or_else(|| panic!("{} carries no plan", filter.name))
    }
}

pub fn split<T: TableName, S: Emitting + Default>(
    mut system: SystemSpec,
    standings: &Standings,
    extras: &[TypeId],
) -> SystemSpec {
    let supported = system.tracing.row_ops().is_some()
        && extras
            .iter()
            .all(|ty| *ty == TypeId::of::<crate::fault::FaultWords>());
    system.filter = supported
        .then(|| S::default().spec_under(standings))
        .filter(|first| independent::<T>(&system, first) && Selection::worthwhile(&system, first))
        .map(|first| FilterTouch {
            name: std::any::type_name::<S>(),
            table: T::NAME,
            reads: first.observed(),
            plan: Arc::new(FilterPlan::Prepared(|| {
                Pipeline::<S::Record>::from(S::default()).finish()
            })),
        });
    system
}

fn independent<T: TableName>(system: &SystemSpec, first: &SystemSpec) -> bool {
    let observed = system.observed();
    let local = first.writes.iter().all(|write| {
        write.column.table == T::NAME
            && write.reach == Reach::Own
            && !system.past.contains(&write.column)
            && !observed
                .iter()
                .chain(&system.writes)
                .any(|other| other.column == write.column && other.reach == Reach::Any)
    });
    let stable = first.reads.iter().all(|read| {
        system.writes.iter().all(|write| {
            write.column != read.column || read.reach.widened(write.reach) == Reach::Own
        })
    });
    let isolated = first.configs.is_empty()
        && first
            .resources
            .iter()
            .all(|resource| *resource == crate::fault::FaultWords::touched(Sharing::Commute))
        && first.indexes.is_empty()
        && first.surveys.is_empty()
        && first.tallies.is_empty()
        && first.gifts.is_empty()
        && first.looks.is_empty()
        && first.past.is_empty();
    local && stable && isolated && !first.writes.is_empty()
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Selection {
    Direct,
    Packed,
}

impl Selection {
    pub fn of(unit: &Unit<'_>) -> Self {
        match &unit.spec.filter {
            Some(filter) if unit.arguments.holds(filter.name) => Self::Packed,
            _ => Self::Direct,
        }
    }

    fn worthwhile(system: &SystemSpec, guard: &SystemSpec) -> bool {
        const MIN_OPS: usize = 1_024;
        let minimum_ratio = match guard.writes.is_empty() {
            true => 4,
            false => 2,
        };
        let independent = system.tallies.is_empty()
            && system.emits.is_empty()
            && system.gifts.is_empty()
            && system.surveys.is_empty()
            && system.looks.is_empty();
        matches!((system.tracing.row_ops(), guard.tracing.row_ops()),
            (Some(work), Some(check)) if independent && work >= MIN_OPS && work / minimum_ratio >= check)
    }

    fn for_system(system: &SystemSpec, guard: &SystemSpec, table: &str) -> Self {
        let local = guard
            .reads
            .iter()
            .filter(|touch| touch.column.table == table)
            .count();
        let consumed = guard.reads.iter().any(|read| {
            read.column.table == table
                && system
                    .writes
                    .iter()
                    .any(|write| write.column == read.column)
        });
        let pure = guard.writes.is_empty()
            && guard.faults.is_empty()
            && guard.configs.is_empty()
            && guard.resources.is_empty()
            && guard.surveys.is_empty()
            && guard.tallies.is_empty()
            && guard.indexes.is_empty();
        let cached = guard
            .reads
            .iter()
            .any(|read| read.column.table == table && read.column.name.starts_with("__shared_"));
        match pure && (local >= 2 || consumed || cached) && Self::worthwhile(system, guard) {
            true => Self::Packed,
            false => Self::Direct,
        }
    }
}

pub trait Filter: System + Default {
    type Table: TableName;

    fn plan() -> CompiledPipeline {
        Pipeline::<Active<Self::Table>>::from(Self::default()).finish()
    }

    fn automatic(mut system: SystemSpec) -> SystemSpec {
        let guard = Self::default().spec();
        if Selection::for_system(&system, &guard, Self::Table::NAME) == Selection::Packed {
            let mut filter = Self::named(std::any::type_name::<Self>(), &guard);
            if let [read] = filter.reads.as_slice()
                && read.column.table == filter.table
                && read.reach == Reach::Own
            {
                filter.plan = Arc::new(FilterPlan::Counted {
                    rule: system.name,
                    work: system.tracing.row_ops().unwrap_or_default(),
                    column: read.column,
                    build: Self::plan,
                });
            }
            system.filter = Some(filter);
        }
        system
    }

    fn touch() -> FilterTouch {
        let spec = Self::default().spec();
        Self::named(spec.name, &spec)
    }

    fn named(name: &'static str, spec: &SystemSpec) -> FilterTouch {
        FilterTouch {
            name,
            table: Self::Table::NAME,
            reads: spec.observed(),
            plan: Arc::new(FilterPlan::Cached(Self::plan)),
        }
    }
}

pub(crate) const DERIVED_ROWS: &str = "changes/derived";

#[derive(KernelType, KernelArgs, Clone)]
#[expand(derive(Clone))]
pub struct ActiveInput {
    rows: Words,
    counts: Words,
    count_word: u32,
    population: u32,
    dense_at: u32,
}

#[device_fn]
impl ActiveInput {
    fn dense(&self, count: u32) -> bool {
        self.population > 0 && count >= self.dense_at
    }

    pub fn count(&self) -> u32 {
        let count = self.counts.get(self.count_word);
        select(self.dense(count), self.population, count)
    }

    pub fn row(&self, item: u32) -> u32 {
        let mut start = 0u32;
        if self.population > 0 {
            start = self.counts.get(4u32);
        }
        if self.dense(self.counts.get(self.count_word)) {
            item
        } else if start != 0 {
            start - 1 + item
        } else {
            self.rows.get(item)
        }
    }
}

#[device_fn]
fn restore<R: Record>(rows: &Words, slot: u32) -> R {
    R::load(rows, rows.len() / comptime!(R::WORDS as u32), slot)
}

pub fn saved<R: Record>(unit: &Unit<'_>) -> ComptimeOptionExpand<R> {
    let active = unit
        .spec
        .filter
        .as_ref()
        .and_then(|filter| unit.arguments.find::<ActiveInput>(filter.name));
    match active {
        Some(input) => Option::Some(restore::expand::<R>(
            unit.scope,
            &input.rows,
            unit.place().thread,
        )),
        None => Option::None,
    }
}

pub struct ActiveSet {
    streams: StreamSet,
    output: usize,
    pub(crate) reads: Vec<ColumnId>,
}

impl ActiveSet {
    pub(crate) fn build(filter: &FilterTouch, world: &World, plan: CompiledPipeline) -> Self {
        let plan = match FilterPlan::of(filter) {
            FilterPlan::Counted {
                rule, work, column, ..
            } => plan.by_count(world, *column, rule, *work),
            _ => plan,
        };
        Self {
            output: plan.output().0,
            streams: plan
                .run(world)
                .unwrap_or_else(|error| panic!("{} could not run: {error:#}", filter.name)),
            reads: filter.reads.iter().map(|touch| touch.column).collect(),
        }
    }

    fn store(&self) -> &StreamStore {
        &self.streams.stores[self.output]
    }

    fn counts(&self) -> &Counts {
        &self.streams.counts
    }

    pub(crate) fn tiling(&self, width: u32) -> Tiling {
        let store = self.store();
        Tiling::whole(store.capacity, width)
            .indirect(&self.counts().words, Counts::dispatch_word(store.slot))
    }

    pub(crate) fn tiled(&self, device: &bad_econ_compute::Device, lanes: u32) -> Tiling {
        crate::operator::tiled_rows(device, self.counts(), self.store(), lanes)
    }

    pub(crate) fn argument(&self, filter: &FilterTouch) -> BoundArgument {
        BoundArgument::new::<ActiveInput>(
            filter.name,
            ActiveInputLaunch {
                rows: self.store().records().buffer_arg(),
                counts: self.counts().words.buffer_arg(),
                count_word: Counts::count_word(self.store().slot) as u32,
                population: 0,
                dense_at: 0,
            },
        )
    }
}
