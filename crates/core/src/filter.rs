use crate::{
    pipeline::{CompiledPipeline, Pipeline},
    stream::{Counts, FieldSpan, Record, RecordLoad, StreamStore, Words},
    system::{FilterTouch, System},
    table::{Column, ColumnId, ColumnLoad, Ref, TableName},
    world::{StreamSet, World},
};
use bad_econ_compute::system::{AsBufferArg, BoundArgument};
use cubecl::prelude::*;
use std::sync::Arc;

#[derive(CubeType)]
pub struct Active<T: TableName> {
    pub row: Ref<T>,
}

#[cube]
impl<T: TableName> Active<T> {
    pub fn new(row: u32) -> Active<T> {
        Active::<T> {
            row: Ref::<T>::new(row),
        }
    }
}

#[cube]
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

pub type FilterPlan = fn() -> CompiledPipeline;

pub trait Filter: System + Default {
    type Table: TableName;

    fn plan() -> CompiledPipeline {
        Pipeline::<Active<Self::Table>>::from(Self::default()).finish()
    }

    fn touch() -> FilterTouch {
        let spec = Self::default().spec();
        FilterTouch {
            name: spec.name,
            table: <Self::Table as TableName>::NAME,
            reads: spec.observed(),
            plan: Arc::new(Self::plan as FilterPlan),
        }
    }
}

#[derive(CubeType, CubeLaunch, Clone)]
#[expand(derive(Clone))]
pub struct ActiveInput {
    rows: Words,
    counts: Words,
    count_word: u32,
}

#[cube]
impl ActiveInput {
    pub fn count(&self) -> u32 {
        self.counts.get(self.count_word)
    }

    pub fn row(&self, item: u32) -> u32 {
        self.rows.get(item)
    }
}

pub struct ActiveSet {
    streams: StreamSet,
    output: usize,
    pub(crate) reads: Vec<ColumnId>,
}

impl ActiveSet {
    pub(crate) fn build(filter: &FilterTouch, world: &World) -> Self {
        let plan = filter
            .plan
            .downcast_ref::<FilterPlan>()
            .unwrap_or_else(|| panic!("{} carries no plan", filter.name))();
        Self {
            output: plan.output().0,
            streams: plan
                .run(world)
                .unwrap_or_else(|error| panic!("{} could not run: {error:#}", filter.name)),
            reads: filter.reads.iter().map(|touch| touch.column).collect(),
        }
    }

    pub(crate) fn store(&self) -> &StreamStore {
        &self.streams.stores[self.output]
    }

    pub(crate) fn counts(&self) -> &Counts {
        &self.streams.counts
    }

    pub(crate) fn argument(&self, filter: &FilterTouch) -> BoundArgument {
        BoundArgument::new::<ActiveInput>(
            filter.name,
            ActiveInputLaunch {
                rows: self.store().records().buffer_arg(),
                counts: self.counts().words.buffer_arg(),
                count_word: Counts::count_word(self.store().slot) as u32,
            },
        )
    }
}
