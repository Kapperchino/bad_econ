use super::{Growth, Store, TableStore, World, launch::StreamSet};
use crate::{
    fault::{DanglingReference, FaultId, Faults, FaultsLaunch},
    operator::RowCopy,
    pipeline::{CompiledPipeline, Instantiate, Pipeline, instantiate},
    stream::{Counts, FieldSpan, Record, RecordLoad, Words},
    system,
    system::{StreamBinding, StreamBindings, System},
    table::{Column, ColumnLoad, ColumnSpan, Link, LinkSchema, Ref, Removal, TableName, cell_word},
};
use anyhow::Result;
use bad_econ_compute::{
    parallel::{ScanHierarchy, columns::Places, scan},
    system::{AsBufferArg, Config, Members, Tiling, dispatch},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use std::collections::{BTreeMap, BTreeSet};

#[derive(CubeType)]
pub struct Despawn<T: TableName> {
    pub row: Ref<T>,
    pub heir: Link<T>,
}

#[cube]
impl<T: TableName> Despawn<T> {
    pub fn new(row: Ref<T>) -> Despawn<T> {
        Despawn::<T> {
            row,
            heir: Link::<T>::none(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DespawnHost {
    pub row: u32,
    pub heir: Option<u32>,
}

#[cube]
impl<T: TableName> RecordLoad for Despawn<T> {
    fn load(words: &Words, capacity: u32, row: u32) -> Despawn<T> {
        Despawn::<T> {
            row: Ref::<T>::load(words, row),
            heir: Link::<T>::load(words, capacity + row),
        }
    }

    fn store(words: &mut Words, capacity: u32, row: u32, value: Despawn<T>) {
        Ref::<T>::store(words, row, value.row);
        Link::<T>::store(words, capacity + row, value.heir);
    }
}

impl<T: TableName> Record for Despawn<T> {
    const NAME: &'static str = T::NAME;
    const WORDS: usize = 2;
    type Host = DespawnHost;

    fn fields() -> Vec<FieldSpan> {
        [0, 1].map(|start| FieldSpan { start, words: 1 }).to_vec()
    }

    fn decode(words: &[u32], capacity: usize, row: usize) -> DespawnHost {
        DespawnHost {
            row: words[row],
            heir: Link::<T>::decode(&words[capacity + row..]),
        }
    }

    fn encode(hosts: &[DespawnHost], capacity: usize) -> Vec<u32> {
        let mut words = hosts.iter().map(|host| host.row).collect::<Vec<_>>();
        words.resize(capacity, 0);
        hosts
            .iter()
            .for_each(|host| Link::<T>::encode(host.heir, &mut words));
        words.resize(2 * capacity, 0);
        words
    }
}

pub(super) enum Change {
    Remove,
    Found(Instantiate),
}

pub struct LifecycleStage {
    table: &'static str,
    plan: CompiledPipeline,
    faults: Vec<FaultId>,
    change: Change,
}

impl LifecycleStage {
    pub(super) fn removal<T: TableName>(pipeline: Pipeline<Despawn<T>>) -> Self {
        Self {
            table: T::NAME,
            faults: pipeline.access().faults,
            plan: pipeline.finish(),
            change: Change::Remove,
        }
    }

    pub(super) fn founding<T: TableName, R: Record, S: System>(
        pipeline: Pipeline<R>,
        system: S,
    ) -> Self {
        Self {
            table: T::NAME,
            faults: [pipeline.access().faults, system.spec().faults].concat(),
            plan: pipeline.finish(),
            change: Change::Found(instantiate(system)),
        }
    }

    pub(super) fn faults(&self) -> impl Iterator<Item = FaultId> {
        self.faults.iter().copied()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum FatePass {
    Mark,
    Survive,
}

#[derive(CubeType, CubeLaunch)]
struct FateInput {
    records: Words,
    counts: Words,
    fates: Words,
    places: Words,
    capacity: u32,
    count_word: u32,
    rows: u32,
    #[cube(comptime)]
    pass: FatePass,
}

#[system(threads)]
fn decide_fates(input: Config<FateInput>, members: Members) {
    let input = input.value;
    let mut fates = input.fates;
    let mut places = input.places;
    let item = members.item;
    match comptime!(input.pass) {
        FatePass::Mark => {
            if item < input.counts.get(input.count_word) {
                let heir = input.records.get(input.capacity + item);
                fates.set(input.records.get(item), heir + 1);
            }
        }
        FatePass::Survive => {
            if item < input.rows {
                places.set(item, u32::cast_from(fates.get(item) == 0));
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct MoveInput {
    source: Words,
    target: Words,
    fates: Words,
    places: Words,
    source_base: u32,
    source_stride: u32,
    target_base: u32,
    target_stride: u32,
    rows: u32,
    #[cube(comptime)]
    span: ColumnSpan,
}

#[system(threads)]
fn move_rows(input: Config<MoveInput>, members: Members) {
    let input = input.value;
    let mut target = input.target;
    let row = members.item;
    if row < input.rows && input.fates.get(row) == 0 {
        let place = input.places.get(row) - 1;
        for key in 0..comptime!(input.span.outer * input.span.inner) {
            let to = cell_word(
                input.span,
                input.target_base,
                input.target_stride,
                place,
                key,
            );
            let from = cell_word(input.span, input.source_base, input.source_stride, row, key);
            #[unroll]
            for word in 0..comptime!(input.span.words) {
                target.set(to + word, input.source.get(from + word));
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct RelinkInput {
    table: Words,
    fates: Words,
    places: Words,
    drops: Words,
    faults: Faults,
    base: u32,
    stride: u32,
    rows: u32,
    #[cube(comptime)]
    span: ColumnSpan,
    #[cube(comptime)]
    link: LinkSchema,
}

#[system(threads)]
fn relink_rows(input: Config<RelinkInput>, members: Members) {
    let mut input = input.value;
    let keys = comptime!(input.span.outer * input.span.inner);
    let item = members.item;
    let row = item % input.rows;
    let key = item / input.rows;
    let at = cell_word(input.span, input.base, input.stride, row, key);
    let bias = comptime!(input.link.bias);
    if key < keys && input.table.get(at) >= bias {
        let linked = input.table.get(at) - bias;
        let fate = input.fates.get(linked);
        let mut next = input.places.get(linked);
        if fate > 0 {
            next = 0;
            match comptime!(input.link.removal) {
                Removal::Clear => {}
                Removal::Heir => {
                    let heir = max(fate, 2) - 2;
                    if fate > 1 && input.fates.get(heir) == 0 {
                        next = input.places.get(heir);
                    }
                }
                Removal::Fault => {
                    input
                        .faults
                        .raise(comptime!(FaultId::of::<DanglingReference>()), true);
                }
                Removal::Drop => {
                    let dropped = max(input.drops.get(row), 1);
                    input.drops.set(row, dropped);
                }
            }
        }
        input.table.set(at, max(next + bias, 1) - 1);
    }
}

type Marks = BTreeMap<&'static str, CubeTensor>;

struct Fates {
    marks: CubeTensor,
    places: CubeTensor,
    survivors: usize,
}

impl World {
    fn row_marks(&self, rows: usize) -> CubeTensor {
        let marks = self.device.empty(rows.max(1));
        self.device.clear(&marks);
        marks
    }

    fn settle_fates(&self, marks: CubeTensor, rows: usize) -> Result<Fates> {
        let words = ScanHierarchy::new(0, rows, self.device.workgroup(), 1).end;
        let places = self.device.empty(words.max(1));
        let records = self.device.empty(1);
        self.decide(
            &records,
            &self.faults,
            &marks,
            &places,
            [0, 0, rows],
            FatePass::Survive,
        );
        scan(&self.device, &places, 0, rows);
        let survivors = match rows {
            0 => 0,
            _ => self.device.read_range(&places, rows - 1, 1)?[0] as usize,
        };
        Ok(Fates {
            marks,
            places,
            survivors,
        })
    }

    fn decide(
        &self,
        records: &CubeTensor,
        counts: &CubeTensor,
        marks: &CubeTensor,
        places: &CubeTensor,
        [capacity, count_word, rows]: [usize; 3],
        pass: FatePass,
    ) {
        dispatch(
            &self.device,
            decide_fates,
            Tiling::items(capacity.max(rows)),
            FateInputLaunch {
                records: records.buffer_arg(),
                counts: counts.buffer_arg(),
                fates: marks.buffer_arg(),
                places: places.buffer_arg(),
                capacity: capacity as u32,
                count_word: count_word as u32,
                rows: rows as u32,
                pass,
            },
        );
    }

    fn move_survivors(&self, source: &TableStore, target: &TableStore, fates: &Fates) {
        source.layout.spans().iter().for_each(|&span| {
            dispatch(&self.device, move_rows, Tiling::items(source.rows), {
                MoveInputLaunch {
                    source: source.buffer.buffer_arg(),
                    target: target.buffer.buffer_arg(),
                    fates: fates.marks.buffer_arg(),
                    places: fates.places.buffer_arg(),
                    source_base: source.base as u32,
                    source_stride: source.stride as u32,
                    target_base: target.base as u32,
                    target_stride: target.stride as u32,
                    rows: source.rows as u32,
                    span,
                }
            });
        });
    }

    fn thinned(&self, name: &str, fates: &Fates) -> Store {
        let store = self.store(self.table(name).storage.owner);
        let next = store.relaid(&self.device, |table| match table.schema.name == name {
            true => table.schema.capacity(fates.survivors),
            false => table.stride,
        });
        let pairs = store.tables().iter().zip(next.tables());
        pairs.for_each(|(source, target)| match source.schema.name == name {
            true => {
                self.move_survivors(source, target, fates);
                let spans = target.layout.spans().into();
                self.clear_rows(target, spans, fates.survivors..target.stride);
            }
            false => RowCopy {
                source,
                target,
                rows: target.stride,
                places: Places::Padded { held: source.rows },
            }
            .run(&self.device),
        });
        next
    }

    fn relink(&self, removed: &'static str, fates: &Fates, marks: &mut Marks) {
        let linked = self
            .tables
            .values()
            .filter(|table| table.rows > 0)
            .flat_map(|table| {
                table
                    .schema
                    .columns
                    .iter()
                    .filter(|column| table.layout.lists(column.id))
                    .filter_map(move |column| column.link.map(|link| (table, column.id, link)))
            })
            .filter(|(.., link)| link.target == removed);
        linked.for_each(|(table, column, link)| {
            let drops = match (link.removal, table.schema.name == removed) {
                (Removal::Drop, false) => marks
                    .entry(table.schema.name)
                    .or_insert_with(|| self.row_marks(table.rows))
                    .clone(),
                _ => self.device.empty(table.rows),
            };
            dispatch(
                &self.device,
                relink_rows,
                Tiling::items(table.rows * table.layout.span(column).keys() as usize),
                RelinkInputLaunch {
                    table: table.buffer.buffer_arg(),
                    fates: fates.marks.buffer_arg(),
                    places: fates.places.buffer_arg(),
                    drops: drops.buffer_arg(),
                    faults: FaultsLaunch::bound(self.faults.buffer_arg(), self.fault_kinds.clone()),
                    base: table.base as u32,
                    stride: table.stride as u32,
                    rows: table.rows as u32,
                    span: table.layout.span(column),
                    link,
                },
            );
            self.wrote(&BTreeSet::from([column]));
        });
    }

    fn remove_marked(&mut self, name: &'static str, marks: &mut Marks) -> Result<()> {
        let rows = self.table(name).rows;
        let marked = marks.remove(name).unwrap_or_else(|| self.row_marks(rows));
        let fates = self.settle_fates(marked, rows)?;
        match fates.survivors == rows {
            true => {}
            false => {
                self.relink(name, &fates, marks);
                let thinned = self.thinned(name, &fates);
                self.replace(thinned);
                let survivors = self.table(name).with_rows(fates.survivors);
                self.adopt([survivors]);
                self.thin_seats(name, &fates)?;
                self.forget_derived();
            }
        }
        Ok(())
    }

    fn thin_seats(&mut self, name: &'static str, fates: &Fates) -> Result<()> {
        let parts = self.table(name).schema.parts.clone();
        parts.into_iter().for_each(|part| {
            assert!(
                part.standing.is_none(),
                "{name} rows cannot be removed while others stand in {}",
                part.name
            );
            let thinned = self.thinned(part.seats, fates);
            self.replace(thinned);
            let seats = self.table(part.seats).with_rows(fates.survivors);
            self.tables.insert(seats);
        });
        self.compact(name)
    }

    fn remove(&mut self, mut marks: Marks) -> Result<()> {
        while let Some(&name) = marks.keys().next() {
            self.remove_marked(name, &mut marks)?;
        }
        Ok(())
    }

    fn mark(&self, stage: &LifecycleStage, streams: &StreamSet, marks: &mut Marks) {
        let rows = self.table(stage.table).rows;
        let marked = marks
            .entry(stage.table)
            .or_insert_with(|| self.row_marks(rows));
        let last = stage.plan.output().0;
        let store = &streams.stores[last];
        self.decide(
            &store.records(),
            &streams.counts.words,
            marked,
            &self.faults,
            [store.capacity, Counts::count_word(last), 0],
            FatePass::Mark,
        );
    }

    fn found(
        &mut self,
        name: &'static str,
        founded: usize,
        founding: &Instantiate,
        streams: &StreamSet,
        stream: usize,
    ) {
        let rows = self.table(name).rows;
        self.grow([Growth::named(name, rows + founded)]);
        self.forget_derived();
        let store = &streams.stores[stream];
        let mut based = streams.clone();
        based.stores[stream].base = rows;
        let instance = founding(
            self,
            StreamBindings {
                input: Some(StreamBinding {
                    record: streams.records[stream],
                    label: store.label.clone(),
                }),
                ..StreamBindings::default()
            },
        );
        self.launch_over(&[instance], &based);
    }

    fn counted(&self, stages: &[LifecycleStage], planned: &[StreamSet]) -> Result<Vec<usize>> {
        match stages.is_empty() {
            true => Ok(Vec::new()),
            false => {
                let log = self.device.empty(stages.len());
                stages
                    .iter()
                    .zip(planned)
                    .enumerate()
                    .for_each(|(at, (stage, streams))| {
                        streams
                            .counts
                            .note(&self.device, stage.plan.output().0, &log, at);
                    });
                let counts = self.device.read(&log)?;
                Ok(counts.into_iter().map(|count| count as usize).collect())
            }
        }
    }

    fn apply(&mut self, stages: &[LifecycleStage]) -> Result<()> {
        let planned = stages
            .iter()
            .map(|stage| stage.plan.run(self))
            .collect::<Result<Vec<_>>>()?;
        let counts = self.counted(stages, &planned)?;
        let pending = stages
            .iter()
            .zip(&planned)
            .zip(counts)
            .filter(|(_, count)| *count > 0)
            .collect::<Vec<_>>();
        pending.iter().for_each(|&((stage, streams), count)| {
            if let Change::Found(founding) = &stage.change {
                self.found(stage.table, count, founding, streams, stage.plan.output().0);
            }
        });
        let mut marks = Marks::new();
        pending
            .iter()
            .filter(|((stage, _), _)| matches!(stage.change, Change::Remove))
            .for_each(|((stage, streams), _)| self.mark(stage, streams, &mut marks));
        self.remove(marks)
    }

    pub(super) fn commit(&mut self) -> Result<()> {
        let stages = std::mem::take(&mut self.lifecycle);
        let outcome = self.apply(&stages);
        self.lifecycle = stages;
        outcome
    }
}
