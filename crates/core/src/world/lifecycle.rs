use super::{TableStore, World, launch::StreamSet};
use crate::{
    fault::{DanglingReference, FaultId, Faults, FaultsLaunch},
    pipeline::{CompiledPipeline, Instantiate, Pipeline, instantiate},
    stream::{Counts, FieldSpan, Record, RecordLoad, Words},
    system,
    system::{StreamBinding, StreamBindings, System},
    table::{Column, ColumnId, ColumnLoad, ColumnSpan, Link, LinkSchema, Ref, Removal, TableName},
};
use anyhow::Result;
use bad_econ_compute::{
    parallel::{ScanHierarchy, scan},
    system::{AsBufferArg, Config, Members, Tiling, dispatch},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Population {
    Unchanged,
    Changed,
}

pub(super) enum Change {
    Remove,
    Found(Instantiate),
}

pub struct LifecycleStage {
    table: &'static str,
    plan: CompiledPipeline,
    pub(super) written: BTreeSet<ColumnId>,
    faults: Vec<FaultId>,
    change: Change,
}

impl LifecycleStage {
    pub(super) fn removal<T: TableName>(pipeline: Pipeline<Despawn<T>>) -> Self {
        let access = pipeline.access();
        Self {
            table: T::NAME,
            written: access.written(),
            faults: access.faults,
            plan: pipeline.finish(),
            change: Change::Remove,
        }
    }

    pub(super) fn founding<T: TableName, R: Record, S: System>(
        pipeline: Pipeline<R>,
        system: S,
    ) -> Self {
        let access = pipeline.access();
        let spec = system.spec();
        Self {
            table: T::NAME,
            written: access
                .written()
                .into_iter()
                .chain(spec.writes.iter().map(|touch| touch.column))
                .collect(),
            faults: [access.faults, spec.faults].concat(),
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
    source_stride: u32,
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
            let column = comptime!(input.span.start) + key * comptime!(input.span.words);
            #[unroll]
            for word in 0..comptime!(input.span.words) {
                target.set(
                    column * input.target_stride + place * comptime!(input.span.words) + word,
                    input.source.get(
                        column * input.source_stride + row * comptime!(input.span.words) + word,
                    ),
                );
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
    let at = (comptime!(input.span.start) + key) * input.stride + row;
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

    fn resized(&self, name: &str, fates: &Fates, rows: usize) -> TableStore {
        let table = self.table(name);
        let mut resized = table.sized(&self.device, rows);
        table.layout.spans().iter().for_each(|&span| {
            dispatch(&self.device, move_rows, Tiling::items(table.rows), {
                MoveInputLaunch {
                    source: table.owned().buffer_arg(),
                    target: resized.buffer.buffer_arg(),
                    fates: fates.marks.buffer_arg(),
                    places: fates.places.buffer_arg(),
                    source_stride: table.stride as u32,
                    target_stride: resized.stride as u32,
                    rows: table.rows as u32,
                    span,
                }
            });
        });
        resized.rows = rows;
        resized
    }

    fn relink(&self, removed: &'static str, fates: &Fates, marks: &mut Marks) {
        let linked = self
            .tables
            .iter()
            .filter(|(_, table)| table.rows > 0)
            .flat_map(|(&name, table)| {
                table.schema.columns.iter().filter_map(move |column| {
                    column.link.map(|link| (name, table, column.id, link))
                })
            })
            .filter(|(.., link)| link.target == removed);
        linked.for_each(|(name, table, column, link)| {
            let drops = match (link.removal, name == removed) {
                (Removal::Drop, false) => marks
                    .entry(name)
                    .or_insert_with(|| self.row_marks(table.rows))
                    .clone(),
                _ => self.device.empty(table.rows),
            };
            dispatch(
                &self.device,
                relink_rows,
                Tiling::items(table.rows * table.layout.span(column).keys() as usize),
                RelinkInputLaunch {
                    table: table.owned().buffer_arg(),
                    fates: fates.marks.buffer_arg(),
                    places: fates.places.buffer_arg(),
                    drops: drops.buffer_arg(),
                    faults: FaultsLaunch::bound(self.faults.buffer_arg(), self.fault_kinds.clone()),
                    stride: table.stride as u32,
                    rows: table.rows as u32,
                    span: table.layout.span(column),
                    link,
                },
            );
        });
    }

    fn replace(&mut self, name: &'static str, table: TableStore) {
        let previous = self.tables.insert(name, Arc::new(table));
        previous.into_iter().for_each(|previous| {
            self.retired.entry(name).or_insert(previous);
        });
        self.forget_derived();
    }

    fn duplicate_linked(&mut self, removed: &'static str) {
        let linked = self
            .tables
            .iter()
            .filter(|(_, table)| {
                table
                    .schema
                    .columns
                    .iter()
                    .any(|column| column.link.is_some_and(|link| link.target == removed))
            })
            .map(|(&name, table)| (name, table.duplicate(&self.device)))
            .collect::<Vec<_>>();
        linked
            .into_iter()
            .for_each(|(name, table)| self.replace(name, table));
    }

    fn remove_marked(&mut self, name: &'static str, marks: &mut Marks) -> Result<()> {
        let rows = self.table(name).rows;
        let marked = marks.remove(name).unwrap_or_else(|| self.row_marks(rows));
        let fates = self.settle_fates(marked, rows)?;
        match fates.survivors == rows {
            true => {}
            false => {
                self.duplicate_linked(name);
                self.relink(name, &fates, marks);
                let resized = self.resized(name, &fates, fates.survivors);
                self.replace(name, resized);
            }
        }
        Ok(())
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

    fn append(&mut self, name: &'static str, founded: usize) {
        let table = self.table(name);
        let rows = table.rows;
        self.clear_rows(table, table.layout.spans().into(), rows..rows + founded);
        let appended = table.with_rows(rows + founded);
        self.replace(name, appended);
    }

    fn enlarge(&mut self, name: &'static str, founded: usize) {
        let rows = self.table(name).rows;
        let marks = self.row_marks(rows);
        let places = self
            .device
            .tensor(&(1..=rows.max(1) as u32).collect::<Vec<_>>());
        let enlarged = self.resized(
            name,
            &Fates {
                marks,
                places,
                survivors: rows,
            },
            rows + founded,
        );
        self.replace(name, enlarged);
    }

    fn found(
        &mut self,
        name: &'static str,
        founded: usize,
        founding: &Instantiate,
        streams: &StreamSet,
        stream: usize,
    ) {
        let TableStore { rows, stride, .. } = *self.table(name);
        match rows + founded <= stride {
            true => self.append(name, founded),
            false => self.enlarge(name, founded),
        }
        self.stamp(name, rows..rows + founded);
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

    fn apply(&mut self, stages: &[LifecycleStage]) -> Result<Population> {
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
        self.remove(marks)?;
        Ok(match pending.is_empty() {
            true => Population::Unchanged,
            false => Population::Changed,
        })
    }

    pub(super) fn commit(&mut self) -> Result<Population> {
        let stages = std::mem::take(&mut self.lifecycle);
        let outcome = self.apply(&stages);
        self.lifecycle = stages;
        outcome
    }

    pub(super) fn rewind(&mut self) {
        let retired = std::mem::take(&mut self.retired);
        self.tables.extend(retired);
        self.identities = self.audited_identities.clone();
        self.copy_audited(super::day::Direction::Restore);
        self.device.clear(&self.faults);
        self.forget_derived();
    }
}
