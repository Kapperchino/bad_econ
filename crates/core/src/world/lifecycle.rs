use super::{TableStore, World, launch::StreamSet};
use crate::{
    fault::{DanglingReference, FaultId, Faults, FaultsLaunch},
    pipeline::{CompiledPipeline, Pipeline},
    stream::{Counts, FieldSpan, Record, RecordLoad, Words},
    system::{StreamBinding, StreamBindings, System, SystemInstance},
    table::{Column, ColumnLoad, ColumnSpan, Link, Ref, Removal, TableName},
};
use anyhow::Result;
use bad_econ_compute::{
    parallel::{ScanHierarchy, scan},
    system::{AsBufferArg, ITEMS, Kernel, Members, Partitioning, System as Launch, Tiling},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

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

    pub fn leaving_to(row: Ref<T>, heir: Link<T>) -> Despawn<T> {
        Despawn::<T> { row, heir }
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

type Found = Box<dyn Fn(&World, StreamBindings) -> SystemInstance + Send + Sync>;

pub(super) enum Change {
    Remove,
    Found(Found),
}

pub struct LifecycleStage {
    table: &'static str,
    plan: CompiledPipeline,
    change: Change,
}

impl LifecycleStage {
    pub(super) fn removal<T: TableName>(pipeline: Pipeline<Despawn<T>>) -> Self {
        Self {
            table: T::NAME,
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
            plan: pipeline.finish(),
            change: Change::Found(Box::new(move |world, streams| {
                world.instance_over(system.clone(), streams)
            })),
        }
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

struct DecideFates;

#[cube]
impl Kernel for DecideFates {
    type Input = FateInput;

    fn execute(input: FateInput, space: &Partitioning) {
        let mut fates = input.fates;
        let mut places = input.places;
        for group in space {
            for unit in &group {
                let item = Members::of(space, &unit).item;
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

struct MoveRows;

#[cube]
impl Kernel for MoveRows {
    type Input = MoveInput;

    fn execute(input: MoveInput, space: &Partitioning) {
        let mut target = input.target;
        for group in space {
            for unit in &group {
                let row = Members::of(space, &unit).item;
                if row < input.rows && input.fates.get(row) == 0 {
                    let place = input.places.get(row) - 1;
                    for key in 0..comptime!(input.span.outer * input.span.inner) {
                        let column =
                            comptime!(input.span.start) + key * comptime!(input.span.words);
                        #[unroll]
                        for word in 0..comptime!(input.span.words) {
                            target.set(
                                column * input.target_stride
                                    + place * comptime!(input.span.words)
                                    + word,
                                input.source.get(
                                    column * input.source_stride
                                        + row * comptime!(input.span.words)
                                        + word,
                                ),
                            );
                        }
                    }
                }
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
    removal: Removal,
}

struct Relink;

#[cube]
impl Kernel for Relink {
    type Input = RelinkInput;

    fn execute(mut input: RelinkInput, space: &Partitioning) {
        let keys = comptime!(input.span.outer * input.span.inner);
        for group in space {
            for unit in &group {
                let item = Members::of(space, &unit).item;
                let row = item % input.rows;
                let key = item / input.rows;
                let at = (comptime!(input.span.start) + key) * input.stride + row;
                if key < keys && input.table.get(at) > 0 {
                    let linked = input.table.get(at) - 1;
                    let fate = input.fates.get(linked);
                    let mut next = input.places.get(linked);
                    if fate > 0 {
                        next = 0;
                        match comptime!(input.removal) {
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
                            Removal::Drop => input.drops.set(row, 1),
                        }
                    }
                    input.table.set(at, next);
                }
            }
        }
    }
}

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
        DecideFates::launch_tiled(
            &self.device,
            Tiling::whole(ITEMS, capacity.max(rows), self.device.workgroup()),
            |_| FateInputLaunch {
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
            MoveRows::launch_tiled(
                &self.device,
                Tiling::whole(ITEMS, table.rows, self.device.workgroup()),
                |_| MoveInputLaunch {
                    source: table.owned().buffer_arg(),
                    target: resized.buffer.buffer_arg(),
                    fates: fates.marks.buffer_arg(),
                    places: fates.places.buffer_arg(),
                    source_stride: table.stride as u32,
                    target_stride: resized.stride as u32,
                    rows: table.rows as u32,
                    span,
                },
            );
        });
        resized.rows = rows;
        resized
    }

    fn relink(&self, removed: &'static str, fates: &Fates) -> Vec<(&'static str, CubeTensor)> {
        self.tables
            .iter()
            .filter(|(_, table)| table.rows > 0)
            .flat_map(|(&name, table)| {
                let drops = self.row_marks(table.rows);
                table
                    .schema
                    .columns
                    .iter()
                    .filter_map(move |column| {
                        column
                            .link
                            .filter(|link| link.target == removed)
                            .map(|link| (column.id, link.removal))
                    })
                    .filter_map(|(column, removal)| {
                        Relink::launch_tiled(
                            &self.device,
                            Tiling::whole(
                                ITEMS,
                                table.rows * table.layout.span(column).keys() as usize,
                                self.device.workgroup(),
                            ),
                            |_| RelinkInputLaunch {
                                table: table.owned().buffer_arg(),
                                fates: fates.marks.buffer_arg(),
                                places: fates.places.buffer_arg(),
                                drops: drops.buffer_arg(),
                                faults: FaultsLaunch::bound(
                                    self.faults.buffer_arg(),
                                    self.fault_kinds.clone(),
                                ),
                                stride: table.stride as u32,
                                rows: table.rows as u32,
                                span: table.layout.span(column),
                                removal,
                            },
                        );
                        (removal == Removal::Drop).then(|| (name, drops.clone()))
                    })
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    fn replace(&mut self, name: &'static str, table: TableStore) {
        let previous = self.tables.insert(name, table);
        previous.into_iter().for_each(|previous| {
            self.retired.entry(name).or_insert(previous);
        });
        self.stale_indexes();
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

    fn remove_marked(&mut self, name: &'static str, marks: CubeTensor) -> Result<()> {
        let rows = self.table(name).rows;
        let fates = self.settle_fates(marks, rows)?;
        self.duplicate_linked(name);
        let dropped = self.relink(name, &fates);
        let resized = self.resized(name, &fates, fates.survivors);
        self.replace(name, resized);
        dropped
            .into_iter()
            .filter(|(table, _)| *table != name)
            .try_for_each(|(table, drops)| self.remove_marked(table, drops))
    }

    fn found(
        &mut self,
        name: &'static str,
        founded: usize,
        founding: &Found,
        streams: &StreamSet,
        stream: usize,
    ) {
        let rows = self.table(name).rows;
        let marks = self.row_marks(rows);
        let places = self
            .device
            .tensor(&(1..=rows.max(1) as u32).collect::<Vec<_>>());
        let resized = self.resized(
            name,
            &Fates {
                marks,
                places,
                survivors: rows,
            },
            rows + founded,
        );
        self.replace(name, resized);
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
                emitted: Vec::new(),
            },
        );
        self.launch_over(&[instance], &based);
    }

    pub(super) fn commit(&mut self) -> Result<Population> {
        let stages = std::mem::take(&mut self.lifecycle);
        let outcome = stages
            .iter()
            .try_fold(Population::Unchanged, |population, stage| {
                let streams = stage.plan.run(self);
                let last = stage.plan.output().0;
                let count_word = Counts::count_word(last);
                let count = self
                    .device
                    .read_range(&streams.counts.words, count_word, 1)?[0];
                match (count, &stage.change) {
                    (0, _) => Ok(population),
                    (_, Change::Remove) => {
                        let rows = self.table(stage.table).rows;
                        let marks = self.row_marks(rows);
                        let store = &streams.stores[last];
                        self.decide(
                            &store.records(),
                            &streams.counts.words,
                            &marks,
                            &self.faults,
                            [store.capacity, count_word, 0],
                            FatePass::Mark,
                        );
                        self.remove_marked(stage.table, marks)?;
                        Ok(Population::Changed)
                    }
                    (count, Change::Found(founding)) => {
                        self.found(stage.table, count as usize, founding, &streams, last);
                        Ok(Population::Changed)
                    }
                }
            });
        self.lifecycle = stages;
        outcome
    }

    pub(super) fn rewind(&mut self) {
        let retired = std::mem::take(&mut self.retired);
        self.tables.extend(retired);
        self.copy_audited(super::day::Direction::Restore);
        self.device.clear(&self.faults);
        self.stale_indexes();
    }
}
