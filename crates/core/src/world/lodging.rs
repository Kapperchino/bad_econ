use super::{
    Partition, Plot, Store, TableShape, TableStore, World,
    partition::{Seating, count_from, room_for},
};
use crate::{
    fault::{Faults, FaultsLaunch},
    gift::AtomicWords,
    operator::RowCopy,
    system,
    table::{
        ColumnId, ColumnSchema, ColumnSpan, Identity, PartSchema, SeatingInput, TableSchema, Width,
        cell_word,
    },
};
use anyhow::Result;
use bad_econ_compute::{
    Device,
    parallel::{ScanHierarchy, columns::Places, scan},
    storage::tiles::Words,
    system::{AsBufferArg, Config, Members, Tiling, dispatch},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, LazyLock, Mutex, PoisonError},
};

const IDLE_ROWS: usize = 1024;
const SCARCE_ROWS: usize = 16;
const CROWDED_ROWS: usize = 8;
const ROOM_ROWS: usize = 64;
const LEAST_SAVED: usize = 32;
const WATCHED_SAVES: usize = 8;
const CHUNK_ROWS: u32 = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Lodging {
    Idle,
    Scarce,
}

type Quarters = BTreeMap<(&'static str, Lodging), PartSchema>;

static QUARTERS: LazyLock<Mutex<Quarters>> = LazyLock::new(Mutex::default);

impl Lodging {
    const ALL: [Self; 2] = [Self::Idle, Self::Scarce];

    fn label(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Scarce => "scarce",
        }
    }

    fn part(self, table: &'static str) -> PartSchema {
        let mut quarters = QUARTERS.lock().unwrap_or_else(PoisonError::into_inner);
        *quarters.entry((table, self)).or_insert_with(|| {
            let name: &'static str = format!("{table} {}", self.label()).leak();
            PartSchema {
                name,
                store: format!("{table} seats").leak(),
                seats: format!("{name} seats").leak(),
                taken: format!("{name} taken").leak(),
                standing: None,
            }
        })
    }

    pub(super) fn least_seated(table: &'static str, part: &PartSchema, first: usize) -> usize {
        match Self::ALL
            .iter()
            .any(|lodging| lodging.part(table).name == part.name)
        {
            true => first / ROOM_ROWS,
            false => 0,
        }
    }

    fn of(column: &ColumnSchema) -> Option<Self> {
        let part = column.part?;
        Self::ALL
            .into_iter()
            .find(|lodging| lodging.part(column.id.table).name == part)
    }

    fn suiting(held: usize, rows: usize) -> Option<Self> {
        match held {
            held if held * IDLE_ROWS <= rows => Some(Self::Idle),
            held if held * SCARCE_ROWS <= rows => Some(Self::Scarce),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Lodgings {
    columns: BTreeMap<ColumnId, Lodging>,
}

impl Lodgings {
    fn of(schema: &TableSchema) -> Self {
        let columns = schema.columns.iter();
        Self {
            columns: columns
                .filter_map(|column| Some((column.id, Lodging::of(column)?)))
                .collect(),
        }
    }

    fn chosen(schema: &TableSchema, occupancy: &Occupancy, common: &BTreeSet<ColumnId>) -> Self {
        let held = Self::of(schema);
        let movable = schema
            .columns
            .iter()
            .filter(|column| movable(column) && !common.contains(&column.id))
            .map(|column| column.id)
            .collect::<BTreeSet<_>>();
        let columns = movable.iter().filter_map(|&column| {
            let together = schema.together(&BTreeSet::from([column]));
            let most = together
                .iter()
                .map(|column| occupancy.held.get(column).copied().unwrap_or_default())
                .max()?;
            let kept = held.columns.get(&column).copied();
            let kept = kept.filter(|_| most * CROWDED_ROWS <= occupancy.rows);
            let kept = kept.map(|_| Lodging::Scarce);
            let lodging = Lodging::suiting(most, occupancy.rows).or(kept)?;
            together.is_subset(&movable).then_some((column, lodging))
        });
        Self {
            columns: columns.collect(),
        }
    }

    fn without(&self, common: &BTreeSet<ColumnId>) -> Self {
        let columns = self.columns.iter();
        Self {
            columns: columns
                .filter(|(column, _)| !common.contains(column))
                .map(|(&column, &lodging)| (column, lodging))
                .collect(),
        }
    }

    fn within(&self, lodging: Lodging) -> BTreeSet<ColumnId> {
        let columns = self.columns.iter();
        columns
            .filter(|(_, held)| **held == lodging)
            .map(|(&column, _)| column)
            .collect()
    }

    fn schema(&self, schema: &TableSchema, standing: Option<&'static str>) -> TableSchema {
        let quarters = Lodging::ALL.map(|lodging| lodging.part(schema.name));
        let declared = schema.parts.iter().copied();
        let declared = declared.filter(|part| quarters.iter().all(|own| own.name != part.name));
        let used = Lodging::ALL
            .into_iter()
            .filter(|&lodging| !self.within(lodging).is_empty())
            .map(|lodging| PartSchema {
                standing,
                ..lodging.part(schema.name)
            });
        TableSchema {
            parts: declared.chain(used).collect(),
            columns: schema
                .columns
                .iter()
                .map(|column| ColumnSchema {
                    part: match (self.columns.get(&column.id), Lodging::of(column)) {
                        (Some(lodging), _) => Some(lodging.part(schema.name).name),
                        (None, Some(_)) => None,
                        (None, None) => column.part,
                    },
                    ..column.clone()
                })
                .collect(),
            ..schema.clone()
        }
    }
}

fn movable(column: &ColumnSchema) -> bool {
    let settled = column.part.is_none() || Lodging::of(column).is_some();
    settled
        && column.width == Width::Narrow
        && column.link.is_none()
        && column.sight.is_none()
        && column.identity == Identity::None
}

struct Occupancy {
    rows: usize,
    held: BTreeMap<ColumnId, usize>,
}

impl Occupancy {
    fn counted(device: &Device, table: &TableStore, rows: usize) -> Result<Vec<(ColumnId, usize)>> {
        let spans = table.layout.spans();
        let held = device.empty(spans.len().max(1));
        device.clear(&held);
        let shapes = spans
            .iter()
            .flat_map(|span| [span.start, span.keys(), span.words])
            .collect::<Vec<_>>();
        let chunks = rows.div_ceil(CHUNK_ROWS as usize);
        dispatch(
            device,
            count_holding,
            Tiling::items(chunks * spans.len()),
            CountInputLaunch {
                cells: table.buffer.buffer_arg(),
                shapes: device.tensor(&shapes).buffer_arg(),
                held: held.buffer_arg(),
                base: table.base as u32,
                stride: table.stride as u32,
                rows: rows as u32,
                chunks: chunks as u32,
                columns: spans.len() as u32,
            },
        );
        let held = device.read_range(&held, 0, spans.len())?;
        let columns = spans.iter().map(|span| span.column);
        Ok(columns
            .zip(held.into_iter().map(|held| held as usize))
            .collect())
    }

    fn of(world: &World, table: &TableStore) -> Result<Self> {
        let partitions = world.tables.partitions(table.schema.name);
        let partitions = partitions.collect::<Vec<_>>();
        let rows = lodgers(world, table).first;
        let parts = partitions
            .iter()
            .map(|partition| Self::counted(&world.device, &partition.cells, partition.seating.room))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            rows,
            held: Self::counted(&world.device, table, rows)?
                .into_iter()
                .chain(parts.into_iter().flatten())
                .collect(),
        })
    }
}

struct Lodgers {
    first: usize,
    standing: Option<&'static str>,
}

fn lodgers(world: &World, table: &TableStore) -> Lodgers {
    let standing = world.tables.values().find(|other| {
        other.storage.owner == table.storage.owner
            && other.origin > 0
            && other.origin + other.rows == table.rows
    });
    Lodgers {
        first: standing.map_or(table.rows, |standing| standing.origin),
        standing: standing.map(|standing| standing.schema.name),
    }
}

#[derive(Clone, Debug, Default)]
pub(super) struct Lodgekeeper {
    common: BTreeSet<ColumnId>,
    seen: BTreeMap<ColumnId, usize>,
    saves: usize,
}

enum Watch {
    Resting,
    Counting,
    Deciding,
}

fn found_slots(
    device: &Device,
    partition: &Partition,
    asked: Asked,
    tenants: &CubeTensor,
    count: usize,
) -> CubeTensor {
    let slots = device.empty(count);
    dispatch(
        device,
        find_slots,
        Tiling::items(count),
        SlotInputLaunch {
            tenants: tenants.buffer_arg(),
            slots: slots.buffer_arg(),
            seating: partition.launch(),
            count: count as u32,
            asked,
        },
    );
    slots
}

impl Lodgekeeper {
    fn watch(&self) -> Watch {
        let decision = self.saves.next_power_of_two().max(WATCHED_SAVES);
        match decision - self.saves {
            0 => Watch::Deciding,
            1..WATCHED_SAVES => Watch::Counting,
            _ => Watch::Resting,
        }
    }

    fn note(&mut self, occupancy: Occupancy) {
        occupancy.held.into_iter().for_each(|(column, held)| {
            let seen = self.seen.entry(column).or_default();
            *seen = held.max(*seen);
        });
    }
}

struct Move<'a> {
    device: &'a Device,
    table: &'a TableStore,
    held: Vec<Partition>,
    target: TableShape,
    lodgers: Lodgers,
}

impl Move<'_> {
    fn sharing<'a>(&'a self, target: &'a TableStore) -> impl Iterator<Item = &'a Partition> {
        self.held
            .iter()
            .filter(|partition| shares(&partition.cells, target))
    }

    fn table(&self, store: &Store) -> Store {
        let plots = store.tables().iter().map(|table| {
            let plot = Plot::from(table);
            match table.schema.name == self.table.schema.name {
                true => Plot {
                    shape: self.target.clone(),
                    ..plot
                },
                false => plot,
            }
        });
        let next = Store::laid(self.device, store.owner(), plots);
        store
            .tables()
            .iter()
            .zip(next.tables())
            .filter(|(source, _)| !source.region().is_empty())
            .for_each(|(source, target)| {
                RowCopy {
                    source,
                    target,
                    rows: source.stride,
                    places: Places::After(0),
                }
                .run(self.device);
            });
        let target = next
            .tables()
            .iter()
            .find(|table| table.schema.name == self.table.schema.name)
            .expect("a store keeps its tables");
        self.sharing(target).for_each(|partition| {
            let blank = self.device.blank();
            let slots = found_slots(
                self.device,
                partition,
                Asked::EveryRow,
                &blank,
                self.table.rows,
            );
            RowCopy {
                source: &partition.cells,
                target,
                rows: self.table.rows,
                places: Places::From(&slots),
            }
            .run(self.device);
        });
        next
    }

    fn mark(
        &self,
        source: &TableStore,
        slots: Option<&CubeTensor>,
        spans: Arc<[ColumnSpan]>,
        places: &CubeTensor,
    ) {
        let blank = self.device.blank();
        dispatch(
            self.device,
            mark_lodgers,
            Tiling::items(self.lodgers.first),
            MarkInputLaunch {
                cells: source.buffer.buffer_arg(),
                slots: slots.unwrap_or(&blank).buffer_arg(),
                places: places.buffer_arg(),
                base: source.base as u32,
                stride: source.stride as u32,
                rows: self.lodgers.first as u32,
                spans,
                lying: match slots {
                    Some(_) => Lying::Seated,
                    None => Lying::Beside,
                },
            },
        );
    }

    fn part(&self, shape: TableShape, part: PartSchema) -> Result<[Store; 2]> {
        let first = self.lodgers.first;
        let words = ScanHierarchy::new(0, first, self.device.workgroup(), 1).end;
        let places = self.device.empty(words.max(1));
        self.device.clear(&places);
        let spans = |source: &TableStore| {
            let spans = source.layout.spans().iter().copied();
            spans
                .filter(|span| shape.layout.lists(span.column))
                .collect::<Arc<[_]>>()
        };
        let blank = self.device.blank();
        self.mark(self.table, None, spans(self.table), &places);
        self.held
            .iter()
            .map(|partition| (partition, spans(&partition.cells)))
            .filter(|(_, spans)| !spans.is_empty())
            .for_each(|(partition, spans)| {
                let slots = found_slots(self.device, partition, Asked::EveryRow, &blank, first);
                self.mark(&partition.cells, Some(&slots), spans, &places);
            });
        scan(self.device, &places, 0, first);
        let seated = self.device.read_range(&places, first - 1, 1)?[0] as usize;
        let seating = Seating {
            rows: self.table.rows,
            capacity: self.table.stride,
            first,
            room: room_for(seated.max(first / ROOM_ROWS)),
        };
        let stores = seating.laid(self.device, shape, part);
        let [cells, seats] = [&stores[0].tables()[0], &stores[1].tables()[0]];
        let tenants = self.device.empty(cells.rows);
        self.device.clear(&tenants);
        let standing = self.table.rows - first;
        dispatch(
            self.device,
            seat_lodgers,
            Tiling::items(first.max(standing)),
            SeatInputLaunch {
                places: places.buffer_arg(),
                seats: seats.buffer.buffer_arg(),
                tenants: tenants.buffer_arg(),
                rows: first as u32,
                standing: standing as u32,
                room: seating.room as u32,
            },
        );
        RowCopy {
            source: self.table,
            target: cells,
            rows: cells.rows,
            places: Places::Held(&tenants),
        }
        .run(self.device);
        self.sharing(cells).for_each(|partition| {
            let slots = found_slots(self.device, partition, Asked::Tenants, &tenants, cells.rows);
            RowCopy {
                source: &partition.cells,
                target: cells,
                rows: cells.rows,
                places: Places::From(&slots),
            }
            .run(self.device);
        });
        count_from(self.device, &stores[1].tables()[1], seated + 1);
        Ok(stores)
    }
}

fn shares(source: &TableStore, target: &TableStore) -> bool {
    let spans = source.layout.spans().iter();
    spans
        .into_iter()
        .any(|span| target.layout.lists(span.column))
}

impl World {
    pub fn column_store(&self, column: ColumnId) -> Cow<'_, TableStore> {
        match self.tables.partition(column) {
            None => Cow::Borrowed(self.home(column)),
            Some(partition) => {
                let table = self.table(column.table);
                let gathered = TableStore {
                    lattice: table.lattice,
                    ..TableStore::gathering(&self.device, &partition.cells, column, table.rows)
                };
                let blank = self.device.blank();
                let slots = found_slots(
                    &self.device,
                    &partition,
                    Asked::EveryRow,
                    &blank,
                    table.rows,
                );
                RowCopy {
                    source: &partition.cells,
                    target: &gathered,
                    rows: table.rows,
                    places: Places::From(&slots),
                }
                .run(&self.device);
                Cow::Owned(gathered)
            }
        }
    }

    pub(crate) fn return_column(&self, column: ColumnId, gathered: &TableStore) {
        self.tables.partition(column).iter().for_each(|partition| {
            dispatch(
                &self.device,
                return_cells,
                Tiling::items(gathered.rows),
                ReturnInputLaunch {
                    gathered: gathered.buffer.buffer_arg(),
                    cells: partition.cells.buffer.buffer_arg(),
                    seating: partition.launch(),
                    faults: FaultsLaunch::bound(self.faults.buffer_arg(), self.fault_kinds.clone()),
                    base: partition.cells.base as u32,
                    stride: partition.cells.stride as u32,
                    rows: gathered.rows as u32,
                    source: gathered.layout.span(column),
                    target: partition.cells.layout.span(column),
                },
            );
        });
        self.wrote(&self.settled_with(column).collect());
    }

    fn lodge(&mut self, name: &'static str, lodgings: &Lodgings) -> Result<()> {
        let table = self.table(name).clone();
        let before = Lodgings::of(&table.schema);
        let lodgers = lodgers(self, &table);
        let schema = lodgings.schema(&table.schema, lodgers.standing);
        let moving = Move {
            device: &self.device,
            held: self.tables.partitions(name).collect(),
            target: TableShape::over(schema.clone(), &self.extents),
            table: &table,
            lodgers,
        };
        let changed = Lodging::ALL
            .into_iter()
            .filter(|&lodging| before.within(lodging) != lodgings.within(lodging));
        let parts = changed
            .map(|lodging| lodging.part(name))
            .collect::<Vec<_>>();
        let stores = schema
            .parts
            .iter()
            .filter(|part| parts.iter().any(|changed| changed.name == part.name))
            .map(|&part| moving.part(TableShape::over(schema.part(&part), &self.extents), part))
            .collect::<Result<Vec<_>>>()?;
        let own = moving.table(&self.store(table.storage.owner));
        parts.iter().for_each(|part| {
            self.seat_use.remove(part.name);
            [part.name, part.seats, part.taken]
                .into_iter()
                .for_each(|name| self.tables.remove(name));
        });
        self.seat_parts(&schema.parts, stores);
        self.replace(own);
        Ok(())
    }

    fn rehouse(&mut self, name: &'static str, lodgings: &Lodgings) -> Result<()> {
        self.archive.vacate(self.table(name).storage.owner);
        self.forget_derived();
        self.device.release_memory()?;
        self.lodge(name, lodgings)?;
        self.device.release_memory()
    }

    fn lodging(&self) -> Vec<&'static str> {
        let seating = self.tables.seating();
        self.kept()
            .filter(|table| lodgers(self, table).first >= self.device.lodged_rows.max(1))
            .filter(|table| !seating.contains(table.schema.name) && table.origin == 0)
            .filter(|table| table.schema.columns.iter().any(movable))
            .map(|table| table.schema.name)
            .collect()
    }

    fn relodge(&mut self, name: &'static str) -> Result<()> {
        let table = self.table(name);
        let occupancy = Occupancy {
            rows: lodgers(self, table).first,
            held: self.lodgekeeper.seen.clone(),
        };
        let before = Lodgings::of(&table.schema);
        let next = Lodgings::chosen(&table.schema, &occupancy, &self.lodgekeeper.common);
        let words = |lodgings: &Lodgings| {
            let columns = table.schema.columns.iter();
            let own = columns.filter(|column| lodgings.columns.contains_key(&column.id));
            own.map(|column| {
                let [outer, inner] = column.extents.map(|key| self.extents.count(key));
                (outer * inner) as usize
            })
            .sum::<usize>()
        };
        let saved = words(&next).saturating_sub(words(&before));
        match saved * LEAST_SAVED >= table.layout.row_words() {
            true => self.rehouse(name, &next),
            false => Ok(()),
        }
    }

    fn count_columns(&mut self, names: &[&'static str]) -> Result<()> {
        names.iter().try_for_each(|name| {
            let occupancy = Occupancy::of(self, self.table(name))?;
            self.lodgekeeper.note(occupancy);
            Ok(())
        })
    }

    pub(super) fn lodge_rare_columns(&mut self) -> Result<()> {
        self.lodgekeeper.saves += 1;
        let names = self.lodging();
        match self.lodgekeeper.watch() {
            Watch::Resting => Ok(()),
            Watch::Counting => self.count_columns(&names),
            Watch::Deciding => {
                self.count_columns(&names)?;
                names.into_iter().try_for_each(|name| self.relodge(name))?;
                self.lodgekeeper.seen.clear();
                Ok(())
            }
        }
    }

    pub(super) fn crowded(
        &self,
        called: &BTreeMap<&'static str, usize>,
    ) -> Result<BTreeSet<ColumnId>> {
        let names = self.lodging().into_iter();
        let crowded = names
            .flat_map(|name| self.tables.partitions(name))
            .filter(|partition| {
                let quarters = Lodging::ALL.map(|lodging| lodging.part(partition.table()).name);
                quarters.contains(&partition.part.name)
            })
            .filter_map(|partition| Some((called.get(partition.part.name).copied()?, partition)))
            .map(|(called, partition)| {
                let Seating { room, first, .. } = partition.seating;
                let called = called.min(first);
                let held = Occupancy::counted(&self.device, &partition.cells, room)?.into_iter();
                Ok(held
                    .filter(|(_, held)| held * called / room * SCARCE_ROWS > first)
                    .map(|(column, _)| column)
                    .collect::<Vec<_>>())
            })
            .collect::<Result<Vec<_>>>()?;
        let crowded = crowded.into_iter().flatten().collect::<BTreeSet<_>>();
        Ok(self
            .tables
            .values()
            .fold(crowded, |crowded, table| table.schema.together(&crowded)))
    }

    pub(super) fn unlodge(&mut self, crowded: BTreeSet<ColumnId>) -> Result<()> {
        self.lodgekeeper.common.extend(crowded);
        self.lodging().into_iter().try_for_each(|name| {
            let held = Lodgings::of(&self.table(name).schema);
            let next = held.without(&self.lodgekeeper.common);
            match next == held {
                true => Ok(()),
                false => self.rehouse(name, &next),
            }
        })
    }
}

#[derive(CubeType, CubeLaunch)]
struct CountInput {
    cells: Words,
    shapes: Words,
    held: AtomicWords,
    base: u32,
    stride: u32,
    rows: u32,
    chunks: u32,
    columns: u32,
}

#[system(threads)]
fn count_holding(input: Config<CountInput>, members: Members) {
    let input = input.value;
    let column = members.item / input.chunks;
    if column < input.columns {
        let shape = input.shapes.window(3 * column);
        let start = shape.get(0u32);
        let keys = shape.get(1u32);
        let words = shape.get(2u32);
        let first = members.item % input.chunks * CHUNK_ROWS;
        let mut count = 0u32;
        for row in first..min(first + CHUNK_ROWS, input.rows) {
            let mut held = 0u32;
            for key in 0..keys {
                let cell = input.base + (start + key * words) * input.stride + row * words;
                for word in 0..words {
                    held |= input.cells.get(cell + word);
                }
            }
            count += u32::cast_from(held != 0);
        }
        if count > 0 {
            input.held[column as usize].fetch_add(count);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Asked {
    EveryRow,
    Tenants,
}

#[derive(CubeType, CubeLaunch)]
struct SlotInput {
    tenants: Words,
    slots: Words,
    seating: SeatingInput,
    count: u32,
    #[cube(comptime)]
    asked: Asked,
}

#[system(threads)]
fn find_slots(input: Config<SlotInput>, members: Members) {
    let mut input = input.value;
    let item = members.item;
    if item < input.count {
        let tenant = match comptime!(input.asked) {
            Asked::EveryRow => item + 1,
            Asked::Tenants => input.tenants.get(item),
        };
        let mut slot = 0u32;
        if tenant > 0 {
            slot = input.seating.seat(tenant - 1);
        }
        input.slots.set(item, slot);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Lying {
    Beside,
    Seated,
}

#[derive(CubeType, CubeLaunch)]
struct MarkInput {
    cells: Words,
    slots: Words,
    places: Words,
    base: u32,
    stride: u32,
    rows: u32,
    #[cube(comptime)]
    spans: Arc<[ColumnSpan]>,
    #[cube(comptime)]
    lying: Lying,
}

#[system(threads)]
fn mark_lodgers(input: Config<MarkInput>, members: Members) {
    let mut input = input.value;
    let row = members.item;
    if row < input.rows {
        let slot = match comptime!(input.lying) {
            Lying::Beside => row,
            Lying::Seated => input.slots.get(row),
        };
        let mut held = input.places.get(row);
        #[unroll]
        for at in 0..comptime!(input.spans.len()) {
            let span = comptime!(input.spans[at]);
            for key in 0..comptime!(span.keys()) {
                let cell = cell_word(span, input.base, input.stride, slot, key);
                #[unroll]
                for word in 0..comptime!(span.words) {
                    held |= input.cells.get(cell + word);
                }
            }
        }
        input.places.set(row, u32::cast_from(held != 0));
    }
}

#[derive(CubeType, CubeLaunch)]
struct SeatInput {
    places: Words,
    seats: Words,
    tenants: Words,
    rows: u32,
    standing: u32,
    room: u32,
}

#[system(threads)]
fn seat_lodgers(input: Config<SeatInput>, members: Members) {
    let mut input = input.value;
    let item = members.item;
    if item < input.rows {
        let place = input.places.get(item);
        let mut before = 0u32;
        if item > 0 {
            before = input.places.get(item - 1);
        }
        if place > before {
            input.seats.set(item, place);
            input.tenants.set(place, item + 1);
        }
    }
    if item < input.standing {
        input.tenants.set(input.room + item, input.rows + item + 1);
    }
}

#[derive(CubeType, CubeLaunch)]
struct ReturnInput {
    gathered: Words,
    cells: Words,
    seating: SeatingInput,
    faults: Faults,
    base: u32,
    stride: u32,
    rows: u32,
    #[cube(comptime)]
    source: ColumnSpan,
    #[cube(comptime)]
    target: ColumnSpan,
}

#[system(threads)]
fn return_cells(input: Config<ReturnInput>, members: Members) {
    let mut input = input.value;
    let row = members.item;
    if row < input.rows {
        let mut held = 0u32;
        for key in 0..comptime!(input.source.keys()) {
            let from = cell_word(input.source, 0u32, input.rows, row, key);
            #[unroll]
            for word in 0..comptime!(input.source.words) {
                held |= input.gathered.get(from + word);
            }
        }
        let seat = input.seating.occupy(row, held == 0, &mut input.faults);
        if seat > 0 {
            for key in 0..comptime!(input.source.keys()) {
                let from = cell_word(input.source, 0u32, input.rows, row, key);
                let to = cell_word(input.target, input.base, input.stride, seat, key);
                #[unroll]
                for word in 0..comptime!(input.source.words) {
                    input.cells.set(to + word, input.gathered.get(from + word));
                }
            }
        }
    }
}
