use super::{
    CellRun, Growth, Plot, Store, TableShape, TableStore, Tables, World,
    runs::{SeatWords, StoredRun},
};
use crate::{
    fault::{Faults, FaultsLaunch},
    gift::AtomicWords,
    operator::{ColumnPatches, Excerpt, RowCopy, TickPatch},
    system,
    table::{
        ColumnId, ColumnMarker, ColumnSpan, Extents, Mirror, PartSchema, SeatingInput,
        SeatingInputLaunch, SeatingTerms, SeatingTermsLaunch, TableLayout, TableSchema, cell_word,
    },
};
use anyhow::Result;
use bad_econ_compute::{
    Device,
    parallel::{
        ScanHierarchy,
        columns::{Places, WordPatch, patch_words},
        scan,
    },
    storage::tiles::Words,
    system::{AsBufferArg, BoundArgument, Config, Members, Tiling, dispatch},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

const ROOM_STEP: usize = 64;
const SPARE_PART: usize = 4;
const LEAST_FREE_PART: usize = 16;
const SPRAWL: usize = 2;
const FADING_PART: usize = 64;
const PATCH_WORDS: usize = 5;

pub(super) fn expected_rows(daily: usize) -> usize {
    daily + daily / SPARE_PART
}

pub(super) fn room_for(seated: usize, rows: usize) -> usize {
    let spare = (seated / SPARE_PART).min(rows.saturating_sub(seated));
    (1 + seated + spare).next_multiple_of(ROOM_STEP)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Seating {
    pub rows: usize,
    pub capacity: usize,
    pub first: usize,
    pub room: usize,
}

impl Seating {
    fn standing(&self) -> usize {
        self.rows - self.first
    }

    fn seats(&self) -> usize {
        self.room + self.capacity - self.first
    }

    pub fn words(&self, row_words: usize) -> usize {
        self.seats() * row_words + self.capacity + 1
    }

    fn laid(&self, device: &Device, cells: TableShape, part: PartSchema) -> [Store; 2] {
        let counter = |column| TableShape::over(TableSchema::counter(column), &Extents::default());
        let cells = Plot::new(cells, self.room + self.standing()).holding(self.seats());
        let seats = Plot::new(counter(part.seat()), self.rows).holding(self.capacity);
        let count = Plot::new(counter(part.count()), 1).holding(1);
        [
            Store::laid(device, part.name, [cells]),
            Store::laid(device, part.store, [seats, count]),
        ]
    }

    pub fn seated(&self, seats: &[u32]) -> Vec<Seated> {
        let called = seats.iter().take(self.first).enumerate();
        called
            .filter(|(_, seat)| **seat > 0)
            .map(|(row, &seat)| Seated {
                row,
                seat: seat as usize,
            })
            .collect()
    }

    pub fn spread(&self, seated: &[Seated], width: usize, held: &[u32], target: &mut [u32]) {
        seated.iter().for_each(|&Seated { row, seat }| {
            target[row * width..(row + 1) * width]
                .copy_from_slice(&held[seat * width..(seat + 1) * width]);
        });
        target[self.first * width..self.rows * width]
            .copy_from_slice(&held[self.room * width..(self.room + self.standing()) * width]);
    }

    fn gather(&self, seated: &[Seated], width: usize, rows: &[u32], target: &mut [u32]) {
        seated.iter().for_each(|&Seated { row, seat }| {
            target[seat * width..(seat + 1) * width]
                .copy_from_slice(&rows[row * width..(row + 1) * width]);
        });
        target[self.room * width..(self.room + self.standing()) * width]
            .copy_from_slice(&rows[self.first * width..self.rows * width]);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Seated {
    row: usize,
    seat: usize,
}

#[derive(Clone)]
pub(crate) struct Partition {
    pub part: PartSchema,
    pub cells: TableStore,
    pub seats: TableStore,
    count: TableStore,
    pub seating: Seating,
}

fn first_standing(tables: &Tables, part: PartSchema, rows: usize) -> usize {
    part.standing
        .and_then(|standing| tables.get(standing))
        .map_or(rows, |standing| standing.origin.min(rows))
}

impl Partition {
    pub(super) fn of(tables: &Tables, table: &TableStore, part: PartSchema) -> Option<Self> {
        let cells = tables.get(part.name)?.clone();
        let first = first_standing(tables, part, table.rows);
        Some(Self {
            part,
            seats: tables.get(part.seats)?.clone(),
            count: tables.get(part.taken)?.clone(),
            seating: Seating {
                rows: table.rows,
                capacity: table.stride,
                first,
                room: cells.rows.saturating_sub(table.rows - first),
            },
            cells,
        })
    }

    pub(super) fn table(&self) -> &'static str {
        self.cells.layout.spans()[0].column.table
    }

    pub fn launch(&self) -> SeatingInputLaunch {
        SeatingInputLaunch {
            seats: self.seats.buffer.buffer_arg(),
            terms: self.terms(),
        }
    }

    fn terms(&self) -> SeatingTermsLaunch {
        SeatingTermsLaunch {
            base: self.seats.base as u32,
            count: self.count.base as u32,
            room: self.seating.room as u32,
            first: self.seating.first as u32,
            rows: self.seating.rows as u32,
        }
    }

    pub fn arguments(&self) -> [BoundArgument; 2] {
        assert!(
            self.seats.rows == self.seating.rows,
            "{} seats {} rows of the {} its table holds",
            self.part.name,
            self.seats.rows,
            self.seating.rows
        );
        [
            BoundArgument::new::<AtomicWords>(self.part.store, self.seats.buffer.buffer_arg()),
            BoundArgument::new::<SeatingTerms>(self.part.seats, self.terms()),
        ]
    }

    pub(super) fn words(&self) -> usize {
        let tables = [&self.cells, &self.seats, &self.count];
        tables.iter().map(|table| table.words()).sum()
    }

    fn shape(&self) -> TableShape {
        TableShape {
            schema: self.cells.schema.clone(),
            layout: self.cells.layout.clone(),
        }
    }

    fn called(&self, device: &Device) -> Result<usize> {
        Ok(device.read_range(&self.count.buffer, self.count.base, 1)?[0] as usize)
    }

    fn short(&self, device: &Device, arriving: usize) -> Result<Option<usize>> {
        let called = self.called(device)?;
        Ok((self.seating.room < called + arriving).then_some(arriving))
    }

    fn unfit(&self, SeatUse { called, daily }: SeatUse) -> Option<usize> {
        let Seating { room, first, .. } = self.seating;
        let expected = expected_rows(daily);
        let spare = expected.max(room / LEAST_FREE_PART);
        let wanted = (called + expected).min(first);
        match (first, room) {
            (0, _) => None,
            (_, room) if room < (called + spare).min(room_for(first, first)) => Some(spare),
            (_, room) if room > SPRAWL * room_for(wanted, first) => Some(expected),
            _ => None,
        }
    }

    fn clear(&self, world: &World) {
        [&self.cells, &self.seats].into_iter().for_each(|table| {
            world.clear_rows(table, table.layout.spans().into(), 0..table.stride);
        });
    }

    pub(super) fn joined(
        &self,
        own: &Mirror,
        cells: &Mirror,
        seats: &Mirror,
        logical: &TableLayout,
    ) -> Mirror {
        let listed = |column| own.layout.lists(column) || cells.layout.lists(column);
        let layout = logical.retain(listed).packed();
        let seated = self.seating.seated(&seats.words);
        layout
            .strips()
            .fold(Mirror::empty(layout.clone(), own.stride, own.rows), {
                |mut joined, (span, key)| {
                    let target = joined.strip_mut(span.column, key);
                    let [ours, seated_apart] =
                        [&own.layout, &cells.layout].map(|layout| layout.holds(span.column, key));
                    match (ours, seated_apart) {
                        (true, _) => target.copy_from_slice(own.strip(span.column, key)),
                        (false, true) => self.seating.spread(
                            &seated,
                            span.words as usize,
                            cells.strip(span.column, key),
                            target,
                        ),
                        (false, false) => {}
                    }
                    joined
                }
            })
    }

    pub fn found(&self, device: &Device, rows: &[u32]) -> CubeTensor {
        let found = device.empty(rows.len());
        dispatch(
            device,
            find_seats,
            Tiling::items(rows.len()),
            FindInputLaunch {
                rows: device.tensor(rows).buffer_arg(),
                found: found.buffer_arg(),
                seating: self.launch(),
                count: rows.len() as u32,
            },
        );
        found
    }

    fn grown(&self, growth: &Growth, table: &TableStore, first: usize) -> [Growth; 2] {
        let rows = self.seating.room + growth.rows - first;
        let capacity = growth.capacity(table);
        let cells = (self.seating.room + capacity - first).max(self.cells.stride);
        [
            Growth::named(self.part.name, rows).holding(cells),
            Growth::named(self.part.seats, growth.rows).holding(capacity),
        ]
    }

    fn held(&self, device: &Device) -> Result<Held> {
        let first = self.seating.first;
        let words = ScanHierarchy::new(0, first, device.workgroup(), 1).end;
        let places = device.empty(words.max(1));
        dispatch(
            device,
            mark_held,
            Tiling::items(first),
            HeldInputLaunch {
                cells: self.cells.buffer.buffer_arg(),
                seats: self.seats.buffer.buffer_arg(),
                places: places.buffer_arg(),
                base: self.cells.base as u32,
                stride: self.cells.stride as u32,
                seats_base: self.seats.base as u32,
                rows: first as u32,
                spans: self.cells.layout.spans().into(),
            },
        );
        scan(device, &places, 0, first);
        Ok(Held {
            rows: match first {
                0 => 0,
                _ => device.read_range(&places, first - 1, 1)?[0] as usize,
            },
            places,
        })
    }

    fn reseated(&self, device: &Device, arriving: usize, called: usize) -> Result<[Store; 2]> {
        let held = self.held(device)?;
        let missed = self.called(device)?.saturating_sub(self.seating.room);
        let wanted = (held.rows + arriving).min(self.seating.first).max(called);
        let next = Seating {
            room: room_for(wanted, self.seating.first),
            ..self.seating
        };
        let stores = next.laid(device, self.shape(), self.part);
        let [cells, seats] = [&stores[0].tables()[0], &stores[1].tables()[0]];
        let sources = device.empty(cells.rows);
        device.clear(&sources);
        dispatch(
            device,
            reseat_rows,
            Tiling::items(next.first.max(next.standing())),
            ReseatInputLaunch {
                seats: self.seats.buffer.buffer_arg(),
                places: held.places.buffer_arg(),
                next: seats.buffer.buffer_arg(),
                sources: sources.buffer_arg(),
                seats_base: self.seats.base as u32,
                rows: next.first as u32,
                standing: next.standing() as u32,
                room: self.seating.room as u32,
                next_room: next.room as u32,
            },
        );
        RowCopy {
            source: &self.cells,
            target: cells,
            rows: cells.rows,
            places: Places::From(&sources),
        }
        .run(device);
        let called = match missed {
            0 => held.rows + 1,
            _ => next.room + missed,
        };
        count_from(device, &stores[1].tables()[1], called);
        Ok(stores)
    }

    fn furnished<'b>(
        &self,
        device: &Device,
        strip: &dyn Fn(ColumnId, u32) -> Cow<'b, [u32]>,
    ) -> [Store; 2] {
        let whole = self.cells.layout.whole();
        let strips = || whole.strips();
        let first = self.seating.first;
        let holds = strips().fold(vec![false; first], |mut holds, (span, key)| {
            strip(span.column, key)
                .chunks_exact(span.words as usize)
                .zip(&mut holds)
                .for_each(|(words, holds)| *holds |= words.iter().any(|&word| word != 0));
            holds
        });
        let seated = holds
            .iter()
            .enumerate()
            .filter(|(_, holds)| **holds)
            .zip(1..)
            .map(|((row, _), seat)| Seated { row, seat })
            .collect::<Vec<_>>();
        let next = Seating {
            room: room_for(seated.len(), first).max(self.seating.room),
            ..self.seating
        };
        let stores = next.laid(device, self.shape(), self.part);
        let [cells, seats] = [&stores[0].tables()[0], &stores[1].tables()[0]];
        cells.pour(device, |span, key| {
            let width = span.value_words() as usize;
            let mut held = vec![0; cells.rows * width];
            next.gather(&seated, width, &strip(span.column, key), &mut held);
            held.into()
        });
        let mut map = seats.mirror();
        seated.iter().for_each(|&Seated { row, seat }| {
            map.words[row] = seat as u32;
        });
        seats.write(device, &map);
        count_from(device, &stores[1].tables()[1], seated.len() + 1);
        stores
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct SeatUse {
    called: usize,
    daily: usize,
}

impl SeatUse {
    fn after(self, called: usize) -> Self {
        let taken = called.saturating_sub(self.called);
        Self {
            called,
            daily: taken.max(self.daily - self.daily.div_ceil(FADING_PART)),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rewound {
    Alike,
    Roomier,
}

#[derive(Clone, Debug, Default)]
pub struct Shortfall {
    pub(super) called: BTreeMap<&'static str, usize>,
    pub(super) outgrown: BTreeSet<ColumnId>,
}

struct Held {
    places: CubeTensor,
    rows: usize,
}

fn count_from(device: &Device, count: &TableStore, next: usize) {
    patch_words(
        device,
        &count.buffer,
        &[WordPatch {
            at: count.base as u32,
            value: next as u32,
        }],
    );
}

#[derive(CubeType, CubeLaunch)]
struct FindInput {
    rows: Words,
    found: Words,
    seating: SeatingInput,
    count: u32,
}

#[system(threads)]
fn find_seats(input: Config<FindInput>, members: Members) {
    let mut input = input.value;
    if members.item < input.count {
        let seat = input.seating.seat(input.rows.get(members.item));
        input.found.set(members.item, seat);
    }
}

#[derive(CubeType, CubeLaunch)]
struct SeatInput {
    rows: Words,
    seating: SeatingInput,
    faults: Faults,
    count: u32,
}

#[system(threads)]
fn seat_rows(input: Config<SeatInput>, members: Members) {
    let mut input = input.value;
    if members.item < input.count {
        input
            .seating
            .occupy(input.rows.get(members.item), false, &mut input.faults);
    }
}

#[derive(CubeType, CubeLaunch)]
struct SeatPatchInput {
    patches: Words,
    cells: Words,
    seating: SeatingInput,
    base: u32,
    stride: u32,
    count: u32,
}

#[system(threads)]
fn patch_seats(input: Config<SeatPatchInput>, members: Members) {
    let mut input = input.value;
    if members.item < input.count {
        let patch = input
            .patches
            .window(comptime!(PATCH_WORDS as u32) * members.item);
        let seat = input.seating.seat(patch.get(0u32));
        let words = patch.get(2u32);
        let at = input.base + patch.get(1u32) * input.stride + seat * words;
        if seat > 0 {
            input.cells.set(at, patch.get(3u32));
            if words > 1 {
                input.cells.set(at + 1, patch.get(4u32));
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct HeldInput {
    cells: Words,
    seats: Words,
    places: Words,
    base: u32,
    stride: u32,
    seats_base: u32,
    rows: u32,
    #[cube(comptime)]
    spans: Arc<[ColumnSpan]>,
}

#[system(threads)]
fn mark_held(input: Config<HeldInput>, members: Members) {
    let mut input = input.value;
    if members.item < input.rows {
        let seat = input.seats.get(input.seats_base + members.item);
        let mut held = 0u32;
        if seat > 0 {
            #[unroll]
            for at in 0..comptime!(input.spans.len()) {
                let span = comptime!(input.spans[at]);
                for key in 0..comptime!(span.keys()) {
                    let cell = cell_word(span, input.base, input.stride, seat, key);
                    #[unroll]
                    for word in 0..comptime!(span.words) {
                        held |= input.cells.get(cell + word);
                    }
                }
            }
        }
        input.places.set(members.item, u32::cast_from(held != 0));
    }
}

#[derive(CubeType, CubeLaunch)]
struct ReseatInput {
    seats: Words,
    places: Words,
    next: Words,
    sources: Words,
    seats_base: u32,
    rows: u32,
    standing: u32,
    room: u32,
    next_room: u32,
}

#[system(threads)]
fn reseat_rows(input: Config<ReseatInput>, members: Members) {
    let mut input = input.value;
    let item = members.item;
    if item < input.rows {
        let place = input.places.get(item);
        let mut before = 0u32;
        if item > 0 {
            before = input.places.get(item - 1);
        }
        if place > before {
            input.next.set(item, place);
            input
                .sources
                .set(place, input.seats.get(input.seats_base + item));
        }
    }
    if item < input.standing {
        input.sources.set(input.next_room + item, input.room + item);
    }
}

impl World {
    pub(crate) fn home(&self, column: ColumnId) -> &TableStore {
        let ColumnId { table, name } = column;
        let homes = self.tables.homes(column).collect::<Vec<_>>();
        match homes.as_slice() {
            [home] => home,
            [] => panic!("no module declares {table}::{name}"),
            _ => panic!("the keys of {table}::{name} lie in two places"),
        }
    }

    pub(super) fn home_of(&self, column: ColumnId, key: u32) -> &TableStore {
        self.tables
            .homes(column)
            .find(|home| home.layout.holds(column, key))
            .unwrap_or_else(|| panic!("{}::{} has no key {key}", column.table, column.name))
    }

    pub(super) fn named_homes(&self, column: ColumnId) -> impl Iterator<Item = &'static str> {
        self.tables.homes(column).map(|home| home.schema.name)
    }

    pub(crate) fn bound_for(&self, column: ColumnId) -> impl Iterator<Item = &'static str> {
        let part = self.tables.partition(column).map(|held| held.part);
        std::iter::once(column.table)
            .chain(part.into_iter().flat_map(|part| [part.name, part.store]))
    }

    pub(super) fn settled_with(&self, column: ColumnId) -> impl Iterator<Item = ColumnId> {
        let part = self.tables.partition(column).map(|held| held.part);
        std::iter::once(column).chain(
            part.into_iter()
                .flat_map(|part| [part.seat(), part.count()]),
        )
    }

    pub fn table_words(&self, name: &str) -> usize {
        let parts = self.tables.partitions(name);
        self.table(name).words() + parts.map(|part| part.words()).sum::<usize>()
    }

    fn divided(&self) -> Vec<&'static str> {
        self.tables
            .values()
            .filter(|table| !table.schema.parts.is_empty())
            .map(|table| table.schema.name)
            .collect()
    }

    fn opened(&self, table: &TableStore, part: PartSchema) -> [Store; 2] {
        let shape = TableShape::over(table.schema.part(&part), &self.extents);
        let first = first_standing(&self.tables, part, table.rows);
        let seating = Seating {
            rows: table.rows,
            capacity: table.stride,
            first,
            room: room_for(0, first),
        };
        let stores = seating.laid(&self.device, shape, part);
        count_from(&self.device, &stores[1].tables()[1], 1);
        stores
    }

    pub(super) fn divide(&mut self) {
        self.divided().into_iter().for_each(|name| {
            let table = self.table(name);
            let parts = table.schema.parts.clone();
            let opened = parts
                .iter()
                .filter(|part| !self.tables.contains_key(part.name))
                .map(|&part| self.opened(table, part))
                .collect();
            self.seat_parts(&parts, opened);
        });
        let kept = self
            .kept()
            .flat_map(|table| &table.schema.parts)
            .flat_map(|part| [part.name, part.store])
            .collect::<Vec<_>>();
        kept.into_iter().for_each(|owner| self.archive.keep(owner));
    }

    fn seat_parts(&mut self, parts: &[PartSchema], stores: Vec<[Store; 2]>) {
        let [cells, seats]: [Vec<Store>; 2] = stores
            .into_iter()
            .map(|[cells, seats]| (cells, seats))
            .unzip::<_, _, Vec<_>, Vec<_>>()
            .into();
        let owner = seats.first().map(Store::owner);
        let seats = seats
            .into_iter()
            .flat_map(Store::into_tables)
            .collect::<Tables>();
        let held = parts
            .iter()
            .flat_map(|part| [part.seats, part.taken])
            .filter_map(|name| seats.get(name).or(self.tables.get(name)).cloned())
            .collect::<Vec<_>>();
        let gathered = owner.map(|owner| Store::gathered(&self.device, owner, held));
        cells
            .into_iter()
            .chain(gathered)
            .for_each(|store| self.install(store));
    }

    fn install(&mut self, store: Store) {
        let tables = self.rewritten(store).into_iter();
        tables.for_each(|table| self.tables.insert(table));
    }

    pub(super) fn with_parts(&self, growths: &[Growth]) -> Vec<Growth> {
        growths
            .iter()
            .flat_map(|growth| {
                let table = self.table(growth.table);
                let partitions = self.tables.partitions(growth.table);
                let parts = partitions.flat_map(|partition| {
                    let first = first_standing(&self.tables, partition.part, growth.rows);
                    partition.grown(growth, table, first)
                });
                std::iter::once(*growth).chain(parts).collect::<Vec<_>>()
            })
            .collect()
    }

    fn reseat(
        &mut self,
        name: &str,
        arriving: impl Fn(&Partition) -> Result<Option<usize>>,
    ) -> Result<()> {
        let stores = self
            .tables
            .partitions(name)
            .map(|partition| {
                let called = self.called.get(partition.part.name).copied();
                arriving(&partition)?
                    .map(|arriving| {
                        partition.reseated(&self.device, arriving, called.unwrap_or_default())
                    })
                    .transpose()
            })
            .collect::<Result<Vec<_>>>()?;
        let parts = self.table(name).schema.parts.clone();
        let stores = stores.into_iter().flatten().collect::<Vec<_>>();
        let reseated = stores
            .iter()
            .map(|[cells, _]| cells.owner())
            .collect::<BTreeSet<_>>();
        self.seat_parts(&parts, stores);
        let used = self
            .tables
            .partitions(name)
            .filter(|partition| reseated.contains(partition.part.name))
            .map(|partition| Ok((partition.part.name, partition.called(&self.device)?)))
            .collect::<Result<Vec<_>>>()?;
        used.into_iter().for_each(|(part, called)| {
            self.seat_use.entry(part).or_default().called = called;
        });
        Ok(())
    }

    pub fn expect_daily_rows<C: ColumnMarker>(&mut self, rows: usize) {
        let share = self
            .tables
            .get(C::ID.table)
            .and_then(|table| table.schema.column(C::ID))
            .and_then(|column| column.share);
        if let Some(share) = share {
            self.seat_use.entry(share.part).or_default().daily = rows;
        }
    }

    pub(super) fn tidy(&mut self) -> Result<()> {
        self.divided().into_iter().try_for_each(|name| {
            let used = self
                .tables
                .partitions(name)
                .map(|partition| {
                    let part = partition.part.name;
                    let called = partition.called(&self.device)?;
                    let opened = SeatUse { called, daily: 0 };
                    let held = self.seat_use.get(part).copied().unwrap_or(opened);
                    Ok((part, held.after(called)))
                })
                .collect::<Result<Vec<_>>>()?;
            self.seat_use.extend(used);
            let used = self.seat_use.clone();
            self.reseat(name, |partition| {
                Ok(partition.unfit(used[partition.part.name]))
            })
        })
    }

    pub(super) fn overrun(&self) -> Result<BTreeMap<&'static str, usize>> {
        let partitions = self.divided().into_iter();
        let called = partitions
            .flat_map(|name| self.tables.partitions(name))
            .map(|partition| {
                let called = partition.called(&self.device)?;
                let over = called > partition.seating.room;
                Ok(over.then_some((partition.part.name, called)))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(called.into_iter().flatten().collect())
    }

    pub(super) fn widen(&mut self, overrun: BTreeMap<&'static str, usize>) -> Result<()> {
        overrun.into_iter().for_each(|(part, called)| {
            let held = self.called.entry(part).or_default();
            *held = called.max(*held);
        });
        let called = self.called.clone();
        self.divided().into_iter().try_for_each(|name| {
            self.reseat(name, |partition| {
                Ok(called.get(partition.part.name).map(|_| 0))
            })
        })
    }

    pub(super) fn unseat(&mut self, names: &BTreeSet<&'static str>) {
        let parts = names
            .iter()
            .filter_map(|name| self.tables.get(name))
            .flat_map(|table| &table.schema.parts)
            .flat_map(|part| [part.name, part.seats, part.taken])
            .collect::<Vec<_>>();
        parts.into_iter().for_each(|name| self.tables.remove(name));
    }

    #[cfg(any(test, feature = "testing"))]
    pub fn make_room(&mut self) -> Result<()> {
        self.divided()
            .into_iter()
            .try_for_each(|name| self.reseat(name, |partition| Ok(Some(partition.seating.first))))
    }

    pub(super) fn compact(&mut self, name: &str) -> Result<()> {
        self.reseat(name, |_| Ok(Some(0)))
    }

    pub(super) fn vacate(&self, name: &str) {
        self.tables
            .partitions(name)
            .for_each(|partition| partition.clear(self));
    }

    pub(super) fn furnish<'a>(
        &mut self,
        name: &str,
        strip: &dyn Fn(ColumnId, u32) -> Cow<'a, [u32]>,
    ) {
        let outgrown = self.tables.partitions(name).flat_map(|partition| {
            let strips = partition.cells.layout.strips();
            strips
                .filter(|(span, key)| span.outgrown(&strip(span.column, *key)))
                .map(|(span, _)| span.column)
                .collect::<Vec<_>>()
        });
        self.hold_whole(&outgrown.collect());
        let partitions = self.tables.partitions(name);
        let stores = partitions
            .map(|partition| partition.furnished(&self.device, strip))
            .collect::<Vec<_>>();
        let parts = self.table(name).schema.parts.clone();
        self.seat_parts(&parts, stores);
    }

    fn housed<'a>(
        &self,
        patches: &'a [TickPatch],
    ) -> impl Iterator<Item = (&TableStore, ColumnPatches<'a>)> {
        ColumnPatches::grouped(patches).flat_map(move |patches| {
            let ColumnPatches { column, .. } = patches;
            let kept = self
                .tables
                .homes(column)
                .next()
                .and_then(|home| home.layout.kept(column))
                .unwrap_or_default();
            patches
                .lying_together(kept)
                .map(move |patches| (self.home_of(column, patches.patches[0].key), patches))
        })
    }

    pub fn amend(&mut self, patches: &[TickPatch]) -> Result<()> {
        let outgrown = self
            .housed(patches)
            .filter(|(home, patches)| patches.outgrow(home))
            .map(|(_, patches)| patches.column)
            .collect();
        self.hold_whole(&outgrown);
        let tables = self.housed(patches).fold(
            BTreeMap::<&'static str, Vec<ColumnPatches>>::new(),
            |mut tables, (home, patches)| {
                tables.entry(home.schema.name).or_default().push(patches);
                tables
            },
        );
        tables
            .into_iter()
            .try_for_each(|(name, patches)| match self.divided_into(name) {
                Some(table) => self.amend_part(table, name, &patches),
                None => {
                    self.amend_table(name, &patches);
                    Ok(())
                }
            })
    }

    fn divided_into(&self, part: &str) -> Option<&'static str> {
        self.divided().into_iter().find(|name| {
            let parts = &self.table(name).schema.parts;
            parts.iter().any(|held| held.name == part)
        })
    }

    fn amend_table(&self, name: &str, columns: &[ColumnPatches]) {
        let table = self.table(name);
        let words = columns
            .iter()
            .flat_map(|patches| patches.words(table))
            .collect::<Vec<_>>();
        patch_words(&self.device, &table.buffer, &words);
        self.wrote(&columns.iter().map(|patches| patches.column).collect());
    }

    fn amend_part(&mut self, table: &str, part: &str, columns: &[ColumnPatches]) -> Result<()> {
        let device = self.device.clone();
        let arriving = |partition: &Partition| {
            columns
                .iter()
                .flat_map(|column| column.patches)
                .filter(|patch| patch.value != 0)
                .filter(|patch| (patch.row as usize) < partition.seating.first)
                .map(|patch| patch.row)
                .collect::<BTreeSet<_>>()
        };
        self.reseat(table, |partition| {
            match (partition.part.name == part, arriving(partition).len()) {
                (false, _) | (true, 0) => Ok(None),
                (true, rows) => partition.short(&device, rows),
            }
        })?;
        self.tables
            .partitions(table)
            .filter(|partition| partition.part.name == part)
            .for_each(|partition| {
                let arriving = arriving(&partition).into_iter().collect::<Vec<_>>();
                self.patch_partition(&partition, &arriving, columns);
                let written = [partition.part.seat(), partition.part.count()];
                self.wrote(&partition.cells.columns().chain(written).collect());
            });
        Ok(())
    }

    fn patch_partition(&self, partition: &Partition, arriving: &[u32], columns: &[ColumnPatches]) {
        let device = &self.device;
        if !arriving.is_empty() {
            dispatch(
                device,
                seat_rows,
                Tiling::items(arriving.len()),
                SeatInputLaunch {
                    rows: device.tensor(arriving).buffer_arg(),
                    seating: partition.launch(),
                    faults: FaultsLaunch::bound(self.faults.buffer_arg(), self.fault_kinds.clone()),
                    count: arriving.len() as u32,
                },
            );
        }
        let words = columns
            .iter()
            .flat_map(|column| {
                let span = partition.cells.layout.span(column.column);
                column.patches.iter().flat_map(move |patch| {
                    let [low, high] = patch.halves();
                    let start = span.start + span.slot(patch.key) * span.words;
                    [patch.row, start, span.words, low, high]
                })
            })
            .collect::<Vec<_>>();
        let count = words.len() / PATCH_WORDS;
        dispatch(
            device,
            patch_seats,
            Tiling::items(count),
            SeatPatchInputLaunch {
                patches: device.tensor(&words).buffer_arg(),
                cells: partition.cells.buffer.buffer_arg(),
                seating: partition.launch(),
                base: partition.cells.base as u32,
                stride: partition.cells.stride as u32,
                count: count as u32,
            },
        );
    }

    pub fn read_cells(&self, runs: &[CellRun]) -> Result<Vec<Vec<u32>>> {
        let stored = runs
            .iter()
            .map(|run| StoredRun::of(self, run))
            .collect::<Vec<_>>();
        let seats = stored
            .iter()
            .filter_map(StoredRun::seats)
            .collect::<BTreeMap<_, _>>();
        let cells = stored.iter().map(|stored| &stored.cells);
        let mut words = self.device.read_pieces(cells.chain(seats.values()))?;
        let seated = words.split_off(stored.len());
        let seats = seats.into_keys().zip(seated).collect::<SeatWords>();
        Ok(stored
            .iter()
            .zip(words)
            .map(|(stored, held)| stored.unpacked(held, &seats))
            .collect())
    }

    pub fn excerpt(
        &self,
        name: &str,
        rows: Vec<u32>,
        listed: impl Fn(ColumnId) -> bool,
    ) -> Excerpt {
        let table = self.table(name);
        let columns = table.schema.logical(&self.extents).retain(listed);
        Excerpt::joined(table, self.tables.partitions(name), rows, columns)
    }
}
