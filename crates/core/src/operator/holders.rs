use crate::{
    record,
    stream::{Record, StreamStore, Strip, starts},
    system,
    table::{ColumnId, ColumnSpan},
    world::TableStore,
};
use anyhow::{Context, Result};
use bad_econ_compute::{
    Device,
    gpu::device::WordRange,
    parallel::{ScanMode, scan_prefix},
    storage::tiles::Words,
    system::{AsBufferArg, Config, Members, Tiling, dispatch},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

const SEAT_WORDS: u32 = 2;
const FLAGGED_ROWS: usize = 1 << 17;

#[record]
pub struct Holder {
    pub row: u32,
}

#[derive(CubeType, CubeLaunch)]
struct Holdings {
    table: Words,
    base: u32,
    stride: u32,
    rows: u32,
    #[cube(comptime)]
    column: ColumnSpan,
}

#[derive(CubeType, CubeLaunch)]
struct FlagInput {
    holdings: Holdings,
    lists: Words,
    pitch: u32,
    records: u32,
}

#[derive(CubeType, CubeLaunch)]
struct MarkInput {
    holdings: Holdings,
    marks: Words,
    tiles: u32,
    all: u32,
    #[cube(comptime)]
    mode: ScanMode,
}

#[derive(CubeType, CubeLaunch)]
struct SeatInput {
    marks: Words,
    seats: Words,
    lists: Words,
    tiles: u32,
    all: u32,
}

#[derive(CubeType)]
struct Lane {
    key: u32,
    first: u32,
    mask: u32,
    rank: u32,
}

#[cube]
impl Lane {
    fn of(tiles: u32, all: u32, members: &Members) -> Lane {
        let place = members.group % tiles * members.width + members.unit;
        Lane {
            key: members.group / tiles,
            first: place * comptime!(u32::BITS),
            mask: all + members.item,
            rank: all + all * members.width + members.item,
        }
    }
}

#[cube]
impl Holdings {
    fn holds(&self, key: u32, row: u32) -> bool {
        let width = comptime!(self.column.words);
        let column = self.base + (comptime!(self.column.start) + key * width) * self.stride;
        let mut held = 0u32;
        #[unroll]
        for word in 0..width {
            held |= self.table.get(column + row * width + word);
        }
        held != 0
    }

    fn mask(&self, lane: &Lane) -> u32 {
        let mut mask = 0u32;
        let past = min(lane.first + comptime!(u32::BITS), self.rows);
        for row in min(lane.first, past)..past {
            mask |= u32::cast_from(self.holds(lane.key, row)) << (row - lane.first);
        }
        mask
    }
}

#[system(threads)]
fn flag_holders(input: Config<FlagInput>, members: Members) {
    let mut input = input.value;
    let rows = input.holdings.rows;
    let key = members.item / rows;
    if key < comptime!(input.holdings.column.keys()) {
        let row = members.item % rows;
        let flag = key * input.pitch + row;
        let held = input.holdings.holds(key, row);
        input.lists.set(flag, u32::cast_from(held));
        input.lists.set(flag + input.records, row);
    }
}

#[system(threads)]
fn mark_holders(input: Config<MarkInput>, members: Members) {
    let mut input = input.value;
    let lane = Lane::of(input.tiles, input.all, &members);
    let mut mask = 0u32;
    if members.group < input.all {
        mask = input.holdings.mask(&lane);
    }
    let held = mask.count_ones();
    let placed = scan_prefix(held, comptime!(input.mode), &members);
    if members.group < input.all {
        input.marks.set(lane.mask, mask);
        input.marks.set(lane.rank, placed.inclusive - held);
        if members.unit == 0 {
            input.marks.set(members.group, placed.total);
        }
    }
}

#[system(threads)]
fn seat_holders(input: Config<SeatInput>, members: Members) {
    let mut input = input.value;
    if members.group < input.all {
        let lane = Lane::of(input.tiles, input.all, &members);
        let mask = input.marks.get(lane.mask);
        let mut next = input.marks.get(lane.rank);
        let flags = input.seats.get(members.group * comptime!(SEAT_WORDS));
        let rows = input.seats.get(members.group * comptime!(SEAT_WORDS) + 1);
        for bit in 0..comptime!(u32::BITS) {
            if (mask >> bit) & 1 == 1 {
                input.lists.set(flags + next, 1u32);
                input.lists.set(rows + next, lane.first + bit);
                next += 1;
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Precision {
    Flagged,
    Exact,
}

impl Precision {
    fn of(rows: usize) -> Self {
        match rows {
            1..=FLAGGED_ROWS => Self::Flagged,
            _ => Self::Exact,
        }
    }
}

enum Roll {
    Flagged(Vec<StreamStore>),
    Exact(Marked),
}

impl Roll {
    fn held(&self) -> Option<WordRange<'_>> {
        match self {
            Self::Flagged(_) => None,
            Self::Exact(marked) => Some(marked.held()),
        }
    }
}

pub struct Holders<'a> {
    pub table: &'a TableStore,
    pub column: ColumnId,
}

struct Marked {
    marks: CubeTensor,
    tiles: usize,
    all: usize,
}

impl Holders<'_> {
    pub fn list(device: &Device, holders: &[Self]) -> Result<Vec<Vec<StreamStore>>> {
        Self::list_as(device, holders, Precision::of)
    }

    fn list_as(
        device: &Device,
        holders: &[Self],
        precision: fn(usize) -> Precision,
    ) -> Result<Vec<Vec<StreamStore>>> {
        let rolls = holders
            .iter()
            .map(|holders| match precision(holders.table.rows) {
                Precision::Flagged => Roll::Flagged(holders.flag(device)),
                Precision::Exact => Roll::Exact(holders.mark(device)),
            })
            .collect::<Vec<_>>();
        let mut held = device
            .read_batch(rolls.iter().filter_map(Roll::held))?
            .into_iter();
        rolls
            .into_iter()
            .map(|roll| match roll {
                Roll::Flagged(lists) => Ok(lists),
                Roll::Exact(marked) => {
                    let held = held
                        .next()
                        .context("every marked table reports its holders")?;
                    Ok(marked.seat(device, &held))
                }
            })
            .collect()
    }

    fn holdings(&self) -> HoldingsLaunch {
        HoldingsLaunch {
            table: self.table.buffer.buffer_arg(),
            base: self.table.base as u32,
            stride: self.table.stride as u32,
            rows: self.table.rows as u32,
            column: self.table.layout.span(self.column),
        }
    }

    fn flag(&self, device: &Device) -> Vec<StreamStore> {
        let rows = self.table.rows;
        let keys = self.table.layout.span(self.column).keys() as usize;
        let raw = StreamStore::raw_words(Holder::WORDS, rows);
        let strip = Strip::new(device, std::iter::repeat_n(raw, keys));
        let lists = (0..keys)
            .map(|key| StreamStore::over(strip.part(key), "holders", Holder::WORDS, rows, 0))
            .collect::<Vec<_>>();
        lists.first().into_iter().for_each(|first| {
            dispatch(
                device,
                flag_holders,
                Tiling::over(rows * keys, device.workgroup()),
                FlagInputLaunch {
                    holdings: self.holdings(),
                    lists: strip.words.buffer_arg(),
                    pitch: strip.start(keys.min(2) - 1) as u32,
                    records: first.records_start() as u32,
                },
            );
        });
        lists
    }

    fn mark(&self, device: &Device) -> Marked {
        let column = self.table.layout.span(self.column);
        let width = device.workgroup();
        let tiles = self
            .table
            .rows
            .div_ceil((width * u32::BITS) as usize)
            .max(1);
        let all = tiles * column.keys() as usize;
        let marks = device.empty(all + 2 * all * width as usize);
        dispatch(
            device,
            mark_holders,
            Tiling::over(all * width as usize, width),
            MarkInputLaunch {
                holdings: self.holdings(),
                marks: marks.buffer_arg(),
                tiles: tiles as u32,
                all: all as u32,
                mode: ScanMode::new(device),
            },
        );
        Marked { marks, tiles, all }
    }
}

impl Marked {
    fn held(&self) -> WordRange<'_> {
        WordRange::prefix(&self.marks, self.all)
    }

    fn seat(&self, device: &Device, held: &[u32]) -> Vec<StreamStore> {
        let firsts = held
            .chunks_exact(self.tiles)
            .map(|held| starts(held.iter().map(|&rows| rows as usize)))
            .collect::<Vec<_>>();
        let counts = || firsts.iter().map(|firsts| firsts[self.tiles]);
        let strip = Strip::new(
            device,
            counts().map(|rows| StreamStore::raw_words(Holder::WORDS, rows)),
        );
        let lists = counts()
            .enumerate()
            .map(|(key, rows)| match rows {
                0 => StreamStore::vacant::<Holder>(device),
                _ => StreamStore::over(strip.part(key), "holders", Holder::WORDS, rows, 0),
            })
            .collect::<Vec<_>>();
        let seats = firsts
            .iter()
            .zip(&lists)
            .enumerate()
            .flat_map(|(key, (firsts, list))| {
                let flags = strip.start(key);
                firsts[..self.tiles]
                    .iter()
                    .flat_map(move |first| [flags + first, flags + list.records_start() + first])
            })
            .map(|seat| seat as u32)
            .collect::<Vec<_>>();
        let width = device.workgroup();
        dispatch(
            device,
            seat_holders,
            Tiling::over(self.all * width as usize, width),
            SeatInputLaunch {
                marks: self.marks.buffer_arg(),
                seats: device.tensor(&seats).buffer_arg(),
                lists: strip.words.buffer_arg(),
                tiles: self.tiles as u32,
                all: self.all as u32,
            },
        );
        lists
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Ticks, table,
        table::{ColumnMarker, Key, KeyCount},
    };
    use bad_econ_compute::testing::device;

    const GOODS: u32 = 5;

    pub struct Good;

    impl Key for Good {
        const COUNT: KeyCount = KeyCount::Fixed(GOODS);
    }

    pub struct Ware;

    impl Key for Ware {
        const COUNT: KeyCount = KeyCount::Fixed(0);
    }

    #[table]
    pub struct Cellar {
        shelf: u32,
        stock: Indexed<Ware, Ticks>,
    }

    #[table]
    pub struct Pantry {
        shelf: u32,
        stock: Indexed<Good, Ticks>,
    }

    fn stock(row: usize, good: u32) -> u64 {
        match (good, row % 7) {
            (0, _) | (3, 0..=5) => 0,
            (1, _) => 1,
            (2, rest) => (rest as u64) << 33,
            (_, rest) => u64::from(rest == 6 || row.is_multiple_of(1_000)),
        }
    }

    fn listed(device: &Device, list: &StreamStore) -> Result<Vec<u32>> {
        let words = device.read(&list.words)?;
        let rows = &words[list.records_start()..][..list.capacity];
        let flagged = words.iter().zip(rows).filter(|&(&flag, _)| flag == 1);
        Ok(flagged.map(|(_, &row)| row).collect())
    }

    #[test]
    fn every_key_lists_the_rows_that_hold_it_in_order_on_gpu() -> Result<()> {
        let device = device(64)?;
        let pantries = [1usize, 31, 64, 5_000, 70_000].map(|rows| {
            TableStore::filled::<Pantry, PantryMirror, _>(&device, 0..rows, |pantries, row, _| {
                pantries.set_shelf(row, 1);
                (0..GOODS)
                    .for_each(|good| pantries.set_stock(row, good as usize, stock(row, good)));
            })
        });
        let holders = pantries.each_ref().map(|table| Holders {
            table,
            column: pantry::stock::ID,
        });
        let exact = Holders::list_as(&device, &holders, |_| Precision::Exact)?;
        let flagged = Holders::list_as(&device, &holders, |_| Precision::Flagged)?;
        let lists = exact.iter().zip(&flagged);
        pantries
            .iter()
            .zip(lists)
            .try_for_each(|(pantry, (exact, flagged))| {
                assert_eq!([exact.len(), flagged.len()], [GOODS as usize; 2]);
                (0..GOODS).zip(exact.iter().zip(flagged)).try_for_each(
                    |(good, (exact, flagged))| {
                        let expected = (0..pantry.rows)
                            .filter(|&row| stock(row, good) > 0)
                            .map(|row| row as u32)
                            .collect::<Vec<_>>();
                        assert_eq!(exact.capacity, expected.len());
                        assert_eq!(flagged.capacity, pantry.rows);
                        assert!(listed(&device, exact)? == expected);
                        assert!(listed(&device, flagged)? == expected);
                        Ok(())
                    },
                )
            })
    }

    #[test]
    fn a_column_without_keys_has_no_lists_on_gpu() -> Result<()> {
        let device = device(64)?;
        let table =
            TableStore::filled::<Cellar, CellarMirror, _>(&device, 0..3, |cellars, row, _| {
                cellars.set_shelf(row, 1);
            });
        [|_| Precision::Exact, |_| Precision::Flagged]
            .into_iter()
            .try_for_each(|precision: fn(usize) -> Precision| {
                let holders = Holders {
                    table: &table,
                    column: cellar::stock::ID,
                };
                assert!(Holders::list_as(&device, &[holders], precision)?[0].is_empty());
                Ok(())
            })
    }

    #[test]
    fn a_table_without_rows_lists_nobody_on_gpu() -> Result<()> {
        let device = device(64)?;
        let table = TableStore::filled::<Pantry, PantryMirror, _>(&device, 0..0, |_, _, _| {});
        let lists = Holders::list(
            &device,
            &[Holders {
                table: &table,
                column: pantry::stock::ID,
            }],
        )?;
        assert!(lists[0].iter().all(|list| list.capacity == 0));
        Ok(())
    }
}
