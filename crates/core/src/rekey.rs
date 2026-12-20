use crate::{
    index::{IndexId, IndexStore, OrderPlace},
    system,
    table::{ColumnSpan, Domain, Mirror},
    world::TableStore,
};
use bad_econ_compute::{
    Device,
    parallel::search::{SortedProbe, SortedProbeExpand, partition_point},
    storage::tiles::Words,
    system::{AsBufferArg, Config, Members, Tiling, dispatch},
};
use cubecl::prelude::*;

const SEAT_WORDS: u32 = 2;
const REKEYED: OrderPlace = OrderPlace { first: 1, total: 0 };

#[derive(CubeType, CubeLaunch)]
pub(crate) struct KeyedRows {
    table: Words,
    base: u32,
    rows: u32,
    stride: u32,
    #[cube(comptime)]
    span: ColumnSpan,
    #[cube(comptime)]
    domain: Domain,
}

impl KeyedRowsLaunch {
    pub fn of(table: &TableStore, id: IndexId) -> Self {
        Self {
            table: table.buffer.buffer_arg(),
            base: table.base as u32,
            rows: table.rows as u32,
            stride: table.stride as u32,
            span: table.layout.span(id.column),
            domain: id.domain,
        }
    }
}

#[cube]
impl KeyedRows {
    pub fn stored(&self, row: u32) -> u32 {
        let value = self.table.get(
            self.base + comptime!(self.span.start) * self.stride + row * comptime!(self.span.words),
        );
        let stored = match comptime!(self.domain) {
            Domain::Links(_) => value,
            Domain::Rows(_) | Domain::Codes(_) | Domain::Unbounded => min(value, u32::MAX - 1) + 1,
        };
        select(row < self.rows, stored, 0u32)
    }
}

fn seat_key(domain: Domain, value: u32) -> Option<u32> {
    match domain {
        Domain::Links(_) => value.checked_sub(1),
        Domain::Rows(_) | Domain::Codes(_) | Domain::Unbounded => Some(value.min(u32::MAX - 1)),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct SeatRecord {
    key: u32,
    row: u32,
}

pub struct KeyMoves {
    leaving: Vec<SeatRecord>,
    joining: Vec<SeatRecord>,
}

impl KeyMoves {
    pub fn between(id: IndexId, rows: &[u32], before: &Mirror, after: &Mirror) -> Self {
        let span = after.layout.span(id.column);
        let key = |mirror: &Mirror, slot: usize| {
            (slot < mirror.rows)
                .then(|| {
                    seat_key(
                        id.domain,
                        mirror.words[span.word(mirror.stride, slot, [0, 0])],
                    )
                })
                .flatten()
        };
        let moved = (0..rows.len())
            .filter(|&slot| key(before, slot) != key(after, slot))
            .collect::<Vec<_>>();
        let seats = |mirror: &Mirror| {
            let mut seats = moved
                .iter()
                .filter_map(|&slot| {
                    key(mirror, slot).map(|key| SeatRecord {
                        key,
                        row: rows[slot],
                    })
                })
                .collect::<Vec<_>>();
            seats.sort_unstable();
            seats
        };
        Self {
            leaving: seats(before),
            joining: seats(after),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.leaving.is_empty() && self.joining.is_empty()
    }
}

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
struct Seat {
    key: u32,
    row: u32,
}

#[cube]
impl Seat {
    fn opening(key: u32) -> Seat {
        Seat { key, row: 0u32 }
    }

    fn precedes(self, other: Seat) -> bool {
        self.key < other.key || (self.key == other.key && self.row < other.row)
    }

    fn is(self, other: Seat) -> bool {
        self.key == other.key && self.row == other.row
    }
}

#[derive(CubeType, CubeLaunch, Clone)]
#[expand(derive(Clone))]
struct SeatList {
    words: Words,
    count: u32,
}

impl SeatListLaunch {
    fn of(device: &Device, seats: &[SeatRecord]) -> Self {
        let words = seats
            .iter()
            .map(|seat| [seat.key, seat.row])
            .collect::<Vec<_>>();
        Self {
            words: device.record_tensor(&words).buffer_arg(),
            count: seats.len() as u32,
        }
    }
}

#[cube]
impl SeatList {
    fn seat(&self, index: u32) -> Seat {
        Seat {
            key: self.words.get(index * SEAT_WORDS),
            row: self.words.get(index * SEAT_WORDS + 1),
        }
    }

    fn before(&self, seat: Seat) -> u32 {
        let probe = ListedSeat {
            list: self.clone(),
            seat,
        };
        partition_point::<ListedSeat>(&probe, 0u32, self.count)
    }

    fn holds(&self, index: u32, seat: Seat) -> bool {
        index < self.count && self.seat(index).is(seat)
    }
}

#[derive(CubeType)]
struct ListedSeat {
    list: SeatList,
    seat: Seat,
}

#[cube]
impl SortedProbe for ListedSeat {
    fn precedes(&self, index: u32) -> bool {
        self.list.seat(index).precedes(self.seat)
    }
}

#[derive(CubeType, CubeLaunch, Clone)]
#[expand(derive(Clone))]
struct HeldSeats {
    keys: Words,
    order: Words,
    ranges: Words,
    first: u32,
    total: u32,
}

#[cube]
impl HeldSeats {
    fn count(&self) -> u32 {
        self.order.get(self.total)
    }

    fn seat(&self, place: u32) -> Seat {
        let row = self.order.get(self.first + place);
        Seat {
            key: self.keys.get(row) - 1,
            row,
        }
    }

    fn before(&self, seat: Seat) -> u32 {
        let probe = HeldSeat {
            held: self.clone(),
            seat,
        };
        partition_point::<HeldSeat>(&probe, 0u32, self.count())
    }
}

#[derive(CubeType)]
struct HeldSeat {
    held: HeldSeats,
    seat: Seat,
}

#[cube]
impl SortedProbe for HeldSeat {
    fn precedes(&self, index: u32) -> bool {
        self.held.seat(index).precedes(self.seat)
    }
}

#[derive(CubeType, CubeLaunch)]
struct RekeyInput {
    table: KeyedRows,
    held: HeldSeats,
    leaving: SeatList,
    joining: SeatList,
    keys: Words,
    order: Words,
    ranges: Words,
    domain: u32,
}

#[cube]
impl RekeyInput {
    fn seat_row(&mut self, seat: Seat, place: u32) {
        self.order.set(comptime!(REKEYED.first) + place, seat.row);
    }

    fn keep(&mut self, place: u32) {
        let seat = self.held.seat(place);
        let left = self.leaving.before(seat);
        if !self.leaving.holds(left, seat) {
            let joined = self.joining.before(seat);
            self.seat_row(seat, place - left + joined);
        }
    }

    fn join(&mut self, joining: u32) {
        let seat = self.joining.seat(joining);
        let place = self.held.before(seat) - self.leaving.before(seat) + joining;
        self.seat_row(seat, place);
    }

    fn range(&mut self, key: u32) {
        let opening = Seat::opening(key);
        let closing = Seat::opening(key + 1);
        let left = self.leaving.before(opening);
        let joined = self.joining.before(opening);
        let held = self.held.ranges.get(self.domain + key) - self.held.ranges.get(key);
        let count =
            held + self.joining.before(closing) - joined + left - self.leaving.before(closing);
        let mut start = 0u32;
        if count > 0 {
            start = self.held.ranges.get(key);
            if held == 0 {
                start = self.held.before(opening);
            }
            start = start - left + joined;
        }
        self.ranges.set(key, start);
        self.ranges.set(self.domain + key, start + count);
    }
}

#[system(threads)]
fn rekey_rows(input: Config<RekeyInput>, members: Members) {
    let mut input = input.value;
    let item = members.item;
    let held = input.held.count();
    if item == 0 {
        input.order.set(
            comptime!(REKEYED.total),
            held - input.leaving.count + input.joining.count,
        );
    }
    if item < input.table.rows {
        input.keys.set(item, input.table.stored(item));
    }
    if item < held {
        input.keep(item);
    }
    if item < input.joining.count {
        input.join(item);
    }
    if item < input.domain {
        input.range(item);
    }
}

pub(crate) struct Rekey<'a> {
    pub held: &'a IndexStore,
    pub table: &'a TableStore,
    pub id: IndexId,
    pub moves: &'a KeyMoves,
}

impl Rekey<'_> {
    pub fn run(self, device: &Device) -> IndexStore {
        let Self {
            held,
            table,
            id,
            moves,
        } = self;
        let rows = table.rows.max(1);
        let rekeyed = IndexStore {
            keys: device.empty(rows),
            order: device.empty(rows + 1),
            ranges: device.empty(2 * held.domain),
            place: REKEYED,
            domain: held.domain,
        };
        dispatch(
            device,
            rekey_rows,
            Tiling::items(rows.max(held.domain)),
            RekeyInputLaunch {
                table: KeyedRowsLaunch::of(table, id),
                held: HeldSeatsLaunch {
                    keys: held.keys.buffer_arg(),
                    order: held.order.buffer_arg(),
                    ranges: held.ranges.buffer_arg(),
                    first: held.place.first,
                    total: held.place.total,
                },
                leaving: SeatListLaunch::of(device, &moves.leaving),
                joining: SeatListLaunch::of(device, &moves.joining),
                keys: rekeyed.keys.buffer_arg(),
                order: rekeyed.order.buffer_arg(),
                ranges: rekeyed.ranges.buffer_arg(),
                domain: rekeyed.domain as u32,
            },
        );
        rekeyed
    }
}
