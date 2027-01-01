use crate::{
    index::{IndexId, IndexInput, IndexStore, OrderPlace},
    system,
    table::{ColumnSpan, Domain, Mirror, cell_word},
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

#[derive(CubeType, CubeLaunch, Clone)]
#[expand(derive(Clone))]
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
    pub fn half(&self, row: u32, #[comptime] shift: u32, #[comptime] mask: u32) -> u32 {
        let at = cell_word(self.span, self.base, self.stride, row, 0u32);
        let value = self.table.get(at + comptime!(shift / 32)) ^ comptime!(mask);
        select(
            row < self.rows,
            ((value >> comptime!(shift % 32)) & 0xffffu32) + 1,
            0u32,
        )
    }

    pub fn stored(&self, row: u32) -> u32 {
        let value = self
            .table
            .get(cell_word(self.span, self.base, self.stride, row, 0u32));
        let stored = match comptime!(self.domain) {
            Domain::Links(_) => value,
            Domain::Unbounded | Domain::Ordered { .. } | Domain::Ranked { .. } => value + 1,
            Domain::Rows(_) | Domain::Codes(_) => min(value, u32::MAX - 1) + 1,
        };
        select(row < self.rows, stored, 0u32)
    }
}

fn seat_key(domain: Domain, value: u32) -> Option<u32> {
    match domain {
        Domain::Links(_) => value.checked_sub(1),
        Domain::Unbounded | Domain::Ordered { .. } | Domain::Ranked { .. } => Some(value),
        Domain::Rows(_) | Domain::Codes(_) => Some(value.min(u32::MAX - 1)),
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
    fn before(&self, seat: Seat) -> u32 {
        seats_before::<SeatList>(self.clone(), seat, self.count)
    }

    fn holds(&self, index: u32, seat: Seat) -> bool {
        index < self.count && self.seat(index).is(seat)
    }
}

#[cube]
trait Seats: CubeType {
    fn seat(&self, index: u32) -> Seat;
}

#[cube]
impl Seats for SeatList {
    fn seat(&self, index: u32) -> Seat {
        Seat {
            key: self.words.get(index * SEAT_WORDS),
            row: self.words.get(index * SEAT_WORDS + 1),
        }
    }
}

#[cube]
impl Seats for HeldSeats {
    fn seat(&self, place: u32) -> Seat {
        let row = self.index.row(place);
        Seat {
            key: self.table.stored(row) - 1,
            row,
        }
    }
}

#[derive(CubeType)]
struct SeatProbe<S: Seats> {
    seats: S,
    seat: Seat,
}

#[cube]
impl<S: Seats> SortedProbe for SeatProbe<S> {
    fn precedes(&self, index: u32) -> bool {
        self.seats.seat(index).precedes(self.seat)
    }
}

#[cube]
fn seats_before<S: Seats>(seats: S, seat: Seat, count: u32) -> u32 {
    let probe = SeatProbe::<S> { seats, seat };
    partition_point::<SeatProbe<S>>(&probe, 0u32, count)
}

#[derive(CubeType, CubeLaunch, Clone)]
#[expand(derive(Clone))]
struct HeldSeats {
    index: IndexInput,
    table: KeyedRows,
}

#[cube]
impl HeldSeats {
    fn count(&self) -> u32 {
        self.index.count()
    }

    fn before(&self, seat: Seat) -> u32 {
        seats_before::<HeldSeats>(self.clone(), seat, self.count())
    }
}

#[derive(CubeType, CubeLaunch)]
struct RekeyInput {
    held: HeldSeats,
    leaving: SeatList,
    joining: SeatList,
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
        let held = self.held.index.held(key);
        let count =
            held + self.joining.before(closing) - joined + left - self.leaving.before(closing);
        let mut start = 0u32;
        if count > 0 {
            start = self.held.index.first(key);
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
    pub before: &'a TableStore,
    pub rows: usize,
    pub id: IndexId,
    pub moves: &'a KeyMoves,
}

impl Rekey<'_> {
    pub fn run(self, device: &Device) -> IndexStore {
        let Self {
            held,
            before,
            rows,
            id,
            moves,
        } = self;
        let rows = rows.max(1);
        let rekeyed = IndexStore {
            order: device.empty(rows + 1),
            ranges: device.empty(2 * held.domain),
            place: REKEYED,
            retained: crate::index::Retained::None,
            domain: held.domain,
        };
        dispatch(
            device,
            rekey_rows,
            Tiling::items(rows.max(held.domain)),
            RekeyInputLaunch {
                held: HeldSeatsLaunch {
                    index: held.input(),
                    table: KeyedRowsLaunch::of(before, id),
                },
                leaving: SeatListLaunch::of(device, &moves.leaving),
                joining: SeatListLaunch::of(device, &moves.joining),
                order: rekeyed.order.buffer_arg(),
                ranges: rekeyed.ranges.buffer_arg(),
                domain: rekeyed.domain as u32,
            },
        );
        rekeyed
    }
}
