use super::{ladder::supply, pool::Census};
use crate::{
    Ticks, record,
    stream::{FieldSpan, Part, Parts},
    system,
};
use bad_econ_compute::system::FrameArg;
use bad_econ_compute::{
    Device,
    gpu::tensor::{copy_contiguous, word_slice},
    storage::{
        layout::TICK_WORDS,
        tiles::Words,
        words::{native, ticks},
    },
    system::{AsBufferArg, Binding, Config, Members, Program, Resource, Tiling, dispatch},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

const PRECISE: u64 = 1 << 31;
const LATECOMERS: u64 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
enum Cell {
    Offered = 0,
    Stock = 2,
    Left = 4,
    Capacity = 6,
    Expected = 8,
    End = 10,
}

#[derive(CubeType, CubeLaunch, FrameArg)]
pub struct RoomView {
    table: Words,
    sellers: u32,
    stands: u32,
    stand: u32,
    skipped: u32,
}

impl Resource for RoomView {
    const NAME: &'static str = "room";
}

#[derive(CubeType)]
pub struct Opening {
    pub capacity: Ticks,
    pub stock: Ticks,
    pub expected: Ticks,
    pub offered: Ticks,
}

#[cube]
fn wide(value: u64) -> Ticks {
    ticks(u32::cast_from(value), u32::cast_from(value >> 32u64))
}

#[cube]
fn portion(amount: u64, part: u64, whole: u64) -> u64 {
    let shift = select(whole > comptime!(PRECISE), 20u64, 0u64);
    let divisor = max((whole + ((1u64 << shift) - 1u64)) >> shift, 1u64);
    select(
        amount >= whole,
        part,
        ((amount >> shift) * (part >> shift) / divisor) << shift,
    )
}

#[cube]
impl RoomView {
    fn cell(&self, stand: u32, seller: u32, #[comptime] cell: Cell) -> u32 {
        (stand * self.sellers + seller) * comptime!(Cell::End as u32) + comptime!(cell as u32)
    }

    fn capacity(&self, seller: u32) -> u64 {
        let mut capacity = 0u64;
        for stand in 0..self.stands {
            capacity = max(
                capacity,
                self.amount(stand, seller, comptime!(Cell::Capacity)),
            );
        }
        capacity
    }

    pub fn open(&mut self, owner: u32, opening: &Opening) {
        if owner >= self.skipped {
            let seller = owner - self.skipped;
            let room = self.cell(self.stand, seller, comptime!(Cell::Capacity));
            let offer = self.cell(self.stand, seller, comptime!(Cell::Offered));
            let held = self.cell(self.stand, seller, comptime!(Cell::Stock));
            let left = self.cell(self.stand, seller, comptime!(Cell::Left));
            let expected = self.cell(self.stand, seller, comptime!(Cell::Expected));
            self.table.set_amount(room, opening.capacity);
            self.table.set_amount(offer, opening.offered);
            self.table.set_amount(held, opening.stock);
            self.table.set_amount(left, opening.offered);
            self.table.set_amount(expected, opening.expected);
        }
    }

    fn amount(&self, stand: u32, seller: u32, #[comptime] cell: Cell) -> u64 {
        native(self.table.amount(self.cell(stand, seller, cell)))
    }

    fn sold(&self, stand: u32, seller: u32) -> u64 {
        self.amount(stand, seller, comptime!(Cell::Offered))
            - self.amount(stand, seller, comptime!(Cell::Left))
    }

    fn unsold(&self, stand: u32, seller: u32) -> u64 {
        self.amount(stand, seller, comptime!(Cell::Stock)) - self.sold(stand, seller)
    }

    fn awaited(&self, stand: u32, seller: u32) -> u64 {
        let expected = self.amount(stand, seller, comptime!(Cell::Expected));
        let sold = self.sold(stand, seller);
        min(expected - min(expected, sold), self.unsold(stand, seller))
    }

    fn lingering(&self, stand: u32, seller: u32) -> u64 {
        min(
            self.awaited(stand, seller),
            self.sold(stand, seller) >> comptime!(LATECOMERS),
        )
    }

    fn grant(&mut self, stand: u32, seller: u32, granted: u64) {
        let offered = self.sold(stand, seller) + granted;
        let left = self.cell(stand, seller, comptime!(Cell::Left));
        let offer = self.cell(stand, seller, comptime!(Cell::Offered));
        self.table.set_amount(left, wide(granted));
        self.table.set_amount(offer, wide(offered));
    }
}

#[record]
pub struct Stocking {
    supplies: u32,
    rows: u32,
    stand: u32,
    skipped: u32,
    counted: u32,
}

#[derive(CubeType, CubeLaunch)]
struct ShelfInput {
    room: RoomView,
    supplies: Words,
    stocked: Words,
}

#[cube]
impl ShelfInput {
    fn holds(&self, part: &Stocking, row: u32) -> bool {
        let mut holds = row < self.stocked.get(part.counted);
        if holds {
            holds = self.owner(part, row) >= part.skipped;
        }
        holds
    }

    fn owner(&self, part: &Stocking, row: u32) -> u32 {
        self.supplies.get(
            part.supplies + comptime!(FieldSpan::of::<supply::owner>().start) * part.rows + row,
        )
    }
}

#[cube]
fn amount_at(part: &Stocking, row: u32) -> u32 {
    part.supplies
        + comptime!(FieldSpan::of::<supply::amount>().start) * part.rows
        + row * comptime!(TICK_WORDS as u32)
}

#[system(threads)]
fn count_left(input: Config<ShelfInput>, part: Part<Stocking>, members: Members) {
    let mut input = input.value;
    let part = part.value;
    let row = members.item;
    if input.holds(&part, row) {
        let left = input.supplies.amount(amount_at(&part, row));
        let cell = input.room.cell(
            part.stand,
            input.owner(&part, row) - part.skipped,
            comptime!(Cell::Left),
        );
        input.room.table.set_amount(cell, left);
    }
}

#[system(threads)]
fn reshelve(input: Config<ShelfInput>, part: Part<Stocking>, members: Members) {
    let mut input = input.value;
    let part = part.value;
    let row = members.item;
    if input.holds(&part, row) {
        let left = input.room.table.amount(input.room.cell(
            part.stand,
            input.owner(&part, row) - part.skipped,
            comptime!(Cell::Left),
        ));
        input.supplies.set_amount(amount_at(&part, row), left);
    }
}

#[derive(CubeType, CubeLaunch)]
struct SplitInput {
    room: RoomView,
    tiers: Words,
    opened: u32,
}

#[cube]
impl SplitInput {
    fn held(&self, stand: u32, seller: u32, past: u32) -> u64 {
        select(
            past < self.opened,
            self.room.lingering(stand, seller),
            self.room.awaited(stand, seller),
        )
    }

    fn past(&self, first: u32) -> u32 {
        let mut past = first + 1;
        while past < self.room.stands && self.tiers.get(past) == self.tiers.get(first) {
            past += 1;
        }
        past
    }
}

#[system(threads)]
fn share_room(mut input: Config<SplitInput>, members: Members) {
    let seller = members.item;
    if seller < input.value.room.sellers {
        let stands = input.value.room.stands;
        let mut sold = 0u64;
        let mut unsold = 0u64;
        for stand in 0..stands {
            sold += input.value.room.sold(stand, seller);
            unsold += input.value.room.unsold(stand, seller);
        }
        let capacity = input.value.room.capacity(seller);
        let mut left = min(capacity - min(capacity, sold), unsold);
        let mut first = 0u32;
        while first < stands {
            let past = input.value.past(first);
            let closing = past < input.value.opened;
            let mut needed = 0u64;
            let mut idle = 0u64;
            for stand in first..past {
                let own = input.value.held(stand, seller, past);
                needed += own;
                idle += input.value.room.unsold(stand, seller) - own;
            }
            let served = min(left, needed);
            left -= served;
            let surplus = select(closing, 0u64, min(left, idle));
            left = select(closing, left, 0u64);
            for stand in first..past {
                let own = input.value.held(stand, seller, past);
                let rest = input.value.room.unsold(stand, seller) - own;
                let granted = portion(served, own, needed) + portion(surplus, rest, idle);
                input.value.room.grant(stand, seller, granted);
            }
            first = past;
        }
    }
}

pub struct Room {
    table: CubeTensor,
    tiers: CubeTensor,
    sellers: usize,
    skipped: Vec<usize>,
}

impl Room {
    pub fn new(device: &Device, sellers: usize, skipped: Vec<usize>, tiers: &[u32]) -> Self {
        let words = sellers * skipped.len() * Cell::End as usize;
        let table = device.empty(words.max(1));
        device.clear(&table);
        Self {
            table,
            tiers: device.tensor(tiers),
            sellers,
            skipped,
        }
    }

    #[cfg(test)]
    pub(super) fn stocked(device: &Device, capacity: &[u64], stands: &[Vec<[u64; 2]>]) -> Self {
        let words = stands
            .iter()
            .flat_map(|shelves| {
                shelves
                    .iter()
                    .zip(capacity)
                    .flat_map(|(&[offered, stock], &capacity)| {
                        [offered, stock, offered, capacity, stock]
                    })
            })
            .flat_map(|amount| [amount as u32, (amount >> u32::BITS) as u32])
            .collect::<Vec<_>>();
        Self {
            table: device.tensor(&words),
            tiers: device.tensor(&vec![0; stands.len()]),
            sellers: capacity.len(),
            skipped: vec![0; stands.len()],
        }
    }

    pub fn view(&self, stand: usize) -> RoomViewLaunch {
        let words = self.sellers * Cell::End as usize;
        RoomViewLaunch {
            table: word_slice(&self.table, stand * words, words).buffer_arg(),
            sellers: self.sellers as u32,
            stands: 1,
            stand: 0,
            skipped: self.skipped[stand] as u32,
        }
    }

    fn whole(&self) -> RoomViewLaunch {
        RoomViewLaunch {
            table: self.table.buffer_arg(),
            sellers: self.sellers as u32,
            stands: self.skipped.len() as u32,
            stand: 0,
            skipped: 0,
        }
    }

    pub(super) fn saved(&self, device: &Device) -> CubeTensor {
        let saved = device.empty(self.table.meta.num_elements());
        copy_contiguous(device, &self.table, &saved);
        saved
    }

    pub(super) fn restore(&self, device: &Device, saved: &CubeTensor) {
        copy_contiguous(device, saved, &self.table);
    }

    pub(super) fn stocking(
        &self,
        stand: usize,
        supplies: usize,
        rows: usize,
        counted: usize,
    ) -> StockingHost {
        StockingHost {
            counted: counted as u32,
            supplies: supplies as u32,
            rows: rows as u32,
            stand: stand as u32,
            skipped: self.skipped[stand] as u32,
        }
    }

    pub(super) fn share_again(
        &self,
        device: &Device,
        opened: usize,
        supplies: &CubeTensor,
        census: Census<'_>,
        stocked: &[StockingHost],
    ) {
        let parts = Parts::<Stocking>::new(device, stocked);
        let shelves = [
            parts.binding(),
            Binding::of::<ShelfInput>(|| ShelfInputLaunch {
                room: self.whole(),
                supplies: supplies.buffer_arg(),
                stocked: census.stocked.buffer_arg(),
            }),
        ];
        let rows = |part: usize| stocked[part].rows as usize;
        Program::over(device, stocked.len())
            .items(count_left, rows)
            .build()
            .run(device, &shelves);
        dispatch(device, share_room, Tiling::items(self.sellers), {
            SplitInputLaunch {
                room: self.whole(),
                tiers: self.tiers.buffer_arg(),
                opened: opened as u32,
            }
        });
        Program::over(device, stocked.len())
            .items(reshelve, rows)
            .build()
            .run(device, &shelves);
    }
}
