use super::ladder::supply;
use crate::{
    Ticks,
    stream::{FieldSpan, StreamStore},
    system,
};
use bad_econ_compute::{
    Device,
    gpu::tensor::word_slice,
    storage::{
        layout::TICK_WORDS,
        tiles::Words,
        words::{native, ticks},
    },
    system::{AsBufferArg, Config, ITEMS, Members, Tiling, dispatch},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

const PRECISE: u64 = 1 << 31;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
enum Cell {
    Offered = 0,
    Stock = 2,
    Left = 4,
    Capacity = 6,
    End = 8,
}

#[derive(CubeType, CubeLaunch)]
pub struct RoomView {
    table: Words,
    sellers: u32,
    stands: u32,
    stand: u32,
    skipped: u32,
}

#[cube]
fn wide(value: u64) -> Ticks {
    ticks(u32::cast_from(value), u32::cast_from(value >> 32u64))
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

    pub fn open(&mut self, owner: u32, capacity: Ticks, stock: Ticks, offered: Ticks) {
        if owner >= self.skipped {
            let seller = owner - self.skipped;
            let room = self.cell(self.stand, seller, comptime!(Cell::Capacity));
            let offer = self.cell(self.stand, seller, comptime!(Cell::Offered));
            let held = self.cell(self.stand, seller, comptime!(Cell::Stock));
            let left = self.cell(self.stand, seller, comptime!(Cell::Left));
            self.table.set_amount(room, capacity);
            self.table.set_amount(offer, offered);
            self.table.set_amount(held, stock);
            self.table.set_amount(left, offered);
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
}

#[derive(CubeType, CubeLaunch)]
struct ShelfInput {
    room: RoomView,
    supplies: Words,
    rows: u32,
}

#[cube]
impl ShelfInput {
    fn owner(&self, row: u32) -> u32 {
        self.supplies
            .get(comptime!(FieldSpan::of::<supply::owner>().start) * self.rows + row)
    }

    fn amount_at(&self, row: u32) -> u32 {
        comptime!(FieldSpan::of::<supply::amount>().start) * self.rows
            + row * comptime!(TICK_WORDS as u32)
    }
}

#[system(threads)]
fn count_left(input: Config<ShelfInput>, members: Members) {
    let mut input = input.value;
    let row = members.item;
    if row < input.rows && input.owner(row) >= input.room.skipped {
        let seller = input.owner(row) - input.room.skipped;
        let left = input.supplies.amount(input.amount_at(row));
        let cell = input
            .room
            .cell(input.room.stand, seller, comptime!(Cell::Left));
        input.room.table.set_amount(cell, left);
    }
}

#[system(threads)]
fn reshelve(input: Config<ShelfInput>, members: Members) {
    let mut input = input.value;
    let row = members.item;
    if row < input.rows && input.owner(row) >= input.room.skipped {
        let seller = input.owner(row) - input.room.skipped;
        let left = input.room.table.amount(input.room.cell(
            input.room.stand,
            seller,
            comptime!(Cell::Left),
        ));
        let at = input.amount_at(row);
        input.supplies.set_amount(at, left);
    }
}

#[system(threads)]
fn share_room(input: Config<RoomView>, members: Members) {
    let mut input = input.value;
    let seller = members.item;
    if seller < input.sellers {
        let mut sold = 0u64;
        let mut unsold = 0u64;
        for stand in 0..input.stands {
            sold += input.sold(stand, seller);
            unsold += input.unsold(stand, seller);
        }
        let capacity = input.capacity(seller);
        let spare = min(capacity - min(capacity, sold), unsold);
        let shift = select(unsold > comptime!(PRECISE), 20u64, 0u64);
        let whole = max((unsold + ((1u64 << shift) - 1u64)) >> shift, 1u64);
        for stand in 0..input.stands {
            let own = input.unsold(stand, seller);
            let part = select(
                spare == unsold,
                own,
                ((spare >> shift) * (own >> shift) / whole) << shift,
            );
            let left = input.cell(stand, seller, comptime!(Cell::Left));
            input.table.set_amount(left, wide(min(part, own)));
        }
    }
}

pub struct Room {
    table: CubeTensor,
    sellers: usize,
    skipped: Vec<usize>,
}

impl Room {
    pub fn new(device: &Device, sellers: usize, skipped: Vec<usize>) -> Self {
        let words = sellers * skipped.len() * Cell::End as usize;
        let table = device.empty(words.max(1));
        device.clear(&table);
        Self {
            table,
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
                    .flat_map(|(&[offered, stock], &capacity)| [offered, stock, offered, capacity])
            })
            .flat_map(|amount| [amount as u32, (amount >> u32::BITS) as u32])
            .collect::<Vec<_>>();
        Self {
            table: device.tensor(&words),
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

    pub(super) fn share_again(&self, device: &Device, shelves: &[(usize, &StreamStore)]) {
        let each = |rows| Tiling::whole(ITEMS, rows, device.workgroup());
        let launch = |stand: usize, supplies: &StreamStore| ShelfInputLaunch {
            room: self.view(stand),
            supplies: supplies.records().buffer_arg(),
            rows: supplies.capacity as u32,
        };
        shelves.iter().for_each(|&(stand, supplies)| {
            dispatch::<_, ShelfInput>(device, count_left, each(supplies.capacity), |_| {
                launch(stand, supplies)
            });
        });
        dispatch::<_, RoomView>(device, share_room, each(self.sellers), |_| self.whole());
        shelves.iter().for_each(|&(stand, supplies)| {
            dispatch::<_, ShelfInput>(device, reshelve, each(supplies.capacity), |_| {
                launch(stand, supplies)
            });
        });
    }
}
