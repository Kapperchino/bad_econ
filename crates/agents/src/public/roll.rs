use crate::*;
use bad_econ_compute::Device;
use bad_econ_core::operator::{prefix_words, tick_prefix_at};
use burn_wgpu::CubeTensor;

#[derive(CubeType, CubeLaunch, Clone, Copy)]
pub struct Roll {
    start: u32,
    rows: u32,
}

#[cube]
impl Roll {
    fn place(&self, row: u32) -> u32 {
        self.start + row * comptime!(TICK_WORDS as u32)
    }

    pub fn enter(&self, entries: &mut Words, row: u32, amount: Ticks) {
        entries.set_amount(self.place(row), amount);
    }

    fn through(&self, entries: &Words, row: u32) -> Ticks {
        entries.amount(self.place(row))
    }

    fn before(&self, entries: &Words, row: u32) -> Ticks {
        select(row == 0, zero(), self.through(entries, max(row, 1) - 1))
    }

    pub fn total(&self, entries: &Words) -> Ticks {
        self.through(entries, self.rows - 1)
    }

    pub fn share(&self, entries: &Words, row: u32, amount: Ticks) -> Ticks {
        let total = maximum(self.total(entries), ticks(1, 0));
        minus(
            bounded_product_ratio(self.through(entries, row), amount, total),
            bounded_product_ratio(self.before(entries, row), amount, total),
        )
    }
}

#[derive(Clone, Copy)]
pub struct RollRange {
    start: usize,
    rows: usize,
}

impl RollRange {
    pub fn launch(self) -> RollLaunch {
        RollLaunch {
            start: self.start as u32,
            rows: self.rows as u32,
        }
    }
}

pub struct RollBook<const ROLLS: usize> {
    pub entries: CubeTensor,
    pub rolls: [RollRange; ROLLS],
}

impl<const ROLLS: usize> RollBook<ROLLS> {
    pub fn new(device: &Device, rows: [usize; ROLLS]) -> Self {
        let mut end = 0;
        let rolls = rows.map(|rows| {
            let start = end;
            end += prefix_words(device, rows);
            RollRange { start, rows }
        });
        Self {
            entries: device.empty(end),
            rolls,
        }
    }

    pub fn accumulate(&self, device: &Device, roll: RollRange) {
        tick_prefix_at(device, &self.entries, roll.start, roll.rows);
    }
}
