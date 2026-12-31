use super::{ScanHierarchy, scan};
use crate::{
    Device,
    storage::tiles::Words,
    system,
    system::{AsBufferArg, Config, Members, Tiling, dispatch},
};
use anyhow::{Context, Result};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RecordLayout {
    pub slots: usize,
    pub words: usize,
    pub presence: usize,
}

impl RecordLayout {
    pub fn prepare<'a>(
        self,
        device: &'a Device,
        records: &[u32],
        spare_per_row: usize,
    ) -> Result<Packing<'a>> {
        let width = self
            .slots
            .checked_mul(self.words)
            .context("row too large")?;
        (self.presence < self.words
            && width > 0
            && !records.is_empty()
            && records.len().is_multiple_of(width))
        .then_some(())
        .context("expected complete rows and a valid presence column")?;
        let rows = records.len() / width;
        let occupied = records
            .chunks_exact(self.words)
            .filter(|slot| slot[self.presence] != 0)
            .count();
        let capacity = rows
            .checked_mul(spare_per_row)
            .and_then(|extra| occupied.checked_add(extra))
            .context("overflow capacity exceeds address space")?
            .max(1);
        let words = capacity
            .checked_mul(self.words)
            .context("too many records")?;
        let scratch = ScanHierarchy::new(0, rows + 1, device.workgroup(), 1).end;
        u32::try_from(words.max(records.len()).max(scratch))?;
        Ok(Packing {
            device,
            layout: self,
            rows,
            capacity,
            records: device.tensor(records),
            offsets: device.empty(scratch),
            columns: device.empty(words),
        })
    }
}

pub struct Packing<'a> {
    device: &'a Device,
    layout: RecordLayout,
    rows: usize,
    capacity: usize,
    records: CubeTensor,
    offsets: CubeTensor,
    columns: CubeTensor,
}

impl Packing<'_> {
    pub fn run(&self) {
        let input = || RecordsLaunch {
            dense: self.records.buffer_arg(),
            offsets: self.offsets.buffer_arg(),
            columns: self.columns.buffer_arg(),
            rows: self.rows as u32,
            stride: self.capacity as u32,
            layout: self.layout,
        };
        dispatch(self.device, measure, Tiling::items(self.rows), input());
        scan(self.device, &self.offsets, 0, self.rows + 1);
        dispatch(self.device, pack, Tiling::items(self.rows), input());
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn offsets(&self) -> Result<Vec<u32>> {
        self.device.read_range(&self.offsets, 0, self.rows + 1)
    }

    pub fn columns(&self) -> Result<Vec<u32>> {
        self.device.read(&self.columns)
    }
}

#[derive(CubeType, CubeLaunch)]
struct Records {
    dense: Words,
    offsets: Words,
    columns: Words,
    rows: u32,
    stride: u32,
    #[cube(comptime)]
    layout: RecordLayout,
}

#[cube]
impl Records {
    fn index(&self, row: u32, slot: u32) -> u32 {
        (row * comptime!(self.layout.slots as u32) + slot) * comptime!(self.layout.words as u32)
    }

    fn present(&self, index: u32) -> bool {
        self.dense
            .get(index + comptime!(self.layout.presence as u32))
            != 0
    }
}

#[system(threads)]
fn measure(input: Config<Records>, members: Members) {
    let mut records = input.value;
    let row = members.item;
    if row < records.rows {
        let mut count = 0u32;
        for slot in 0..comptime!(records.layout.slots as u32) {
            count += u32::cast_from(records.present(records.index(row, slot)));
        }
        records.offsets.set(row + 1, count);
    }
    if row == 0 {
        records.offsets.set(0, 0);
    }
}

#[system(threads)]
fn pack(input: Config<Records>, members: Members) {
    let mut records = input.value;
    let row = members.item;
    if row < records.rows {
        let mut next = records.offsets.get(row);
        for slot in 0..comptime!(records.layout.slots as u32) {
            let index = records.index(row, slot);
            if records.present(index) {
                for column in 0..comptime!(records.layout.words as u32) {
                    records.columns.set(
                        column * records.stride + next,
                        records.dense.get(index + column),
                    );
                }
                next += 1;
            }
        }
    }
}
