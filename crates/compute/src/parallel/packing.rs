use super::{ScanHierarchy, scan};
use crate::GpuBuffer;
use crate::{
    Device,
    storage::tiles::Words,
    system,
    system::{AsBufferArg, Config, Members, Tiling, dispatch},
};
use anyhow::{Context, Result};
use bad_econ_compute::kernel::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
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
    records: GpuBuffer,
    offsets: GpuBuffer,
    columns: GpuBuffer,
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

#[derive(KernelType, KernelArgs, crate::system::shader::ShaderInput)]
struct Records {
    dense: Words,
    offsets: Words,
    columns: Words,
    rows: u32,
    stride: u32,
    #[fixed]
    layout: RecordLayout,
}

#[crate::calculation]
#[shader]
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
#[shader]
fn measure(input: Config<Records>, members: Members) {
    let mut records = input.value;
    let row = members.item;
    if row < records.rows {
        let mut count = 0u32;
        for slot in 0..comptime!(records.layout.slots as u32) {
            count += records.present(records.index(row, slot)) as u32;
        }
        records.offsets.set(row + 1, count);
    }
    if row == 0 {
        records.offsets.set(0, 0);
    }
}

#[system(threads)]
#[shader]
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{compare_shaders, device};

    #[test]
    fn naga_record_compaction_matches_general_shader_for_partial_and_empty_rows_on_gpu()
    -> Result<()> {
        let device = device(64)?;
        for layout in [
            RecordLayout {
                slots: 3,
                words: 2,
                presence: 0,
            },
            RecordLayout {
                slots: 5,
                words: 4,
                presence: 2,
            },
        ] {
            let rows = 257;
            let records = (0..rows * layout.slots)
                .flat_map(|index| {
                    (0..layout.words).map(move |field| match field {
                        field if field == layout.presence => {
                            u32::from(index % 5 != 0 && (index / layout.slots) % 7 != 0)
                        }
                        _ => (index * 37 + field) as u32,
                    })
                })
                .collect::<Vec<_>>();
            let candidate = layout.prepare(&device, &records, 1)?;
            let reference = layout.prepare(&device, &records, 1)?;
            let arguments = |p: &Packing<'_>| RecordsLaunch {
                dense: p.records.buffer_arg(),
                offsets: p.offsets.buffer_arg(),
                columns: p.columns.buffer_arg(),
                rows: p.rows as u32,
                stride: p.capacity as u32,
                layout,
            };
            compare_shaders(
                &device,
                measure,
                rows,
                arguments(&candidate),
                arguments(&reference),
            );
            assert_eq!(candidate.offsets()?, reference.offsets()?);
            for p in [&candidate, &reference] {
                device.fill(&p.columns, u32::MAX);
                scan(&device, &p.offsets, 0, rows + 1);
            }
            compare_shaders(
                &device,
                pack,
                rows,
                arguments(&candidate),
                arguments(&reference),
            );
            let columns = candidate.columns()?;
            assert_eq!(columns, reference.columns()?);
            let occupied = records
                .chunks_exact(layout.words)
                .filter(|r| r[layout.presence] != 0);
            for (row, record) in occupied.enumerate() {
                for (field, value) in record.iter().enumerate() {
                    assert_eq!(columns[field * candidate.capacity() + row], *value);
                }
            }
        }
        Ok(())
    }
}
