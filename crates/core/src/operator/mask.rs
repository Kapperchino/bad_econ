use crate::{
    system,
    table::{ColumnId, ColumnSpan},
    world::TableStore,
};
use anyhow::Result;
use bad_econ_compute::{
    Device,
    storage::tiles::Words,
    system::{AsBufferArg, Config, Members, Tiling, dispatch},
};
use cubecl::prelude::*;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RowMask {
    words: Vec<u32>,
}

#[derive(CubeType, CubeLaunch)]
struct MaskInput {
    table: Words,
    mask: Words,
    base: u32,
    stride: u32,
    rows: u32,
    words: u32,
    #[cube(comptime)]
    column: ColumnSpan,
}

#[cube]
impl MaskInput {
    fn holds(&self, row: u32) -> bool {
        let width = comptime!(self.column.row_words());
        let mut held = 0u32;
        #[unroll]
        for word in 0..width {
            held |= self
                .table
                .get(self.base + comptime!(self.column.start) * self.stride + row * width + word);
        }
        held != 0
    }
}

#[system(threads)]
fn mark_rows(input: Config<MaskInput>, members: Members) {
    let mut input = input.value;
    let word = members.item;
    if word < input.words {
        let first = word * comptime!(u32::BITS);
        let mut mask = 0u32;
        for bit in 0..min(input.rows - first, comptime!(u32::BITS)) {
            mask |= u32::cast_from(input.holds(first + bit)) << bit;
        }
        input.mask.set(word, mask);
    }
}

impl RowMask {
    pub fn holding(device: &Device, table: &TableStore, column: ColumnId) -> Result<Self> {
        let words = table.rows.div_ceil(u32::BITS as usize);
        let span = table.layout.span(column);
        assert!(
            span.keys() == 1,
            "{}::{} has several cells per row",
            column.table,
            column.name
        );
        let mask = device.empty(words.max(1));
        dispatch(
            device,
            mark_rows,
            Tiling::items(words),
            MaskInputLaunch {
                table: table.buffer.buffer_arg(),
                mask: mask.buffer_arg(),
                base: table.base as u32,
                stride: table.stride as u32,
                rows: table.rows as u32,
                words: words as u32,
                column: span,
            },
        );
        Ok(Self {
            words: device.read_range(&mask, 0, words)?,
        })
    }

    pub fn rows(&self) -> impl Iterator<Item = usize> + '_ {
        self.words.iter().enumerate().flat_map(|(at, &word)| {
            let held = |word: u32| (word != 0).then_some(word);
            std::iter::successors(held(word), move |word| held(word & (word - 1)))
                .map(move |word| at * u32::BITS as usize + word.trailing_zeros() as usize)
        })
    }

    #[inline]
    pub fn contains(&self, row: usize) -> bool {
        self.words
            .get(row / u32::BITS as usize)
            .is_some_and(|word| word >> (row % u32::BITS as usize) & 1 != 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Ticks, table, table::ColumnMarker};
    use bad_econ_compute::testing::device;

    #[table]
    pub struct Lodger {
        rent: Ticks,
        room: u32,
    }

    #[test]
    fn masks_hold_the_rows_with_a_value_on_gpu() -> Result<()> {
        let device = device(64)?;
        for rows in [0usize, 1, 31, 64, 2000] {
            let rent = |row: usize| match row % 3 {
                0 => 0,
                1 => 1u64 << 40,
                _ => row as u64,
            };
            let table = TableStore::filled::<Lodger, LodgerMirror, _>(
                &device,
                0..rows,
                |lodgers, row, _| {
                    lodgers.set_rent(row, rent(row));
                    lodgers.set_room(row, u32::from(row % 5 == 0));
                },
            );
            let paying = RowMask::holding(&device, &table, lodger::rent::ID)?;
            let housed = RowMask::holding(&device, &table, lodger::room::ID)?;
            (0..rows).for_each(|row| {
                assert_eq!(paying.contains(row), rent(row) > 0, "{row} of {rows}");
                assert_eq!(housed.contains(row), row % 5 == 0, "{row} of {rows}");
            });
            assert!(!paying.contains(rows + 64));
            assert!(paying.rows().eq((0..rows).filter(|&row| rent(row) > 0)));
        }
        Ok(())
    }
}
