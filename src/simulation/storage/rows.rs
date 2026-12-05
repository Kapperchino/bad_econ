macro_rules! word_layout {
    ($record:ident { $($field:ident : $ty:ty => $constant:ident),+ $(,)? }) => {
        $crate::simulation::storage::rows::word_layout!(pub(crate) struct $record {
            $($field: $ty => $constant),+
        });
    };
    ($(#[$meta:meta])* $vis:vis struct $record:ident { $($field:ident : $ty:ty => $constant:ident),+ $(,)? }) => {
        #[repr(C)]
        #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        $(#[$meta])*
        $vis struct $record {
            $(pub $field: $ty),+
        }
        impl $record {
            #[allow(dead_code)]
            pub const WORDS: usize = size_of::<Self>() / size_of::<u32>();
            $(pub const $constant: usize = std::mem::offset_of!(Self, $field) / size_of::<u32>();)+
        }
    };
}
pub(crate) use word_layout;

macro_rules! tick_layout {
    ($(#[$meta:meta])* $vis:vis struct $record:ident { $($field:ident : $ty:ty => $constant:ident),+ $(,)? }) => {
        #[repr(C)]
        #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        $(#[$meta])*
        $vis struct $record {
            $(pub $field: $ty),+
        }
        impl $record {
            pub const TICKS: usize = size_of::<Self>() / $crate::simulation::storage::layout::TICK_BYTES;
            pub const WORDS: usize = size_of::<Self>() / $crate::simulation::storage::layout::WORD_BYTES;
            $(pub const $constant: u32 =
                (std::mem::offset_of!(Self, $field) / $crate::simulation::storage::layout::TICK_BYTES) as u32;)+
        }
    };
}
pub(crate) use tick_layout;

macro_rules! row_layout {
    ($rows:ident, $record:ident { $first:ident : $first_ty:ty => $first_constant:ident $(, $field:ident : $ty:ty => $constant:ident)* $(,)? }) => {
        $crate::simulation::storage::rows::word_layout!($record {
            $first: $first_ty => $first_constant,
            $($field: $ty => $constant),*
        });
        #[derive(Default)]
        pub(crate) struct $rows {
            $first: Vec<$first_ty>,
            $($field: Vec<$ty>),*
        }
        impl $rows {
            pub fn len(&self) -> usize {
                self.$first.len()
            }
            pub fn push(&mut self, record: $record) {
                self.$first.push(record.$first);
                $(self.$field.push(record.$field);)*
            }
            pub fn words(&self) -> Vec<u32> {
                let mut words = Vec::with_capacity(self.len() * $record::WORDS);
                words.extend_from_slice(bytemuck::cast_slice(&self.$first));
                $(words.extend_from_slice(bytemuck::cast_slice(&self.$field));)*
                words
            }
        }
        impl Extend<$record> for $rows {
            fn extend<T: IntoIterator<Item = $record>>(&mut self, records: T) {
                records.into_iter().for_each(|record| self.push(record));
            }
        }
        impl FromIterator<$record> for $rows {
            fn from_iter<T: IntoIterator<Item = $record>>(records: T) -> Self {
                let records = records.into_iter();
                let capacity = records.size_hint().0;
                let rows = Self {
                    $first: Vec::with_capacity(capacity),
                    $($field: Vec::with_capacity(capacity)),*
                };
                records.fold(rows, |mut rows, record| {
                    rows.push(record);
                    rows
                })
            }
        }
    };
}
pub(crate) use row_layout;

use super::tiles::Words;
use super::words::{Ticks, read_tick_words, write_tick_words};
use core::marker::PhantomData;
use cubecl::prelude::*;

#[derive(CubeType, Clone, Copy)]
pub struct RowIndex {
    offset: usize,
    count: usize,
    index: usize,
}

#[cube]
impl RowIndex {
    pub fn new(offset: usize, count: usize, index: usize) -> RowIndex {
        RowIndex {
            offset,
            count,
            index,
        }
    }
    pub fn field(&self, #[comptime] field: usize, #[comptime] words: usize) -> usize {
        self.offset + field * self.count + self.index * words
    }
}

pub trait ColumnIndex: Copy + Send + Sync + 'static {
    fn column(self) -> u32;
}

impl ColumnIndex for u32 {
    fn column(self) -> u32 {
        self
    }
}

#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct Columns<C: ColumnIndex> {
    words: Words,
    stride: u32,
    #[cube(comptime)]
    index: PhantomData<C>,
}

#[cube]
impl<C: ColumnIndex> Columns<C> {
    pub fn new(words: &Words, stride: u32) -> Columns<C> {
        Columns::<C> {
            words: words.clone(),
            stride,
            index: PhantomData,
        }
    }

    pub fn get(&self, #[comptime] column: C, row: u32) -> u32 {
        self.words
            .get(comptime!(column.column()) * self.stride + row)
    }
}

#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct ColumnsMut<C: ColumnIndex> {
    words: Words,
    stride: u32,
    #[cube(comptime)]
    index: PhantomData<C>,
}

#[cube]
impl<C: ColumnIndex> ColumnsMut<C> {
    pub fn new(words: &Words, stride: u32) -> ColumnsMut<C> {
        ColumnsMut::<C> {
            words: words.clone(),
            stride,
            index: PhantomData,
        }
    }

    pub fn set(&mut self, #[comptime] column: C, row: u32, value: u32) {
        self.words
            .set(comptime!(column.column()) * self.stride + row, value);
    }
}

#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct RecordView {
    words: Words,
    base: usize,
}

#[cube]
impl RecordView {
    pub fn at(words: &Words, base: usize) -> RecordView {
        RecordView {
            words: words.clone(),
            base,
        }
    }

    pub fn number(&self, #[comptime] offset: usize) -> u32 {
        self.words.get((self.base + offset) as u32)
    }

    pub fn amount(&self, #[comptime] offset: usize) -> Ticks {
        read_tick_words(&self.words, self.base + offset)
    }
}

#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct RecordViewMut {
    words: Words,
    base: usize,
}

#[cube]
impl RecordViewMut {
    pub fn at(words: &Words, base: usize) -> RecordViewMut {
        RecordViewMut {
            words: words.clone(),
            base,
        }
    }

    pub fn set_number(&mut self, #[comptime] offset: usize, value: u32) {
        self.words.set((self.base + offset) as u32, value);
    }

    pub fn set_amount(&mut self, #[comptime] offset: usize, value: Ticks) {
        write_tick_words(&mut self.words, self.base + offset, value);
    }
}

#[derive(CubeType, Clone, Copy)]
pub struct WordOffset {
    start: u32,
}

#[cube]
impl WordOffset {
    pub fn new(start: u32) -> WordOffset {
        WordOffset { start }
    }

    pub fn word(&self, index: u32) -> usize {
        (self.start + index) as usize
    }
}

#[cube]
pub fn offset_word(base: u32, #[comptime] offset: usize) -> u32 {
    match offset {
        0 => base,
        _ => base + comptime!(offset as u32),
    }
}

#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct WordWindow {
    words: Words,
}

#[cube]
impl WordWindow {
    pub fn at(words: &Words, start: u32) -> WordWindow {
        WordWindow {
            words: words.window(start),
        }
    }

    pub fn get(&self, index: u32) -> u32 {
        self.words.get(index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulation::{
        storage::{
            tiles::{Row, RowMut, Words, coordinates},
            words::ticks,
        },
        system::{Kernel, Partitioning, System, Tiling},
    };
    use cubecl::tile::{Dimension, TileTensor};

    const ROW: Dimension = Dimension(2);
    const COLUMN: Dimension = Dimension(3);
    const RECORD_WORD: Dimension = Dimension(4);
    const INDEX: Dimension = Dimension(5);
    const COLUMNS: usize = 3;

    #[repr(u32)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    enum ProbeColumn {
        Second = 1,
        Third = 2,
    }

    impl ColumnIndex for ProbeColumn {
        fn column(self) -> u32 {
            self as u32
        }
    }

    word_layout!(
        struct ProbeRecord {
            first: u32 => FIRST,
            amount: crate::ledger::TickLayout => AMOUNT,
            last: u32 => LAST,
        }
    );

    tick_layout!(
        struct ProbeTicks {
            first: crate::ledger::TickLayout => FIRST,
            many: [crate::ledger::TickLayout; 3] => MANY,
            last: crate::ledger::TickLayout => LAST,
        }
    );

    const _: () = {
        assert!(ProbeTicks::FIRST == 0);
        assert!(ProbeTicks::MANY == 1);
        assert!(ProbeTicks::LAST == 4);
        assert!(ProbeTicks::TICKS == 5);
        assert!(ProbeTicks::WORDS == 10);
    };

    #[derive(CubeType, CubeLaunch)]
    struct ViewTiles {
        columns: TileTensor<'static>,
        indices: TileTensor<'static>,
        records: TileTensor<'static>,
        output: TileTensor<'static>,
        stride: u32,
        selected: u32,
    }

    #[cube]
    fn column_value(
        columns: &cubecl::tile::Tile,
        #[comptime] column: ProbeColumn,
        row: u32,
    ) -> u32 {
        columns.values().read::<u32>(
            comptime!(vec![COLUMN, ROW]),
            &coordinates(comptime!(column.column()), row),
        )
    }

    struct ViewProbe;

    #[cube]
    impl Kernel for ViewProbe {
        type Input = ViewTiles;

        fn execute(mut input: ViewTiles, space: &Partitioning) {
            let columns = input.columns.tile_mut(space);
            let indices = Words::of(&input.indices.tile(space), INDEX);
            let records = input.records.tile(space);
            let output = input.output.tile_mut(space);
            for group in space {
                for unit in &group {
                    let row = unit.origin(ROW) as u32;
                    if row < input.stride {
                        let second = column_value(&columns, ProbeColumn::Second, row);
                        let third = column_value(&columns, ProbeColumn::Third, row);
                        let first = columns
                            .values()
                            .read::<u32>(comptime!(vec![COLUMN, ROW]), &coordinates(0u32, row));
                        let mut cell = columns.at(&unit);
                        let mut write = cell.view_mut::<u32, Const<1>>();
                        write.write(
                            coordinates(comptime!(ProbeColumn::Third.column()), 0u32),
                            Vector::<u32, Const<1>>::cast_from(second + third + first),
                        );
                        let selected =
                            row / input.selected * input.stride + indices.get(row % input.selected);
                        let record = Row::of(&records.at(&unit), RECORD_WORD);
                        let amount = record.amount(ProbeRecord::AMOUNT);
                        let mut result = RowMut::of(output.at(&unit));
                        result.set_number(ProbeRecord::FIRST, selected);
                        result.set_amount(
                            ProbeRecord::AMOUNT,
                            ticks(amount.extract(1usize), record.number(ProbeRecord::FIRST)),
                        );
                        result.set_number(ProbeRecord::LAST, record.number(ProbeRecord::LAST));
                    }
                }
            }
        }
    }

    #[test]
    fn column_selected_row_and_record_views_address_the_declared_words_on_gpu() -> anyhow::Result<()>
    {
        let device = crate::simulation::tests::device(64)?;
        let stride = 5usize;
        let columns = (0..3 * stride as u32)
            .map(|word| word * 7 + 1)
            .collect::<Vec<_>>();
        let indices = [4u32, 0, 2];
        let records = (0..stride as u32 * 4)
            .map(|word| word * 3 + 2)
            .collect::<Vec<_>>();
        let column_buffer = device.tensor(&columns);
        let output = device.empty(stride * ProbeRecord::WORDS);
        let index_buffer = device.tensor(&indices);
        let record_buffer = device.tensor(&records);
        ViewProbe::launch_tiled(
            &device,
            Tiling::over(ROW, stride, 64)
                .axis(COLUMN, COLUMNS)
                .axis(RECORD_WORD, ProbeRecord::WORDS)
                .axis(INDEX, indices.len()),
            |binder| ViewTilesLaunch {
                columns: binder.bind(&column_buffer, &[COLUMN, ROW], &[COLUMNS, stride]),
                indices: binder.bind(&index_buffer, &[INDEX], &[indices.len()]),
                records: binder.bind(
                    &record_buffer,
                    &[ROW, RECORD_WORD],
                    &[stride, ProbeRecord::WORDS],
                ),
                output: binder.bind(&output, &[ROW, RECORD_WORD], &[stride, ProbeRecord::WORDS]),
                stride: stride as u32,
                selected: indices.len() as u32,
            },
        );
        let expected_columns = (0..3 * stride)
            .map(|word| match word / stride {
                2 => {
                    let row = word % stride;
                    columns[stride + row] + columns[2 * stride + row] + columns[row]
                }
                _ => columns[word],
            })
            .collect::<Vec<_>>();
        let expected = (0..stride)
            .flat_map(|row| {
                let record = &records[row * 4..row * 4 + 4];
                [
                    (row / indices.len() * stride) as u32 + indices[row % indices.len()],
                    record[2],
                    record[0],
                    record[3],
                ]
            })
            .collect::<Vec<_>>();
        assert_eq!(device.read(&column_buffer)?, expected_columns);
        assert_eq!(device.read(&output)?, expected);
        Ok(())
    }
}
