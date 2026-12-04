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

use super::layout::TICK_WORDS;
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

#[cube]
impl RowIndex {
    pub fn number(&self, words: &[u32], #[comptime] field: usize) -> u32 {
        words[self.field(field, 1usize)]
    }

    pub fn amount(&self, words: &[u32], #[comptime] field: usize) -> Ticks {
        read_tick_words(words, self.field(field, TICK_WORDS))
    }

    pub fn set_number(&self, words: &mut [u32], #[comptime] field: usize, value: u32) {
        words[self.field(field, 1usize)] = value;
    }

    pub fn set_amount(&self, words: &mut [u32], #[comptime] field: usize, value: Ticks) {
        write_tick_words(words, self.field(field, TICK_WORDS), value);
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

#[derive(CubeType)]
pub struct Columns<'a, C: ColumnIndex> {
    words: &'a [u32],
    stride: u32,
    #[cube(comptime)]
    index: PhantomData<C>,
}

#[cube]
impl<'a, C: ColumnIndex> Columns<'a, C> {
    pub fn new(words: &'a [u32], stride: u32) -> Columns<'a, C> {
        Columns::<'a, C> {
            words,
            stride,
            index: PhantomData,
        }
    }

    pub fn get(&self, #[comptime] column: C, row: u32) -> u32 {
        self.words[(comptime!(column.column()) * self.stride + row) as usize]
    }
}

#[derive(CubeType)]
pub struct ColumnsMut<'a, C: ColumnIndex> {
    words: &'a mut [u32],
    stride: u32,
    #[cube(comptime)]
    index: PhantomData<C>,
}

#[cube]
impl<'a, C: ColumnIndex> ColumnsMut<'a, C> {
    pub fn new(words: &'a mut [u32], stride: u32) -> ColumnsMut<'a, C> {
        ColumnsMut::<'a, C> {
            words,
            stride,
            index: PhantomData,
        }
    }

    pub fn set(&mut self, #[comptime] column: C, row: u32, value: u32) {
        self.words[(comptime!(column.column()) * self.stride + row) as usize] = value;
    }
}

#[derive(CubeType)]
pub struct SelectedRows<'a> {
    indices: &'a [u32],
    rows: u32,
    stride: u32,
}

#[cube]
impl<'a> SelectedRows<'a> {
    pub fn new(indices: &'a [u32], stride: u32) -> SelectedRows<'a> {
        let rows = indices.len() as u32;
        SelectedRows::<'a> {
            indices,
            rows,
            stride,
        }
    }

    pub fn coordinate(&self, id: u32) -> u32 {
        id / self.rows * self.stride + self.indices[(id % self.rows) as usize]
    }
}

#[derive(CubeType)]
pub struct RecordView<'a> {
    words: &'a [u32],
    base: usize,
}

#[cube]
impl<'a> RecordView<'a> {
    pub fn at(words: &'a [u32], base: usize) -> RecordView<'a> {
        RecordView::<'a> { words, base }
    }

    pub fn number(&self, #[comptime] offset: usize) -> u32 {
        self.words[self.base + offset]
    }

    pub fn word(&self, offset: usize) -> u32 {
        self.words[self.base + offset]
    }

    pub fn amount(&self, #[comptime] offset: usize) -> Ticks {
        read_tick_words(self.words, self.base + offset)
    }
}

#[derive(CubeType)]
pub struct RecordViewMut<'a> {
    words: &'a mut [u32],
    base: usize,
}

#[cube]
impl<'a> RecordViewMut<'a> {
    pub fn at(words: &'a mut [u32], base: usize) -> RecordViewMut<'a> {
        RecordViewMut::<'a> { words, base }
    }

    pub fn number(&self, #[comptime] offset: usize) -> u32 {
        self.words[self.base + offset]
    }

    pub fn amount(&self, #[comptime] offset: usize) -> Ticks {
        read_tick_words(&*self.words, self.base + offset)
    }

    pub fn set_number(&mut self, #[comptime] offset: usize, value: u32) {
        self.words[self.base + offset] = value;
    }

    pub fn set_amount(&mut self, #[comptime] offset: usize, value: Ticks) {
        write_tick_words(self.words, self.base + offset, value);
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
pub fn offset_word(base: u32, #[comptime] offset: usize) -> usize {
    match offset {
        0 => base as usize,
        _ => (base + comptime!(offset as u32)) as usize,
    }
}

#[derive(CubeType)]
pub struct WordWindow<'a> {
    words: &'a [u32],
    offset: WordOffset,
}

#[cube]
impl<'a> WordWindow<'a> {
    pub fn at(words: &'a [u32], start: u32) -> WordWindow<'a> {
        WordWindow::<'a> {
            words,
            offset: WordOffset::new(start),
        }
    }

    pub fn get(&self, index: u32) -> u32 {
        self.words[self.offset.word(index)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulation::{
        storage::words::ticks,
        system::{AsBufferArg, Kernel, LaunchShape, System},
    };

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

    #[derive(CubeType, CubeLaunch)]
    struct ViewInput {
        columns: Box<[u32]>,
        indices: Box<[u32]>,
        records: Box<[u32]>,
        output: Box<[u32]>,
        stride: u32,
    }

    struct ViewProbe;

    #[cube]
    impl Kernel for ViewProbe {
        type Input = ViewInput;

        fn execute(mut input: ViewInput) {
            let columns: &mut [u32] = &mut input.columns;
            let indices: &[u32] = &input.indices;
            let records: &[u32] = &input.records;
            let output: &mut [u32] = &mut input.output;
            let stride = input.stride;
            let row = ABSOLUTE_POS as u32;
            if row < stride {
                let read = Columns::<ProbeColumn>::new(&*columns, stride);
                let second = read.get(ProbeColumn::Second, row);
                let third = Columns::<u32>::new(&*columns, stride).get(2u32, row);
                let first = Columns::<u32>::new(&*columns, stride).get(0u32, row);
                let mut write = ColumnsMut::<ProbeColumn>::new(columns, stride);
                write.set(ProbeColumn::Third, row, second + third + first);
                let selected = SelectedRows::new(indices, stride);
                let record = RecordView::at(records, row as usize * ProbeRecord::WORDS);
                let amount = record.amount(ProbeRecord::AMOUNT);
                let mut result = RecordViewMut::at(output, row as usize * ProbeRecord::WORDS);
                result.set_number(ProbeRecord::FIRST, selected.coordinate(row));
                result.set_amount(
                    ProbeRecord::AMOUNT,
                    ticks(amount.extract(1usize), record.word(ProbeRecord::FIRST)),
                );
                result.set_number(ProbeRecord::LAST, record.number(ProbeRecord::LAST));
            }
        }
    }

    #[test]
    fn declared_layouts_place_fields_at_their_offsets() {
        assert_eq!(
            [
                ProbeRecord::FIRST,
                ProbeRecord::AMOUNT,
                ProbeRecord::LAST,
                ProbeRecord::WORDS
            ],
            [0, 1, 3, 4]
        );
        assert_eq!(
            [ProbeTicks::FIRST, ProbeTicks::MANY, ProbeTicks::LAST],
            [0, 1, 4]
        );
        assert_eq!([ProbeTicks::TICKS, ProbeTicks::WORDS], [5, 10]);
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
        ViewProbe::launch(
            &device,
            LaunchShape::new(CubeCount::Static(1, 1, 1), CubeDim::new_1d(64)),
            ViewInputLaunch {
                columns: column_buffer.buffer_arg(),
                indices: device.tensor(&indices).into_buffer_arg(),
                records: device.tensor(&records).into_buffer_arg(),
                output: output.buffer_arg(),
                stride: stride as u32,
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
