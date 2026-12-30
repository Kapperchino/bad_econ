use serde::{
    Deserialize, Deserializer, Serialize, Serializer,
    de::{SeqAccess, Visitor},
};
use std::{fmt, ops::Range};

const BLOCK: usize = 4096;
const FEW: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Exception {
    offset: usize,
    value: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Block {
    Even(u64),
    Few { common: u64, others: Vec<Exception> },
    Narrow(Box<[u32]>),
    Wide(Box<[u64]>),
}

impl Block {
    fn of(values: &[u64]) -> Self {
        let first = values[0];
        let differing = values.iter().fold(0, |all, value| all | (value ^ first));
        let high = values.iter().fold(0, |all, value| all | value) >> u32::BITS;
        match (differing, high) {
            (0, _) => Self::Even(first),
            (_, 0) => Self::Narrow(values.iter().map(|&value| value as u32).collect()),
            _ => Self::Wide(values.into()),
        }
    }

    fn at(&self, offset: usize) -> u64 {
        match self {
            Self::Even(value) => *value,
            Self::Few { common, others } => others
                .binary_search_by_key(&offset, |other| other.offset)
                .map_or(*common, |place| others[place].value),
            Self::Narrow(values) => values[offset].into(),
            Self::Wide(values) => values[offset],
        }
    }

    fn set(&mut self, offset: usize, value: u64) {
        match (&mut *self, u32::try_from(value)) {
            (Self::Even(held), _) if *held == value => (),
            (Self::Even(held), _) => {
                *self = Self::Few {
                    common: *held,
                    others: vec![Exception { offset, value }],
                }
            }
            (Self::Few { others, .. }, _) if others.len() < FEW => {
                match others.binary_search_by_key(&offset, |other| other.offset) {
                    Ok(place) => others[place].value = value,
                    Err(place) => others.insert(place, Exception { offset, value }),
                }
            }
            (Self::Narrow(values), Ok(value)) => values[offset] = value,
            (Self::Wide(values), _) => values[offset] = value,
            _ => {
                let mut values = Vec::with_capacity(BLOCK);
                self.read(0..BLOCK, &mut values);
                values[offset] = value;
                *self = Self::of(&values);
            }
        }
    }

    fn read(&self, offsets: Range<usize>, target: &mut Vec<u64>) {
        match self {
            Self::Even(value) => target.extend(std::iter::repeat_n(*value, offsets.len())),
            Self::Few { common, others } => {
                let start = target.len();
                target.extend(std::iter::repeat_n(*common, offsets.len()));
                others
                    .iter()
                    .filter(|other| offsets.contains(&other.offset))
                    .for_each(|other| target[start + other.offset - offsets.start] = other.value);
            }
            Self::Narrow(values) => target.extend(values[offsets].iter().copied().map(u64::from)),
            Self::Wide(values) => target.extend_from_slice(&values[offsets]),
        }
    }

    fn write(&mut self, offsets: Range<usize>, values: &[u64]) {
        match offsets.len() {
            BLOCK => *self = Self::of(values),
            ..=FEW => offsets
                .zip(values)
                .for_each(|(offset, &value)| self.set(offset, value)),
            _ => {
                let mut held = Vec::with_capacity(BLOCK);
                self.read(0..BLOCK, &mut held);
                held[offsets].copy_from_slice(values);
                *self = Self::of(&held);
            }
        }
    }

    fn bytes(&self) -> usize {
        match self {
            Self::Even(_) => 0,
            Self::Few { others, .. } => size_of_val(&**others),
            Self::Narrow(values) => size_of_val(&**values),
            Self::Wide(values) => size_of_val(&**values),
        }
    }
}

struct Overlap {
    block: usize,
    offsets: Range<usize>,
    within: Range<usize>,
}

fn overlaps(positions: Range<usize>) -> impl Iterator<Item = Overlap> {
    (positions.start / BLOCK..positions.end.div_ceil(BLOCK)).map(move |block| {
        let first = block * BLOCK;
        let start = positions.start.max(first);
        let end = positions.end.min(first + BLOCK);
        Overlap {
            block,
            offsets: start - first..end - first,
            within: start - positions.start..end - positions.start,
        }
    })
}

#[derive(Clone, Debug, Default)]
pub struct StateValues {
    blocks: Vec<Block>,
    len: usize,
}

impl StateValues {
    pub fn zeroed(len: usize) -> Self {
        Self::filled(len, 0)
    }

    pub fn filled(len: usize, value: u64) -> Self {
        Self {
            blocks: vec![Block::Even(value); len.div_ceil(BLOCK)],
            len,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn bytes(&self) -> usize {
        let held = self.blocks.iter().map(Block::bytes).sum::<usize>();
        held + size_of_val(&*self.blocks)
    }

    #[inline]
    pub fn at(&self, position: usize) -> u64 {
        assert!(position < self.len, "no value {position} of {}", self.len);
        self.blocks[position / BLOCK].at(position % BLOCK)
    }

    #[inline]
    pub fn set(&mut self, position: usize, value: u64) {
        assert!(position < self.len, "no value {position} of {}", self.len);
        self.blocks[position / BLOCK].set(position % BLOCK, value);
    }

    pub fn changed_positions<'a>(&'a self, other: &'a Self) -> impl Iterator<Item = usize> + 'a {
        assert_eq!(self.len, other.len);
        self.blocks
            .iter()
            .zip(&other.blocks)
            .enumerate()
            .filter(|(_, (left, right))| left != right)
            .flat_map(|(index, _)| index * BLOCK..self.len.min((index + 1) * BLOCK))
            .filter(|&at| self.at(at) != other.at(at))
    }

    pub fn read(&self, positions: Range<usize>) -> Vec<u64> {
        assert!(positions.end <= self.len, "no values {positions:?}");
        let mut values = Vec::with_capacity(positions.len());
        self.read_into(positions, &mut values);
        values
    }

    pub fn read_into(&self, positions: Range<usize>, target: &mut Vec<u64>) {
        overlaps(positions).for_each(|part| self.blocks[part.block].read(part.offsets, target));
    }

    pub fn write(&mut self, start: usize, values: &[u64]) {
        let positions = start..start + values.len();
        assert!(positions.end <= self.len, "no values {positions:?}");
        overlaps(positions)
            .for_each(|part| self.blocks[part.block].write(part.offsets, &values[part.within]));
    }

    pub fn append(&mut self, values: &[u64]) {
        let start = self.len;
        self.len += values.len();
        self.blocks.resize(self.len.div_ceil(BLOCK), Block::Even(0));
        self.write(start, values);
    }

    pub fn runs(&self) -> impl Iterator<Item = Vec<u64>> + '_ {
        (0..self.len)
            .step_by(BLOCK)
            .map(|start| self.read(start..self.len.min(start + BLOCK)))
    }

    pub fn iter(&self) -> impl Iterator<Item = u64> + '_ {
        self.runs().flatten()
    }

    pub fn with_rows(&self, columns: usize, rows: usize, grown: usize) -> Self {
        let mut values = Self::zeroed(columns * grown);
        (0..columns).for_each(|column| {
            values.write(
                column * grown,
                &self.read(column * rows..(column + 1) * rows),
            );
        });
        values.append(&self.read(columns * rows..self.len));
        values
    }
}

impl FromIterator<u64> for StateValues {
    fn from_iter<I: IntoIterator<Item = u64>>(values: I) -> Self {
        let mut values = values.into_iter();
        std::iter::repeat_with(|| values.by_ref().take(BLOCK).collect::<Vec<_>>())
            .take_while(|run| !run.is_empty())
            .fold(Self::default(), |mut held, run| {
                held.append(&run);
                held
            })
    }
}

impl From<Vec<u64>> for StateValues {
    fn from(values: Vec<u64>) -> Self {
        let mut held = Self::default();
        held.append(&values);
        held
    }
}

impl PartialEq for StateValues {
    fn eq(&self, other: &Self) -> bool {
        self.len == other.len && self.runs().eq(other.runs())
    }
}

impl Eq for StateValues {}

impl Serialize for StateValues {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.iter())
    }
}

struct ValueSequence;

impl<'de> Visitor<'de> for ValueSequence {
    type Value = StateValues;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a sequence of state values")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut values: A) -> Result<StateValues, A::Error> {
        std::iter::from_fn(|| values.next_element::<u64>().transpose()).collect()
    }
}

impl<'de> Deserialize<'de> for StateValues {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_seq(ValueSequence)
    }
}

#[cfg(test)]
mod tests {
    use super::{BLOCK, Exception, FEW, StateValues};

    fn mixed() -> Vec<u64> {
        (0..3 * BLOCK as u64 + 5)
            .map(|position| match position / BLOCK as u64 {
                0 => 7,
                1 => position,
                _ => u64::from(u32::MAX) + position,
            })
            .collect()
    }

    #[test]
    fn values_read_back_as_written_in_any_width() {
        let values = mixed();
        let held = StateValues::from(values.clone());
        assert_eq!(held.iter().collect::<Vec<_>>(), values);
        assert_eq!(held, values.iter().copied().collect());
        assert_eq!(
            held.read(BLOCK - 3..2 * BLOCK + 3),
            values[BLOCK - 3..2 * BLOCK + 3]
        );
        assert_eq!(held.at(2 * BLOCK), values[2 * BLOCK]);
        assert!(held.bytes() < values.len() * size_of::<u64>());
    }

    #[test]
    fn a_block_widens_only_when_a_value_needs_it() {
        let mut held = StateValues::zeroed(2 * BLOCK);
        let empty = held.bytes();
        held.set(3, 0);
        assert_eq!(held.bytes(), empty);
        held.set(3, 9);
        held.set(3, 8);
        assert_eq!(held.bytes(), empty + size_of::<Exception>());
        assert_eq!(held.read(2..6), [0, 8, 0, 0]);
        (0..=FEW).for_each(|offset| held.set(2 * offset + 3, 9));
        assert_eq!(held.bytes(), empty + BLOCK * size_of::<u32>());
        held.set(4, u64::MAX);
        assert_eq!(held.bytes(), empty + BLOCK * size_of::<u64>());
        assert_eq!(held.read(2..6), [0, 9, u64::MAX, 9]);
        assert_eq!(held.at(BLOCK), 0);
    }

    #[test]
    fn equal_values_are_equal_however_they_are_held() {
        let mut held = StateValues::zeroed(BLOCK + 1);
        held.set(1, u64::MAX);
        held.set(1, 0);
        assert_eq!(held, StateValues::zeroed(BLOCK + 1));
        assert!(held != StateValues::zeroed(BLOCK));
    }

    #[test]
    fn values_keep_the_text_form_of_a_list() -> serde_json::Result<()> {
        let values = mixed();
        let held = StateValues::from(values.clone());
        let text = serde_json::to_string(&held)?;
        assert_eq!(text, serde_json::to_string(&values)?);
        assert_eq!(serde_json::from_str::<StateValues>(&text)?, held);
        Ok(())
    }

    #[test]
    fn added_rows_keep_each_column_and_the_tail() {
        let held = StateValues::from(vec![1, 2, 3, 4, 9]);
        let grown = held.with_rows(2, 2, 3).iter().collect::<Vec<_>>();
        assert_eq!(grown, [1, 2, 0, 3, 4, 0, 9]);
    }
}
