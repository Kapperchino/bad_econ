const WORD_ROWS: usize = u64::BITS as usize;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct RowSet {
    words: Vec<u64>,
}

impl RowSet {
    pub fn within(rows: usize) -> Self {
        Self {
            words: vec![0; rows.div_ceil(WORD_ROWS)],
        }
    }

    pub fn joined(mut self, rows: impl IntoIterator<Item = usize>) -> Self {
        self.extend(rows);
        self
    }

    pub fn insert(&mut self, row: usize) {
        self.words[row / WORD_ROWS] |= 1 << (row % WORD_ROWS);
    }

    #[inline]
    pub fn contains(&self, row: usize) -> bool {
        self.words
            .get(row / WORD_ROWS)
            .is_some_and(|word| word >> (row % WORD_ROWS) & 1 != 0)
    }

    pub fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        self.words.iter().enumerate().flat_map(|(at, &word)| {
            let held = |word: u64| (word != 0).then_some(word);
            std::iter::successors(held(word), move |word| held(word & (word - 1)))
                .map(move |word| at * WORD_ROWS + word.trailing_zeros() as usize)
        })
    }

    fn below(&self, row: usize) -> usize {
        let earlier = self.words[row / WORD_ROWS] & ((1 << (row % WORD_ROWS)) - 1);
        earlier.count_ones() as usize
    }
}

impl Extend<usize> for RowSet {
    fn extend<I: IntoIterator<Item = usize>>(&mut self, rows: I) {
        rows.into_iter().for_each(|row| self.insert(row));
    }
}

pub(super) struct RowSlots {
    set: RowSet,
    before: Vec<usize>,
    rows: Vec<usize>,
}

impl From<RowSet> for RowSlots {
    fn from(set: RowSet) -> Self {
        Self {
            before: set
                .words
                .iter()
                .scan(0, |held, word| {
                    let before = *held;
                    *held += word.count_ones() as usize;
                    Some(before)
                })
                .collect(),
            rows: set.iter().collect(),
            set,
        }
    }
}

impl RowSlots {
    pub fn rows(&self) -> &[usize] {
        &self.rows
    }

    pub fn holds(&self, row: usize) -> bool {
        self.set.contains(row)
    }

    #[inline]
    pub fn slot(&self, row: usize) -> Option<usize> {
        self.holds(row)
            .then(|| self.before[row / WORD_ROWS] + self.set.below(row))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slots_number_the_held_rows_in_order() {
        let held = [0, 1, 63, 64, 130, 199];
        let mut set = RowSet::within(200);
        set.extend(held);
        assert!(set.iter().eq(held));
        let slots = RowSlots::from(set);
        assert_eq!(slots.rows(), held);
        (0..400).for_each(|row| {
            assert_eq!(slots.slot(row), held.iter().position(|&held| held == row));
        });
    }
}
