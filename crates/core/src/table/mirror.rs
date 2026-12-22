use super::{Column, ColumnId, ColumnMarker, TableLayout};
use std::{borrow::Cow, collections::BTreeSet, ops::Range};

#[derive(Clone, Debug, PartialEq)]
pub struct Mirror {
    pub layout: TableLayout,
    pub stride: usize,
    pub rows: usize,
    pub words: Vec<u32>,
}

impl Mirror {
    pub fn empty(layout: TableLayout, stride: usize, rows: usize) -> Self {
        let layout = layout.whole();
        let words = vec![0; layout.row_words() * stride];
        Self {
            layout,
            stride,
            rows,
            words,
        }
    }

    pub(crate) fn unpacked(
        layout: &TableLayout,
        stride: usize,
        rows: usize,
        words: Vec<u32>,
    ) -> Self {
        match layout.narrow().next() {
            None => Self {
                layout: layout.clone(),
                stride,
                rows,
                words,
            },
            Some(_) => layout.strips().fold(
                Self::empty(layout.clone(), stride, rows),
                |mut mirror, (span, key)| {
                    let start = span.word(stride, 0, [0, key as usize]);
                    let stored = &words[start..start + rows * span.words as usize];
                    mirror
                        .strip_mut(span.column, key)
                        .copy_from_slice(&span.unpacked(stored));
                    mirror
                },
            ),
        }
    }

    pub(crate) fn packed(&self, layout: &TableLayout) -> Cow<'_, [u32]> {
        match self.layout == *layout {
            true => self.words.as_slice().into(),
            false => layout
                .strips()
                .fold(
                    vec![0; layout.row_words() * self.stride],
                    |mut words, (span, key)| {
                        let start = span.word(self.stride, 0, [0, key as usize]);
                        let stored = start..start + self.rows * span.words as usize;
                        words[stored].copy_from_slice(&span.packed(self.strip(span.column, key)));
                        words
                    },
                )
                .into(),
        }
    }

    pub(crate) fn outgrown(&self, layout: &TableLayout) -> BTreeSet<ColumnId> {
        layout
            .strips()
            .filter(|(span, key)| span.outgrown(self.strip(span.column, *key)))
            .map(|(span, _)| span.column)
            .collect()
    }

    fn cells(&self, column: ColumnId, key: u32) -> Range<usize> {
        let span = self.layout.span(column);
        let start = span.word(self.stride, 0, [0, key as usize]);
        start..start + self.rows * span.words as usize
    }

    pub fn strip(&self, column: ColumnId, key: u32) -> &[u32] {
        &self.words[self.cells(column, key)]
    }

    pub fn strip_mut(&mut self, column: ColumnId, key: u32) -> &mut [u32] {
        let cells = self.cells(column, key);
        &mut self.words[cells]
    }

    pub fn get<C: ColumnMarker>(&self, row: usize, keys: [usize; 2]) -> <C::Value as Column>::Host {
        let at = self.layout.span(C::ID).word(self.stride, row, keys);
        C::Value::decode(&self.words[at..])
    }

    pub fn set<C: ColumnMarker>(
        &mut self,
        row: usize,
        keys: [usize; 2],
        value: <C::Value as Column>::Host,
    ) {
        let at = self.layout.span(C::ID).word(self.stride, row, keys);
        let mut encoded = Vec::with_capacity(C::Value::WORDS);
        C::Value::encode(value, &mut encoded);
        self.words[at..at + C::Value::WORDS].copy_from_slice(&encoded);
    }

    pub fn fill<C: ColumnMarker>(
        &mut self,
        values: impl IntoIterator<Item = <C::Value as Column>::Host>,
    ) {
        let mut encoded = Vec::with_capacity(C::Value::WORDS * self.rows);
        values
            .into_iter()
            .for_each(|value| C::Value::encode(value, &mut encoded));
        let start = self.layout.span(C::ID).word(self.stride, 0, [0, 0]);
        self.words[start..start + encoded.len()].copy_from_slice(&encoded);
    }
}
