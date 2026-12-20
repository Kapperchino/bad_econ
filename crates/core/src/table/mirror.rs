use super::{Column, ColumnMarker, TableLayout};

#[derive(Clone, Debug, PartialEq)]
pub struct Mirror {
    pub layout: TableLayout,
    pub stride: usize,
    pub rows: usize,
    pub words: Vec<u32>,
}

impl Mirror {
    pub fn empty(layout: TableLayout, stride: usize, rows: usize) -> Self {
        let words = vec![0; layout.row_words() * stride];
        Self {
            layout,
            stride,
            rows,
            words,
        }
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
