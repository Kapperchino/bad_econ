use super::ColumnId;
use cubecl::prelude::*;
use std::{
    hash::{DefaultHasher, Hash, Hasher},
    sync::Arc,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ColumnSpan {
    pub column: ColumnId,
    pub start: u32,
    pub words: u32,
    pub outer: u32,
    pub inner: u32,
}

impl ColumnSpan {
    fn assumed(column: ColumnId) -> Self {
        Self {
            column,
            start: 0,
            words: 1,
            outer: 2,
            inner: 1,
        }
    }

    pub fn keys(&self) -> u32 {
        self.outer * self.inner
    }

    pub fn row_words(&self) -> u32 {
        self.keys() * self.words
    }

    pub fn ordinal(&self, key: u32) -> u32 {
        self.start / self.words + key
    }

    pub fn starts(self, stride: usize) -> impl Iterator<Item = usize> {
        (0..self.keys() as usize).map(move |key| self.word(stride, 0, [0, key]))
    }

    pub fn word(&self, stride: usize, row: usize, [outer, inner]: [usize; 2]) -> usize {
        let key = outer * self.inner as usize + inner;
        (self.start as usize + key * self.words as usize) * stride + row * self.words as usize
    }
}

#[cube]
pub fn cell_word(#[comptime] span: ColumnSpan, base: u32, stride: u32, row: u32, key: u32) -> u32 {
    base + (comptime!(span.start) + key * comptime!(span.words)) * stride
        + row * comptime!(span.words)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Unlisted {
    #[default]
    Refused,
    Assumed,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TableLayout {
    spans: Arc<[ColumnSpan]>,
    unlisted: Unlisted,
    digest: u64,
}

impl Hash for TableLayout {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.digest.hash(state);
    }
}

impl TableLayout {
    pub fn new(spans: impl IntoIterator<Item = ColumnSpan>) -> Self {
        let spans = spans.into_iter().collect::<Arc<[ColumnSpan]>>();
        let mut hasher = DefaultHasher::new();
        spans.hash(&mut hasher);
        Self {
            digest: hasher.finish(),
            unlisted: Unlisted::Refused,
            spans,
        }
    }

    pub fn assumed() -> Self {
        Self {
            unlisted: Unlisted::Assumed,
            ..Self::new([])
        }
    }

    pub fn packed(&self) -> Self {
        Self::new(self.spans.iter().scan(0, |start, span| {
            let packed = ColumnSpan {
                start: *start,
                ..*span
            };
            *start += span.row_words();
            Some(packed)
        }))
    }

    pub fn digest(&self) -> u64 {
        self.digest
    }

    pub fn assumes(&self) -> bool {
        self.unlisted == Unlisted::Assumed
    }

    pub fn lists(&self, column: ColumnId) -> bool {
        self.spans.iter().any(|span| span.column == column)
    }

    pub fn spans(&self) -> &[ColumnSpan] {
        &self.spans
    }

    pub fn row_words(&self) -> usize {
        self.spans
            .iter()
            .map(|span| span.row_words() as usize)
            .sum()
    }

    pub fn span(&self, column: ColumnId) -> ColumnSpan {
        let listed = self
            .spans
            .iter()
            .copied()
            .find(|span| span.column == column);
        match (listed, self.unlisted) {
            (Some(span), _) => span,
            (None, Unlisted::Assumed) => ColumnSpan::assumed(column),
            (None, Unlisted::Refused) => {
                panic!("{}::{} is not declared here", column.table, column.name)
            }
        }
    }

    pub fn fit(&self, column: ColumnId, words: usize) {
        let fits = match self.unlisted {
            Unlisted::Assumed => true,
            Unlisted::Refused => self.span(column).words as usize == words,
        };
        assert!(
            fits,
            "{}::{} does not hold values of {words} words",
            column.table, column.name
        );
    }

    pub fn retain(&self, keep: impl Fn(ColumnId) -> bool) -> Self {
        Self::new(self.spans.iter().copied().filter(|span| keep(span.column)))
    }
}
