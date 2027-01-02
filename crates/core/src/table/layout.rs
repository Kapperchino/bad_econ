use super::{ColumnId, KeySet};
use crate::fault::{Faults, column_mark};
use bad_econ_compute::kernel::prelude::*;
use bad_econ_compute::storage::{
    layout::{HIGH_WORD, LOW_WORD, TICK_WORDS, decode},
    tiles::Words,
    words::{Ticks, ticks},
};
use std::{
    borrow::Cow,
    hash::{DefaultHasher, Hash, Hasher},
    ops::Range,
    sync::Arc,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Width {
    Narrow,
    Whole,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ColumnSpan {
    pub column: ColumnId,
    pub start: u32,
    pub words: u32,
    pub width: Width,
    pub outer: u32,
    pub inner: u32,
    pub kept: KeySet,
}

impl ColumnSpan {
    fn assumed(column: ColumnId) -> Self {
        Self {
            column,
            start: 0,
            words: 1,
            width: Width::Whole,
            outer: 2,
            inner: 1,
            kept: KeySet::Every,
        }
    }

    pub(super) fn held(self, width: Width) -> Self {
        Self {
            words: match width {
                Width::Narrow => 1,
                Width::Whole => self.value_words(),
            },
            width,
            ..self
        }
    }

    pub fn value_words(&self) -> u32 {
        match self.width {
            Width::Narrow => TICK_WORDS as u32,
            Width::Whole => self.words,
        }
    }

    pub fn unpacked<'a>(&self, stored: &'a [u32]) -> Cow<'a, [u32]> {
        match self.width {
            Width::Narrow => {
                let mut values = vec![0; stored.len() * TICK_WORDS];
                values
                    .chunks_exact_mut(TICK_WORDS)
                    .zip(stored)
                    .for_each(|(value, &word)| value[LOW_WORD] = word);
                values.into()
            }
            Width::Whole => stored.into(),
        }
    }

    pub fn amounts(&self, stored: &[u32]) -> Vec<u64> {
        match self.width {
            Width::Narrow => stored.iter().copied().map(u64::from).collect(),
            Width::Whole => decode(stored),
        }
    }

    pub fn packed<'a>(&self, values: &'a [u32]) -> Cow<'a, [u32]> {
        match self.width {
            Width::Narrow => values
                .chunks_exact(TICK_WORDS)
                .map(|value| value[LOW_WORD])
                .collect(),
            Width::Whole => values.into(),
        }
    }

    pub fn outgrown(&self, values: &[u32]) -> bool {
        match self.width {
            Width::Narrow => {
                let values = values.chunks_exact(TICK_WORDS);
                values.fold(0, |high, value| high | value[HIGH_WORD]) != 0
            }
            Width::Whole => false,
        }
    }

    fn held_keys(self) -> impl Iterator<Item = u32> {
        (0..self.outer * self.inner).filter(move |&key| self.kept.holds(key))
    }

    pub(crate) fn slot(&self, key: u32) -> u32 {
        self.kept.slot(key)
    }

    pub fn keys(&self) -> u32 {
        self.kept.slot(self.outer * self.inner)
    }

    pub fn row_words(&self) -> u32 {
        self.keys() * self.words
    }

    pub fn starts(self, stride: usize) -> impl Iterator<Item = usize> {
        self.held_keys()
            .map(move |key| self.word(stride, 0, [0, key as usize]))
    }

    pub(crate) fn strip(&self, stride: usize, rows: usize, key: u32) -> Range<usize> {
        let start = self.word(stride, 0, [0, key as usize]);
        start..start + rows * self.words as usize
    }

    pub fn word(&self, stride: usize, row: usize, [outer, inner]: [usize; 2]) -> usize {
        let key = self.kept.slot((outer * self.inner as usize + inner) as u32);
        (self.start as usize + (key * self.words) as usize) * stride + row * self.words as usize
    }
}

#[device_fn]
pub(crate) fn span_word(#[comptime] span: ColumnSpan, stride: u32, row: u32, key: u32) -> u32 {
    (comptime!(span.start) + key * comptime!(span.words)) * stride + row * comptime!(span.words)
}

#[device_fn]
pub fn cell_word(#[comptime] span: ColumnSpan, base: u32, stride: u32, row: u32, key: u32) -> u32 {
    base + span_word(span, stride, row, key)
}

#[device_fn]
pub fn amount_at(words: &Words, at: u32, #[comptime] span: ColumnSpan) -> Ticks {
    match comptime!(span.width) {
        Width::Narrow => ticks(words.get(at), 0u32),
        Width::Whole => words.amount(at),
    }
}

#[device_fn]
pub fn set_amount_at(
    words: &mut Words,
    faults: &mut Faults,
    at: u32,
    #[comptime] span: ColumnSpan,
    amount: Ticks,
) {
    match comptime!(span.width) {
        Width::Narrow => {
            faults.outgrow(
                comptime!(column_mark(span.column)),
                amount.extract(HIGH_WORD) != 0,
            );
            words.set(at, amount.extract(LOW_WORD));
        }
        Width::Whole => words.set_amount(at, amount),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct StripRun {
    first: u32,
    count: u32,
}

#[derive(KernelType)]
pub(super) struct StripPlace {
    pub start: u32,
    pub words: u32,
}

#[device_fn]
pub(super) fn strip_place(#[comptime] layout: TableLayout, strip: u32) -> StripPlace {
    let mut start = strip;
    let mut words = 1u32;
    #[unroll]
    for at in 0..comptime!(layout.whole_strips().len()) {
        let whole = comptime!(layout.whole_strips()[at]);
        let before = max(strip, comptime!(whole.first)) - comptime!(whole.first);
        start += min(before, comptime!(whole.count));
        words += u32::cast_from(strip >= comptime!(whole.first) && before < comptime!(whole.count));
    }
    StripPlace { start, words }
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

    pub(super) fn held(&self, width: impl Fn(ColumnId) -> Width) -> Self {
        let spans = self.spans.iter();
        Self::new(spans.map(|span| span.held(width(span.column)))).packed()
    }

    pub fn whole(&self) -> Self {
        match self.narrow().next() {
            Some(_) => self.held(|_| Width::Whole),
            None => self.clone(),
        }
    }

    pub fn narrow(&self) -> impl Iterator<Item = &ColumnSpan> {
        let spans = self.spans.iter();
        spans.filter(|span| span.width == Width::Narrow)
    }

    fn whole_strips(&self) -> Vec<StripRun> {
        self.strips()
            .enumerate()
            .filter(|(_, (span, _))| span.width == Width::Whole)
            .map(|(strip, _)| strip as u32)
            .fold(Vec::<StripRun>::new(), |mut runs, strip| {
                match runs.last_mut() {
                    Some(run) if run.first + run.count == strip => run.count += 1,
                    _ => runs.push(StripRun {
                        first: strip,
                        count: 1,
                    }),
                }
                runs
            })
    }

    pub fn ordinal(&self, column: ColumnId, key: u32) -> u32 {
        let before = self.spans.iter().take_while(|span| span.column != column);
        let slot = self.kept(column).map_or(key, |kept| kept.slot(key));
        before.map(ColumnSpan::keys).sum::<u32>() + slot
    }

    pub fn digest(&self) -> u64 {
        self.digest
    }

    pub fn assumes(&self) -> bool {
        self.unlisted == Unlisted::Assumed
    }

    pub fn kept(&self, column: ColumnId) -> Option<KeySet> {
        let mut spans = self.spans.iter();
        spans
            .find(|span| span.column == column)
            .map(|span| span.kept)
    }

    pub fn lists(&self, column: ColumnId) -> bool {
        self.kept(column).is_some()
    }

    pub fn holds(&self, column: ColumnId, key: u32) -> bool {
        self.kept(column).is_some_and(|kept| kept.holds(key))
    }

    pub fn spans(&self) -> &[ColumnSpan] {
        &self.spans
    }

    pub fn strips(&self) -> impl Iterator<Item = (&ColumnSpan, u32)> {
        let spans = self.spans.iter();
        spans.flat_map(|span| span.held_keys().map(move |key| (span, key)))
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

    pub fn fit(&self, column: ColumnId, words: usize) -> Width {
        let span = self.span(column);
        let fits = match self.unlisted {
            Unlisted::Assumed => true,
            Unlisted::Refused => span.value_words() as usize == words,
        };
        assert!(
            fits,
            "{}::{} does not hold values of {words} words",
            column.table, column.name
        );
        span.width
    }

    pub fn retain(&self, keep: impl Fn(ColumnId) -> bool) -> Self {
        Self::new(self.spans.iter().copied().filter(|span| keep(span.column)))
    }
}

impl bad_econ_compute::kernel::Symbol for ColumnSpan {
    fn capture(
        &self,
        _: &bad_econ_compute::kernel::Scope,
        _: bad_econ_compute::kernel::Capture,
    ) -> Self {
        *self
    }
}
