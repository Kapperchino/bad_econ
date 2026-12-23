use super::TableStore;
use crate::table::ColumnSpan;
use std::ops::Range;

const WINDOW_WORDS: usize = 4 * 1024 * 1024;

pub struct Strip<'a> {
    pub span: ColumnSpan,
    pub key: u32,
    pub words: &'a [u32],
}

pub(super) struct StripPlace {
    pub span: ColumnSpan,
    pub key: u32,
    pub words: Range<usize>,
}

pub(super) struct Window {
    pub words: Range<usize>,
    pub strips: Vec<StripPlace>,
}

impl Window {
    pub fn over(table: &TableStore) -> Vec<Self> {
        table
            .layout
            .strips()
            .fold(Vec::<Self>::new(), |mut windows, (&span, key)| {
                let strip = table.strip(span.column, key);
                let end = strip.start + table.stride * span.words as usize;
                let place = |window: usize| StripPlace {
                    span,
                    key,
                    words: strip.start - window..strip.end - window,
                };
                match windows.last_mut() {
                    Some(window) if end - window.words.start <= WINDOW_WORDS => {
                        window.strips.push(place(window.words.start));
                        window.words.end = end;
                    }
                    _ => windows.push(Self {
                        words: strip.start..end,
                        strips: vec![place(strip.start)],
                    }),
                }
                windows
            })
    }
}
