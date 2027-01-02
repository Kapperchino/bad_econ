use crate::touch::{Constants, Span, Touch, Usage};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct Level(u32);

impl Level {
    fn next(self) -> Self {
        Self(self.0 + 1)
    }

    pub fn depth(self) -> u32 {
        self.0
    }
}

enum Relation {
    Reads,
    Settles,
    Overwrites,
}

#[derive(Debug)]
struct Trace {
    span: Span,
    read: Level,
    written: Level,
    settled: Level,
    constants: Constants,
}

impl Trace {
    fn untouched(span: Span) -> Self {
        Self {
            span,
            read: Level::default(),
            written: Level::default(),
            settled: Level::default(),
            constants: Constants::default(),
        }
    }

    fn relation(&self, touch: &Touch) -> Relation {
        match &touch.usage {
            Usage::Read => Relation::Reads,
            Usage::Settle(constants)
                if self.span == touch.span && self.constants.agrees(constants) =>
            {
                Relation::Settles
            }
            Usage::Settle(_) | Usage::Write => Relation::Overwrites,
        }
    }

    fn before(&self, touch: &Touch) -> Level {
        match self.relation(touch) {
            Relation::Reads => self.written.max(self.settled),
            Relation::Settles => self.written.max(self.read),
            Relation::Overwrites => self.written.max(self.settled).max(self.read),
        }
    }

    fn touched(self, touch: &Touch, at: Level) -> Self {
        match (self.relation(touch), &touch.usage) {
            (Relation::Reads, _) => Self {
                read: self.read.max(at),
                ..self
            },
            (Relation::Settles, Usage::Settle(constants)) => Self {
                settled: self.settled.max(at),
                constants: self.constants.union(constants),
                ..self
            },
            _ => Self {
                written: at,
                ..Self::untouched(self.span)
            },
        }
    }
}

#[derive(Debug, Default)]
pub struct Levels {
    buffers: HashMap<usize, Vec<Trace>>,
    last: Level,
}

impl Levels {
    pub fn place(&mut self, touches: &[Touch]) -> Level {
        self.place_at(touches, self.before(touches).next())
    }

    pub fn place_in_order(&mut self, touches: &[Touch]) -> Level {
        self.place_at(touches, self.before(touches).next().max(self.last))
    }

    fn place_at(&mut self, touches: &[Touch], level: Level) -> Level {
        touches.iter().for_each(|touch| self.record(touch, level));
        self.last = self.last.max(level);
        level
    }

    pub fn depth(&self) -> u32 {
        self.last.depth()
    }

    pub fn clear(&mut self) {
        self.buffers.clear();
        self.last = Level::default();
    }

    fn before(&self, touches: &[Touch]) -> Level {
        touches
            .iter()
            .flat_map(|touch| {
                self.buffers
                    .get(&touch.span.buffer)
                    .into_iter()
                    .flatten()
                    .filter(|trace| trace.span.overlaps(touch.span))
                    .map(|trace| trace.before(touch))
            })
            .max()
            .unwrap_or_default()
    }

    fn record(&mut self, touch: &Touch, at: Level) {
        let traces = self.buffers.entry(touch.span.buffer).or_default();
        let known = traces
            .iter()
            .position(|trace| trace.span == touch.span)
            .map(|index| traces.swap_remove(index));
        if let Usage::Write = touch.usage {
            traces.retain(|trace| !touch.span.covers(trace.span));
        }
        traces.push(
            known
                .unwrap_or_else(|| Trace::untouched(touch.span))
                .touched(touch, at),
        );
    }
}
