use crate::touch::{Constants, Span, Touch, Usage};
use std::collections::HashMap;

pub trait Mark: Copy + Default {
    fn join(self, other: Self) -> Self;
}

#[derive(Debug)]
struct Trace<M> {
    span: Span,
    read: M,
    written: M,
    settled: M,
    constants: Constants,
}

enum Relation {
    Reads,
    Settles,
    Overwrites,
}

impl<M: Mark> Trace<M> {
    fn untouched(span: Span) -> Self {
        Self {
            span,
            read: M::default(),
            written: M::default(),
            settled: M::default(),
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

    fn before(&self, touch: &Touch) -> M {
        match self.relation(touch) {
            Relation::Reads => self.written.join(self.settled),
            Relation::Settles => self.written.join(self.read),
            Relation::Overwrites => self.written.join(self.settled).join(self.read),
        }
    }

    fn touched(self, touch: &Touch, at: M) -> Self {
        match (self.relation(touch), &touch.usage) {
            (Relation::Reads, _) => Self {
                read: self.read.join(at),
                ..self
            },
            (Relation::Settles, Usage::Settle(constants)) => Self {
                settled: self.settled.join(at),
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

#[derive(Debug)]
pub struct Hazards<M> {
    buffers: HashMap<usize, Vec<Trace<M>>>,
}

impl<M> Default for Hazards<M> {
    fn default() -> Self {
        Self {
            buffers: HashMap::new(),
        }
    }
}

impl<M: Mark> Hazards<M> {
    pub fn before(&self, touches: &[Touch]) -> M {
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
            .fold(M::default(), M::join)
    }

    pub fn record(&mut self, touches: &[Touch], at: M) {
        touches.iter().for_each(|touch| self.touch(touch, at));
    }

    pub fn clear(&mut self) {
        self.buffers.clear();
    }

    fn touch(&mut self, touch: &Touch, at: M) {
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
