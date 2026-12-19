use crate::{
    hazards::{Hazards, Mark},
    touch::Touch,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct Level(u32);

impl Mark for Level {
    fn join(self, other: Self) -> Self {
        self.max(other)
    }
}

impl Level {
    fn next(self) -> Self {
        Self(self.0 + 1)
    }

    pub fn depth(self) -> u32 {
        self.0
    }
}

#[derive(Debug, Default)]
pub struct Levels {
    hazards: Hazards<Level>,
    last: Level,
}

impl Levels {
    pub fn place(&mut self, touches: &[Touch]) -> Level {
        let level = self.hazards.before(touches).next();
        self.hazards.record(touches, level);
        self.last = self.last.join(level);
        level
    }

    pub fn depth(&self) -> u32 {
        self.last.depth()
    }

    pub fn clear(&mut self) {
        self.hazards.clear();
        self.last = Level::default();
    }
}
