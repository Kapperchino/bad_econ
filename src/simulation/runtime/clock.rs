use crate::domain::Phase;
use anyhow::{Context, Result};

#[derive(Clone, Copy)]
pub(in crate::simulation) struct Clock {
    pub(in crate::simulation) day: u64,
    pub(in crate::simulation) audited_day: u64,
    pub(in crate::simulation) next_phase: Phase,
    pub(in crate::simulation) matching_round: usize,
}

impl Clock {
    pub(in crate::simulation) fn opening(day: u64) -> Self {
        Self {
            day,
            audited_day: day,
            next_phase: Phase::Opening,
            matching_round: 0,
        }
    }

    pub(in crate::simulation) fn expect(self, phase: Phase) -> Result<()> {
        (self.next_phase == phase)
            .then_some(())
            .with_context(|| format!("expected {:?}, received {phase:?}", self.next_phase))
    }

    pub(in crate::simulation) fn complete(&mut self, phase: Phase) {
        self.audited_day = match phase {
            Phase::Audit => self.day,
            _ => self.audited_day,
        };
        self.next_phase = phase.next();
    }

    pub(in crate::simulation) fn rewind(&mut self) {
        self.day = self.audited_day;
        self.next_phase = Phase::Opening;
    }
}
