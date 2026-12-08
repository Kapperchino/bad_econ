use anyhow::{Context, Result};
use bad_econ_domain::Phase;

#[derive(Clone, Copy)]
pub(crate) struct Clock {
    pub(crate) day: u64,
    pub(crate) audited_day: u64,
    pub(crate) next_phase: Phase,
}

impl Clock {
    pub(crate) fn opening(day: u64) -> Self {
        Self {
            day,
            audited_day: day,
            next_phase: Phase::Opening,
        }
    }

    pub(crate) fn kernel_day(self) -> Result<u32> {
        u32::try_from(self.day).context("day identity capacity exhausted")
    }

    pub(crate) fn expect(self, phase: Phase) -> Result<()> {
        (self.next_phase == phase)
            .then_some(())
            .with_context(|| format!("expected {:?}, received {phase:?}", self.next_phase))
    }

    pub(crate) fn complete(&mut self, phase: Phase) {
        self.audited_day = match phase {
            Phase::Audit => self.day,
            _ => self.audited_day,
        };
        self.next_phase = phase.next();
    }

    pub(crate) fn rewind(&mut self) {
        self.day = self.audited_day;
        self.next_phase = Phase::Opening;
    }
}
