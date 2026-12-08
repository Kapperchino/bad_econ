use anyhow::{Context, Result};
use bad_econ_domain::Phase;

#[derive(Clone, Copy)]
pub struct Clock {
    pub day: u64,
    pub audited_day: u64,
    pub next_phase: Phase,
}

impl Clock {
    pub fn opening(day: u64) -> Self {
        Self {
            day,
            audited_day: day,
            next_phase: Phase::Opening,
        }
    }

    pub fn kernel_day(self) -> Result<u32> {
        u32::try_from(self.day).context("day identity capacity exhausted")
    }

    pub fn expect(self, phase: Phase) -> Result<()> {
        (self.next_phase == phase)
            .then_some(())
            .with_context(|| format!("expected {:?}, received {phase:?}", self.next_phase))
    }

    pub fn complete(&mut self, phase: Phase) {
        self.audited_day = match phase {
            Phase::Audit => self.day,
            _ => self.audited_day,
        };
        self.next_phase = phase.next();
    }

    pub fn rewind(&mut self) {
        self.day = self.audited_day;
        self.next_phase = Phase::Opening;
    }
}
