use crate::tables::ActorView;
use crate::*;
use bad_econ_domain::labor::{Dispute, EmployerTactic};

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum LaborOrganization {
    Individual,
    Unions,
}

#[derive(CubeType, Clone, Copy)]
pub struct Workplace {
    pub dispute: Code<Dispute>,
    pub tactic: Code<EmployerTactic>,
    pub organized: u32,
}

#[cube]
impl Workplace {
    pub fn of(firm: &ActorView) -> Self {
        Workplace {
            dispute: firm.code::<Dispute>(),
            tactic: firm.code::<EmployerTactic>(),
            organized: firm.organized_firms().extract(LOW_WORD),
        }
    }

    pub fn struck(&self) -> bool {
        self.dispute.is(Dispute::Strike)
    }

    pub fn picketed(&self, firms: u32) -> bool {
        self.struck() && 2 * self.organized >= firms
    }

    pub fn idled(&self, firms: u32) -> bool {
        self.picketed(firms) && self.tactic.is(EmployerTactic::Tolerate)
    }
}
