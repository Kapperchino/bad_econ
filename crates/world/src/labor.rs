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
    pub tactic: Code<EmployerTactic>,
    pub struck: u32,
    pub agreed: u32,
    pub beaten: u32,
}

#[cube]
impl Workplace {
    pub fn of(firm: &ActorView) -> Self {
        Workplace {
            tactic: firm.code::<EmployerTactic>(),
            struck: firm.struck_firms().extract(LOW_WORD),
            agreed: firm.agreed_firms().extract(LOW_WORD),
            beaten: firm.beaten_firms().extract(LOW_WORD),
        }
    }

    pub fn struck(&self) -> bool {
        self.struck > 0
    }

    pub fn picketed(&self, firms: u32) -> bool {
        self.struck() && 2 * self.struck >= firms
    }

    pub fn agrees(&self) -> bool {
        self.agreed > 0
    }

    pub fn disputing(&self, dispute: u32, firms: u32) -> u32 {
        match dispute {
            Dispute::STRIKE_WORD => self.struck,
            Dispute::AGREEMENT_WORD => self.agreed,
            Dispute::DEFEAT_WORD => self.beaten,
            _ => firms - min(self.struck + self.agreed + self.beaten, firms),
        }
    }

    pub fn idled(&self, firms: u32) -> bool {
        self.picketed(firms) && self.tactic.is(EmployerTactic::Tolerate)
    }
}
