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
}

#[cube]
impl Workplace {
    pub fn of(firm: &ActorView) -> Self {
        Workplace {
            dispute: firm.code::<Dispute>(),
            tactic: firm.code::<EmployerTactic>(),
        }
    }

    pub fn struck(&self) -> bool {
        self.dispute.is(Dispute::Strike)
    }

    pub fn idled(&self) -> bool {
        self.struck() && self.tactic.is(EmployerTactic::Tolerate)
    }
}
