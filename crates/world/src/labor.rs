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
    pub fn at(ledger: &Ledger<'_>, firm: u32) -> Self {
        Workplace {
            dispute: ledger.code::<Dispute>(firm),
            tactic: ledger.code::<EmployerTactic>(firm),
        }
    }

    pub fn struck(&self) -> bool {
        self.dispute.is(Dispute::Strike)
    }

    pub fn idled(&self) -> bool {
        self.struck() && self.tactic.is(EmployerTactic::Tolerate)
    }
}

#[cube]
pub fn agreed_wage(ledger: &Ledger<'_>, firm: u32) -> u32 {
    select(
        Workplace::at(ledger, firm).dispute.is(Dispute::Agreement),
        ledger.number(Field::AgreedWage, firm),
        0,
    )
}
