use bad_econ_compute::storage::codes::Code;
use bad_econ_core::{
    Ticks, record, table,
    table::{Ref, Unique},
};
use bad_econ_domain::{codes::word_codes, finance::Consent, ledger::Decision};
use bad_econ_world::tables::Actor;
use cubecl::prelude::*;

word_codes! {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum LoanDecision {
        NoEvent = 0,
        Accepted = 1,
        Rejected = 2,
    }
}

impl LoanDecision {
    pub fn event(self) -> Option<Decision> {
        match self {
            Self::NoEvent => None,
            Self::Accepted => Some(Decision::Accepted),
            Self::Rejected => Some(Decision::Rejected),
        }
    }
}

#[table]
pub struct Bank {
    reserve: Ticks,
    equity: Ticks,
    risk_assets: Ticks,
}

#[table]
pub struct BankRule {
    minimum_capital: u32,
    risk_weight: u32,
}

#[table]
pub struct BankReport {
    reserve: Ticks,
    principal: Ticks,
    interest: Ticks,
    active: Ticks,
    overdue: Ticks,
}

#[table]
pub struct Loan {
    principal: Ticks,
    interest: Ticks,
    interest_remainder: Ticks,
    due: Ticks,
    status: Ticks,
    risk_assets: Ticks,
    last_accrual: Ticks,
}

#[table]
pub struct LoanTerm {
    bank: Ref<Bank>,
    borrower: Unique<Actor>,
    requested: Ticks,
    target_cash: Ticks,
    first_day: u32,
    term: u32,
    daily_rate: u32,
    surplus: Ticks,
    debt_service: Ticks,
    service_fraction: u32,
    advance: u32,
    collateral: Ticks,
    secured: Ticks,
    consent: Code<Consent>,
    decision: Code<LoanDecision>,
}

#[table]
pub struct Treasury {
    balance: Ticks,
}

#[table]
pub struct Claimant {
    household: Unique<Actor>,
    target: Ticks,
    consent: Code<Consent>,
    granted: Ticks,
}

#[record]
pub struct SupportRequest {
    pub claimant: Unique<Claimant>,
    pub household: Unique<Actor>,
    pub need: Ticks,
}

#[record]
pub struct SupportGrant {
    pub claimant: Unique<Claimant>,
    pub household: Unique<Actor>,
    pub treasury: Ref<Treasury>,
    pub amount: Ticks,
}
