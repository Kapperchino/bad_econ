use super::{
    credit::{CreditCapacity, CreditTerms},
    tables::*,
};
use bad_econ_core::model::prelude::*;
use bad_econ_core::storage::{
    codes::{Code, code_word},
    layout::{HIGH_WORD, LOW_WORD},
    words::*,
};
use bad_econ_core::{
    fault::{ArithmeticOverflow, CheckedAmounts, checked, reject},
    index::Partition,
    model,
    system::Clock,
    table::{Ref, Unique},
};
use bad_econ_domain::finance::{Consent, FINANCE_SCALE, LoanStatus};
use bad_econ_world::institutions::{lend, repay};
use bad_econ_world::{host::InvalidCoordinate, tables::Actors};

#[value]
struct BankBook {
    equity: Ticks,
    risk_assets: Ticks,
}

#[calculation]
impl BankBook {
    fn of(row: &BankRow) -> BankBook {
        BankBook {
            equity: row.equity,
            risk_assets: row.risk_assets,
        }
    }

    fn post(&self, row: &mut BankRow) {
        row.equity = self.equity;
        row.risk_assets = self.risk_assets;
    }

    fn settle(&mut self, equity: Ticks, released: Ticks) {
        self.equity = equity;
        self.risk_assets = minus(self.risk_assets, released);
    }
}

#[model]
pub fn issue_loans(
    row: &mut Bank,
    rules: BankRules,
    loans: Loans,
    terms: LoanTerms,
    actors: Actors,
    held: Partition<loan_term::bank>,
    clock: Clock,
) {
    let bank = row.own();
    let day = clock.day();
    let rule = rules.at(Ref::<BankRule>::new(bank.row()));
    let mut book = BankBook::of(&row);
    for at in 0..held.count(bank.row()) {
        let mut contract = terms.edit(held.own(bank, at));
        let mut loan = loans.edit(Unique::<Loan>::beside::<LoanTerm>(contract.own()));
        let mut borrower = actors.edit(contract.borrower());
        let mut decision = Code::<LoanDecision>::of(LoanDecision::NoEvent);
        let cash = borrower.cash();
        let requested = minimum(contract.requested(), positive(contract.target_cash(), cash));
        let eligible = equal(
            loan.status(),
            ticks(code_word::<LoanStatus>(LoanStatus::Dormant), 0),
        ) && day >= contract.first_day()
            && contract.consent().is(Consent::Granted)
            && !equal(requested, zero());
        if eligible {
            decision.set(LoanDecision::Rejected);
            let mut lending = CheckedAmounts::empty();
            let capacity = CreditCapacity {
                equity: book.equity,
                minimum_capital: rule.minimum_capital(),
                risk_assets: book.risk_assets,
                risk_weight: rule.risk_weight(),
                liquidity: row.reserve,
            };
            let credit = CreditTerms {
                requested,
                term: contract.term(),
                rate: contract.daily_rate(),
                surplus: contract.surplus(),
                debt_service: contract.debt_service(),
                service_fraction: contract.service_fraction(),
                advance: contract.advance(),
                collateral: contract.collateral(),
                secured: contract.secured(),
            };
            let amount = credit.limit(&capacity, &mut lending);
            let risk = lending.take(CheckedTicks::ceiling_ratio(
                amount,
                capacity.risk_weight,
                FINANCE_SCALE,
            ));
            let next_risk = lending.take(plus(capacity.risk_assets, risk));
            lending.take(plus(cash, amount));
            let due = day + credit.term;
            let expired = due < day;
            if expired {
                reject::<ArithmeticOverflow>();
            }
            let valid = lending.finish();
            if !expired && valid && !equal(amount, zero()) {
                decision.set(LoanDecision::Accepted);
                lend(&mut row, &mut borrower, amount);
                book.risk_assets = next_risk;
                loan.set_principal(amount);
                loan.set_due(ticks(due, 0));
                loan.set_status(ticks(code_word::<LoanStatus>(LoanStatus::Active), 0));
                loan.set_risk_assets(risk);
                loan.set_last_accrual(ticks(day, 0));
            }
        }
        contract.set_decision(decision);
    }
    book.post(&mut row);
}

#[model]
pub fn collect_loans(
    row: &mut Bank,
    loans: Loans,
    terms: LoanTerms,
    actors: Actors,
    held: Partition<loan_term::bank>,
    clock: Clock,
) {
    let bank = row.own();
    let day = clock.day();
    let mut book = BankBook::of(&row);
    for at in 0..held.count(bank.row()) {
        let mut contract = terms.edit(held.own(bank, at));
        let mut loan = loans.edit(Unique::<Loan>::beside::<LoanTerm>(contract.own()));
        let mut decision = Code::<LoanDecision>::of(LoanDecision::NoEvent);
        let status = Code::<LoanStatus>::load(loan.status().extract(LOW_WORD));
        if status.is(LoanStatus::Active) || status.is(LoanStatus::Overdue) {
            let mut borrower = actors.edit(contract.borrower());
            let mut accrual = CheckedAmounts::empty();
            let principal = loan.principal();
            let last = loan.last_accrual().extract(LOW_WORD);
            let elapsed = day - min(day, last);
            let rate = contract.daily_rate();
            let daily = accrual.take(ratio(principal, rate, FINANCE_SCALE));
            let remainder = minus(
                principal,
                times(divide(principal, FINANCE_SCALE), FINANCE_SCALE).value,
            );
            let daily_remainder = remainder.extract(LOW_WORD) * rate % FINANCE_SCALE;
            let accumulated = accrual.take(plus(
                times32(daily_remainder, elapsed),
                loan.interest_remainder(),
            ));
            let carried = divide(accumulated, FINANCE_SCALE);
            let new_remainder = minus(accumulated, times(carried, FINANCE_SCALE).value);
            let accrued = accrual.take(times(daily, elapsed));
            let increment = accrual.take(plus(accrued, carried));
            let interest = accrual.take(plus(loan.interest(), increment));
            let total = accrual.take(plus(principal, interest));
            let cash = borrower.cash();
            let due = loan.due().extract(LOW_WORD);
            let repayment = day >= due && !lt(cash, total);
            accrual.take(plus(row.reserve, select(repayment, total, zero())));
            let equity = accrual.take(plus(book.equity, select(repayment, interest, zero())));
            let risk = loan.risk_assets();
            let invalid = last > day || lt(book.risk_assets, risk);
            if invalid {
                reject::<InvalidCoordinate>();
            }
            let valid = accrual.finish();
            if !invalid && valid {
                loan.set_interest(interest);
                loan.set_interest_remainder(new_remainder);
                loan.set_last_accrual(ticks(day, 0));
                if day >= due {
                    decision.set(LoanDecision::Rejected);
                    loan.set_status(ticks(code_word::<LoanStatus>(LoanStatus::Overdue), 0));
                }
                if repayment {
                    decision.set(LoanDecision::Accepted);
                    repay(&mut row, &mut borrower, total);
                    book.settle(equity, risk);
                    loan.set_principal(zero());
                    loan.set_interest(zero());
                    loan.set_risk_assets(zero());
                    loan.set_status(ticks(code_word::<LoanStatus>(LoanStatus::Repaid), 0));
                }
            }
        }
        contract.set_decision(decision);
    }
    book.post(&mut row);
}

#[value]
struct BankAudit {
    principal: Ticks,
    interest: Ticks,
    risk: Ticks,
    active: u32,
    overdue: u32,
}

#[calculation]
impl BankAudit {
    fn new() -> Self {
        BankAudit {
            principal: zero(),
            interest: zero(),
            risk: zero(),
            active: 0,
            overdue: 0,
        }
    }

    fn include(
        &mut self,
        principal: Ticks,
        interest: Ticks,
        risk: Ticks,
        status: Code<LoanStatus>,
    ) {
        self.principal = checked(plus(self.principal, principal));
        self.interest = checked(plus(self.interest, interest));
        self.risk = checked(plus(self.risk, risk));
        self.active += status.is(LoanStatus::Active) as u32;
        self.overdue += status.is(LoanStatus::Overdue) as u32;
    }
}

#[model]
pub fn audit_banks(
    row: &Bank,
    rules: BankRules,
    reports: BankReports,
    loans: Loans,
    terms: LoanTerms,
    held: Partition<loan_term::bank>,
    clock: Clock,
) {
    let bank = row.own();
    let rule = rules.at(Ref::<BankRule>::new(bank.row()));
    let today = ticks(clock.day(), 0);
    let mut audit = BankAudit::new();
    for at in 0..held.count(bank.row()) {
        let contract = terms.at(held.nth(bank.row(), at));
        let loan = loans.at(Ref::<Loan>::new(contract.id().row()));
        let principal = loan.principal();
        let interest = loan.interest();
        let risk = loan.risk_assets();
        let remainder = loan.interest_remainder();
        let due = loan.due();
        let last_accrual = loan.last_accrual();
        let status = loan.status();
        let code = Code::<LoanStatus>::load(status.extract(LOW_WORD));
        let dormant = code.is(LoanStatus::Dormant);
        let lifecycle = (dormant
            && equal(principal, zero())
            && equal(interest, zero())
            && equal(remainder, zero())
            && equal(due, zero())
            && equal(last_accrual, zero())
            && equal(risk, zero()))
            || (code.is(LoanStatus::Active)
                && !equal(principal, zero())
                && lt(last_accrual, due)
                && !equal(risk, zero()))
            || (code.is(LoanStatus::Overdue)
                && !equal(principal, zero())
                && !equal(due, zero())
                && !lt(last_accrual, due)
                && !equal(risk, zero()))
            || (code.is(LoanStatus::Repaid)
                && equal(principal, zero())
                && equal(interest, zero())
                && equal(risk, zero())
                && !equal(due, zero())
                && !lt(last_accrual, due));
        let expected_risk = checked(CheckedTicks::ceiling_ratio(
            principal,
            rule.risk_weight(),
            FINANCE_SCALE,
        ));
        let contracted = minimum(contract.requested(), contract.target_cash());
        let earliest_due = contract.first_day() + contract.term();
        audit.include(principal, interest, risk, code);
        let broken = !lifecycle
            || status.extract(HIGH_WORD) != 0
            || due.extract(HIGH_WORD) != 0
            || lt(today, last_accrual)
            || lt(contracted, principal)
            || (!dormant
                && (contract.consent().is_not(Consent::Granted)
                    || lt(due, ticks(earliest_due, 0))))
            || !equal(expected_risk, risk)
            || !lt(remainder, ticks(FINANCE_SCALE, 0));
        if broken {
            reject::<InvalidCoordinate>();
        }
    }
    let assets = checked(plus(row.reserve, audit.principal));
    let unbalanced = !equal(assets, row.equity) || !equal(audit.risk, row.risk_assets);
    if unbalanced {
        reject::<InvalidCoordinate>();
    }
    let mut report = reports.edit(Unique::<BankReport>::beside::<Bank>(bank));
    report.set_reserve(row.reserve);
    report.set_principal(audit.principal);
    report.set_interest(audit.interest);
    report.set_active(ticks(audit.active, 0));
    report.set_overdue(ticks(audit.overdue, 0));
}
