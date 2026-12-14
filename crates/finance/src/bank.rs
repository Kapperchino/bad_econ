use super::{
    credit::{CreditCapacity, CreditTerms},
    tables::*,
};
use bad_econ_compute::storage::{
    codes::{Code, code_word},
    flags::{FaultFlags, KernelFaults},
    layout::{HIGH_WORD, LOW_WORD},
    words::*,
};
use bad_econ_core::{
    fault::{ArithmeticOverflow, Faults},
    index::Partition,
    system,
    system::Clock,
    table::{Ref, Unique},
};
use bad_econ_domain::finance::{Consent, FINANCE_SCALE, LoanStatus};
use bad_econ_world::{
    host::{InvalidCoordinate, raise},
    tables::{Actors, actor},
};
use cubecl::prelude::*;

#[derive(CubeType)]
struct BankBook {
    reserve: Ticks,
    equity: Ticks,
    risk_assets: Ticks,
}

#[cube]
impl BankBook {
    fn lend(&mut self, amount: Ticks, risk_assets: Ticks) {
        self.reserve = minus(self.reserve, amount);
        self.risk_assets = risk_assets;
    }

    fn settle(&mut self, reserve: Ticks, equity: Ticks, released: Ticks) {
        self.reserve = reserve;
        self.equity = equity;
        self.risk_assets = minus(self.risk_assets, released);
    }
}

#[system(over = Bank)]
#[access(
    reads(
        BankRule::minimum_capital,
        BankRule::risk_weight,
        LoanTerm::advance,
        LoanTerm::borrower,
        LoanTerm::collateral,
        LoanTerm::consent,
        LoanTerm::daily_rate,
        LoanTerm::debt_service,
        LoanTerm::first_day,
        LoanTerm::requested,
        LoanTerm::secured,
        LoanTerm::service_fraction,
        LoanTerm::surplus,
        LoanTerm::target_cash,
        LoanTerm::term
    ),
    writes(
        reserve,
        equity,
        risk_assets,
        Actor::cash,
        Loan::due,
        Loan::last_accrual,
        Loan::principal,
        Loan::risk_assets,
        Loan::status,
        LoanTerm::decision
    ),
    index(Partition<loan_term::bank>),
    faults(ArithmeticOverflow, InvalidCoordinate)
)]
pub fn issue_loans(
    mut row: BankRow,
    rules: BankRules,
    loans: Loans,
    terms: LoanTerms,
    actors: Actors,
    held: Partition<loan_term::bank>,
    clock: Clock,
    mut faults: Faults,
) {
    let bank = row.own();
    let day = clock.day();
    let rule = rules.at(Ref::<BankRule>::new(bank.row()));
    let mut book = BankBook {
        reserve: row.reserve(),
        equity: row.equity(),
        risk_assets: row.risk_assets(),
    };
    let mut raised = KernelFaults::none();
    for at in 0..held.count(bank.row()) {
        let mut contract = terms.claim(held.own(bank, at));
        let mut loan = loans.claim(Unique::<Loan>::beside::<LoanTerm>(contract.own()));
        let mut borrower = actors.claim(contract.borrower());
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
            let mut lending = KernelFaults::none();
            let capacity = CreditCapacity {
                equity: book.equity,
                minimum_capital: rule.minimum_capital(),
                risk_assets: book.risk_assets,
                risk_weight: rule.risk_weight(),
                liquidity: book.reserve,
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
            let risk = CheckedTicks::ceiling_ratio(amount, capacity.risk_weight, FINANCE_SCALE)
                .accumulate(&mut lending);
            let next_risk = plus(capacity.risk_assets, risk).accumulate(&mut lending);
            let next_cash = plus(cash, amount).accumulate(&mut lending);
            let due = day + credit.term;
            if due < day {
                lending.insert(KernelFaults::new(comptime!(
                    FaultFlags::ARITHMETIC_OVERFLOW
                )));
            }
            if lending.is_empty() && !equal(amount, zero()) {
                decision.set(LoanDecision::Accepted);
                book.lend(amount, next_risk);
                borrower.set_cash(next_cash);
                loan.set_principal(amount);
                loan.set_due(ticks(due, 0));
                loan.set_status(ticks(code_word::<LoanStatus>(LoanStatus::Active), 0));
                loan.set_risk_assets(risk);
                loan.set_last_accrual(ticks(day, 0));
            }
            raised.insert(lending);
        }
        contract.set_decision(decision);
    }
    row.set_reserve(book.reserve);
    row.set_equity(book.equity);
    row.set_risk_assets(book.risk_assets);
    raise(&mut faults, raised);
}

#[system(over = Bank)]
#[access(
    reads(LoanTerm::borrower, LoanTerm::daily_rate, Loan::due),
    writes(
        reserve,
        equity,
        risk_assets,
        Actor::cash,
        Loan::interest,
        Loan::interest_remainder,
        Loan::last_accrual,
        Loan::principal,
        Loan::risk_assets,
        Loan::status,
        LoanTerm::decision
    ),
    index(Partition<loan_term::bank>),
    faults(ArithmeticOverflow, InvalidCoordinate)
)]
pub fn collect_loans(
    mut row: BankRow,
    loans: Loans,
    terms: LoanTerms,
    actors: Actors,
    held: Partition<loan_term::bank>,
    clock: Clock,
    mut faults: Faults,
) {
    let bank = row.own();
    let day = clock.day();
    let mut book = BankBook {
        reserve: row.reserve(),
        equity: row.equity(),
        risk_assets: row.risk_assets(),
    };
    let mut raised = KernelFaults::none();
    for at in 0..held.count(bank.row()) {
        let mut contract = terms.claim(held.own(bank, at));
        let mut loan = loans.claim(Unique::<Loan>::beside::<LoanTerm>(contract.own()));
        let mut decision = Code::<LoanDecision>::of(LoanDecision::NoEvent);
        let status = Code::<LoanStatus>::load(loan.status().extract(LOW_WORD));
        if status.is(LoanStatus::Active) || status.is(LoanStatus::Overdue) {
            let mut borrower = actors.claim(contract.borrower());
            let mut accrual = KernelFaults::none();
            let principal = loan.principal();
            let last = loan.last_accrual().extract(LOW_WORD);
            let elapsed = day - min(day, last);
            let rate = contract.daily_rate();
            let daily = ratio(principal, rate, FINANCE_SCALE).accumulate(&mut accrual);
            let remainder = minus(
                principal,
                times(divide(principal, FINANCE_SCALE), FINANCE_SCALE).value,
            );
            let daily_remainder = remainder.extract(LOW_WORD) * rate % FINANCE_SCALE;
            let accumulated = plus(times32(daily_remainder, elapsed), loan.interest_remainder())
                .accumulate(&mut accrual);
            let carried = divide(accumulated, FINANCE_SCALE);
            let new_remainder = minus(accumulated, times(carried, FINANCE_SCALE).value);
            let interest = plus(
                loan.interest(),
                plus(times(daily, elapsed).accumulate(&mut accrual), carried)
                    .accumulate(&mut accrual),
            )
            .accumulate(&mut accrual);
            let total = plus(principal, interest).accumulate(&mut accrual);
            let cash = borrower.cash();
            let due = loan.due().extract(LOW_WORD);
            let repayment = day >= due && !lt(cash, total);
            let reserve =
                plus(book.reserve, select(repayment, total, zero())).accumulate(&mut accrual);
            let equity =
                plus(book.equity, select(repayment, interest, zero())).accumulate(&mut accrual);
            let risk = loan.risk_assets();
            if last > day || lt(book.risk_assets, risk) {
                accrual.insert(KernelFaults::new(comptime!(FaultFlags::INVALID_COORDINATE)));
            }
            if accrual.is_empty() {
                loan.set_interest(interest);
                loan.set_interest_remainder(new_remainder);
                loan.set_last_accrual(ticks(day, 0));
                if day >= due {
                    decision.set(LoanDecision::Rejected);
                    loan.set_status(ticks(code_word::<LoanStatus>(LoanStatus::Overdue), 0));
                }
                if repayment {
                    decision.set(LoanDecision::Accepted);
                    borrower.set_cash(minus(cash, total));
                    book.settle(reserve, equity, risk);
                    loan.set_principal(zero());
                    loan.set_interest(zero());
                    loan.set_risk_assets(zero());
                    loan.set_status(ticks(code_word::<LoanStatus>(LoanStatus::Repaid), 0));
                }
            }
            raised.insert(accrual);
        }
        contract.set_decision(decision);
    }
    row.set_reserve(book.reserve);
    row.set_equity(book.equity);
    row.set_risk_assets(book.risk_assets);
    raise(&mut faults, raised);
}

#[derive(CubeType)]
struct BankAudit {
    principal: Ticks,
    interest: Ticks,
    risk: Ticks,
    active: u32,
    overdue: u32,
    faults: KernelFaults,
}

#[cube]
impl BankAudit {
    fn new() -> Self {
        BankAudit {
            principal: zero(),
            interest: zero(),
            risk: zero(),
            active: 0,
            overdue: 0,
            faults: KernelFaults::none(),
        }
    }

    fn include(
        &mut self,
        principal: Ticks,
        interest: Ticks,
        risk: Ticks,
        status: Code<LoanStatus>,
    ) {
        self.principal = plus(self.principal, principal).accumulate(&mut self.faults);
        self.interest = plus(self.interest, interest).accumulate(&mut self.faults);
        self.risk = plus(self.risk, risk).accumulate(&mut self.faults);
        self.active += u32::cast_from(status.is(LoanStatus::Active));
        self.overdue += u32::cast_from(status.is(LoanStatus::Overdue));
    }
}

#[system(over = Bank)]
#[access(
    reads(
        reserve,
        equity,
        risk_assets,
        BankRule::risk_weight,
        Loan::due,
        Loan::interest,
        Loan::interest_remainder,
        Loan::last_accrual,
        Loan::principal,
        Loan::risk_assets,
        Loan::status,
        LoanTerm::consent,
        LoanTerm::first_day,
        LoanTerm::requested,
        LoanTerm::target_cash,
        LoanTerm::term
    ),
    writes(
        BankReport::active,
        BankReport::interest,
        BankReport::overdue,
        BankReport::principal,
        BankReport::reserve
    ),
    index(Partition<loan_term::bank>),
    faults(ArithmeticOverflow, InvalidCoordinate)
)]
pub fn audit_banks(
    row: BankRow,
    rules: BankRules,
    reports: BankReports,
    loans: Loans,
    terms: LoanTerms,
    held: Partition<loan_term::bank>,
    clock: Clock,
    mut faults: Faults,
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
        let mut weighing = KernelFaults::none();
        let expected_risk =
            CheckedTicks::ceiling_ratio(principal, rule.risk_weight(), FINANCE_SCALE)
                .accumulate(&mut weighing);
        let contracted = minimum(contract.requested(), contract.target_cash());
        let earliest_due = contract.first_day() + contract.term();
        audit.faults.insert(weighing);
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
        audit.faults.insert(KernelFaults::when(
            broken,
            KernelFaults::new(comptime!(FaultFlags::INVALID_COORDINATE)),
        ));
    }
    let mut balancing = KernelFaults::none();
    let assets = plus(row.reserve(), audit.principal).accumulate(&mut balancing);
    audit.faults.insert(balancing);
    let unbalanced = !equal(assets, row.equity()) || !equal(audit.risk, row.risk_assets());
    audit.faults.insert(KernelFaults::when(
        unbalanced,
        KernelFaults::new(comptime!(FaultFlags::INVALID_COORDINATE)),
    ));
    let mut report = reports.claim(Unique::<BankReport>::beside::<Bank>(bank));
    report.set_reserve(row.reserve());
    report.set_principal(audit.principal);
    report.set_interest(audit.interest);
    report.set_active(ticks(audit.active, 0));
    report.set_overdue(ticks(audit.overdue, 0));
    raise(&mut faults, audit.faults);
}
