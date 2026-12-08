use super::{
    credit::{CreditCapacity, CreditTerms},
    systems::*,
    *,
};
pub use bad_econ_compute::storage::{
    codes::Code,
    flags::{FaultFlags, KernelFaults},
    layout::{HIGH_WORD, LOW_WORD},
    tiles::{Row, RowMut, Words},
};
use bad_econ_compute::system::{ITEM, ITEM_WORD, Kernel, LOAN, LOAN_WORD, Partitioning};
use cubecl::tile::{Level, TileTensor};

#[derive(CubeType, CubeLaunch)]
pub(super) struct BankTiles {
    pub state: TileTensor<'static>,
    pub banks: TileTensor<'static>,
    pub loans: TileTensor<'static>,
    pub totals: TileTensor<'static>,
    pub decisions: TileTensor<'static>,
    pub outcomes: TileTensor<'static>,
    pub day: u32,
    pub count: u32,
    pub loan_count: u32,
    #[cube(comptime)]
    pub stage: FinanceStage,
}

pub(super) struct BankAccounting;

#[derive(CubeType, Clone, Copy)]
struct BankAccountRow {
    base: u32,
    stride: u32,
    first_loan: u32,
    end_loan: u32,
    minimum_capital: u32,
    risk_weight: u32,
}

#[cube]
impl BankAccountRow {
    fn new(row: &Row, count: u32) -> Self {
        let first_loan = row.number(BankMeta::FIRST_LOAN);
        BankAccountRow {
            base: row.number(BankMeta::STATE),
            stride: count,
            first_loan,
            end_loan: first_loan + row.number(BankMeta::LOAN_COUNT),
            minimum_capital: row.number(BankMeta::MINIMUM_CAPITAL),
            risk_weight: row.number(BankMeta::RISK_WEIGHT),
        }
    }

    fn coordinate(&self, #[comptime] field: BankField) -> u32 {
        self.base + comptime!(field as u32) * self.stride
    }
}

#[derive(CubeType)]
struct LoanAccount {
    row: Row,
    base: u32,
    stride: u32,
}

#[cube]
impl LoanAccount {
    fn new(row: Row, count: u32) -> Self {
        let base = row.number(LoanMeta::STATE);
        LoanAccount {
            row,
            base,
            stride: count,
        }
    }

    fn coordinate(&self, #[comptime] field: LoanField) -> u32 {
        self.base + comptime!(field as u32) * self.stride
    }

    fn number(&self, #[comptime] field: usize) -> u32 {
        self.row.number(field)
    }

    fn amount(&self, #[comptime] field: usize) -> Ticks {
        self.row.amount(field)
    }

    fn consent(&self) -> Code<Consent> {
        Code::<Consent>::load(self.number(LoanMeta::CONSENT))
    }

    fn credit_terms(&self, requested: Ticks) -> CreditTerms {
        CreditTerms {
            requested,
            term: self.number(LoanMeta::TERM),
            rate: self.number(LoanMeta::DAILY_RATE),
            surplus: self.amount(LoanMeta::SURPLUS),
            debt_service: self.amount(LoanMeta::DEBT_SERVICE),
            service_fraction: self.number(LoanMeta::SERVICE_FRACTION),
            advance: self.number(LoanMeta::ADVANCE),
            collateral: self.amount(LoanMeta::COLLATERAL),
            secured: self.amount(LoanMeta::SECURED),
        }
    }
}

#[derive(CubeType)]
struct BankLedger {
    balances: Balances,
    bank: BankAccountRow,
    day: u32,
    faults: KernelFaults,
}

#[cube]
impl BankLedger {
    fn value(&self, #[comptime] field: BankField) -> Ticks {
        self.balances.value(self.bank.coordinate(field))
    }

    fn set(&mut self, #[comptime] field: BankField, amount: Ticks) {
        self.balances.set(self.bank.coordinate(field), amount);
    }

    fn loan_value(&self, loan: &LoanAccount, #[comptime] field: LoanField) -> Ticks {
        self.balances.value(loan.coordinate(field))
    }

    fn set_loan(&mut self, loan: &LoanAccount, #[comptime] field: LoanField, amount: Ticks) {
        self.balances.set(loan.coordinate(field), amount);
    }

    fn set_status(&mut self, loan: &LoanAccount, #[comptime] status: LoanStatus) {
        self.set_loan(
            loan,
            LoanField::Status,
            ticks(code_word::<LoanStatus>(status), 0),
        );
    }

    fn credit_capacity(&self) -> CreditCapacity {
        CreditCapacity {
            equity: self.value(BankField::Equity),
            minimum_capital: self.bank.minimum_capital,
            risk_assets: self.value(BankField::RiskAssets),
            risk_weight: self.bank.risk_weight,
            liquidity: self.value(BankField::Reserve),
        }
    }

    fn issue(&mut self, loan: &LoanAccount) -> Code<LoanDecision> {
        let mut decision = Code::<LoanDecision>::of(LoanDecision::NoEvent);
        let cash_coordinate = loan.number(LoanMeta::CASH);
        let status = self.loan_value(loan, LoanField::Status);
        let cash = self.balances.value(cash_coordinate);
        let requested = minimum(
            loan.amount(LoanMeta::REQUESTED),
            positive(loan.amount(LoanMeta::TARGET_CASH), cash),
        );
        let eligible = equal(
            status,
            ticks(code_word::<LoanStatus>(LoanStatus::Dormant), 0),
        ) && self.day >= loan.number(LoanMeta::FIRST_DAY)
            && loan.consent().is(Consent::Granted)
            && !equal(requested, zero());
        if eligible {
            decision.set(LoanDecision::Rejected);
            let mut faults = KernelFaults::none();
            let capacity = self.credit_capacity();
            let terms = loan.credit_terms(requested);
            let amount = terms.limit(&capacity, &mut faults);
            let risk_debit =
                CheckedTicks::ceiling_ratio(amount, capacity.risk_weight, FINANCE_SCALE)
                    .accumulate(&mut faults);
            let next_risk = plus(capacity.risk_assets, risk_debit).accumulate(&mut faults);
            let next_cash = plus(cash, amount).accumulate(&mut faults);
            let due = self.day + terms.term;
            if due < self.day {
                faults.insert(KernelFaults::new(comptime!(
                    FaultFlags::ARITHMETIC_OVERFLOW
                )));
            }
            if faults.is_empty() && !equal(amount, zero()) {
                decision.set(LoanDecision::Accepted);
                self.set(BankField::Reserve, minus(capacity.liquidity, amount));
                self.set(BankField::RiskAssets, next_risk);
                self.balances.set(cash_coordinate, next_cash);
                self.set_loan(loan, LoanField::Principal, amount);
                self.set_loan(loan, LoanField::Due, ticks(due, 0));
                self.set_status(loan, LoanStatus::Active);
                self.set_loan(loan, LoanField::RiskAssets, risk_debit);
                self.set_loan(loan, LoanField::LastAccrual, ticks(self.day, 0));
            }
            self.faults.insert(faults);
        }
        decision
    }

    fn accrue_and_collect(&mut self, loan: &LoanAccount) -> Code<LoanDecision> {
        let mut decision = Code::<LoanDecision>::of(LoanDecision::NoEvent);
        let status =
            Code::<LoanStatus>::load(self.loan_value(loan, LoanField::Status).extract(LOW_WORD));
        if status.is(LoanStatus::Active) || status.is(LoanStatus::Overdue) {
            let mut faults = KernelFaults::none();
            let principal = self.loan_value(loan, LoanField::Principal);
            let last = self
                .loan_value(loan, LoanField::LastAccrual)
                .extract(LOW_WORD);
            let elapsed = self.day - min(self.day, last);
            let rate = loan.number(LoanMeta::DAILY_RATE);
            let daily = ratio(principal, rate, FINANCE_SCALE).accumulate(&mut faults);
            let remainder = minus(
                principal,
                times(divide(principal, FINANCE_SCALE), FINANCE_SCALE).value,
            );
            let daily_remainder = remainder.extract(LOW_WORD) * rate % FINANCE_SCALE;
            let accumulated = plus(
                times32(daily_remainder, elapsed),
                self.loan_value(loan, LoanField::InterestRemainder),
            )
            .accumulate(&mut faults);
            let carried = divide(accumulated, FINANCE_SCALE);
            let new_remainder = minus(accumulated, times(carried, FINANCE_SCALE).value);
            let interest = plus(
                self.loan_value(loan, LoanField::Interest),
                plus(times(daily, elapsed).accumulate(&mut faults), carried)
                    .accumulate(&mut faults),
            )
            .accumulate(&mut faults);
            let total = plus(principal, interest).accumulate(&mut faults);
            let cash_coordinate = loan.number(LoanMeta::CASH);
            let cash = self.balances.value(cash_coordinate);
            let due = self.loan_value(loan, LoanField::Due).extract(LOW_WORD);
            let repayment = self.day >= due && !lt(cash, total);
            let reserve = plus(
                self.value(BankField::Reserve),
                select(repayment, total, zero()),
            )
            .accumulate(&mut faults);
            let equity = plus(
                self.value(BankField::Equity),
                select(repayment, interest, zero()),
            )
            .accumulate(&mut faults);
            let risk = self.value(BankField::RiskAssets);
            let loan_risk = self.loan_value(loan, LoanField::RiskAssets);
            if last > self.day || lt(risk, loan_risk) {
                faults.insert(KernelFaults::new(comptime!(FaultFlags::INVALID_COORDINATE)));
            }
            if faults.is_empty() {
                self.set_loan(loan, LoanField::Interest, interest);
                self.set_loan(loan, LoanField::InterestRemainder, new_remainder);
                self.set_loan(loan, LoanField::LastAccrual, ticks(self.day, 0));
                if self.day >= due {
                    decision.set(LoanDecision::Rejected);
                    self.set_status(loan, LoanStatus::Overdue);
                }
                if repayment {
                    decision.set(LoanDecision::Accepted);
                    self.balances.set(cash_coordinate, minus(cash, total));
                    self.set(BankField::Reserve, reserve);
                    self.set(BankField::Equity, equity);
                    self.set(BankField::RiskAssets, minus(risk, loan_risk));
                    self.set_loan(loan, LoanField::Principal, zero());
                    self.set_loan(loan, LoanField::Interest, zero());
                    self.set_loan(loan, LoanField::RiskAssets, zero());
                    self.set_status(loan, LoanStatus::Repaid);
                }
            }
            self.faults.insert(faults);
        }
        decision
    }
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

    fn include(&mut self, book: &BankLedger, loan: &LoanAccount) {
        let principal = book.loan_value(loan, LoanField::Principal);
        let interest = book.loan_value(loan, LoanField::Interest);
        let risk = book.loan_value(loan, LoanField::RiskAssets);
        let remainder = book.loan_value(loan, LoanField::InterestRemainder);
        let due = book.loan_value(loan, LoanField::Due);
        let last_accrual = book.loan_value(loan, LoanField::LastAccrual);
        let status = book.loan_value(loan, LoanField::Status);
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
        self.principal = plus(self.principal, principal).accumulate(&mut self.faults);
        self.interest = plus(self.interest, interest).accumulate(&mut self.faults);
        self.risk = plus(self.risk, risk).accumulate(&mut self.faults);
        let expected_risk =
            CheckedTicks::ceiling_ratio(principal, book.bank.risk_weight, FINANCE_SCALE)
                .accumulate(&mut self.faults);
        self.active += u32::cast_from(code.is(LoanStatus::Active));
        self.overdue += u32::cast_from(code.is(LoanStatus::Overdue));
        let contracted = minimum(
            loan.amount(LoanMeta::REQUESTED),
            loan.amount(LoanMeta::TARGET_CASH),
        );
        let earliest_due = loan.number(LoanMeta::FIRST_DAY) + loan.number(LoanMeta::TERM);
        if !lifecycle
            || status.extract(HIGH_WORD) != 0
            || due.extract(HIGH_WORD) != 0
            || lt(ticks(book.day, 0), last_accrual)
            || lt(contracted, principal)
            || (!dormant
                && (loan.consent().is_not(Consent::Granted) || lt(due, ticks(earliest_due, 0))))
            || !equal(expected_risk, risk)
            || !lt(remainder, ticks(FINANCE_SCALE, 0))
        {
            self.faults
                .insert(KernelFaults::new(comptime!(FaultFlags::INVALID_COORDINATE)));
        }
    }

    fn report(&mut self, book: &mut BankLedger, output: &mut Balances, id: u32) {
        let count = book.bank.stride;
        let reserve = book.value(BankField::Reserve);
        let assets = plus(reserve, self.principal).accumulate(&mut self.faults);
        if !equal(assets, book.value(BankField::Equity))
            || !equal(self.risk, book.value(BankField::RiskAssets))
        {
            self.faults
                .insert(KernelFaults::new(comptime!(FaultFlags::INVALID_COORDINATE)));
        }
        output.set_total(BankTotal::Reserve, count, id, reserve);
        output.set_total(BankTotal::Principal, count, id, self.principal);
        output.set_total(BankTotal::Interest, count, id, self.interest);
        output.set_total(BankTotal::Active, count, id, ticks(self.active, 0));
        output.set_total(BankTotal::Overdue, count, id, ticks(self.overdue, 0));
        book.faults.insert(self.faults);
    }
}

#[cube]
impl Kernel for BankAccounting {
    type Input = BankTiles;

    fn execute(mut input: BankTiles, space: &Partitioning) {
        let stage = comptime!(input.stage);
        let banks = input.banks.tile(space);
        let loans = input.loans.tile(space);
        let state = input.state.tile_mut(space);
        let totals = input.totals.tile_mut(space);
        let decisions = input.decisions.tile_mut(space);
        let outcomes = input.outcomes.tile_mut(space);
        for group in space {
            for unit in &group {
                let id = unit.origin(ITEM) as u32;
                if id < input.count {
                    let mut book = BankLedger {
                        balances: Balances::of(&state),
                        bank: BankAccountRow::new(
                            &Row::of(&banks.at(&unit), ITEM_WORD),
                            input.count,
                        ),
                        day: input.day,
                        faults: KernelFaults::none(),
                    };
                    let mut verdicts = Words::of(&decisions, LOAN);
                    let mut audit = BankAudit::new();
                    let mut events = 0u32;
                    let first = book.bank.first_loan;
                    let end = book.bank.end_loan;
                    let run = loans.within(LOAN, first as usize, end as usize);
                    for step in run
                        .over(&comptime!(Level::every(&[(LOAN, 1)])))
                        .range(0usize, (end - first) as usize)
                    {
                        let index = first + step.coord(LOAN) as u32;
                        let loan =
                            LoanAccount::new(Row::of(&run.at(&step), LOAN_WORD), input.loan_count);
                        match stage {
                            FinanceStage::Opening => {
                                let decision = book.accrue_and_collect(&loan);
                                events += post_decision(&mut verdicts, index, decision);
                            }
                            FinanceStage::Lending => {
                                let decision = book.issue(&loan);
                                events += post_decision(&mut verdicts, index, decision);
                            }
                            FinanceStage::Audit => audit.include(&book, &loan),
                        }
                    }
                    if comptime!(matches!(stage, FinanceStage::Audit)) {
                        audit.report(&mut book, &mut Balances::of(&totals), id);
                    }
                    let mut outcome = RowMut::of(outcomes.at(&unit));
                    outcome.set_number(PhaseOutcome::FAULTS, book.faults.bits());
                    outcome.set_number(PhaseOutcome::EVENTS, events);
                }
            }
        }
    }
}

#[cube]
fn post_decision(decisions: &mut Words, index: u32, decision: Code<LoanDecision>) -> u32 {
    decisions.set(index, decision.bits());
    u32::cast_from(decision.is_not(LoanDecision::NoEvent))
}
