use super::{
    census::{Census, Parish, survey_parish},
    earner::{Earner, income_tax},
    medicine::care_needed,
};
use crate::households::{food, heating};
use crate::*;
use bad_econ_core::{
    schedule::{Gating, Schedule, Series},
    system,
    system::RowId,
    tally::{Columns, Enter, Roll, Shares},
};
use bad_econ_domain::{Chapter, legislation::SETTING_SCALE};
use bad_econ_world::{
    host::{Books, Control},
    subsystem::{Hosted, Placed, Slot},
    tables::{Actor, LaterActor},
};

#[derive(CubeType)]
struct Pauper {
    household: u32,
    days: u32,
}

#[cube]
impl Pauper {
    fn fuel_price(tables: &MarketTables) -> u32 {
        min(
            tables.opening_price(good_word(Good::Wood) - 1),
            ceildiv(tables.opening_price(good_word(Good::Coal) - 1), 2),
        )
    }

    fn need(&self, ledger: &Ledger<'_>, tables: &MarketTables, control: &mut [u32]) -> Ticks {
        let household = self.household;
        let living = ledger.number(Field::LivingMembers, household);
        let bread = positive(
            times32(
                food::HouseholdRation::new(ledger, household).minimum(),
                self.days,
            ),
            ledger
                .stock_with_transit(good_word(Good::Bread), household)
                .record(control),
        );
        let heat = plus(
            times(
                ledger
                    .stock_with_transit(good_word(Good::Coal), household)
                    .record(control),
                2,
            )
            .record(control),
            ledger
                .stock_with_transit(good_word(Good::Wood), household)
                .record(control),
        )
        .record(control);
        let fuel = positive(
            times32(heating::freezing_need(ledger.config, living), self.days),
            heat,
        );
        let scale = plus(
            times(bread, ledger.number(Field::FoodPrice, household)).record(control),
            times(fuel, Pauper::fuel_price(tables)).record(control),
        )
        .record(control);
        select(
            living > 0
                && ledger.number(Field::LandPlots, household) == 0
                && !Earner { household }.striking(ledger),
            positive(scale, ledger.value(Field::Cash, household)),
            zero(),
        )
    }
}

#[cube]
fn benefits_due(
    ledger: &Ledger<'_>,
    tables: &MarketTables,
    control: &mut [u32],
    household: u32,
    salary: Ticks,
) -> Ticks {
    let statutes = &ledger.config.statutes;
    let earner = Earner { household };
    let relief = Pauper {
        household,
        days: statutes.setting(Statute::PoorRelief),
    }
    .need(ledger, tables, control);
    let earnings = plus(earner.private_wages(ledger), salary).record(control);
    let net = positive(earnings, income_tax(ledger, control, earnings));
    let living = ledger.number(Field::LivingMembers, household);
    let floor = positive(times32(statutes.setting(Statute::IncomeFloor), living), net);
    let pension = times32(
        statutes.setting(Statute::Pensions),
        ledger.number(Field::Seniors, household),
    );
    let dole = times32(
        statutes.setting(Statute::UnemploymentBenefit),
        earner.unemployed(ledger),
    );
    plus(
        plus(relief, floor).record(control),
        plus(pension, dole).record(control),
    )
    .record(control)
}

#[cube]
fn spare_cash(ledger: &Ledger<'_>, firm: u32) -> Ticks {
    positive(
        ledger.value(Field::Cash, firm),
        ledger.value(Field::OperatingReserve, firm),
    )
}

#[cube]
pub fn rateable(ledger: &Ledger<'_>, control: &mut [u32], firm: u32) -> Ticks {
    ratio(
        spare_cash(ledger, firm),
        ledger.config.statutes.setting(Statute::PoorRate),
        SETTING_SCALE,
    )
    .record(control)
}

struct Claims;
struct Duty;
struct Patients;
struct Funds;
struct Means;
struct Treasury;

impl Roll for Claims {}
impl Roll for Duty {}
impl Roll for Patients {}
impl Roll for Funds {}
impl Roll for Means {}
impl Roll for Treasury {}

#[derive(CubeType, Clone, Copy)]
struct Budget {
    wage: u32,
    claims: Ticks,
    duty: Ticks,
    funds: Ticks,
}

#[cube]
impl Budget {
    fn shortfall(&self, control: &mut [u32]) -> Ticks {
        let salaries = times(self.duty, self.wage).record(control);
        positive(plus(salaries, self.claims).record(control), self.funds)
    }

    fn funded_minutes(&self) -> Ticks {
        minimum(self.duty, divide(self.funds, self.wage))
    }

    fn payroll(&self) -> Ticks {
        times(self.funded_minutes(), self.wage).value
    }

    fn benefits(&self) -> Ticks {
        minimum(self.claims, positive(self.funds, self.payroll()))
    }
}

#[system(over = Actor)]
fn assess_households(
    id: RowId,
    mut books: Books,
    mut control: Control,
    tables: MarketTables,
    returns: Columns<Parish>,
    mut claims: Enter<Claims>,
    mut duties: Enter<Duty>,
    mut patients: Enter<Patients>,
) {
    let household = id.row;
    let config = &books.config;
    if books.profiles.at(Ref::new(household)).kind().is_household() {
        let control = &mut control.words;
        let mut ledger = Ledger::new(&books.words, config);
        let cash = ledger.value(Field::Cash, household);
        let wages = Earner { household }.private_wages(&ledger);
        let tax = minimum(income_tax(&ledger, control, wages), cash);
        ledger.set(Field::Cash, household, minus(cash, tax));
        ledger.increase(control, Field::PublicFunds, household, tax);
        ledger.increase(control, Field::PublicRevenue, household, tax);
        let duty = ledger.value(Field::MedicalMinutes, household);
        let salary = times(duty, Census::of(returns).going_wage(config)).record(control);
        let claim = benefits_due(&ledger, &tables, control, household, salary);
        let care = care_needed(&ledger, control, household);
        ledger.set(Field::PublicClaims, household, claim);
        claims.enter(claim);
        duties.enter(duty);
        patients.enter(care);
    }
}

#[system(over = Actor)]
fn assess_funds(id: RowId, books: Books, mut funds: Enter<Funds>) {
    funds.enter(Ledger::new(&books.words, &books.config).value(Field::PublicFunds, id.row));
}

#[system(over = LaterActor)]
fn assess_ratepayers(id: RowId, books: Books, mut control: Control, mut means: Enter<Means>) {
    let firm = books.later(id.row);
    if !books.profiles.at(Ref::new(firm)).kind().is_household() {
        let ledger = Ledger::new(&books.words, &books.config);
        means.enter(rateable(&ledger, &mut control.words, firm));
    }
}

#[system(over = LaterActor)]
fn levy_poor_rate(
    id: RowId,
    mut books: Books,
    mut control: Control,
    returns: Columns<Parish>,
    claims: Shares<Claims>,
    duty: Shares<Duty>,
    funds: Shares<Funds>,
    means: Shares<Means>,
) {
    let config = &books.config;
    let firm = books.later(id.row);
    if !books.profiles.at(Ref::new(firm)).kind().is_household() {
        let control = &mut control.words;
        let mut ledger = Ledger::new(&books.words, config);
        let budget = Budget {
            wage: Census::of(returns).going_wage(config),
            claims: claims.total(),
            duty: duty.total(),
            funds: funds.total(),
        };
        let paid = minimum(
            means.share(id.row, budget.shortfall(control)),
            rateable(&ledger, control, firm),
        );
        let cash = ledger.value(Field::Cash, firm);
        ledger.set(Field::Cash, firm, minus(cash, paid));
        ledger.increase(control, Field::PoorRate, firm, paid);
        ledger.increase(control, Field::PublicFunds, firm, paid);
        ledger.increase(control, Field::PublicRevenue, firm, paid);
    }
}

#[system(over = Actor)]
fn assess_treasury(id: RowId, books: Books, mut treasury: Enter<Treasury>) {
    treasury.enter(Ledger::new(&books.words, &books.config).value(Field::PublicFunds, id.row));
}

#[system(over = Actor)]
fn draw_treasury(
    id: RowId,
    mut books: Books,
    returns: Columns<Parish>,
    claims: Shares<Claims>,
    duty: Shares<Duty>,
    treasury: Shares<Treasury>,
) {
    let config = &books.config;
    let mut ledger = Ledger::new(&books.words, config);
    let budget = Budget {
        wage: Census::of(returns).going_wage(config),
        claims: claims.total(),
        duty: duty.total(),
        funds: treasury.total(),
    };
    let spent = plus(budget.payroll(), budget.benefits()).value;
    let drawn = treasury.share(id.row, spent);
    let funds = ledger.value(Field::PublicFunds, id.row);
    ledger.set(Field::PublicFunds, id.row, minus(funds, drawn));
}

#[system(over = Actor)]
fn pay_households(
    id: RowId,
    mut books: Books,
    mut control: Control,
    returns: Columns<Parish>,
    claims: Shares<Claims>,
    duty: Shares<Duty>,
    patients: Shares<Patients>,
    treasury: Shares<Treasury>,
) {
    let household = id.row;
    let config = &books.config;
    if books.profiles.at(Ref::new(household)).kind().is_household() {
        let control = &mut control.words;
        let mut ledger = Ledger::new(&books.words, config);
        let budget = Budget {
            wage: Census::of(returns).going_wage(config),
            claims: claims.total(),
            duty: duty.total(),
            funds: treasury.total(),
        };
        let benefit = claims.share(household, budget.benefits());
        ledger.increase(control, Field::Cash, household, benefit);
        ledger.increase(control, Field::PoorRelief, household, benefit);
        let funded = budget.funded_minutes();
        let minutes = duty.share(household, funded);
        let salary = times(minutes, budget.wage).record(control);
        let tax = income_tax(&ledger, control, salary);
        ledger.set(Field::MedicalMinutes, household, minutes);
        ledger.set(Field::PublicPay, household, salary);
        ledger.increase(control, Field::PublicWages, household, salary);
        ledger.increase(control, Field::Cash, household, minus(salary, tax));
        ledger.increase(control, Field::PublicFunds, household, tax);
        ledger.increase(control, Field::PublicRevenue, household, tax);
        let care = patients.share(household, minimum(funded, patients.total()));
        ledger.set(Field::MedicalCare, household, care);
    }
}

fn public_finance<C: Hosted>(context: &C) -> Gating {
    let legislation = &context.economy().config().legislation;
    match legislation.amends(Chapter::Revenue) || legislation.amends(Chapter::Welfare) {
        true => Gating::Run,
        false => Gating::Skip,
    }
}

pub fn schedule_treasury<C: Hosted>(schedule: &mut Schedule<C>) {
    schedule
        .stage(
            "settle_treasury",
            Series::of(survey_parish)
                .then(assess_households)
                .then(assess_funds)
                .then(assess_ratepayers)
                .then(levy_poor_rate)
                .then(assess_treasury)
                .then(draw_treasury)
                .then(pay_households),
        )
        .within(Phase::WorkPayment, Slot::Main)
        .when(public_finance);
}
