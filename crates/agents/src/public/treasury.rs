use super::{
    census::{Census, Parish, survey_parish},
    earner::{income_tax, on_strike, private_wages, unemployed_workers},
    medicine::care_needed,
};
use crate::households::{food, heating};
use crate::*;
use bad_econ_core::{
    schedule::{Gating, Schedule, Series},
    system,
    system::RowId,
    table::Reading,
    tally::{Columns, Enter, Roll, Shares},
};
use bad_econ_domain::{Chapter, legislation::SETTING_SCALE};
use bad_econ_world::{
    columns::TradeCells,
    host::Control,
    purses::{Fortune, Wallets},
    stock::stock_with_transit,
    subsystem::{Hosted, Placed, Slot},
    tables::{Actor, ActorRow, ActorView, Actors, FirmView, Firms, LaterActor},
};

#[derive(CubeType)]
struct Grocer {
    seller: ActorView,
    retail: FirmView,
    known: bool,
}

#[cube]
impl Grocer {
    fn of(actors: &Actors, firms: &Firms, household: &ActorView) -> Grocer {
        let shop = household.bread_shop().extract(LOW_WORD);
        let known = shop > 0;
        let row = Ref::<Actor>::new(select(known, shop - 1, household.id().row()));
        Grocer {
            seller: actors.at(row),
            retail: firms.of(row),
            known,
        }
    }

    fn asks(&self, tables: &MarketTables, profiles: &Profiles<Reading>, good: u32) -> u32 {
        let posted = TradeCells::of(profiles, &self.seller, &self.retail, good).price();
        select(
            self.known && posted > 0,
            posted,
            tables.opening_price(good - 1),
        )
    }

    fn fuel_price(&self, tables: &MarketTables, profiles: &Profiles<Reading>) -> u32 {
        min(
            self.asks(tables, profiles, good_word(Good::Wood)),
            ceildiv(self.asks(tables, profiles, good_word(Good::Coal)), 2),
        )
    }
}

#[derive(CubeType)]
struct Pauper {
    days: u32,
}

#[cube]
impl Pauper {
    fn shortfall(&self, daily: u32, held: Ticks, fortune: &Fortune) -> Ticks {
        let missing = positive(times32(daily, self.days), held);
        #[comptime]
        match &fortune.spread {
            ComptimeOption::Some(_) => {
                let eaten = select(fortune.is_alone(), 0u32, min(self.days, 1));
                maximum(missing, times32(daily, eaten))
            }
            ComptimeOption::None => missing,
        }
    }

    fn need(
        &self,
        config: &EconomyConfig,
        household: &ActorView,
        fortune: &Fortune,
        wallets: &Wallets,
        fuel_price: u32,
        control: &mut [u32],
    ) -> Ticks {
        let living = household.living_members().extract(LOW_WORD);
        let target = times32(food::HouseholdRation::of(household).minimum(), self.days);
        let bread = stock_with_transit(household, good_word(Good::Bread)).record(control);
        let heat = plus(
            times(
                stock_with_transit(household, good_word(Good::Coal)).record(control),
                2,
            )
            .record(control),
            stock_with_transit(household, good_word(Good::Wood)).record(control),
        )
        .record(control);
        let fuel = self.shortfall(heating::freezing_need(config, living), heat, fortune);
        let heating = times(fuel, fuel_price).record(control);
        select(
            living > 0
                && household.land_plots().extract(LOW_WORD) == 0
                && !on_strike(config, household),
            wallets.relief(
                fortune,
                target,
                bread,
                household.food_price(),
                heating,
                control,
            ),
            zero(),
        )
    }
}

#[cube]
fn benefits_due(
    config: &EconomyConfig,
    actors: &Actors,
    household: &ActorView,
    fortune: &Fortune,
    wallets: &Wallets,
    fuel_price: u32,
    salary: Ticks,
    control: &mut [u32],
) -> Ticks {
    let statutes = &config.statutes;
    let relief = Pauper {
        days: statutes.setting(Statute::PoorRelief),
    }
    .need(config, household, fortune, wallets, fuel_price, control);
    let earnings = plus(private_wages(household), salary).record(control);
    let net = positive(earnings, income_tax(config, earnings, control));
    let living = household.living_members().extract(LOW_WORD);
    let floor = positive(times32(statutes.setting(Statute::IncomeFloor), living), net);
    let pension = times32(
        statutes.setting(Statute::Pensions),
        household.seniors().extract(LOW_WORD),
    );
    let dole = times32(
        statutes.setting(Statute::UnemploymentBenefit),
        unemployed_workers(config, actors, household),
    );
    plus(
        plus(relief, floor).record(control),
        plus(pension, dole).record(control),
    )
    .record(control)
}

#[cube]
fn spare_cash(firm: &ActorView) -> Ticks {
    positive(firm.cash(), firm.operating_reserve())
}

#[cube]
pub fn rateable(config: &EconomyConfig, firm: &ActorView, control: &mut [u32]) -> Ticks {
    ratio(
        spare_cash(firm),
        config.statutes.setting(Statute::PoorRate),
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
    mut row: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    firms: Firms,
    wallets: Wallets,
    mut control: Control,
    tables: MarketTables,
    returns: Columns<Parish>,
    mut claims: Enter<Claims>,
    mut duties: Enter<Duty>,
    mut patients: Enter<Patients>,
) {
    if profiles.at(Ref::beside(row.id())).kind().is_household() {
        let control = &mut control.words;
        let cash = row.cash();
        let wages = private_wages(&row.view());
        let tax = minimum(income_tax(&config, wages, control), cash);
        row.set_cash(minus(cash, tax));
        row.add_public_funds(tax);
        row.add_public_revenue(tax);
        let duty = row.medical_minutes();
        let salary = times(duty, Census::of(returns).going_wage(&config)).record(control);
        let fuel_price = Grocer::of(&actors, &firms, &row.view()).fuel_price(&tables, &profiles);
        let fortune = wallets.open(&row.view());
        let claim = benefits_due(
            &config,
            &actors,
            &row.view(),
            &fortune,
            &wallets,
            fuel_price,
            salary,
            control,
        );
        wallets.close(&fortune);
        let care = care_needed(&config, &row.view(), control);
        row.set_public_claims(claim);
        claims.enter(claim);
        duties.enter(duty);
        patients.enter(care);
    }
}

#[system(over = Actor)]
fn assess_funds(row: ActorRow, mut funds: Enter<Funds>) {
    funds.enter(row.public_funds());
}

#[system(over = LaterActor)]
fn assess_ratepayers(
    row: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    mut control: Control,
    mut means: Enter<Means>,
) {
    if !profiles.at(Ref::beside(row.id())).kind().is_household() {
        means.enter(rateable(&config, &row.view(), &mut control.words));
    }
}

#[system(over = LaterActor)]
fn levy_poor_rate(
    id: RowId,
    mut row: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    mut control: Control,
    returns: Columns<Parish>,
    claims: Shares<Claims>,
    duty: Shares<Duty>,
    funds: Shares<Funds>,
    means: Shares<Means>,
) {
    if !profiles.at(Ref::beside(row.id())).kind().is_household() {
        let control = &mut control.words;
        let budget = Budget {
            wage: Census::of(returns).going_wage(&config),
            claims: claims.total(),
            duty: duty.total(),
            funds: funds.total(),
        };
        let paid = minimum(
            means.share(id.row, budget.shortfall(control)),
            rateable(&config, &row.view(), control),
        );
        let cash = row.cash();
        row.set_cash(minus(cash, paid));
        row.add_poor_rate(paid);
        row.add_public_funds(paid);
        row.add_public_revenue(paid);
    }
}

#[system(over = Actor)]
fn assess_treasury(row: ActorRow, mut treasury: Enter<Treasury>) {
    treasury.enter(row.public_funds());
}

#[system(over = Actor)]
fn draw_treasury(
    mut row: ActorRow,
    config: EconomyConfig,
    returns: Columns<Parish>,
    claims: Shares<Claims>,
    duty: Shares<Duty>,
    treasury: Shares<Treasury>,
) {
    let budget = Budget {
        wage: Census::of(returns).going_wage(&config),
        claims: claims.total(),
        duty: duty.total(),
        funds: treasury.total(),
    };
    let spent = plus(budget.payroll(), budget.benefits()).value;
    let drawn = treasury.share(row.id().row(), spent);
    let funds = row.public_funds();
    row.set_public_funds(minus(funds, drawn));
}

#[system(over = Actor)]
fn pay_households(
    mut row: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    wallets: Wallets,
    mut control: Control,
    returns: Columns<Parish>,
    claims: Shares<Claims>,
    duty: Shares<Duty>,
    patients: Shares<Patients>,
    treasury: Shares<Treasury>,
) {
    let household = row.id().row();
    if profiles.at(Ref::beside(row.id())).kind().is_household() {
        let control = &mut control.words;
        let budget = Budget {
            wage: Census::of(returns).going_wage(&config),
            claims: claims.total(),
            duty: duty.total(),
            funds: treasury.total(),
        };
        let benefit = claims.share(household, budget.benefits());
        let mut fortune = wallets.open(&row.view());
        fortune.receive_help(benefit, row.food_price());
        wallets.close(&fortune);
        row.add_cash(benefit);
        row.add_poor_relief(benefit);
        let funded = budget.funded_minutes();
        let minutes = duty.share(household, funded);
        let salary = times(minutes, budget.wage).record(control);
        let tax = income_tax(&config, salary, control);
        row.set_medical_minutes(minutes);
        row.set_public_pay(salary);
        row.add_public_wages(salary);
        row.add_cash(minus(salary, tax));
        row.add_public_funds(tax);
        row.add_public_revenue(tax);
        let care = patients.share(household, minimum(funded, patients.total()));
        row.set_medical_care(care);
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
