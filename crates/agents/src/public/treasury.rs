use super::{
    census::{Census, Parish, survey_parish},
    earner::{income_tax, on_strike, private_wages, unemployed_workers},
    medicine::care_needed,
};
use crate::households::{food, heating};
use crate::*;
use bad_econ_core::fault;
use bad_econ_core::{
    checked_series, model,
    schedule::{Gating, Schedule},
    system::RowId,
    table::Reading,
    tally::{Columns, Enter, Fill, Roll, Shares},
};
use bad_econ_domain::{Chapter, legislation::SETTING_SCALE};
use bad_econ_world::{
    columns::TradeCells,
    purses::{Fortune, Relief, Wallets},
    stock::stock_with_transit,
    subsystem::{Hosted, Placed, Slot},
    tables::{Actor, ActorRow, ActorView, Actors, FirmView, Firms, LaterActor},
};

#[value]
struct Grocer {
    seller: ActorView,
    retail: FirmView,
    known: bool,
}

#[calculation]
impl Grocer {
    fn of(actors: &Actors, firms: &Firms, household: &ActorView) -> Grocer {
        let shop = household.bread_shop.extract(LOW_WORD);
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

#[value]
struct Pauper {
    days: u32,
}

#[calculation]
impl Pauper {
    fn shortfall(&self, daily: u32, held: Ticks, fortune: &Fortune) -> Ticks {
        let missing = positive(times32(daily, self.days), held);
        match &fortune.spread {
            Some(_) => {
                let eaten = select(fortune.is_alone(), 0u32, min(self.days, 1));
                maximum(missing, times32(daily, eaten))
            }
            None => missing,
        }
    }

    fn need(
        &self,
        config: &EconomyConfig,
        household: &ActorView,
        fortune: &Fortune,
        wallets: &Wallets,
        fuel_price: u32,
    ) -> Ticks {
        let living = household.living_members.extract(LOW_WORD);
        let target = times32(food::HouseholdRation::of(household).minimum(), self.days);
        let bread = fault::checked(stock_with_transit(household, good_word(Good::Bread)));
        let heat = fault::checked(plus(
            fault::checked(times(
                fault::checked(stock_with_transit(household, good_word(Good::Coal))),
                2,
            )),
            fault::checked(stock_with_transit(household, good_word(Good::Wood))),
        ));
        let fuel = self.shortfall(heating::freezing_need(config, living), heat, fortune);
        let heating = fault::checked(times(fuel, fuel_price));
        let relief = Relief {
            target,
            stock: bread,
            price: household.food_price,
            heating,
        }
        .settle(wallets, fortune);
        select(
            living > 0
                && household.land_plots.extract(LOW_WORD) == 0
                && !on_strike(config, household),
            relief,
            zero(),
        )
    }
}

#[calculation]
fn benefits_due(
    config: &EconomyConfig,
    actors: &Actors,
    household: &ActorView,
    fortune: &Fortune,
    wallets: &Wallets,
    fuel_price: u32,
    salary: Ticks,
) -> Ticks {
    let statutes = &config.statutes;
    let relief = Pauper {
        days: statutes.setting(Statute::PoorRelief),
    }
    .need(config, household, fortune, wallets, fuel_price);
    let earnings = fault::checked(plus(private_wages(household), salary));
    let net = positive(earnings, income_tax(config, earnings));
    let living = household.living_members.extract(LOW_WORD);
    let floor = positive(times32(statutes.setting(Statute::IncomeFloor), living), net);
    let pension = times32(
        statutes.setting(Statute::Pensions),
        household.seniors.extract(LOW_WORD),
    );
    let dole = times32(
        statutes.setting(Statute::UnemploymentBenefit),
        unemployed_workers(config, actors, household),
    );
    fault::checked(plus(
        fault::checked(plus(relief, floor)),
        fault::checked(plus(pension, dole)),
    ))
}

#[calculation]
fn spare_cash(firm: &ActorView) -> Ticks {
    positive(firm.cash, firm.operating_reserve)
}

#[calculation]
pub fn rateable(config: &EconomyConfig, firm: &ActorView) -> Ticks {
    fault::checked(ratio(
        spare_cash(firm),
        config.statutes.setting(Statute::PoorRate),
        SETTING_SCALE,
    ))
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

#[value]
#[derive(Clone, Copy)]
struct Budget {
    wage: u32,
    claims: Ticks,
    duty: Ticks,
    funds: Ticks,
}

#[calculation]
impl Budget {
    fn shortfall(&self) -> Ticks {
        let salaries = fault::checked(times(self.duty, self.wage));
        positive(fault::checked(plus(salaries, self.claims)), self.funds)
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

#[model]
#[dataflow]
fn assess_households(
    row: &mut Actor,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    firms: Firms,
    wallets: Wallets,
    tables: MarketTables,
    returns: Columns<Parish>,
    mut claims: Enter<Claims>,
    mut duties: Enter<Duty>,
    mut patients: Enter<Patients>,
) {
    if profiles.at(Ref::beside(row.id())).kind().is_household() {
        let cash = row.cash;
        let wages = private_wages(&row.view());
        let tax = minimum(income_tax(&config, wages), cash);
        bad_econ_world::posting::tax(&mut row, tax);
        let duty = row.medical_minutes;
        let salary = fault::checked(times(duty, Census::of(returns).going_wage(&config)));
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
        );
        let care = care_needed(&config, &row.view());
        row.public_claims = claim;
        claims.enter(claim);
        duties.enter(duty);
        patients.enter(care);
    }
}

#[model]
#[dataflow]
fn assess_funds(row: &Actor, mut funds: Enter<Funds>) {
    funds.enter(row.public_funds);
}

#[model(LaterActor)]
#[dataflow]
fn assess_ratepayers(
    row: &Actor,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    mut means: Enter<Means>,
) {
    if !profiles.at(Ref::beside(row.id())).kind().is_household() {
        means.enter(rateable(&config, &row.view()));
    }
}

#[model(LaterActor)]
#[dataflow]
fn levy_poor_rate(
    id: RowId,
    row: &mut Actor,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    returns: Columns<Parish>,
    claims: Shares<Claims>,
    duty: Shares<Duty>,
    funds: Shares<Funds>,
    means: Shares<Means>,
) {
    if !profiles.at(Ref::beside(row.id())).kind().is_household() {
        let budget = Budget {
            wage: Census::of(returns).going_wage(&config),
            claims: claims.total(),
            duty: duty.total(),
            funds: funds.total(),
        };
        let paid = minimum(
            means.share(id.row, budget.shortfall()),
            rateable(&config, &row.view()),
        );
        bad_econ_world::posting::tax(&mut row, paid);
        row.poor_rate += paid;
    }
}

#[model]
#[dataflow]
fn assess_treasury(row: &Actor, mut treasury: Enter<Treasury>) {
    treasury.enter(row.public_funds);
}

#[model]
#[dataflow]
fn draw_treasury(
    row: &mut Actor,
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
    let outlay = bad_econ_world::posting::Spending {
        total: drawn,
        wages: zero(),
    };
    outlay.draw(&mut row.treasury_account());
}

#[model]
#[dataflow]
fn pay_households(
    row: &mut Actor,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    wallets: Wallets,
    returns: Columns<Parish>,
    claims: Shares<Claims>,
    duty: Shares<Duty>,
    patients: Shares<Patients>,
    treasury: Shares<Treasury>,
) {
    let household = row.id().row();
    if profiles.at(Ref::beside(row.id())).kind().is_household() {
        let budget = Budget {
            wage: Census::of(returns).going_wage(&config),
            claims: claims.total(),
            duty: duty.total(),
            funds: treasury.total(),
        };
        let benefit = claims.share(household, budget.benefits());
        let mut fortune = wallets.open(&row.view());
        fortune.receive_help(benefit, row.food_price);
        wallets.close(&fortune);
        let funded = budget.funded_minutes();
        let minutes = duty.share(household, funded);
        let salary = fault::checked(times(minutes, budget.wage));
        let tax = income_tax(&config, salary);
        row.medical_minutes = minutes;
        row.public_pay = salary;
        let spending = bad_econ_world::posting::Spending {
            total: fault::checked(plus(benefit, salary)),
            wages: salary,
        };
        spending.disburse(&mut row.employee());
        bad_econ_world::posting::tax(&mut row, tax);
        let care = patients.share(household, minimum(funded, patients.total()));
        row.medical_care = care;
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
            checked_series!(
                survey_parish() => (parish: Fill<Parish>),
                assess_households(parish) => (claims: Enter<Claims>, duty: Enter<Duty>, patients: Enter<Patients>),
                assess_funds() => (funds: Enter<Funds>),
                assess_ratepayers() => (means: Enter<Means>),
                levy_poor_rate(parish, claims, duty, funds, means) => (),
                assess_treasury() => (treasury: Enter<Treasury>),
                draw_treasury(parish, claims, duty, treasury) => (),
                pay_households(parish, claims, duty, patients, treasury) => (),
            ),
        )
        .within(Phase::WorkPayment, Slot::Main)
        .when(public_finance);
}
