use super::{
    census::Census,
    earner::{Earner, income_tax},
    medicine::care_needed,
    roll::{Roll, RollBook},
};
use crate::households::{food, heating};
use crate::*;
use anyhow::Result;
use bad_econ_compute::system::Sharing;
use bad_econ_core::{
    schedule::{Gating, HostStage, Schedule},
    system,
    system::Config,
};
use bad_econ_domain::{Chapter, legislation::SETTING_SCALE};
use bad_econ_world::{
    configuration::market_tables,
    host::{Books, Control, EconomyHost, control, economy_config},
    subsystem::{Hosted, Placed, Slot},
    tables::actor,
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

#[derive(CubeType, CubeLaunch)]
struct BudgetInput {
    tables: MarketTables,
    census: Census,
    entries: Words,
    claims: Roll,
    duty: Roll,
    patients: Roll,
    funds: Roll,
    means: Roll,
    treasury: Roll,
}

#[cube]
impl BudgetInput {
    fn shortfall(&self, config: &EconomyConfig, control: &mut [u32]) -> Ticks {
        let salaries = times(
            self.duty.total(&self.entries),
            self.census.going_wage(config),
        )
        .record(control);
        positive(
            plus(salaries, self.claims.total(&self.entries)).record(control),
            self.funds.total(&self.entries),
        )
    }

    fn funded_minutes(&self, config: &EconomyConfig) -> Ticks {
        minimum(
            self.duty.total(&self.entries),
            divide(
                self.treasury.total(&self.entries),
                self.census.going_wage(config),
            ),
        )
    }

    fn payroll(&self, config: &EconomyConfig) -> Ticks {
        times(self.funded_minutes(config), self.census.going_wage(config)).value
    }

    fn benefits(&self, config: &EconomyConfig) -> Ticks {
        minimum(
            self.claims.total(&self.entries),
            positive(self.treasury.total(&self.entries), self.payroll(config)),
        )
    }
}

#[system(threads)]
#[access(
    reads(
        Actor::cash,
        Actor::eligible_workers,
        Actor::employed,
        Actor::enterprise_status,
        Actor::food_need,
        Actor::food_price,
        Actor::goods_transit,
        Actor::gross_income,
        Actor::inventory,
        Actor::investment_firm,
        Actor::land_plots,
        Actor::living_members,
        Actor::medical_minutes,
        Actor::medical_officers,
        Actor::nutrition_need,
        Actor::opening_gross_income,
        Actor::seniors,
        Actor::union_standing,
        Actor::worker
    ),
    writes(
        Actor::cash,
        Actor::public_claims,
        Actor::public_funds,
        Actor::public_revenue
    )
)]
fn assess_households(
    books: Books,
    mut control: Control,
    input: Config<BudgetInput>,
    members: Members,
) {
    let config = &books.config;
    let household = members.item;
    let mut input = input.value;
    if household < config.first_firm {
        let mut ledger = Ledger::new(&books.words, config);
        let cash = ledger.value(Field::Cash, household);
        let wages = Earner { household }.private_wages(&ledger);
        let tax = minimum(income_tax(&ledger, &mut control.words, wages), cash);
        ledger.set(Field::Cash, household, minus(cash, tax));
        ledger.increase(&mut control.words, Field::PublicFunds, household, tax);
        ledger.increase(&mut control.words, Field::PublicRevenue, household, tax);
        let duty = ledger.value(Field::MedicalMinutes, household);
        let salary = times(duty, input.census.going_wage(config)).record(&mut control.words);
        let claim = benefits_due(
            &ledger,
            &input.tables,
            &mut control.words,
            household,
            salary,
        );
        let care = care_needed(&ledger, &mut control.words, household);
        ledger.set(Field::PublicClaims, household, claim);
        input.claims.enter(&mut input.entries, household, claim);
        input.duty.enter(&mut input.entries, household, duty);
        input.patients.enter(&mut input.entries, household, care);
    }
}

#[system(threads)]
#[access(reads(Actor::public_funds))]
fn assess_funds(books: Books, input: Config<BudgetInput>, members: Members) {
    let config = &books.config;
    let row = members.item;
    let mut input = input.value;
    if row < config.actors {
        let funds = Ledger::new(&books.words, config).value(Field::PublicFunds, row);
        input.funds.enter(&mut input.entries, row, funds);
    }
}

#[system(threads)]
#[access(reads(Actor::cash, Actor::operating_reserve))]
fn assess_ratepayers(
    books: Books,
    mut control: Control,
    input: Config<BudgetInput>,
    members: Members,
) {
    let config = &books.config;
    let row = members.item;
    let firm = config.first_firm + row;
    let mut input = input.value;
    if firm < config.actors {
        let means = rateable(&Ledger::new(&books.words, config), &mut control.words, firm);
        input.means.enter(&mut input.entries, row, means);
    }
}

#[system(threads)]
#[access(
    reads(Actor::operating_reserve),
    writes(
        Actor::cash,
        Actor::poor_rate,
        Actor::public_funds,
        Actor::public_revenue
    )
)]
fn levy_poor_rate(
    books: Books,
    mut control: Control,
    input: Config<BudgetInput>,
    members: Members,
) {
    let config = &books.config;
    let row = members.item;
    let firm = config.first_firm + row;
    let input = input.value;
    if firm < config.actors {
        let mut ledger = Ledger::new(&books.words, config);
        let shortfall = input.shortfall(config, &mut control.words);
        let paid = minimum(
            input.means.share(&input.entries, row, shortfall),
            rateable(&ledger, &mut control.words, firm),
        );
        let cash = ledger.value(Field::Cash, firm);
        ledger.set(Field::Cash, firm, minus(cash, paid));
        ledger.increase(&mut control.words, Field::PoorRate, firm, paid);
        ledger.increase(&mut control.words, Field::PublicFunds, firm, paid);
        ledger.increase(&mut control.words, Field::PublicRevenue, firm, paid);
    }
}

#[system(threads)]
#[access(reads(Actor::public_funds))]
fn assess_treasury(books: Books, input: Config<BudgetInput>, members: Members) {
    let config = &books.config;
    let row = members.item;
    let mut input = input.value;
    if row < config.actors {
        let funds = Ledger::new(&books.words, config).value(Field::PublicFunds, row);
        input.treasury.enter(&mut input.entries, row, funds);
    }
}

#[system(threads)]
#[access(writes(Actor::public_funds))]
fn draw_treasury(books: Books, input: Config<BudgetInput>, members: Members) {
    let config = &books.config;
    let row = members.item;
    let input = input.value;
    if row < config.actors {
        let mut ledger = Ledger::new(&books.words, config);
        let spent = plus(input.payroll(config), input.benefits(config)).value;
        let drawn = input.treasury.share(&input.entries, row, spent);
        let funds = ledger.value(Field::PublicFunds, row);
        ledger.set(Field::PublicFunds, row, minus(funds, drawn));
    }
}

#[system(threads)]
#[access(writes(
    Actor::cash,
    Actor::medical_care,
    Actor::medical_minutes,
    Actor::poor_relief,
    Actor::public_funds,
    Actor::public_pay,
    Actor::public_revenue,
    Actor::public_wages
))]
fn pay_households(
    books: Books,
    mut control: Control,
    input: Config<BudgetInput>,
    members: Members,
) {
    let config = &books.config;
    let household = members.item;
    let input = input.value;
    if household < config.first_firm {
        let mut ledger = Ledger::new(&books.words, config);
        let entries = &input.entries;
        let benefit = input
            .claims
            .share(entries, household, input.benefits(config));
        ledger.increase(&mut control.words, Field::Cash, household, benefit);
        ledger.increase(&mut control.words, Field::PoorRelief, household, benefit);
        let funded = input.funded_minutes(config);
        let minutes = input.duty.share(entries, household, funded);
        let salary = times(minutes, input.census.going_wage(config)).record(&mut control.words);
        let tax = income_tax(&ledger, &mut control.words, salary);
        ledger.set(Field::MedicalMinutes, household, minutes);
        ledger.set(Field::PublicPay, household, salary);
        ledger.increase(&mut control.words, Field::PublicWages, household, salary);
        ledger.increase(
            &mut control.words,
            Field::Cash,
            household,
            minus(salary, tax),
        );
        ledger.increase(&mut control.words, Field::PublicFunds, household, tax);
        ledger.increase(&mut control.words, Field::PublicRevenue, household, tax);
        let care = input.patients.share(
            entries,
            household,
            minimum(funded, input.patients.total(entries)),
        );
        ledger.set(Field::MedicalCare, household, care);
    }
}

fn settle(host: &EconomyHost<'_>) -> Result<()> {
    let device = host.device();
    let config = host.config();
    let width = device.workgroup();
    let households = config.first_firm as usize;
    let actors = config.actors as usize;
    let firms = (config.actors - config.first_firm).max(1) as usize;
    let census = Census::take(host)?;
    let book = RollBook::new(
        device,
        [households, households, households, actors, firms, actors],
    );
    let [claims, duty, patients, funds, means, treasury] = book.rolls;
    let input = || BudgetInputLaunch {
        tables: config.tables(),
        census: Census::launch(&census),
        entries: book.entries.buffer_arg(),
        claims: claims.launch(),
        duty: duty.launch(),
        patients: patients.launch(),
        funds: funds.launch(),
        means: means.launch(),
        treasury: treasury.launch(),
    };
    let tiling = |rows: usize| Tiling::whole(ITEMS, rows, width);
    host.dispatch::<_, BudgetInput>(assess_households, tiling(households), |_| input());
    host.dispatch::<_, BudgetInput>(assess_funds, tiling(actors), |_| input());
    host.dispatch::<_, BudgetInput>(assess_ratepayers, tiling(firms), |_| input());
    [claims, duty, patients, funds, means]
        .into_iter()
        .for_each(|roll| book.accumulate(device, roll));
    host.dispatch::<_, BudgetInput>(levy_poor_rate, tiling(firms), |_| input());
    host.dispatch::<_, BudgetInput>(assess_treasury, tiling(actors), |_| input());
    book.accumulate(device, treasury);
    host.dispatch::<_, BudgetInput>(draw_treasury, tiling(actors), |_| input());
    host.dispatch::<_, BudgetInput>(pay_households, tiling(households), |_| input());
    Ok(())
}

fn public_finance<C: Hosted>(context: &C) -> Gating {
    let legislation = &context.world().economy.config.legislation;
    match legislation.amends(Chapter::Revenue) || legislation.amends(Chapter::Welfare) {
        true => Gating::Run,
        false => Gating::Skip,
    }
}

pub fn schedule_treasury<C: Hosted>(schedule: &mut Schedule<C>) {
    schedule
        .stage(
            "settle_treasury",
            HostStage::launching(super::systems(), |context: &mut C| {
                settle(&context.world().hosted()?)
            })
            .touching([
                economy_config(Sharing::Read),
                market_tables(Sharing::Read),
                control(Sharing::Write),
            ]),
        )
        .within(Phase::WorkPayment, Slot::Main)
        .when(public_finance);
}
