use crate::*;
use bad_econ_domain::{Economy, HiringTerm, codes::word_codes, enterprise::EnterpriseModel};

#[derive(CubeType)]
pub(crate) struct ShiftBudget {
    pub cash: Ticks,
    pub pay: u32,
}

#[cube]
impl ShiftBudget {
    pub fn new(ledger: &Ledger<'_>, control: &mut [u32], firm: u32) -> Self {
        let config = ledger.config;
        let cash = positive(
            ledger.value(Field::BusinessOpeningCash, firm),
            rent::obligation(ledger, control, firm),
        );
        let wage = match comptime!(config.bargaining.wages) {
            WageSetting::Bargained => legal_grid_rate(config),
            WageSetting::Posted => ledger.number(Field::Wage, firm),
        };
        ShiftBudget {
            cash,
            pay: wage * ledger.number(Field::LaborMinutes, firm),
        }
    }
}

#[derive(CubeType)]
struct StandingJob {
    employer: u32,
    days: u32,
    active: bool,
}

word_codes! {
    #[derive(Clone, Copy)]
    enum OutsideWork {
        NewContract = 0,
        Unavailable = 1,
        Temporary = 2,
    }
}

#[cube]
impl StandingJob {
    fn load(ledger: &Ledger<'_>, worker: u32) -> Self {
        let employer = ledger.number(Field::Job, worker);
        let days = ledger.number(Field::JobDaysRemaining, worker);
        let status = ledger.code::<EnterpriseState>(assigned_row(employer));
        StandingJob {
            employer,
            days,
            active: employer > 0 && days > 0 && status.before(EnterpriseState::Liquidating),
        }
    }

    fn outside_work(&self, economy: &EconomyView<'_>, control: &mut [u32]) -> Code<OutsideWork> {
        let config = economy.ledger.config;
        let firm = assigned_row(self.employer);
        let mut work = code_word::<OutsideWork>(OutsideWork::NewContract);
        if self.active && economy.ledger.number(Field::Plan, firm) == 0 {
            let budget = ShiftBudget::new(&economy.ledger, control, firm);
            let seasonal = config.home.seasonal()
                && farming::FarmSite::new(firm, economy.actors.kind(firm).bits())
                    .is_farm(&economy.ledger);
            let funded = Code::<OutsideWork>::select(
                seasonal,
                Code::<OutsideWork>::of(OutsideWork::Temporary),
                Code::<OutsideWork>::of(OutsideWork::Unavailable),
            );
            work = select(lt(budget.cash, ticks(budget.pay, 0)), work, funded.bits());
        }
        Code::<OutsideWork>::load(work)
    }
}

#[derive(CubeType)]
pub(crate) struct LaborSearch {
    pub peer: u32,
    pub quantity: Ticks,
    pub trip: u32,
    pub vacancies: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum LaborRound {
    Retained,
    Vacancies,
}

#[cube]
impl LaborSearch {
    pub fn new(
        tables: &MarketTables,
        economy: &EconomyView<'_>,
        control: &mut [u32],
        parameters: &EconomyParameters,
        actor: u32,
        #[comptime] round: LaborRound,
    ) -> Self {
        let config = economy.ledger.config;
        let retained = match comptime!(round) {
            LaborRound::Retained => true,
            LaborRound::Vacancies => false,
        };
        let job = StandingJob::load(&economy.ledger, actor);
        let available = economy.actors.kind(actor).is_household()
            && economy.ledger.number(Field::Employed, actor) == 0
            && economy.ledger.number(Field::Time, actor) > 0;
        let rural = economy.ledger.number(Field::LandPlots, actor) > 0;
        let industrial = comptime!(config.economy == Economy::Industrial);
        let open = available
            && !retained
            && (!industrial || !rural || parameters.matching_round + 1 == MATCHING_ROUNDS as u32);
        let firm = assigned_row(job.employer);
        let vacancies = if open {
            job.outside_work(economy, control)
                .is_not(OutsideWork::Unavailable)
        } else {
            false
        };
        let mut result = LaborSearch {
            peer: no_actor(),
            quantity: zero(),
            trip: 0,
            vacancies,
        };
        if retained && available && job.active && economy.ledger.number(Field::Slots, firm) > 0 {
            let offer = search::OfferRequest::labor(economy, actor, firm)
                .evaluate(tables, economy, control, parameters);
            result.peer = select(offer.eligible, firm, result.peer);
            result.quantity = offer.quantity;
            result.trip = offer.trip;
        }
        result
    }
}

#[cube]
pub(crate) fn finish_day(economy: &mut EconomyView<'_>, control: &mut [u32], actor: u32) {
    let employer = economy.ledger.number(Field::Employer, actor);
    let job = StandingJob::load(&economy.ledger, actor);
    let living = economy.ledger.number(Field::LivingMembers, actor) > 0;
    let continuing = job.active
        && (employer == 0
            || employer == job.employer
            || job
                .outside_work(&*economy, control)
                .is(OutsideWork::Temporary));
    let mut days = select(continuing, job.days, 0);
    if employer > 0 && !continuing {
        let firm = employer - 1;
        let good = economy.actors.kind(firm).bits();
        let producer = economy
            .ledger
            .code::<EnterpriseModel>(firm)
            .is(EnterpriseModel::Producer);
        let farm_term = select(
            economy.ledger.number(Field::LandPlots, actor) > 0,
            term_days(HiringTerm::Day),
            term_days(HiringTerm::Year),
        );
        let regular_term = select(
            producer && good == good_word(Good::Coal),
            term_days(HiringTerm::Month),
            term_days(HiringTerm::Fortnight),
        );
        days = select(
            farming::FarmSite::new(firm, good).is_farm(&economy.ledger),
            farm_term,
            regular_term,
        );
    }
    let remaining = select(living, max(days, 1) - 1, 0);
    let renewal = living && continuing;
    let current = select(continuing, job.employer, employer);
    economy.ledger.set_number(
        Field::Job,
        actor,
        select(remaining > 0 || renewal, current, 0),
    );
    economy
        .ledger
        .set_number(Field::JobDaysRemaining, actor, remaining);
}

#[cube]
pub(crate) fn team(ledger: &Ledger<'_>, actor: u32) -> u32 {
    let config = ledger.config;
    match comptime!(config.household_members) {
        HouseholdMembers::Multiple => max(ledger.number(Field::EligibleWorkers, actor), 1),
        HouseholdMembers::Single => u32::new(1),
    }
}

#[cube]
pub(crate) fn shifts(config: &EconomyConfig, quantity: Ticks) -> u32 {
    match comptime!(config.household_members) {
        HouseholdMembers::Multiple => max(quantity.extract(HIGH_WORD), 1),
        HouseholdMembers::Single => u32::new(1),
    }
}

#[cube]
pub(crate) fn payroll_members(actors: &ActorTable, config: &EconomyConfig, actor: u32) -> u32 {
    match comptime!(config.household_members) {
        HouseholdMembers::Multiple => max(actors.capacity(actor), 1),
        HouseholdMembers::Single => u32::new(1),
    }
}

#[cube]
fn term_days(#[comptime] term: HiringTerm) -> u32 {
    comptime!(term as u32)
}

word_codes! {
    #[derive(Clone, Copy)]
    enum WageChange {
        Hold = 0,
        Cut = 1 => CUT_WORD,
        Raise = 2 => RAISE_WORD,
    }
}

#[cube]
fn spendable_cash(ledger: &Ledger<'_>, control: &mut [u32], firm: u32) -> Ticks {
    positive(
        ledger.value(Field::Cash, firm),
        rent::obligation(ledger, control, firm),
    )
}

#[cube]
fn standing_wage(ledger: &Ledger<'_>, firm: u32) -> u32 {
    max(
        ledger.number(Field::UncappedWage, firm),
        ledger.number(Field::Wage, firm),
    )
}

#[cube]
fn offer_wage(ledger: &mut Ledger<'_>, firm: u32, rate: u32, cap: Ticks) {
    let offered = max(minimum(ticks(rate, 0), cap).extract(LOW_WORD), MINIMUM_WAGE);
    if comptime!(ledger.config.economy == Economy::Industrial) {
        ledger.set_number(Field::UncappedWage, firm, select(offered < rate, rate, 0));
    }
    ledger.set_number(Field::Wage, firm, offered);
}

#[cube]
pub(crate) fn post_wage(ledger: &mut Ledger<'_>, control: &mut [u32], firm: u32) {
    let config = ledger.config;
    let minutes = ledger.number(Field::LaborMinutes, firm);
    if comptime!(config.economy == Economy::Industrial) && config.wage_increment > 0 && minutes > 0
    {
        let cash = spendable_cash(&*ledger, control, firm);
        let rate = standing_wage(&*ledger, firm);
        offer_wage(ledger, firm, rate, divide(cash, minutes));
    }
}

#[cube]
pub(crate) fn bid_for_vacancies(
    ledger: &mut Ledger<'_>,
    control: &mut [u32],
    firm: u32,
    good: u32,
    day: u32,
    previous_plan: u32,
    previous_vacancies: u32,
) {
    let config = ledger.config;
    let plan = ledger.number(Field::Plan, firm);
    let increment = config.wage_increment;
    if comptime!(config.economy == Economy::Industrial)
        && increment > 0
        && previous_vacancies > 0
        && plan > previous_plan - previous_vacancies
    {
        let minutes = ledger.number(Field::LaborMinutes, firm);
        let wage = min(standing_wage(&*ledger, firm) + increment, MAXIMUM_WAGE);
        let budget = ShiftBudget {
            cash: spendable_cash(&*ledger, control, firm),
            pay: wage * minutes,
        };
        let funded = farming::FarmPlan::new(&*ledger, farming::FarmSite::new(firm, good), day)
            .funded_shifts(control, &budget);
        let rise = times32(increment * minutes, plan);
        let spare = positive(
            ledger.value(Field::Cash, firm),
            ledger.value(Field::OperatingReserve, firm),
        );
        if !lt(spare, rise) && !lt(funded, ticks(plan, 0)) {
            ledger.set_number(Field::UncappedWage, firm, 0);
            ledger.set_number(Field::Wage, firm, wage);
        }
    }
}

#[cube]
pub(crate) fn adjust_wage(
    ledger: &mut Ledger<'_>,
    control: &mut [u32],
    firm: u32,
    good: u32,
    day: u32,
    excess: Ticks,
) {
    let config = ledger.config;
    let increment = config.wage_increment;
    if increment > 0 {
        let plan = ledger.number(Field::Plan, firm);
        let industrial = comptime!(config.economy == Economy::Industrial);
        let mut cash = ledger.value(Field::Cash, firm);
        let mut cut = true;
        if comptime!(config.economy == Economy::Industrial) {
            cash = positive(cash, rent::obligation(&*ledger, control, firm));
            let seasonal_idle = plan == 0
                && config.home.seasonal()
                && farming::FarmSite::new(firm, good).is_farm(&*ledger);
            let batch = ledger.value(Field::OutputTicks, firm);
            cut = ledger.number(Field::Slots, firm) == 0
                && (day + firm).is_multiple_of(REVIEW_DAYS)
                && !seasonal_idle
                && !equal(excess, zero())
                && equal(ledger.value(Field::Unfilled, firm), zero())
                && lt(ledger.value(Field::Sales, firm), batch)
                && lt(ledger.value(Field::Demand, firm), batch);
        }
        let cap = divide(
            divide(cash, ledger.number(Field::LaborMinutes, firm)),
            select(industrial, 1, max(plan, 1)),
        );
        let wage = if comptime!(config.economy == Economy::Industrial) {
            standing_wage(&*ledger, firm)
        } else {
            ledger.number(Field::Wage, firm)
        };
        let change = Code::<WageChange>::select(
            !industrial && ledger.number(Field::Slots, firm) > 0,
            Code::<WageChange>::of(WageChange::Raise),
            Code::<WageChange>::select(
                cut,
                Code::<WageChange>::of(WageChange::Cut),
                Code::<WageChange>::of(WageChange::Hold),
            ),
        );
        let offered = match change.bits() {
            WageChange::CUT_WORD => max(wage, increment + MINIMUM_WAGE) - increment,
            WageChange::RAISE_WORD => wage + increment,
            _ => wage,
        };
        let rate = min(offered, MAXIMUM_WAGE);
        offer_wage(ledger, firm, rate, cap);
    }
}
