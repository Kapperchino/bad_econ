pub use crate::households::{WorkerDay, team};
use crate::{settlement::labor::Application, *};
use bad_econ_compute::gpu::random::mix;
use bad_econ_core::table::Reading;
use bad_econ_core::table::Ref;
use bad_econ_domain::{
    Economy, HiringTerm, codes::word_codes, enterprise::EnterpriseModel, labor::UnionStanding,
    legislation::SETTING_SCALE,
};
pub use bad_econ_world::firms::ShiftBudget;
use bad_econ_world::{
    firms::shift_minutes,
    legislation::wage_floor,
    tables::{Actor, LaterActor},
};

const UNION_DRAW: u32 = 0x5eed_0b1d;
const UNION_RESERVE_DAYS: u32 = 30;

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
                && farming::FarmSite::new(firm, economy.profiles.at(Ref::new(firm)).kind().bits())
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
pub(crate) struct LaborOffer {
    pub eligible: bool,
    pub wage: u32,
    pub shifts: u32,
    pub score: Ticks,
    pub trip: u32,
}

#[cube]
impl LaborOffer {
    pub fn new(economy: &EconomyView<'_>, control: &mut [u32], worker: u32, firm: u32) -> Self {
        let worker_at = economy.profiles.at(Ref::new(worker)).location();
        let trip = worker_at.distance(&economy.profiles.at(Ref::new(firm)).location());
        let mut offer = LaborOffer {
            eligible: false,
            wage: 0,
            shifts: 0,
            score: zero(),
            trip,
        };
        if trip <= economy.ledger.config.search_radius {
            offer.evaluate(economy, control, worker, firm);
        }
        offer
    }

    pub fn application(&self, config: &EconomyConfig, worker: u32, firm: u32) -> Application {
        Application {
            employer: Ref::<LaterActor>::new(firm - config.first_firm),
            worker: Ref::<Actor>::new(worker),
            wage: self.wage,
            shifts: self.shifts,
            trip: self.trip,
        }
    }

    fn evaluate(&mut self, economy: &EconomyView<'_>, control: &mut [u32], id: u32, firm: u32) {
        let config = economy.ledger.config;
        let shift = shift_minutes(&economy.ledger, firm);
        let mut eligible = true;
        let mut wage = economy.ledger.number(Field::Wage, firm);
        if comptime!(config.bargaining.wages == WageSetting::Bargained) {
            let members = payroll_members(economy.profiles, config, id);
            let negotiation = negotiate(
                NegotiationRequest {
                    prior_gross: divide(economy.ledger.value(Field::GrossIncome, id), members),
                    household_cash: divide(economy.ledger.value(Field::Cash, id), members),
                    funded_per_packet: divide(
                        economy.ledger.value(Field::Cash, firm),
                        max(economy.ledger.number(Field::Slots, firm), 1),
                    ),
                    candidate_wage: wage,
                    payable_minutes: shift,
                },
                config,
                control,
            );
            eligible = eligible && negotiation.status.is(NegotiationStatus::Agreed);
            wage = negotiation.wage.extract(LOW_WORD);
        }
        let crew = team(&economy.ledger, id);
        let slots = economy.ledger.number(Field::Slots, firm);
        let shifts = min(slots, crew);
        let time = economy.ledger.number(Field::Time, id);
        let day = WorkerDay {
            capacity: time / crew,
            shift,
            commute: ceildiv(self.trip, config.commute_speed) * COMMUTE_LEGS,
        };
        let duration = day.duration();
        eligible = eligible && slots > 0 && day.capacity >= duration;
        let mut score = divide(times32(wage * shift, POLICY_SCALE), duration);
        if comptime!(config.home_production == HomeProduction::Available) {
            let conditions = 500
                + economy.ledger.number(Field::EquipmentCondition, firm) / 2
                + economy.ledger.number(Field::SafetyProvision, firm) / 4;
            score = ratio(score, conditions, 1000).record(control);
            let need = economy.ledger.number(Field::FoodNeed, id);
            let bread = economy.ledger.number(Field::Bread, id);
            let missing = max(need, bread) - bread;
            let flour = food::HomeKitchen::new(&economy.ledger, id)
                .flour_for_bread(control, ticks(missing, 0));
            let minutes = times(flour, config.home.baking_minutes).record(control);
            let remaining =
                day.left_for(shifts, crew - shifts) + economy.ledger.number(Field::HomeTime, id);
            let self_provision = food::HomeKitchen::available(&economy.ledger, id)
                && missing > 0
                && !lt(economy.ledger.value(Field::Flour, id), flour);
            let paid = times32(wage, shift * shifts);
            let food_cost = times32(missing, economy.ledger.number(Field::FoodPrice, id));
            eligible = eligible
                && !(self_provision && lt(ticks(remaining, 0), minutes) && lt(paid, food_cost));
        }
        let incumbent = economy.ledger.number(Field::Job, id) == firm + 1;
        let doubled = plus(score, score).record(control);
        score = ticks(
            doubled.extract(LOW_WORD) | u32::cast_from(incumbent),
            doubled.extract(HIGH_WORD),
        );
        self.eligible = eligible;
        self.wage = wage;
        self.shifts = shifts;
        self.score = score;
    }
}

#[cube]
pub(crate) fn seeks_work(
    economy: &EconomyView<'_>,
    control: &mut [u32],
    parameters: &EconomyParameters,
    actor: u32,
) -> bool {
    let config = economy.ledger.config;
    let rural = economy.ledger.number(Field::LandPlots, actor) > 0;
    let industrial = comptime!(config.economy == Economy::Industrial);
    let mut seeking = false;
    if available_worker(economy, actor)
        && (!industrial || !rural || parameters.matching_round + 1 == MATCHING_ROUNDS as u32)
    {
        seeking = StandingJob::load(&economy.ledger, actor)
            .outside_work(economy, control)
            .is_not(OutsideWork::Unavailable);
    }
    seeking
}

#[cube]
pub(crate) fn standing_employer(economy: &EconomyView<'_>, worker: u32) -> u32 {
    let job = StandingJob::load(&economy.ledger, worker);
    let open = available_worker(economy, worker)
        && job.active
        && economy
            .ledger
            .number(Field::Slots, assigned_row(job.employer))
            > 0;
    select(open, job.employer, 0)
}

#[cube]
fn available_worker(economy: &EconomyView<'_>, actor: u32) -> bool {
    economy.profiles.at(Ref::new(actor)).kind().is_household()
        && economy.ledger.number(Field::Employed, actor) == 0
        && economy.ledger.number(Field::Time, actor) > 0
        && !blacklisted(&economy.ledger, actor)
}

#[cube]
fn blacklisted(ledger: &Ledger<'_>, worker: u32) -> bool {
    match comptime!(ledger.config.labor) {
        LaborOrganization::Individual => false,
        LaborOrganization::Unions => ledger
            .code::<UnionStanding>(worker)
            .is(UnionStanding::Blacklisted),
    }
}

#[cube]
fn union_wage(ledger: &Ledger<'_>, firm: u32) -> u32 {
    match comptime!(ledger.config.labor) {
        LaborOrganization::Individual => 0,
        LaborOrganization::Unions => agreed_wage(ledger, firm),
    }
}

#[cube]
fn unionized(ledger: &Ledger<'_>, firm: u32) -> bool {
    match comptime!(ledger.config.labor) {
        LaborOrganization::Individual => true,
        LaborOrganization::Unions => ledger.number(Field::UnionMembers, firm) > 0,
    }
}

#[cube]
fn struck(ledger: &Ledger<'_>, firm: u32) -> bool {
    match comptime!(ledger.config.labor) {
        LaborOrganization::Individual => false,
        LaborOrganization::Unions => Workplace::at(ledger, firm).struck(),
    }
}

#[cube]
fn rest_workers(economy: &mut EconomyView<'_>, actor: u32, employer: u32) {
    let crew = team(&economy.ledger, actor);
    let hired = economy.ledger.number(Field::Employed, actor);
    let actor_at = economy.profiles.at(Ref::new(actor)).location();
    let workplace_at = economy
        .profiles
        .at(Ref::new(max(employer, 1) - 1))
        .location();
    let trip = actor_at.distance(&workplace_at);
    let shift = economy.ledger.number(Field::Hours, actor) / max(hired, 1);
    let commute = ceildiv(trip, economy.ledger.config.commute_speed) * COMMUTE_LEGS;
    let day = WorkerDay {
        capacity: (economy.ledger.number(Field::Time, actor) + hired * (shift + commute)) / crew,
        shift,
        commute,
    };
    let left = day.left_for(hired, crew - hired);
    economy.ledger.set_number(Field::Time, actor, left);
}

#[cube]
pub fn finish_day(economy: &mut EconomyView<'_>, control: &mut [u32], actor: u32) {
    let employer = economy.ledger.number(Field::Employer, actor);
    rest_workers(economy, actor, employer);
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
        let good = economy.profiles.at(Ref::new(firm)).kind().bits();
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
        let term = select(
            farming::FarmSite::new(firm, good).is_farm(&economy.ledger),
            farm_term,
            regular_term,
        );
        days = select(
            struck(&economy.ledger, firm),
            term_days(HiringTerm::Day),
            term,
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
pub(crate) fn payroll_members(
    profiles: &Profiles<Reading>,
    config: &EconomyConfig,
    actor: u32,
) -> u32 {
    match comptime!(config.household_members) {
        HouseholdMembers::Multiple => max(profiles.at(Ref::new(actor)).capacity(), 1),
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
fn offer_wage(ledger: &mut Ledger<'_>, firm: u32, proposed: u32, cap: Ticks) {
    let rate = max(proposed, union_wage(&*ledger, firm));
    let offered = max(
        minimum(ticks(rate, 0), cap).extract(LOW_WORD),
        wage_floor(ledger.config),
    );
    if comptime!(ledger.config.economy == Economy::Industrial) {
        ledger.set_number(Field::UncappedWage, firm, select(offered < rate, rate, 0));
    }
    ledger.set_number(Field::Wage, firm, offered);
}

#[cube]
pub fn post_wage(ledger: &mut Ledger<'_>, control: &mut [u32], firm: u32) {
    let config = ledger.config;
    let minutes = shift_minutes(&*ledger, firm);
    if comptime!(config.economy == Economy::Industrial) && config.wage_increment > 0 && minutes > 0
    {
        let cash = spendable_cash(&*ledger, control, firm);
        let rate = standing_wage(&*ledger, firm);
        offer_wage(ledger, firm, rate, divide(cash, minutes));
    }
}

#[cube]
pub fn bid_for_vacancies(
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
        && !struck(&*ledger, firm)
    {
        let minutes = shift_minutes(&*ledger, firm);
        let wage = min(standing_wage(&*ledger, firm) + increment, MAXIMUM_WAGE);
        let cash = spendable_cash(&*ledger, control, firm);
        let budget = ShiftBudget::at(&*ledger, firm, cash, wage);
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

#[derive(CubeType)]
struct Union {
    organised: bool,
}

#[cube]
impl Union {
    fn at(ledger: &Ledger<'_>, firm: u32, day: u32) -> Self {
        let draw = mix(firm ^ mix(day ^ UNION_DRAW)) % SETTING_SCALE;
        let protected = draw < ledger.config.statutes.setting(Statute::UnionProtection);
        Union {
            organised: protected && unionized(ledger, firm),
        }
    }

    fn claims_premium(&self, ledger: &Ledger<'_>, firm: u32, increment: u32) -> bool {
        let rise = times32(
            increment * shift_minutes(ledger, firm),
            max(ledger.number(Field::Plan, firm), 1) * UNION_RESERVE_DAYS,
        );
        let spare = positive(
            ledger.value(Field::Cash, firm),
            ledger.value(Field::OperatingReserve, firm),
        );
        self.organised && !lt(spare, rise)
    }
}

#[cube]
pub fn adjust_wage(ledger: &mut Ledger<'_>, control: &mut [u32], firm: u32, day: u32) {
    let config = ledger.config;
    let increment = config.wage_increment;
    if increment > 0 {
        let plan = ledger.number(Field::Plan, firm);
        let industrial = comptime!(config.economy == Economy::Industrial);
        let trade_union = Union::at(&*ledger, firm, day);
        let premium = trade_union.claims_premium(&*ledger, firm, increment);
        let mut cash = ledger.value(Field::Cash, firm);
        let mut cut = !trade_union.organised;
        if comptime!(config.economy == Economy::Industrial) {
            cash = positive(cash, rent::obligation(&*ledger, control, firm));
            cut = cut && plan > 0 && ledger.number(Field::Slots, firm) == 0;
        }
        let cap = divide(
            divide(cash, shift_minutes(&*ledger, firm)),
            select(industrial, 1, max(plan, 1)),
        );
        let wage = if comptime!(config.economy == Economy::Industrial) {
            standing_wage(&*ledger, firm)
        } else {
            ledger.number(Field::Wage, firm)
        };
        let change = Code::<WageChange>::select(
            (!industrial && ledger.number(Field::Slots, firm) > 0) || premium,
            Code::<WageChange>::of(WageChange::Raise),
            Code::<WageChange>::select(
                cut,
                Code::<WageChange>::of(WageChange::Cut),
                Code::<WageChange>::of(WageChange::Hold),
            ),
        );
        let offered = match change.bits() {
            WageChange::CUT_WORD => max(wage, increment + wage_floor(config)) - increment,
            WageChange::RAISE_WORD => wage + increment,
            _ => wage,
        };
        let rate = min(offered, MAXIMUM_WAGE);
        offer_wage(ledger, firm, rate, cap);
    }
}
