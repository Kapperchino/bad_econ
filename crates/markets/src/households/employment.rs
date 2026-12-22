use crate::{
    households::{self, WorkerDay},
    settlement::labor::Application,
    *,
};
use bad_econ_compute::gpu::random::mix;
use bad_econ_core::table::Reading;
use bad_econ_core::table::Ref;
use bad_econ_domain::{
    Economy, HiringTerm, codes::word_codes, enterprise::EnterpriseModel, labor::UnionStanding,
    legislation::SETTING_SCALE,
};
use bad_econ_world::{
    business::{ShiftBudget, agreed_wage, obligation, shift_minutes},
    labor::Workplace,
    legislation::wage_floor,
    stock::each_good,
    tables::{Actor, ActorRow, ActorView, Actors, LaterActor},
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
fn job_site(actors: &Actors, worker: &ActorView) -> ActorView {
    actors.at(Ref::<Actor>::new(assigned_row(
        worker.job().extract(LOW_WORD),
    )))
}

#[cube]
impl StandingJob {
    fn load(worker: &ActorView, site: &ActorView) -> Self {
        let employer = worker.job().extract(LOW_WORD);
        let days = worker.job_days_remaining().extract(LOW_WORD);
        let status = site.code::<EnterpriseState>();
        StandingJob {
            employer,
            days,
            active: employer > 0 && days > 0 && status.before(EnterpriseState::Liquidating),
        }
    }

    fn outside_work(
        &self,
        config: &EconomyConfig,
        profiles: &Profiles<Reading>,
        site: &ActorView,
        control: &mut [u32],
    ) -> Code<OutsideWork> {
        let mut work = code_word::<OutsideWork>(OutsideWork::NewContract);
        if self.active && site.plan().extract(LOW_WORD) == 0 {
            let budget = ShiftBudget::of(config, site, control);
            let seasonal = config.home.seasonal()
                && farming::is_farm(site, profiles.at(Ref::beside(site.id())).kind().bits());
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
    pub fn new(
        config: &EconomyConfig,
        profiles: &Profiles<Reading>,
        worker: &ActorView,
        firm: &ActorView,
        control: &mut [u32],
    ) -> Self {
        let worker_at = profiles.at(Ref::beside(worker.id())).location();
        let trip = worker_at.distance(&profiles.at(Ref::beside(firm.id())).location());
        let mut offer = LaborOffer {
            eligible: false,
            wage: 0,
            shifts: 0,
            score: zero(),
            trip,
        };
        if trip <= config.search_radius {
            offer.evaluate(config, profiles, worker, firm, control);
        }
        offer
    }

    pub fn application(
        &self,
        config: &EconomyConfig,
        worker: &ActorView,
        firm: &ActorView,
    ) -> Application {
        Application {
            employer: Ref::<LaterActor>::new(firm.id().row() - config.first_firm),
            worker: worker.id(),
            wage: self.wage,
            shifts: self.shifts,
            trip: self.trip,
        }
    }

    fn evaluate(
        &mut self,
        config: &EconomyConfig,
        profiles: &Profiles<Reading>,
        worker: &ActorView,
        firm: &ActorView,
        control: &mut [u32],
    ) {
        let shift = shift_minutes(config, firm);
        let mut eligible = true;
        let mut wage = firm.wage().extract(LOW_WORD);
        if comptime!(config.bargaining.wages == WageSetting::Bargained) {
            let members = payroll_members(profiles, config, worker.id());
            let negotiation = negotiate(
                NegotiationRequest {
                    prior_gross: divide(worker.gross_income(), members),
                    household_cash: divide(worker.cash(), members),
                    funded_per_packet: divide(firm.cash(), max(firm.slots().extract(LOW_WORD), 1)),
                    candidate_wage: wage,
                    payable_minutes: shift,
                },
                config,
                control,
            );
            eligible = eligible && negotiation.status.is(NegotiationStatus::Agreed);
            wage = negotiation.wage.extract(LOW_WORD);
        }
        let crew = households::team(config, worker);
        let slots = firm.slots().extract(LOW_WORD);
        let shifts = min(slots, crew);
        let time = worker.time().extract(LOW_WORD);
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
                + firm.equipment_condition().extract(LOW_WORD) / 2
                + firm.safety_provision().extract(LOW_WORD) / 4;
            score = ratio(score, conditions, 1000).record(control);
            let need = worker.food_need().extract(LOW_WORD);
            let bread = worker
                .inventory(each_good(good_word(Good::Bread)))
                .extract(LOW_WORD);
            let missing = max(need, bread) - bread;
            let flour =
                food::HomeKitchen::of(config, worker).flour_for_bread(control, ticks(missing, 0));
            let minutes = times(flour, config.home.baking_minutes).record(control);
            let remaining =
                day.left_for(shifts, crew - shifts) + worker.home_time().extract(LOW_WORD);
            let self_provision = food::HomeKitchen::available(config, worker)
                && missing > 0
                && !lt(worker.inventory(each_good(good_word(Good::Flour))), flour);
            let paid = times32(wage, shift * shifts);
            let food_cost = times32(missing, worker.food_price().extract(LOW_WORD));
            eligible = eligible
                && !(self_provision && lt(ticks(remaining, 0), minutes) && lt(paid, food_cost));
        }
        let incumbent = worker.job().extract(LOW_WORD) == firm.id().row() + 1;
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

#[derive(CubeType)]
pub(crate) struct Seeker<'a> {
    pub config: &'a EconomyConfig,
    pub profiles: &'a Profiles<Reading>,
    pub actors: &'a Actors,
}

#[cube]
impl<'a> Seeker<'a> {
    pub fn new(
        config: &'a EconomyConfig,
        profiles: &'a Profiles<Reading>,
        actors: &'a Actors,
    ) -> Self {
        Seeker::<'a> {
            config,
            profiles,
            actors,
        }
    }

    pub fn seeks_work(
        &self,
        worker: &ActorView,
        parameters: &EconomyParameters,
        control: &mut [u32],
    ) -> bool {
        let config = self.config;
        let rural = worker.land_plots().extract(LOW_WORD) > 0;
        let industrial = comptime!(config.economy == Economy::Industrial);
        let mut seeking = false;
        if available_worker(config, self.profiles, worker)
            && (!industrial || !rural || parameters.matching_round + 1 == MATCHING_ROUNDS as u32)
        {
            let site = job_site(self.actors, worker);
            seeking = StandingJob::load(worker, &site)
                .outside_work(config, self.profiles, &site, control)
                .is_not(OutsideWork::Unavailable);
        }
        seeking
    }

    pub fn standing_employer(&self, worker: &ActorView) -> u32 {
        let site = job_site(self.actors, worker);
        let job = StandingJob::load(worker, &site);
        let open = available_worker(self.config, self.profiles, worker)
            && job.active
            && site.slots().extract(LOW_WORD) > 0;
        select(open, job.employer, 0)
    }

    pub fn offer(&self, worker: &ActorView, firm: &ActorView, control: &mut [u32]) -> LaborOffer {
        LaborOffer::new(self.config, self.profiles, worker, firm, control)
    }
}

#[cube]
fn available_worker(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    worker: &ActorView,
) -> bool {
    profiles.at(Ref::beside(worker.id())).kind().is_household()
        && worker.employed().extract(LOW_WORD) == 0
        && worker.time().extract(LOW_WORD) > 0
        && !blacklisted(config, worker)
}

#[cube]
fn blacklisted(config: &EconomyConfig, worker: &ActorView) -> bool {
    match comptime!(config.labor) {
        LaborOrganization::Individual => false,
        LaborOrganization::Unions => worker
            .code::<UnionStanding>()
            .is(UnionStanding::Blacklisted),
    }
}

#[cube]
fn union_wage(config: &EconomyConfig, firm: &ActorView) -> u32 {
    match comptime!(config.labor) {
        LaborOrganization::Individual => 0,
        LaborOrganization::Unions => agreed_wage(firm),
    }
}

#[cube]
fn unionized(config: &EconomyConfig, firm: &ActorView) -> bool {
    match comptime!(config.labor) {
        LaborOrganization::Individual => true,
        LaborOrganization::Unions => firm.union_members().extract(LOW_WORD) > 0,
    }
}

#[cube]
fn struck(config: &EconomyConfig, firm: &ActorView) -> bool {
    match comptime!(config.labor) {
        LaborOrganization::Individual => false,
        LaborOrganization::Unions => Workplace::of(firm).struck(),
    }
}

#[cube]
fn rest_workers(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    worker: &mut ActorRow,
    employer: u32,
) {
    let crew = households::team(config, &worker.view());
    let hired = worker.employed().extract(LOW_WORD);
    let worker_at = profiles.at(Ref::beside(worker.id())).location();
    let workplace_at = profiles.at(Ref::new(max(employer, 1) - 1)).location();
    let trip = worker_at.distance(&workplace_at);
    let shift = worker.hours().extract(LOW_WORD) / max(hired, 1);
    let commute = ceildiv(trip, config.commute_speed) * COMMUTE_LEGS;
    let day = WorkerDay {
        capacity: (worker.time().extract(LOW_WORD) + hired * (shift + commute)) / crew,
        shift,
        commute,
    };
    let left = day.left_for(hired, crew - hired);
    worker.set_time(ticks(left, 0));
}

#[cube]
fn contract_days(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    worker: &ActorView,
    firm: &ActorView,
) -> u32 {
    let good = profiles.at(Ref::beside(firm.id())).kind().bits();
    let producer = firm.code::<EnterpriseModel>().is(EnterpriseModel::Producer);
    let farm_term = select(
        worker.land_plots().extract(LOW_WORD) > 0,
        term_days(HiringTerm::Day),
        term_days(HiringTerm::Year),
    );
    let regular_term = select(
        producer && good == good_word(Good::Coal),
        term_days(HiringTerm::Month),
        term_days(HiringTerm::Fortnight),
    );
    let term = select(farming::is_farm(firm, good), farm_term, regular_term);
    select(struck(config, firm), term_days(HiringTerm::Day), term)
}

#[cube]
pub fn finish_day(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    actors: &Actors,
    worker: &mut ActorRow,
    control: &mut [u32],
) {
    let employer = worker.employer().extract(LOW_WORD);
    rest_workers(config, profiles, worker, employer);
    let site = job_site(actors, &worker.view());
    let job = StandingJob::load(&worker.view(), &site);
    let living = worker.living_members().extract(LOW_WORD) > 0;
    let continuing = job.active
        && (employer == 0
            || employer == job.employer
            || job
                .outside_work(config, profiles, &site, control)
                .is(OutsideWork::Temporary));
    let mut days = select(continuing, job.days, 0);
    if employer > 0 && !continuing {
        let firm = actors.at(Ref::<Actor>::new(employer - 1));
        days = contract_days(config, profiles, &worker.view(), &firm);
    }
    let remaining = select(living, max(days, 1) - 1, 0);
    let renewal = living && continuing;
    let current = select(continuing, job.employer, employer);
    worker.set_job(ticks(select(remaining > 0 || renewal, current, 0), 0));
    worker.set_job_days_remaining(ticks(remaining, 0));
}

#[cube]
pub(crate) fn payroll_members(
    profiles: &Profiles<Reading>,
    config: &EconomyConfig,
    actor: Ref<Actor>,
) -> u32 {
    match comptime!(config.household_members) {
        HouseholdMembers::Multiple => max(profiles.at(Ref::beside(actor)).capacity(), 1),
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
fn spendable_cash(firm: &ActorView, control: &mut [u32]) -> Ticks {
    positive(firm.cash(), obligation(firm, control))
}

#[cube]
fn standing_wage(firm: &ActorView) -> u32 {
    max(
        firm.uncapped_wage().extract(LOW_WORD),
        firm.wage().extract(LOW_WORD),
    )
}

#[cube]
fn offer_wage(config: &EconomyConfig, firm: &mut ActorRow, proposed: u32, cap: Ticks) {
    let rate = max(proposed, union_wage(config, &firm.view()));
    let offered = max(
        minimum(ticks(rate, 0), cap).extract(LOW_WORD),
        wage_floor(config),
    );
    if comptime!(config.economy == Economy::Industrial) {
        firm.set_uncapped_wage(ticks(select(offered < rate, rate, 0), 0));
    }
    firm.set_wage(ticks(offered, 0));
}

#[cube]
pub fn post_wage(config: &EconomyConfig, firm: &mut ActorRow, control: &mut [u32]) {
    let minutes = shift_minutes(config, &firm.view());
    if comptime!(config.economy == Economy::Industrial) && config.wage_increment > 0 && minutes > 0
    {
        let cash = spendable_cash(&firm.view(), control);
        let rate = standing_wage(&firm.view());
        offer_wage(config, firm, rate, divide(cash, minutes));
    }
}

#[derive(CubeType)]
pub struct PlannedCrew {
    plan: u32,
    vacancies: u32,
}

#[cube]
impl PlannedCrew {
    pub fn of(firm: &ActorView) -> Self {
        PlannedCrew {
            plan: firm.plan().extract(LOW_WORD),
            vacancies: firm.slots().extract(LOW_WORD),
        }
    }
}

#[cube]
pub fn bid_for_vacancies(
    config: &EconomyConfig,
    firm: &mut ActorRow,
    good: u32,
    day: u32,
    previous: &PlannedCrew,
    control: &mut [u32],
) {
    let plan = firm.plan().extract(LOW_WORD);
    let increment = config.wage_increment;
    if comptime!(config.economy == Economy::Industrial)
        && increment > 0
        && previous.vacancies > 0
        && plan > previous.plan - previous.vacancies
        && !struck(config, &firm.view())
    {
        let minutes = shift_minutes(config, &firm.view());
        let wage = min(standing_wage(&firm.view()) + increment, MAXIMUM_WAGE);
        let cash = spendable_cash(&firm.view(), control);
        let budget = ShiftBudget::paying(config, &firm.view(), cash, wage);
        let date = farming::CropCalendar::new(config).on(day);
        let funded = date.funded_shifts(config, &firm.view(), good, &budget, control);
        let rise = times32(increment * minutes, plan);
        let spare = positive(firm.cash(), firm.operating_reserve());
        if !lt(spare, rise) && !lt(funded, ticks(plan, 0)) {
            firm.set_uncapped_wage(zero());
            firm.set_wage(ticks(wage, 0));
        }
    }
}

#[derive(CubeType)]
struct Union {
    organised: bool,
}

#[cube]
impl Union {
    fn at(config: &EconomyConfig, firm: &ActorView, day: u32) -> Self {
        let draw = mix(firm.id().row() ^ mix(day ^ UNION_DRAW)) % SETTING_SCALE;
        let protected = draw < config.statutes.setting(Statute::UnionProtection);
        Union {
            organised: protected && unionized(config, firm),
        }
    }

    fn claims_premium(&self, config: &EconomyConfig, firm: &ActorView, increment: u32) -> bool {
        let rise = times32(
            increment * shift_minutes(config, firm),
            max(firm.plan().extract(LOW_WORD), 1) * UNION_RESERVE_DAYS,
        );
        let spare = positive(firm.cash(), firm.operating_reserve());
        self.organised && !lt(spare, rise)
    }
}

#[cube]
pub fn adjust_wage(config: &EconomyConfig, firm: &mut ActorRow, day: u32, control: &mut [u32]) {
    let increment = config.wage_increment;
    if increment > 0 {
        let plan = firm.plan().extract(LOW_WORD);
        let industrial = comptime!(config.economy == Economy::Industrial);
        let trade_union = Union::at(config, &firm.view(), day);
        let premium = trade_union.claims_premium(config, &firm.view(), increment);
        let mut cash = firm.cash();
        let mut cut = !trade_union.organised;
        if comptime!(config.economy == Economy::Industrial) {
            cash = positive(cash, obligation(&firm.view(), control));
            cut = cut && plan > 0 && firm.slots().extract(LOW_WORD) == 0;
        }
        let cap = divide(
            divide(cash, shift_minutes(config, &firm.view())),
            select(industrial, 1, max(plan, 1)),
        );
        let wage = if comptime!(config.economy == Economy::Industrial) {
            standing_wage(&firm.view())
        } else {
            firm.wage().extract(LOW_WORD)
        };
        let change = Code::<WageChange>::select(
            (!industrial && firm.slots().extract(LOW_WORD) > 0) || premium,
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
        offer_wage(config, firm, rate, cap);
    }
}
