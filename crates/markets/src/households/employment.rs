use crate::{
    households::{self, WorkerDay},
    settlement::labor::Application,
    *,
};
use bad_econ_compute::gpu::random::mix;
use bad_econ_core::groups::picked;
use bad_econ_core::table::{At, Reading, Ref, Unique};
use bad_econ_domain::{
    Economy, HiringTerm, Parting, codes::word_codes, enterprise::EnterpriseModel,
    labor::UnionStanding, legislation::SETTING_SCALE,
};
use bad_econ_world::{
    business::{ShiftBudget, agreed_wage, obligation, shift_minutes},
    crews::{Berth, Roster, SEATS, seated_workers, seats_taken, trim_crews},
    labor::Workplace,
    legislation::wage_floor,
    stock::each_good,
    tables::{Actor, ActorRow, ActorView, Actors, Crew, CrewRow, CrewView, LaterActor, Seat},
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
        StandingJob::of(
            worker.job().extract(LOW_WORD),
            worker.job_days_remaining().extract(LOW_WORD),
            site,
        )
    }

    fn of(employer: u32, days: u32, site: &ActorView) -> Self {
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

#[cube]
pub(crate) fn working_conditions(firm: &ActorView) -> u32 {
    500 + firm.equipment_condition().extract(LOW_WORD) / 2
        + firm.safety_provision().extract(LOW_WORD) / 4
}

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub(crate) struct Party {
    pub hands: u32,
    pub capacity: u32,
    pub team: u32,
}

#[cube]
impl Party {
    pub fn everyone(config: &EconomyConfig, worker: &ActorView) -> Party {
        let team = households::team(config, worker);
        Party {
            hands: team,
            capacity: worker.time().extract(LOW_WORD) / team,
            team,
        }
    }

    pub fn some(config: &EconomyConfig, worker: &ActorView, crew: &CrewView, hands: u32) -> Party {
        let team = households::team(config, worker);
        Party {
            hands,
            capacity: (worker.time().extract(LOW_WORD) + crew.away()) / team,
            team,
        }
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
    pub fn application(
        &self,
        config: &EconomyConfig,
        worker: &ActorView,
        firm: &ActorView,
        seat: u32,
    ) -> Application {
        Application {
            employer: Ref::<LaterActor>::new(firm.id().row() - config.first_firm),
            worker: worker.id(),
            seat,
            wage: self.wage,
            shifts: self.shifts,
            trip: self.trip,
        }
    }

    fn evaluate(
        &mut self,
        config: &EconomyConfig,
        worker: &ActorView,
        party: &Party,
        firm: &ActorView,
        control: &mut [u32],
    ) {
        let shift = shift_minutes(config, firm);
        let mut eligible = true;
        let mut wage = firm.wage().extract(LOW_WORD);
        if comptime!(config.bargaining.wages == WageSetting::Bargained) {
            let members = max(households::consumers(config, worker), 1);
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
        let crew = party.team;
        let slots = firm.slots().extract(LOW_WORD);
        let shifts = min(slots, party.hands);
        let day = WorkerDay {
            capacity: party.capacity,
            shift,
            commute: ceildiv(self.trip, config.commute_speed) * COMMUTE_LEGS,
        };
        let duration = day.duration();
        eligible = eligible && slots > 0 && day.capacity >= duration;
        let mut score = divide(times32(wage * shift, POLICY_SCALE), duration);
        if comptime!(config.home_production == HomeProduction::Available) {
            score = ratio(score, working_conditions(firm), 1000).record(control);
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

    pub fn seekers(
        &self,
        roster: &Roster,
        worker: &ActorView,
        parameters: &EconomyParameters,
        control: &mut [u32],
    ) -> u32 {
        #[comptime]
        match &roster.crews {
            ComptimeOption::None => select(
                self.seeks_work(worker, parameters, control),
                households::team(self.config, worker),
                0,
            ),
            ComptimeOption::Some(crews) => {
                let crew = crews.at(Ref::<Crew>::new(worker.id().row()));
                let rural = worker.land_plots().extract(LOW_WORD) > 0;
                let waits = comptime!(self.config.economy == Economy::Industrial)
                    && rural
                    && parameters.matching_round + 1 != MATCHING_ROUNDS as u32;
                select(
                    waits || worker.time().extract(LOW_WORD) == 0,
                    0,
                    self.idle(&crew, worker, control),
                )
            }
        }
    }

    pub fn party(&self, roster: &Roster, worker: &ActorView, hands: u32) -> Party {
        #[comptime]
        match &roster.crews {
            ComptimeOption::None => Party::everyone(self.config, worker),
            ComptimeOption::Some(crews) => {
                let crew = crews.at(Ref::<Crew>::new(worker.id().row()));
                Party::some(self.config, worker, &crew, hands)
            }
        }
    }

    fn idle(&self, crew: &CrewView, worker: &ActorView, control: &mut [u32]) -> u32 {
        let mut busy = 0u32;
        let mut free = 0u32;
        for seat in 0..comptime!(SEATS) {
            let berth = Berth::at(crew, seat);
            let hired = crew.hired(At::<Seat>::new(seat));
            let mut bound = 0u32;
            if berth.workers > 0 && hired < berth.workers {
                let site = self
                    .actors
                    .at(Ref::<Actor>::new(assigned_row(berth.employer)));
                let job = StandingJob::of(berth.employer, berth.days, &site);
                let kept = job
                    .outside_work(self.config, self.profiles, &site, control)
                    .is(OutsideWork::Unavailable);
                let working =
                    Code::<UnionStanding>::load(berth.standing).is(UnionStanding::Working);
                bound = select(kept || !working, berth.workers, 0);
            }
            busy += max(hired, bound);
            free += select(berth.workers == 0, 1u32, 0u32);
        }
        let team = households::team(self.config, worker);
        select(free > 0, team - min(team, busy), 0)
    }

    pub fn returns(&self, berth: &Berth, worker: &ActorView) -> bool {
        let site = self
            .actors
            .at(Ref::<Actor>::new(assigned_row(berth.employer)));
        berth.workers > 0
            && StandingJob::of(berth.employer, berth.days, &site).active
            && Code::<UnionStanding>::load(berth.standing).is(UnionStanding::Working)
            && worker.time().extract(LOW_WORD) > 0
            && site.slots().extract(LOW_WORD) > 0
    }

    pub fn offer(&self, worker: &ActorView, firm: &ActorView, control: &mut [u32]) -> LaborOffer {
        self.offer_to(worker, &Party::everyone(self.config, worker), firm, control)
    }

    pub fn offer_to(
        &self,
        worker: &ActorView,
        party: &Party,
        firm: &ActorView,
        control: &mut [u32],
    ) -> LaborOffer {
        let config = self.config;
        let profiles = self.profiles;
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
            offer.evaluate(config, worker, party, firm, control);
        }
        offer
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
fn picketed(config: &EconomyConfig, profiles: &Profiles<Reading>, firm: &ActorView) -> bool {
    match comptime!(config.labor) {
        LaborOrganization::Individual => false,
        LaborOrganization::Unions => {
            Workplace::of(firm).picketed(profiles.at(Ref::beside(firm.id())).firms())
        }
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
        HiringTerm::Day as u32,
        HiringTerm::Year as u32,
    );
    let regular_term = select(
        producer && good == good_word(Good::Coal),
        HiringTerm::Month as u32,
        HiringTerm::Fortnight as u32,
    );
    let term = select(farming::is_farm(firm, good), farm_term, regular_term);
    select(
        picketed(config, profiles, firm),
        HiringTerm::Day as u32,
        term,
    )
}

#[cube]
pub fn finish_day(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    actors: &Actors,
    roster: &Roster,
    worker: &mut ActorRow,
    control: &mut [u32],
) {
    #[comptime]
    match &roster.crews {
        ComptimeOption::None => finish_household(config, profiles, actors, worker, control),
        ComptimeOption::Some(crews) => {
            let row = Ref::<Crew>::new(worker.id().row());
            let mut crew = crews.claim(Unique::<Crew>::assume(row));
            rest_crews(config, profiles, actors, worker, &crew.view());
            let team = select(
                worker.living_members().extract(LOW_WORD) > 0,
                worker.eligible_workers().extract(LOW_WORD),
                0,
            );
            let visitors = visitors(config, profiles, actors, &crew.view(), team, control);
            renew_contracts(
                config,
                profiles,
                actors,
                &worker.view(),
                &mut crew,
                visitors,
                control,
            );
            trim_crews(&mut crew, team, worker.union_members().extract(LOW_WORD));
            report_crews(worker, &crew.view());
            let idle = team - min(team, seated_workers(&crew.view()));
            if seats_taken(&crew.view()) == comptime!(SEATS) && idle > 0 {
                worker.set_parting_workers(ticks(idle, 0));
                worker.set_code(Code::<Parting>::of(Parting::Crowded));
            }
        }
    }
}

#[cube]
fn rest_crews(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    actors: &Actors,
    worker: &mut ActorRow,
    crew: &CrewView,
) {
    let team = households::team(config, &worker.view());
    let capacity = (worker.time().extract(LOW_WORD) + crew.away()) / team;
    let home = profiles.at(Ref::beside(worker.id())).location();
    let mut left = 0u32;
    let mut hired = 0u32;
    for seat in 0..comptime!(SEATS) {
        let working = crew.hired(At::<Seat>::new(seat));
        if working > 0 {
            let site = assigned_row(Berth::at(crew, seat).employer);
            let trip = home.distance(&profiles.at(Ref::new(site)).location());
            let day = WorkerDay {
                capacity,
                shift: shift_minutes(config, &actors.at(Ref::<Actor>::new(site))),
                commute: ceildiv(trip, config.commute_speed) * COMMUTE_LEGS,
            };
            left += day.left_for(working, 0);
            hired += working;
        }
    }
    let idle = WorkerDay {
        capacity,
        shift: 0,
        commute: 0,
    };
    left += idle.left_for(0, team - min(team, hired));
    worker.set_time(ticks(left, 0));
}

#[cube]
fn earned(berth: &Berth, pay: Ticks, control: &mut [u32]) -> u32 {
    let each = ratio(pay, POLICY_SCALE, max(berth.workers, 1)).record(control);
    households::blend(
        ticks(berth.earnings, 0),
        each,
        POLICY_SCALE / REVIEW_DAYS,
        control,
    )
    .extract(LOW_WORD)
}

#[cube]
fn visitors(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    actors: &Actors,
    crew: &CrewView,
    team: u32,
    control: &mut [u32],
) -> u32 {
    let present = seated_workers(crew);
    let mut returning = 0u32;
    let mut leaving = 0u32;
    for seat in 0..comptime!(SEATS) {
        let berth = Berth::at(crew, seat);
        let idle = berth.workers - min(crew.hired(At::<Seat>::new(seat)), berth.workers);
        if idle > 0 {
            let site = actors.at(Ref::<Actor>::new(assigned_row(berth.employer)));
            let work = StandingJob::of(berth.employer, berth.days, &site)
                .outside_work(config, profiles, &site, control);
            returning += select(work.is(OutsideWork::Temporary), idle, 0);
            leaving += select(work.is(OutsideWork::NewContract), idle, 0);
        }
    }
    let surplus = min(present - min(present, team), returning + leaving);
    let lot = mix(crew.id().row() ^ mix(present ^ mix(returning)));
    picked(lot, surplus, returning, max(returning + leaving, 1))
}

#[cube]
fn renew_contracts(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    actors: &Actors,
    worker: &ActorView,
    crew: &mut CrewRow,
    visitors: u32,
    control: &mut [u32],
) {
    let mut visitors = visitors;
    for seat in 0..comptime!(SEATS) {
        let berth = Berth::at(&crew.view(), seat);
        if berth.workers > 0 && berth.employer > 0 {
            let site = actors.at(Ref::<Actor>::new(assigned_row(berth.employer)));
            let hired = crew.hired(At::<Seat>::new(seat));
            let open = site
                .code::<EnterpriseState>()
                .before(EnterpriseState::Liquidating);
            let ending = berth.days <= 1;
            let signed = select(
                ending && hired > 0,
                contract_days(config, profiles, worker, &site),
                berth.days,
            );
            let remaining = max(signed, 1) - 1;
            let visiting = min(visitors, crew.newcomers(At::<Seat>::new(seat)));
            visitors -= visiting;
            let kept = select(ending, hired, berth.workers) - visiting;
            Berth {
                employer: berth.employer,
                workers: select(open && remaining > 0, kept, 0),
                days: remaining,
                members: picked(
                    mix(worker.id().row() ^ mix(berth.employer ^ mix(berth.workers))),
                    min(kept, berth.workers),
                    berth.members,
                    berth.workers,
                ),
                standing: berth.standing,
                grievance: berth.grievance,
                earnings: earned(&berth, crew.pay(At::<Seat>::new(seat)), control),
                spent: berth.spent,
            }
            .settle(crew, seat);
        }
    }
}

#[cube]
fn report_crews(worker: &mut ActorRow, crew: &CrewView) {
    let mut main = Berth::newcomers(0, 0);
    let mut members = 0u32;
    for seat in 0..comptime!(SEATS) {
        let berth = Berth::at(crew, seat);
        members += berth.members;
        let larger = berth.employer > 0 && berth.workers > main.workers;
        main.employer = select(larger, berth.employer, main.employer);
        main.days = select(larger, berth.days, main.days);
        main.standing = select(larger, berth.standing, main.standing);
        main.workers = select(larger, berth.workers, main.workers);
    }
    worker.set_job(ticks(main.employer, 0));
    worker.set_job_days_remaining(ticks(main.days, 0));
    let able = worker.eligible_workers().extract(LOW_WORD);
    let everyone = min(worker.union_members().extract(LOW_WORD), able);
    worker.set_union_members(ticks(max(everyone, members), 0));
    worker.set_code(Code::<UnionStanding>::load(main.standing));
}

#[cube]
fn finish_household(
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
        let hired = worker.employed().extract(LOW_WORD);
        let unhired = households::team(config, &worker.view()) - hired;
        if unhired > 0 {
            worker.set_parting_workers(ticks(unhired, 0));
            worker.set_code(Code::<Parting>::of(Parting::Unhired));
        }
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
    profiles: &Profiles<Reading>,
    firm: &mut ActorRow,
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
        && !picketed(config, profiles, &firm.view())
    {
        let good = profiles.at(Ref::beside(firm.id())).kind().bits();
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

#[cube]
fn organised(config: &EconomyConfig, firm: &ActorView, day: u32) -> bool {
    let draw = mix(firm.id().row() ^ mix(day ^ UNION_DRAW)) % SETTING_SCALE;
    draw < config.statutes.setting(Statute::UnionProtection) && unionized(config, firm)
}

#[cube]
fn affords_premium(config: &EconomyConfig, firm: &ActorView, increment: u32) -> bool {
    let rise = times32(
        increment * shift_minutes(config, firm),
        max(firm.plan().extract(LOW_WORD), 1) * UNION_RESERVE_DAYS,
    );
    !lt(positive(firm.cash(), firm.operating_reserve()), rise)
}

#[cube]
pub fn adjust_wage(config: &EconomyConfig, firm: &mut ActorRow, day: u32, control: &mut [u32]) {
    let increment = config.wage_increment;
    if increment > 0 {
        let plan = firm.plan().extract(LOW_WORD);
        let industrial = comptime!(config.economy == Economy::Industrial);
        let organised = organised(config, &firm.view(), day);
        let premium = organised && affords_premium(config, &firm.view(), increment);
        let mut cash = firm.cash();
        let mut cut = !organised;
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
