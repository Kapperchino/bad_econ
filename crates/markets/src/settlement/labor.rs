use super::evidence::{
    Decisions, Rotation, Turnout, Turnouts, Verdict, Verdicts, count_orders, decisions,
};
use crate::{
    employment::{Party, Seeker},
    market::hiring::{self, Jobseekers},
    *,
};
use anyhow::Result;
use bad_econ_compute::{
    gpu::random::mix,
    storage::flags::{FaultFlags, KernelFaults},
};
use bad_econ_core::{
    list::{List, Listed, Listing, Packed},
    proof::reserve_shifts,
    proven, record,
    settlement::{Closed, Open, Ordered, order},
    system,
    system::RowId,
    table::{At, Ref, Unique},
    world::World as CoreWorld,
};
use bad_econ_world::posting::reserve_wages;
use bad_econ_world::{
    business::shift_minutes,
    crews::{Berth, Jobless, SEATS, Staffing},
    host::Control,
    labor::Workplace,
    subsystem::Trace,
    tables::{Actor, ActorRow, ActorView, Actors, Crew, CrewRow, Crews, LaterActor, Seat},
    world::World,
};

#[derive(Clone, Copy)]
pub enum Recruitment<'a> {
    Retained,
    Open(&'a Jobseekers),
}

impl<'a> Recruitment<'a> {
    fn stage(self, world: &'a World) -> &'a CoreWorld {
        match self {
            Self::Retained => world,
            Self::Open(seekers) => seekers.stage(),
        }
    }
}

#[record]
pub struct Application {
    employer: Ref<LaterActor>,
    worker: Ref<Actor>,
    seat: u32,
    wage: u32,
    shifts: u32,
    trip: u32,
}

#[cube]
impl Application {
    fn applicant(&self) -> Unique<Actor> {
        Unique::<Actor>::assume(self.worker)
    }

    fn crew(&self) -> Unique<Crew> {
        Unique::<Crew>::assume(Ref::<Crew>::new(self.worker.row()))
    }
}

pub struct Applications;

impl List for Applications {
    type Row = Application;
}

enum Hired {}
enum CrewsHired {}

pub fn hire(
    world: &World,
    recruitment: Recruitment<'_>,
    parameters: EconomyParameters,
    trace: Trace,
) -> Result<Decisions> {
    let stage = recruitment.stage(world);
    let day = stage.play().tune(parameters).tune(Rotation {
        start: parameters.settlement_rotation,
    });
    let staffing = Staffing::of(world);
    match (recruitment, staffing) {
        (Recruitment::Retained, Staffing::Households) => {
            day.run(return_to_work);
        }
        (Recruitment::Retained, Staffing::Crews) => {
            day.run(return_crews);
        }
        (Recruitment::Open(_), _) => hiring::offer_jobs(world, &day)?,
    }
    match (day.list::<Applications>().capacity, staffing) {
        (0, _) => {}
        (_, Staffing::Households) => {
            order::<Applications, application::employer>()
                .then(hire_in_turn())
                .then(start_work())
                .run(&day);
            day.run(count_orders);
        }
        (_, Staffing::Crews) => {
            order::<Applications, application::employer>()
                .then(hire_crews_in_turn())
                .then(start_crews())
                .run(&day);
            day.run(count_orders);
        }
    }
    match staffing {
        Staffing::Households => decisions(world, &day, trace, confirm_hires),
        Staffing::Crews => decisions(world, &day, trace, confirm_crews),
    }
}

#[system(over = Actor)]
fn return_to_work(
    worker: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    mut control: Control,
    mut applications: Listing<Applications>,
) {
    let seeker = Seeker::new(&config, &profiles, &actors);
    let view = worker.view();
    let employer = seeker.standing_employer(&view);
    if employer > 0 {
        let firm = actors.at(Ref::<Actor>::new(employer - 1));
        let offer = seeker.offer(&view, &firm, &mut control.words);
        if offer.eligible {
            applications.list(offer.application(&config, &view, &firm, 0));
        }
    }
}

#[system(over = Crew, per = Seat)]
#[partitioned(crew, seat)]
fn return_crews(
    mut crew: CrewRow,
    seat: At<Seat>,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    mut control: Control,
    mut applications: Listing<Applications>,
) {
    let berth = Berth::at(&crew.view(), seat.index());
    if berth.workers > 0 {
        let seeker = Seeker::new(&config, &profiles, &actors);
        let worker = actors.at(Ref::<Actor>::new(crew.id().row()));
        if seeker.returns(&berth, &worker) {
            let firm = actors.at(Ref::<Actor>::new(assigned_row(berth.employer)));
            let party = Party::some(&config, &worker, &crew.view(), berth.workers);
            let offer = seeker.offer_to(&worker, &party, &firm, &mut control.words);
            if offer.eligible {
                crew.set_wage(seat, offer.wage);
                applications.list(offer.application(&config, &worker, &firm, seat.index()));
            }
        }
    }
}

#[derive(CubeType)]
struct Vacancies {
    minutes: u32,
    cash: Ticks,
    slots: Ticks,
    batch_work: Ticks,
}

#[cube]
impl Vacancies {
    fn open(config: &EconomyConfig, firm: &ActorView) -> Vacancies {
        Vacancies {
            minutes: shift_minutes(config, firm),
            cash: firm.cash(),
            slots: firm.slots(),
            batch_work: firm.batch_work(),
        }
    }

    fn grant(&mut self, application: &Application, control: &mut [u32]) -> u32 {
        let hire = reserve_shifts(
            self.cash,
            self.slots,
            application.shifts,
            self.minutes,
            application.wage,
        );
        self.cash = hire.cash_left;
        self.slots = hire.slots_left;
        self.batch_work = plus(self.batch_work, hire.work).record(control);
        hire.count
    }

    fn close(&self, firm: &mut ActorRow) {
        let reserved = minus(firm.cash(), self.cash);
        reserve_wages(&mut firm.employer_account(), reserved);
        firm.set_slots(self.slots);
        firm.set_batch_work(self.batch_work);
    }
}

#[system(over = LaterActor)]
#[transition(Ordered<Open, Applications, application::employer> -> Hired)]
fn hire_in_turn(
    id: RowId,
    mut firm: ActorRow,
    config: EconomyConfig,
    actors: Actors,
    mut control: Control,
    rotation: Rotation,
    applications: Packed<Applications>,
    mut turnouts: Listing<Turnouts>,
) {
    let applicants =
        applications.queue::<application::employer, application::worker>(id.row, rotation.start);
    if applicants.length() > 0 {
        let mut vacancies = Vacancies::open(&config, &firm.view());
        for turn in 0..applicants.length() {
            let application = applications.at(applicants.place(turn));
            let shifts = vacancies.grant(&application, &mut control.words);
            if shifts > 0 {
                actors
                    .claim(application.applicant())
                    .set_employed(ticks(shifts, 0));
            }
        }
        vacancies.close(&mut firm);
        turnouts.list(Turnout {
            orders: applicants.length(),
        });
    }
}

#[system(over = LaterActor)]
#[transition(Ordered<Open, Applications, application::employer> -> CrewsHired)]
fn hire_crews_in_turn(
    id: RowId,
    mut firm: ActorRow,
    config: EconomyConfig,
    crews: Crews,
    mut control: Control,
    rotation: Rotation,
    applications: Packed<Applications>,
    mut turnouts: Listing<Turnouts>,
) {
    let applicants =
        applications.queue::<application::employer, application::worker>(id.row, rotation.start);
    if applicants.length() > 0 {
        let mut vacancies = Vacancies::open(&config, &firm.view());
        for turn in 0..applicants.length() {
            let application = applications.at(applicants.place(turn));
            let shifts = vacancies.grant(&application, &mut control.words);
            crews
                .claim(application.crew())
                .set_fresh(At::<Seat>::new(application.seat), shifts);
        }
        vacancies.close(&mut firm);
        turnouts.list(Turnout {
            orders: applicants.length(),
        });
    }
}

#[derive(CubeType)]
struct Shift {
    paid: Ticks,
    away: Ticks,
    remaining: Ticks,
}

#[proven(
    budget == result.remaining + result.away,
    result.away == result.paid + journey,
    result.paid <= work,
    journey <= commute,
    result.away <= budget
)]
fn shift(budget: Ticks, work: Ticks, commute: Ticks) -> Shift {
    let paid = minimum(work, budget);
    let free = minus(budget, paid);
    let journey = minimum(commute, free);
    let remaining = minus(free, journey);
    let away = plus(paid, journey);
    Shift {
        paid,
        away,
        remaining,
    }
}

#[system(over = Crew)]
#[transition(CrewsHired -> Closed)]
fn start_crews(
    mut crew: CrewRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    mut control: Control,
) {
    let mut started = 0u32;
    let mut worked = zero();
    let mut travel = zero();
    let mut earned = zero();
    let mut largest = 0u32;
    let mut employer = 0u32;
    let mut railway = 0u32;
    let mut crossing = 0u32;
    let account = actors.at(Ref::<Actor>::new(crew.id().row()));
    let mut jobless = Jobless::of(&account, &crew.view(), households::team(&config, &account));
    for seat in 0..comptime!(SEATS) {
        let at = At::<Seat>::new(seat);
        let fresh = crew.fresh(at);
        if fresh > 0 {
            let berth = Berth::at(&crew.view(), seat);
            let firm = assigned_row(berth.employer);
            let home = profiles.at(Ref::new(crew.id().row())).location();
            let trip = home.distance(&profiles.at(Ref::new(firm)).location());
            let commute = ceildiv(trip, config.commute_speed) * COMMUTE_LEGS;
            let work = times32(
                shift_minutes(&config, &actors.at(Ref::<Actor>::new(firm))),
                fresh,
            );
            let wages = times(work, crew.wage(at)).record(&mut control.words);
            let hired = crew.hired(at) + fresh;
            let newcomers = max(berth.workers, hired) - berth.workers;
            let income = account.income_forecast().extract(LOW_WORD);
            let lot = mix(crew.id().row() ^ mix(berth.employer ^ mix(income)));
            let members = jobless.hire(newcomers, lot);
            berth
                .joined_by(&jobless, newcomers, members)
                .settle(&mut crew, seat);
            crew.set_hired(at, hired);
            crew.set_newcomers(at, crew.newcomers(at) + newcomers);
            crew.set_pay(at, plus(crew.pay(at), wages).record(&mut control.words));
            crew.set_fresh(at, 0u32);
            let site = actors.at(Ref::<Actor>::new(firm));
            let rails = profiles.at(Ref::new(firm)).kind().produces(Good::Railway);
            let crossed = berth.days == 0 && Workplace::of(&site).struck();
            railway += select(rails, fresh, 0);
            crossing += select(crossed, fresh, 0);
            started += fresh;
            worked = plus(worked, work).record(&mut control.words);
            travel = plus(travel, times32(commute, fresh)).record(&mut control.words);
            earned = plus(earned, wages).record(&mut control.words);
            employer = select(fresh > largest, berth.employer, employer);
            largest = max(largest, fresh);
        }
    }
    if started > 0 {
        let mut worker = actors.claim(Unique::<Actor>::beside::<Crew>(crew.own()));
        let job = shift(worker.time(), worked, travel);
        if !equal(job.paid, worked) {
            KernelFaults::new(comptime!(FaultFlags::UNSETTLED_COMMITMENTS))
                .record(&mut control.words);
        }
        worker.set_time(job.remaining);
        worker.set_employer(ticks(employer, 0));
        worker.add_employed(ticks(started, 0));
        worker.add_due(earned);
        worker.add_hours(job.paid);
        crew.set_away(crew.away() + job.away.extract(LOW_WORD));
        crew.set_railway(crew.railway() + railway);
        crew.set_crossing(crew.crossing() + crossing);
    }
}

#[system(over = Crew, per = Seat)]
fn confirm_crews(crew: CrewRow, seat: At<Seat>, mut verdicts: Listing<Verdicts>) {
    if Berth::at(&crew.view(), seat.index()).workers > 0 {
        verdicts.list(Verdict {
            worker: Ref::<Actor>::new(crew.id().row()),
            accepted: u32::cast_from(crew.hired(seat) > 0),
        });
    }
}

#[system(over = Listed<Applications>)]
#[transition(Hired -> Closed)]
fn start_work(
    id: RowId,
    config: EconomyConfig,
    actors: Actors,
    applications: Listed<Applications>,
    mut control: Control,
) {
    if applications.holds(id.row) {
        let application = applications.at(id.row);
        let mut worker = actors.claim(application.applicant());
        let shifts = worker.employed().extract(LOW_WORD);
        if shifts > 0 {
            let firm = config.first_firm + application.employer.row();
            let work = times32(
                shift_minutes(&config, &actors.at(Ref::<Actor>::new(firm))),
                shifts,
            );
            let commute = ceildiv(application.trip, config.commute_speed) * COMMUTE_LEGS;
            let travel = times32(commute, shifts);
            let job = shift(worker.time(), work, travel);
            if !equal(job.paid, work) || !equal(minus(job.away, job.paid), travel) {
                KernelFaults::new(comptime!(FaultFlags::UNSETTLED_COMMITMENTS))
                    .record(&mut control.words);
            }
            worker.set_time(job.remaining);
            worker.add_employer(ticks(firm + 1, 0));
            worker.add_due(times(job.paid, application.wage).record(&mut control.words));
            worker.add_hours(job.paid);
        }
    }
}

#[system(over = Listed<Applications>)]
fn confirm_hires(
    id: RowId,
    actors: Actors,
    applications: Listed<Applications>,
    mut verdicts: Listing<Verdicts>,
) {
    if applications.holds(id.row) {
        let worker = applications.at(id.row).worker;
        let shifts = actors.at(worker).employed().extract(LOW_WORD);
        verdicts.list(Verdict {
            worker,
            accepted: u32::cast_from(shifts > 0),
        });
    }
}
