use super::evidence::{
    Decisions, Rotation, Turnout, Turnouts, Verdict, Verdicts, count_orders, decisions,
};
use crate::{
    employment::{Party, Seeker},
    market::hiring::{self, Jobseekers},
    *,
};
use anyhow::Result;
use bad_econ_core::{
    list::{List, Listed, Listing, Packed},
    record, system,
    system::RowId,
    table::{At, Ref, Unique},
    world::World as CoreWorld,
};
use bad_econ_world::{
    business::shift_minutes,
    crews::{Berth, SEATS, Staffing, part_of, seated_workers, union_members},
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
        (0, _) => &day,
        (_, Staffing::Households) => day
            .line_up::<Applications, application::employer>()
            .run(hire_in_turn)
            .run(start_work)
            .run(count_orders),
        (_, Staffing::Crews) => day
            .line_up::<Applications, application::employer>()
            .run(hire_crews_in_turn)
            .run(start_crews)
            .run(count_orders),
    };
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
    escrow: Ticks,
    slots: Ticks,
    batch_work: Ticks,
}

#[cube]
impl Vacancies {
    fn open(config: &EconomyConfig, firm: &ActorView) -> Vacancies {
        Vacancies {
            minutes: shift_minutes(config, firm),
            cash: firm.cash(),
            escrow: firm.escrow(),
            slots: firm.slots(),
            batch_work: firm.batch_work(),
        }
    }

    fn grant(&mut self, application: &Application, control: &mut [u32]) -> u32 {
        let shifts = affordable(
            self.cash,
            times32(application.wage, self.minutes),
            minimum(ticks(application.shifts, 0), self.slots).extract(LOW_WORD),
        );
        if shifts > 0 {
            let wage = times32(application.wage, self.minutes * shifts);
            self.cash = minus(self.cash, wage);
            self.escrow = plus(self.escrow, wage).record(control);
            self.slots = minus(self.slots, ticks(shifts, 0));
            self.batch_work = plus(self.batch_work, times32(self.minutes, shifts)).record(control);
        }
        shifts
    }

    fn close(&self, firm: &mut ActorRow) {
        firm.set_cash(self.cash);
        firm.set_escrow(self.escrow);
        firm.set_slots(self.slots);
        firm.set_batch_work(self.batch_work);
    }
}

#[cube]
fn fits(balance: Ticks, price: Ticks, shifts: u32) -> bool {
    let cost = times(price, shifts);
    cost.faults.is_empty() && !lt(balance, cost.value)
}

#[cube]
fn affordable(balance: Ticks, price: Ticks, limit: u32) -> u32 {
    let mut low = select(fits(balance, price, limit), limit, 0);
    let mut high = limit;
    while low < high {
        let middle = low + ceildiv(high - low, 2);
        let paid = fits(balance, price, middle);
        low = select(paid, middle, low);
        high = select(paid, high, middle - 1);
    }
    low
}

#[system(over = LaterActor)]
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

#[system(over = Crew)]
fn start_crews(
    mut crew: CrewRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
) {
    let mut started = 0u32;
    let mut worked = 0u32;
    let mut away = 0u32;
    let mut earned = zero();
    let mut largest = 0u32;
    let mut employer = 0u32;
    let mut railway = 0u32;
    let mut crossing = 0u32;
    let account = actors.at(Ref::<Actor>::new(crew.id().row()));
    let seated = seated_workers(&crew.view());
    let team = households::team(&config, &account);
    let mut jobless = team - min(team, seated);
    let everyone = account.union_members().extract(LOW_WORD);
    let mut unattached = everyone - min(everyone, union_members(&crew.view()));
    for seat in 0..comptime!(SEATS) {
        let at = At::<Seat>::new(seat);
        let fresh = crew.fresh(at);
        if fresh > 0 {
            let berth = Berth::at(&crew.view(), seat);
            let firm = assigned_row(berth.employer);
            let home = profiles.at(Ref::new(crew.id().row())).location();
            let trip = home.distance(&profiles.at(Ref::new(firm)).location());
            let commute = ceildiv(trip, config.commute_speed) * COMMUTE_LEGS;
            let work = shift_minutes(&config, &actors.at(Ref::<Actor>::new(firm))) * fresh;
            let wages = times32(crew.wage(at), work);
            let hired = crew.hired(at) + fresh;
            let newcomers = max(berth.workers, hired) - berth.workers;
            let joined = part_of(unattached, newcomers, jobless);
            unattached -= joined;
            jobless -= min(jobless, newcomers);
            crew.set_hired(at, hired);
            crew.set_workers(at, berth.workers + newcomers);
            crew.set_members(at, min(berth.members + joined, berth.workers + newcomers));
            if berth.workers == 0 {
                crew.set_grievance(at, account.grievance().extract(LOW_WORD));
            }
            crew.set_pay(at, plus(crew.pay(at), wages).value);
            crew.set_fresh(at, 0u32);
            let site = actors.at(Ref::<Actor>::new(firm));
            let rails = profiles.at(Ref::new(firm)).kind().produces(Good::Railway);
            let crossed = berth.days == 0 && Workplace::of(&site).struck();
            railway += select(rails, fresh, 0);
            crossing += select(crossed, fresh, 0);
            started += fresh;
            worked += work;
            away += work + commute * fresh;
            earned = plus(earned, wages).value;
            employer = select(fresh > largest, berth.employer, employer);
            largest = max(largest, fresh);
        }
    }
    if started > 0 {
        let row = Ref::<Actor>::new(crew.id().row());
        let mut worker = actors.claim(Unique::<Actor>::assume(row));
        let spent = minimum(worker.time(), ticks(away, 0));
        worker.set_time(minus(worker.time(), spent));
        worker.set_employer(ticks(employer, 0));
        worker.add_employed(ticks(started, 0));
        worker.add_due(earned);
        worker.add_hours(ticks(worked, 0));
        crew.set_away(crew.away() + spent.extract(LOW_WORD));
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
fn start_work(
    id: RowId,
    config: EconomyConfig,
    actors: Actors,
    applications: Listed<Applications>,
) {
    if applications.holds(id.row) {
        let application = applications.at(id.row);
        let mut worker = actors.claim(application.applicant());
        let shifts = worker.employed().extract(LOW_WORD);
        if shifts > 0 {
            let firm = config.first_firm + application.employer.row();
            let work = shift_minutes(&config, &actors.at(Ref::<Actor>::new(firm))) * shifts;
            let commute = ceildiv(application.trip, config.commute_speed) * COMMUTE_LEGS;
            let time = worker.time();
            worker.set_time(minus(time, ticks(work + commute * shifts, 0)));
            worker.add_employer(ticks(firm + 1, 0));
            worker.add_due(times32(application.wage, work));
            worker.add_hours(ticks(work, 0));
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
