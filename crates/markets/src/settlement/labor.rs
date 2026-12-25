use super::evidence::{
    Decisions, Rotation, Turnout, Turnouts, Verdict, Verdicts, count_orders, decisions,
};
use crate::{
    employment::Seeker,
    market::hiring::{self, Jobseekers},
    *,
};
use anyhow::Result;
use bad_econ_core::{
    list::{List, Listed, Listing, Packed},
    record, system,
    system::RowId,
    table::{Ref, Unique},
    world::World as CoreWorld,
};
use bad_econ_world::{
    business::shift_minutes,
    host::Control,
    subsystem::Trace,
    tables::{Actor, ActorRow, ActorView, Actors, LaterActor},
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
    wage: u32,
    shifts: u32,
    trip: u32,
}

#[cube]
impl Application {
    fn applicant(&self) -> Unique<Actor> {
        Unique::<Actor>::assume(self.worker)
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
    match recruitment {
        Recruitment::Retained => {
            day.run(return_to_work);
        }
        Recruitment::Open(_) => hiring::offer_jobs(world, &day)?,
    }
    match day.list::<Applications>().capacity {
        0 => &day,
        _ => day
            .line_up::<Applications, application::employer>()
            .run(hire_in_turn)
            .run(start_work)
            .run(count_orders),
    };
    decisions(world, &day, trace, confirm_hires)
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
            applications.list(offer.application(&config, &view, &firm));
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

    fn consider(&mut self, actors: &Actors, application: &Application, control: &mut [u32]) {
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
            actors
                .claim(application.applicant())
                .set_employed(ticks(shifts, 0));
        }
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
            vacancies.consider(&actors, &application, &mut control.words);
        }
        vacancies.close(&mut firm);
        turnouts.list(Turnout {
            orders: applicants.length(),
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
