use super::evidence::{
    Decisions, Rotation, Turnout, Turnouts, Verdict, Verdicts, count_orders, decisions,
};
use crate::{employment::LaborOffer, market::hiring, *};
use anyhow::Result;
use bad_econ_core::{
    list::{List, Listed, Listing, Packed},
    record, system,
    system::RowId,
    table::Ref,
};
use bad_econ_world::{
    host::{Books, Control, EconomyHost},
    subsystem::Trace,
    tables::{Actor, LaterActor},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Recruitment {
    Retained,
    Open,
}

#[record]
pub struct Application {
    employer: Ref<LaterActor>,
    worker: Ref<Actor>,
    wage: u32,
    shifts: u32,
    trip: u32,
}

pub struct Applications;

impl List for Applications {
    type Row = Application;
}

pub fn hire(
    host: &EconomyHost<'_>,
    recruitment: Recruitment,
    parameters: EconomyParameters,
    trace: Trace,
) -> Result<Decisions> {
    let day = host
        .play()
        .supply::<EconomyParameters>(move || parameters.launch())
        .tune(Rotation {
            start: parameters.settlement_rotation,
        });
    match recruitment {
        Recruitment::Retained => {
            day.run(return_to_work);
        }
        Recruitment::Open => hiring::offer_jobs(host, &day)?,
    }
    match day.list::<Applications>().capacity {
        0 => &day,
        _ => day
            .line_up::<Applications, application::employer>()
            .run(hire_in_turn)
            .run(start_work)
            .run(count_orders),
    };
    decisions(host, &day, trace, confirm_hires)
}

#[system(over = Actor)]
fn return_to_work(
    id: RowId,
    books: Books,
    mut control: Control,
    mut applications: Listing<Applications>,
) {
    let worker = id.row;
    let economy = EconomyView::of(&books);
    let employer = employment::standing_employer(&economy, worker);
    if employer > 0 {
        let offer = LaborOffer::new(&economy, &mut control.words, worker, employer - 1);
        if offer.eligible {
            applications.list(offer.application(&books.config, worker, employer - 1));
        }
    }
}

#[derive(CubeType)]
struct Vacancies {
    firm: u32,
    minutes: u32,
    cash: Ticks,
    escrow: Ticks,
    slots: Ticks,
    batch_work: Ticks,
}

#[cube]
impl Vacancies {
    fn open(ledger: &Ledger<'_>, firm: u32) -> Vacancies {
        Vacancies {
            firm,
            minutes: firms::shift_minutes(ledger, firm),
            cash: ledger.value(Field::Cash, firm),
            escrow: ledger.value(Field::Escrow, firm),
            slots: ledger.value(Field::Slots, firm),
            batch_work: ledger.value(Field::BatchWork, firm),
        }
    }

    fn consider(
        &mut self,
        ledger: &mut Ledger<'_>,
        control: &mut [u32],
        application: &Application,
    ) {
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
            ledger.set(Field::Employed, application.worker.row(), ticks(shifts, 0));
        }
    }

    fn close(&self, ledger: &mut Ledger<'_>) {
        let firm = self.firm;
        ledger.set(Field::Cash, firm, self.cash);
        ledger.set(Field::Escrow, firm, self.escrow);
        ledger.set(Field::Slots, firm, self.slots);
        ledger.set(Field::BatchWork, firm, self.batch_work);
    }
}

#[cube]
fn affordable(balance: Ticks, price: Ticks, limit: u32) -> u32 {
    let mut low = 0u32;
    let mut high = limit;
    while low < high {
        let middle = low + ceildiv(high - low, 2);
        let cost = times(price, middle);
        let fits = cost.faults.is_empty() && !lt(balance, cost.value);
        low = select(fits, middle, low);
        high = select(fits, high, middle - 1);
    }
    low
}

#[system(over = LaterActor)]
fn hire_in_turn(
    id: RowId,
    mut books: Books,
    mut control: Control,
    rotation: Rotation,
    applications: Packed<Applications>,
    mut turnouts: Listing<Turnouts>,
) {
    let firm = books.later(id.row);
    let applicants =
        applications.queue::<application::employer, application::worker>(id.row, rotation.start);
    if applicants.length() > 0 {
        let mut ledger = Ledger::new(&books.words, &books.config);
        let mut vacancies = Vacancies::open(&ledger, firm);
        for turn in 0..applicants.length() {
            let application = applications.at(applicants.place(turn));
            vacancies.consider(&mut ledger, &mut control.words, &application);
        }
        vacancies.close(&mut ledger);
        turnouts.list(Turnout {
            orders: applicants.length(),
        });
    }
}

#[system(over = Listed<Applications>)]
fn start_work(
    id: RowId,
    mut books: Books,
    mut control: Control,
    applications: Listed<Applications>,
) {
    if applications.holds(id.row) {
        let application = applications.at(id.row);
        let worker = application.worker.row();
        let firm = books.later(application.employer.row());
        let mut ledger = Ledger::new(&books.words, &books.config);
        let shifts = ledger.number(Field::Employed, worker);
        if shifts > 0 {
            let control = &mut control.words;
            let work = firms::shift_minutes(&ledger, firm) * shifts;
            let commute = ceildiv(application.trip, ledger.config.commute_speed) * COMMUTE_LEGS;
            let time = ledger.value(Field::Time, worker);
            ledger.set(
                Field::Time,
                worker,
                minus(time, ticks(work + commute * shifts, 0)),
            );
            ledger.increase(control, Field::Employer, worker, ticks(firm + 1, 0));
            ledger.increase(control, Field::Due, worker, times32(application.wage, work));
            ledger.increase(control, Field::Hours, worker, ticks(work, 0));
        }
    }
}

#[system(over = Listed<Applications>)]
fn confirm_hires(
    id: RowId,
    books: Books,
    applications: Listed<Applications>,
    mut verdicts: Listing<Verdicts>,
) {
    if applications.holds(id.row) {
        let worker = applications.at(id.row).worker;
        let shifts = Ledger::new(&books.words, &books.config).number(Field::Employed, worker.row());
        verdicts.list(Verdict {
            worker,
            accepted: u32::cast_from(shifts > 0),
        });
    }
}
