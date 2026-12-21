use super::{
    census::{Census, Parish, Return, survey_parish},
    earner::Earner,
};
use crate::*;
use bad_econ_core::{
    schedule::{Gating, Schedule, Series},
    system,
    system::RowId,
    tally::{Columns, Enter, Roll, Shares},
};
use bad_econ_domain::{
    legislation::{CARE_MINUTES_PER_HEAD, SETTING_SCALE},
    shifts::Trade,
};
use bad_econ_world::{
    host::{Books, Control},
    legislation::workday_limit,
    subsystem::{Hosted, Placed, Slot},
    tables::Actor,
};

#[cube]
pub fn practice_day(config: &EconomyConfig, capacity: u32) -> u32 {
    min(
        capacity,
        min(workday_limit(config), comptime!(Trade::Practice.minutes())),
    )
}

#[cube]
pub fn care_needed(ledger: &Ledger<'_>, control: &mut [u32], household: u32) -> Ticks {
    ratio(
        times32(
            CARE_MINUTES_PER_HEAD,
            ledger.number(Field::LivingMembers, household),
        ),
        ledger.config.statutes.setting(Statute::Healthcare),
        SETTING_SCALE,
    )
    .record(control)
}

#[cube]
pub fn officers_in_post(ledger: &Ledger<'_>, household: u32, workers: u32) -> u32 {
    select(
        ledger.config.statutes.setting(Statute::Healthcare) > 0,
        min(ledger.number(Field::MedicalOfficers, household), workers),
        0,
    )
}

#[derive(CubeType)]
struct Establishment {
    vacancies: Ticks,
    dismissals: Ticks,
}

#[cube]
impl Establishment {
    fn review(census: &Census, config: &EconomyConfig, control: &mut [u32]) -> Self {
        let patients = census.total(Return::Patients);
        let duty = census.total(Return::Duty);
        let wages = times(patients, census.going_wage(config)).record(control);
        let budget = maximum(
            plus(wages, census.total(Return::Claims)).record(control),
            ticks(1, 0),
        );
        let power = plus(
            plus(census.total(Return::Funds), census.total(Return::Receipts)).record(control),
            census.total(Return::Means),
        )
        .record(control);
        let funded = bounded_product_ratio(minimum(power, budget), patients, budget);
        let day = max(practice_day(config, config.work_cap), 1);
        Establishment {
            vacancies: divide_up(positive(funded, duty), day, control),
            dismissals: divide(positive(duty, funded), day),
        }
    }
}

struct Applicants;
struct Staff;

impl Roll for Applicants {}
impl Roll for Staff {}

#[system(over = Actor)]
fn call_applicants(
    id: RowId,
    books: Books,
    returns: Columns<Parish>,
    mut applicants: Enter<Applicants>,
    mut staff: Enter<Staff>,
) {
    let config = &books.config;
    let household = id.row;
    if books.profiles.at(Ref::new(household)).kind().is_household() {
        let ledger = Ledger::new(&books.words, config);
        let wage = Census::of(returns).going_wage(config);
        let willing = Earner { household }.applicants(&ledger, wage);
        applicants.enter(ticks(willing, 0));
        staff.enter(ledger.value(Field::MedicalOfficers, household));
    }
}

#[system(over = Actor)]
fn appoint_officers(
    id: RowId,
    mut books: Books,
    mut control: Control,
    returns: Columns<Parish>,
    applicants: Shares<Applicants>,
    staff: Shares<Staff>,
) {
    let config = &books.config;
    let household = id.row;
    if books.profiles.at(Ref::new(household)).kind().is_household() {
        let mut ledger = Ledger::new(&books.words, config);
        let posts = Establishment::review(&Census::of(returns), config, &mut control.words);
        let hired = applicants.share(household, minimum(posts.vacancies, applicants.total()));
        let dismissed = staff.share(household, minimum(posts.dismissals, staff.total()));
        let officers = plus(ledger.value(Field::MedicalOfficers, household), hired).value;
        ledger.set(
            Field::MedicalOfficers,
            household,
            minus(officers, dismissed),
        );
    }
}

fn public_medicine<C: Hosted>(context: &C) -> Gating {
    match context
        .economy()
        .config()
        .legislation
        .setting(Statute::Healthcare)
    {
        0 => Gating::Skip,
        _ => Gating::Run,
    }
}

pub fn schedule_appointments<C: Hosted>(schedule: &mut Schedule<C>) {
    schedule
        .stage(
            "appoint_officers",
            Series::of(survey_parish)
                .then(call_applicants)
                .then(appoint_officers),
        )
        .within(Phase::Opening, Slot::Prepare)
        .when(public_medicine);
}
