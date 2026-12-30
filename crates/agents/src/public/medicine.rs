use super::{
    census::{Census, Parish, Return, survey_parish},
    earner::willing_applicants,
};
use crate::*;
use bad_econ_core::{
    checked_series,
    schedule::{Gating, Schedule},
    system,
    tally::{Columns, Enter, Fill, Roll, Shares},
};
use bad_econ_domain::{
    legislation::{CARE_MINUTES_PER_HEAD, SETTING_SCALE},
    shifts::Trade,
};
use bad_econ_world::{
    host::Control,
    legislation::workday_limit,
    subsystem::{Hosted, Placed, Slot},
    tables::{Actor, ActorRow, ActorView, Actors},
};

#[cube]
pub fn practice_day(config: &EconomyConfig, capacity: u32) -> u32 {
    min(
        capacity,
        min(workday_limit(config), comptime!(Trade::Practice.minutes())),
    )
}

#[cube]
pub fn care_needed(config: &EconomyConfig, household: &ActorView, control: &mut [u32]) -> Ticks {
    ratio(
        times32(
            CARE_MINUTES_PER_HEAD,
            household.living_members().extract(LOW_WORD),
        ),
        config.statutes.setting(Statute::Healthcare),
        SETTING_SCALE,
    )
    .record(control)
}

#[cube]
pub fn officers_in_post(config: &EconomyConfig, household: &ActorView, workers: u32) -> u32 {
    select(
        config.statutes.setting(Statute::Healthcare) > 0,
        min(household.medical_officers().extract(LOW_WORD), workers),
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
#[dataflow]
fn call_applicants(
    row: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    returns: Columns<Parish>,
    mut applicants: Enter<Applicants>,
    mut staff: Enter<Staff>,
) {
    if profiles.at(Ref::beside(row.id())).kind().is_household() {
        let wage = Census::of(returns).going_wage(&config);
        let willing = willing_applicants(&config, &actors, &row.view(), wage);
        applicants.enter(ticks(willing, 0));
        staff.enter(row.medical_officers());
    }
}

#[system(over = Actor)]
#[dataflow]
fn appoint_officers(
    mut row: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    mut control: Control,
    returns: Columns<Parish>,
    applicants: Shares<Applicants>,
    staff: Shares<Staff>,
) {
    let household = row.id().row();
    if profiles.at(Ref::beside(row.id())).kind().is_household() {
        let posts = Establishment::review(&Census::of(returns), &config, &mut control.words);
        let hired = applicants.share(household, minimum(posts.vacancies, applicants.total()));
        let dismissed = staff.share(household, minimum(posts.dismissals, staff.total()));
        let officers = plus(row.medical_officers(), hired).value;
        row.set_medical_officers(minus(officers, dismissed));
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
            checked_series!(
                survey_parish() => (parish: Fill<Parish>),
                call_applicants(parish) => (applicants: Enter<Applicants>, staff: Enter<Staff>),
                appoint_officers(parish, applicants, staff) => (),
            ),
        )
        .within(Phase::Opening, Slot::Prepare)
        .when(public_medicine);
}
