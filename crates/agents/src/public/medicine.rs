use super::{
    census::{Census, Return},
    earner::Earner,
    roll::{Roll, RollBook},
};
use crate::*;
use anyhow::Result;
use bad_econ_compute::system::Sharing;
use bad_econ_core::{
    schedule::{Gating, HostStage, Schedule},
    system,
    system::Config,
};
use bad_econ_domain::{
    legislation::{CARE_MINUTES_PER_HEAD, SETTING_SCALE},
    shifts::Trade,
};
use bad_econ_world::{
    host::{Books, Control, EconomyHost, control, economy_config},
    legislation::workday_limit,
    subsystem::{Hosted, Placed, Slot},
    tables::actor,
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

#[derive(CubeType, CubeLaunch)]
struct AppointmentInput {
    census: Census,
    entries: Words,
    applicants: Roll,
    staff: Roll,
}

#[system(threads)]
#[access(reads(
    Actor::eligible_workers,
    Actor::employed,
    Actor::enterprise_status,
    Actor::gross_income,
    Actor::hours,
    Actor::investment_firm,
    Actor::land_plots,
    Actor::medical_officers,
    Actor::move_due,
    Actor::opening_gross_income,
    Actor::worker
))]
fn call_applicants(books: Books, input: Config<AppointmentInput>, members: Members) {
    let config = &books.config;
    let household = members.item;
    let mut input = input.value;
    if household < config.first_firm {
        let ledger = Ledger::new(&books.words, config);
        let applicants = Earner { household }.applicants(&ledger, input.census.going_wage(config));
        input
            .applicants
            .enter(&mut input.entries, household, ticks(applicants, 0));
        input.staff.enter(
            &mut input.entries,
            household,
            ledger.value(Field::MedicalOfficers, household),
        );
    }
}

#[system(threads)]
#[access(writes(Actor::medical_officers))]
fn appoint_officers(
    books: Books,
    mut control: Control,
    input: Config<AppointmentInput>,
    members: Members,
) {
    let config = &books.config;
    let household = members.item;
    let input = input.value;
    if household < config.first_firm {
        let mut ledger = Ledger::new(&books.words, config);
        let posts = Establishment::review(&input.census, config, &mut control.words);
        let hired = input.applicants.share(
            &input.entries,
            household,
            minimum(posts.vacancies, input.applicants.total(&input.entries)),
        );
        let dismissed = input.staff.share(
            &input.entries,
            household,
            minimum(posts.dismissals, input.staff.total(&input.entries)),
        );
        let officers = plus(ledger.value(Field::MedicalOfficers, household), hired).value;
        ledger.set(
            Field::MedicalOfficers,
            household,
            minus(officers, dismissed),
        );
    }
}

fn appoint(host: &EconomyHost<'_>) -> Result<()> {
    let device = host.device();
    let households = host.config().first_firm as usize;
    let census = Census::take(host)?;
    let book = RollBook::new(device, [households; 2]);
    let [applicants, staff] = book.rolls;
    let input = || AppointmentInputLaunch {
        census: Census::launch(&census),
        entries: book.entries.buffer_arg(),
        applicants: applicants.launch(),
        staff: staff.launch(),
    };
    let tiling = || Tiling::whole(ITEMS, households, device.workgroup());
    host.dispatch::<_, AppointmentInput>(call_applicants, tiling(), |_| input());
    book.rolls
        .into_iter()
        .for_each(|roll| book.accumulate(device, roll));
    host.dispatch::<_, AppointmentInput>(appoint_officers, tiling(), |_| input());
    Ok(())
}

fn public_medicine<C: Hosted>(context: &C) -> Gating {
    match context
        .world()
        .economy
        .config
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
            HostStage::launching(super::systems(), |context: &mut C| {
                appoint(&context.world().hosted()?)
            })
            .touching([economy_config(Sharing::Read), control(Sharing::Write)]),
        )
        .within(Phase::Opening, Slot::Prepare)
        .when(public_medicine);
}
