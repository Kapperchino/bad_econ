use super::{DemographyParameters, LIVING, NO_WORKER, cohorts, kernels::HouseholdDay, tables::*};
use bad_econ_compute::storage::words::*;
use bad_econ_core::{
    list::{List, Listed, Listing},
    record, system,
    system::{Clock, Res, RowId},
    table::Ref,
    tally::{Fill, Sheet},
};
use bad_econ_domain::Field;
use bad_econ_world::{
    host::{Books, Control},
    state::Ledger,
    tables::{Actor, Residences},
};
use cubecl::prelude::*;

#[system(over = Actor)]
pub(super) fn observe_households(
    id: RowId,
    mut books: Books,
    residents: Residents,
    residences: Residences,
    policy: Res<PolicyTables>,
    clock: Clock,
) {
    let policy = policy.get();
    HouseholdDay::new(&books, residents, residences, policy, clock.day(), id.row)
        .observe(comptime!(policy.model));
}

#[system(over = Actor)]
pub(super) fn plan_household_diets(
    id: RowId,
    mut books: Books,
    residents: Residents,
    residences: Residences,
    policy: Res<PolicyTables>,
    clock: Clock,
) {
    let policy = policy.get();
    HouseholdDay::new(&books, residents, residences, policy, clock.day(), id.row)
        .plan_diet(comptime!(policy.model));
}

#[system(over = Actor)]
pub(super) fn assess_food_requirements(
    id: RowId,
    mut books: Books,
    residents: Residents,
    residences: Residences,
    policy: Res<PolicyTables>,
    clock: Clock,
) {
    let policy = policy.get();
    HouseholdDay::new(&books, residents, residences, policy, clock.day(), id.row)
        .require_food(comptime!(policy.model));
}

#[system(over = Actor)]
pub(super) fn age_residents(
    id: RowId,
    mut books: Books,
    mut control: Control,
    residents: Residents,
    residences: Residences,
    policy: Res<PolicyTables>,
    samples: Res<Samples>,
    clock: Clock,
) {
    HouseholdDay::new(
        &books,
        residents,
        residences,
        policy.get(),
        clock.day(),
        id.row,
    )
    .age_people(&mut control.words, &books.actors, samples.get());
}

#[system(over = Actor)]
pub(super) fn age_cohorts(
    id: RowId,
    mut books: Books,
    mut control: Control,
    policy: Res<PolicyTables>,
    samples: Res<Samples>,
) {
    cohorts::advance(
        &mut Ledger::new(&books.words, &books.config),
        &books.actors,
        policy.get(),
        samples.get(),
        &mut control.words,
        id.row,
    );
}

#[record]
pub struct Employee {
    identity: Ticks,
}

pub(super) struct Employees;

impl List for Employees {
    type Row = Employee;
}

#[system(over = Actor)]
pub(super) fn name_workers(
    id: RowId,
    books: Books,
    residents: Residents,
    residences: Residences,
    mut workers: Listing<Employees>,
) {
    if id.row < residences.count() {
        let worker = Ledger::new(&books.words, &books.config).number(Field::Worker, id.row);
        if MemberSpan::of(&residences, id.row).holds(worker) {
            workers.list(Employee {
                identity: residents.at(Ref::<Resident>::new(worker)).identity(),
            });
        }
    }
}

#[system(over = Actor)]
pub(super) fn reseat_workers(
    id: RowId,
    mut books: Books,
    residents: Residents,
    residences: Residences,
    parameters: DemographyParameters,
    workers: Listed<Employees>,
) {
    let mut ledger = Ledger::new(&books.words, &books.config);
    let members = MemberSpan::of(&residences, id.row);
    let inhabited = members.count > 0 || workers.holds(id.row);
    if inhabited && ledger.number(Field::Worker, id.row) != NO_WORKER {
        let mut worker = u32::new(comptime!(i64::from(NO_WORKER)));
        if workers.holds(id.row) {
            worker = members.find(&residents, workers.at(id.row).identity);
        }
        if worker == NO_WORKER {
            worker = members.first_eligible(&residents, &parameters);
        }
        ledger.set_number(Field::Worker, id.row, worker);
    }
}

pub(super) struct Departed;

impl Sheet for Departed {}

#[system(over = Departure)]
pub(super) fn leave_home(
    departure: DepartureRow,
    residents: Residents,
    residences: Residences,
    mut departed: Fill<Departed>,
) {
    let home = MemberSpan::of(&residences, departure.parent().row());
    let mut left = 0u32;
    for offset in 0..home.count {
        let mut resident = member(&residents, home.start + offset);
        if equal(resident.identity(), departure.person()) && resident.cause() == LIVING {
            resident.set_household(departure.household());
            left += 1;
        }
    }
    departed.fill(0u32, ticks(left, 0));
}
