use super::{DemographyParameters, LIVING, cohorts, kernels::HouseholdDay, tables::*};
use bad_econ_agents::public::earner::NO_WORKER;
use bad_econ_compute::storage::{layout::LOW_WORD, words::*};
use bad_econ_core::{
    list::{List, Listed, Listing},
    lookup::Lookup,
    record, system,
    system::{Clock, Res},
    table::{Reading, Ref},
    tally::{Fill, Sheet},
};
use bad_econ_world::{
    configuration::EconomyConfig,
    host::Control,
    tables::{Actor, ActorRow, Actors, Profiles, Residences},
};
use cubecl::prelude::*;

#[system(over = Actor)]
pub(super) fn observe_households(
    row: ActorRow,
    config: EconomyConfig,
    actors: Actors,
    residents: Residents,
    residences: Residences,
    policy: PolicyTables,
    clock: Clock,
) {
    HouseholdDay::new(
        &config,
        &actors,
        row,
        residents,
        residences,
        &policy,
        clock.day(),
    )
    .observe(comptime!(policy.population.model));
}

#[system(over = Actor)]
pub(super) fn plan_household_diets(
    row: ActorRow,
    config: EconomyConfig,
    actors: Actors,
    residents: Residents,
    residences: Residences,
    policy: PolicyTables,
    clock: Clock,
) {
    HouseholdDay::new(
        &config,
        &actors,
        row,
        residents,
        residences,
        &policy,
        clock.day(),
    )
    .plan_diet(comptime!(policy.population.model));
}

#[system(over = Actor)]
pub(super) fn assess_food_requirements(
    row: ActorRow,
    config: EconomyConfig,
    actors: Actors,
    residents: Residents,
    residences: Residences,
    policy: PolicyTables,
    clock: Clock,
) {
    HouseholdDay::new(
        &config,
        &actors,
        row,
        residents,
        residences,
        &policy,
        clock.day(),
    )
    .require_food(comptime!(policy.population.model));
}

#[system(over = Actor)]
pub(super) fn age_residents(
    row: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    mut control: Control,
    residents: Residents,
    residences: Residences,
    policy: PolicyTables,
    samples: Res<Lookup<Fates>>,
    clock: Clock,
) {
    HouseholdDay::new(
        &config,
        &actors,
        row,
        residents,
        residences,
        &policy,
        clock.day(),
    )
    .age_people(&mut control.words, &profiles, samples.get());
}

#[system(over = Actor)]
pub(super) fn age_cohorts(
    mut row: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    mut control: Control,
    policy: PolicyTables,
    samples: Res<Lookup<Fates>>,
) {
    cohorts::advance(
        &config,
        &profiles,
        &actors,
        &mut row,
        &policy,
        samples.get(),
        &mut control.words,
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
    row: ActorRow,
    residents: Residents,
    residences: Residences,
    mut workers: Listing<Employees>,
) {
    let household = row.id().row();
    if household < residences.count() {
        let worker = row.worker().extract(LOW_WORD);
        if MemberSpan::of(&residences, household).holds(worker) {
            workers.list(Employee {
                identity: residents.at(Ref::<Resident>::new(worker)).identity(),
            });
        }
    }
}

#[system(over = Actor)]
pub(super) fn reseat_workers(
    mut row: ActorRow,
    residents: Residents,
    residences: Residences,
    parameters: DemographyParameters,
    workers: Listed<Employees>,
) {
    let household = row.id().row();
    let members = MemberSpan::of(&residences, household);
    let inhabited = members.count > 0 || workers.holds(household);
    if inhabited && row.worker().extract(LOW_WORD) != NO_WORKER {
        let mut worker = u32::new(comptime!(i64::from(NO_WORKER)));
        if workers.holds(household) {
            worker = members.find(&residents, workers.at(household).identity);
        }
        if worker == NO_WORKER {
            worker = members.first_eligible(&residents, &parameters);
        }
        row.set_worker(ticks(worker, 0));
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
