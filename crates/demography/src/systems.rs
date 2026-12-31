use super::{DemographyParameters, LIVING, cohorts, kernels::HouseholdDay, tables::*};
use bad_econ_agents::public::earner::NO_WORKER;
use bad_econ_core::model::prelude::*;
use bad_econ_core::storage::{layout::LOW_WORD, words::*};
use bad_econ_core::{
    list::{List, Listed, Listing},
    lookup::Lookup,
    model, record,
    system::{Draw, Purpose, Res},
    table::{Reading, Ref},
    tally::{Fill, Sheet},
};
use bad_econ_world::{
    configuration::EconomyConfig,
    host::Control,
    purses::Wallets,
    tables::{Actor, ActorRow, Actors, Profiles, Residences},
};

#[model]
pub(super) fn observe_households(row: &Actor, homes: Homes) {
    HouseholdDay::new(&homes, row).observe();
}

#[model]
pub(super) fn plan_household_diets(row: &Actor, homes: Homes) {
    HouseholdDay::new(&homes, row).plan_diet();
}

#[model]
pub(super) fn assess_food_requirements(row: &Actor, homes: Homes) {
    HouseholdDay::new(&homes, row).require_food();
}

#[model]
pub(super) fn age_residents(
    row: &Actor,
    homes: Homes,
    profiles: Profiles<Reading>,
    mut control: Control,
    samples: Res<Lookup<Fates>>,
) {
    HouseholdDay::new(&homes, row).age_people(&mut control.words, &profiles, samples.get());
}

pub(super) struct Life;

impl Purpose for Life {
    const NAME: &'static str = "cohort life events";
}

#[model]
pub(super) fn age_cohorts(
    life: Draw<Life>,
    row: &mut Actor,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    wallets: Wallets,
    mut control: Control,
    policy: PolicyTables,
    samples: Res<Lookup<Fates>>,
) {
    cohorts::advance(
        &config,
        &profiles,
        &actors,
        &mut row,
        &life,
        &wallets,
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

#[model]
pub(super) fn name_workers(
    row: &Actor,
    residents: Residents,
    residences: Residences,
    mut workers: Listing<Employees>,
) {
    let household = row.id().row();
    if household < residences.count() {
        let worker = row.worker.extract(LOW_WORD);
        if MemberSpan::of(&residences, household).holds(worker) {
            workers.list(Employee {
                identity: residents.at(Ref::<Resident>::new(worker)).identity(),
            });
        }
    }
}

#[model]
pub(super) fn reseat_workers(
    row: &mut Actor,
    residents: Residents,
    residences: Residences,
    parameters: DemographyParameters,
    workers: Listed<Employees>,
) {
    let household = row.id().row();
    let members = MemberSpan::of(&residences, household);
    let inhabited = members.count > 0 || workers.holds(household);
    if inhabited && row.worker.extract(LOW_WORD) != NO_WORKER {
        let mut worker = const { NO_WORKER };
        if workers.holds(household) {
            worker = members.find(&residents, workers.at(household).identity);
        }
        if worker == NO_WORKER {
            worker = members.first_eligible(&residents, &parameters);
        }
        row.worker = ticks(worker, 0);
    }
}

pub(super) struct Departed;

impl Sheet for Departed {}

#[model]
pub(super) fn leave_home(
    departure: &Departure,
    residents: Residents,
    residences: Residences,
    mut departed: Fill<Departed>,
) {
    let home = MemberSpan::of(&residences, departure.parent.row());
    let mut left = 0u32;
    for offset in 0..home.count {
        let mut resident = member(&residents, home.start + offset);
        if equal(resident.identity(), departure.person) && resident.cause() == LIVING {
            resident.set_household(departure.household);
            left += 1;
        }
    }
    departed.fill(0u32, ticks(left, 0));
}
