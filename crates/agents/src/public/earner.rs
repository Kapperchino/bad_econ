use crate::*;
use bad_econ_domain::{labor::UnionStanding, legislation::SETTING_SCALE};
use bad_econ_world::tables::{Actor, ActorView, Actors};

pub const NO_WORKER: u32 = u32::MAX;

#[calculation]
pub fn income_tax(config: &EconomyConfig, earnings: Ticks, control: &mut [u32]) -> Ticks {
    ratio(
        earnings,
        config.statutes.setting(Statute::IncomeTax),
        SETTING_SCALE,
    )
    .record(control)
}

#[calculation]
pub fn private_wages(household: &ActorView) -> Ticks {
    positive(household.gross_income, household.opening_gross_income)
}

#[calculation]
pub fn able_workers(config: &EconomyConfig, household: &ActorView) -> u32 {
    match const { config.household_members } {
        HouseholdMembers::Multiple => household.eligible_workers.extract(LOW_WORD),
        HouseholdMembers::Single => {
            (household.worker.extract(LOW_WORD) != NO_WORKER
                && household.medical_officers.extract(LOW_WORD) == 0) as u32
        }
    }
}

#[calculation]
fn proprietors(actors: &Actors, household: &ActorView) -> u32 {
    let investment = household.investment_firm.extract(LOW_WORD);
    (investment > 0
        && actors
            .at(Ref::<Actor>::new(assigned_row(investment)))
            .code::<EnterpriseState>()
            .before(EnterpriseState::Closed)) as u32
}

#[calculation]
fn landless(household: &ActorView) -> bool {
    household.land_plots.extract(LOW_WORD) == 0
}

#[calculation]
pub fn idle_workers(config: &EconomyConfig, actors: &Actors, household: &ActorView) -> u32 {
    let workers = able_workers(config, household);
    let occupied = proprietors(actors, household) + household.employed.extract(LOW_WORD);
    select(landless(household), workers - min(workers, occupied), 0)
}

#[calculation]
pub fn on_strike(config: &EconomyConfig, household: &ActorView) -> bool {
    match const { config.labor } {
        LaborOrganization::Individual => false,
        LaborOrganization::Unions => household
            .code::<UnionStanding>()
            .is(UnionStanding::Striking),
    }
}

#[calculation]
pub fn unemployed_workers(config: &EconomyConfig, actors: &Actors, household: &ActorView) -> u32 {
    select(
        on_strike(config, household),
        0,
        idle_workers(config, actors, household),
    )
}

#[calculation]
pub fn willing_applicants(
    config: &EconomyConfig,
    actors: &Actors,
    household: &ActorView,
    rate: u32,
) -> u32 {
    let workers = able_workers(config, household);
    let offered = times32(household.hours.extract(LOW_WORD), rate);
    let tempted = select(
        lt(offered, private_wages(household)),
        0,
        household.employed.extract(LOW_WORD),
    );
    let settled = landless(household) && household.move_due.extract(LOW_WORD) == 0;
    select(
        settled,
        min(
            idle_workers(config, actors, household) + tempted,
            workers - min(workers, proprietors(actors, household)),
        ),
        0,
    )
}
