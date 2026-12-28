use super::{
    acquisitions, assets::forfeit_land, formation::form_households, settlement::Settlement,
};
use anyhow::{Context, Result, anyhow};
use bad_econ_domain::{
    Economy, Establishments, Field, MOVING_FARE, Position, Scenario, State, arithmetic::add,
    demography::LivingState, enterprise::EnterpriseState,
};
use bad_econ_world::registry::HouseholdFormation;
use bad_econ_world::registry::request::{Request, RequestWord};

#[derive(Clone, Copy)]
enum LandTenure {
    Portable,
    Forfeited,
}

impl LandTenure {
    fn of(scenario: &Scenario) -> Self {
        match (&scenario.config().property, scenario.config().economy) {
            (None, Economy::Agrarian) => Self::Portable,
            _ => Self::Forfeited,
        }
    }
}

pub fn transitions(state: &mut State, scenario: &Scenario, requests: &[RequestWord]) -> Result<()> {
    transitions_in_rows(state, scenario, requests, |row| row)
}

fn rehouse(state: &mut State, formation: &HouseholdFormation) -> Result<()> {
    let household = state.actors.at(formation.household).identity;
    let person = state
        .people
        .iter_mut()
        .find(|person| person.identity == formation.person)
        .context("unknown household formation person")?;
    match person.state {
        LivingState::Living => (),
        _ => Err(anyhow!("deceased person cannot form a household"))?,
    }
    person.household = household;
    Ok(())
}

fn moving_fare(state: &State, scenario: &Scenario, household: usize) -> u64 {
    let people = match scenario.config().people {
        Some(_) => state.get(Field::LivingMembers, household),
        None => 1,
    };
    people * u64::from(MOVING_FARE)
}

fn depart(state: &mut State, scenario: &Scenario, actor: usize, destination: usize) -> Result<()> {
    let position = state
        .actors
        .get(destination)
        .context("unknown migration destination")?
        .position;
    let fare = moving_fare(state, scenario, actor);
    let cash = state
        .get(Field::Cash, actor)
        .checked_sub(fare)
        .context("unfunded migration")?;
    state.set(Field::Cash, actor, cash);
    state.set(
        Field::Cash,
        destination,
        add(state.get(Field::Cash, destination), fare)?,
    );
    let previous = state.actors.at(actor).position;
    state.set(Field::PreviousX, actor, previous.x.into());
    state.set(Field::PreviousY, actor, previous.y.into());
    state.set(Field::MoveX, actor, position.x.into());
    state.set(Field::MoveY, actor, position.y.into());
    let duration = previous
        .distance(position)
        .div_ceil(scenario.config().shipment_speed)
        .max(1);
    state.set(Field::MoveDue, actor, state.day + u64::from(duration));
    Ok(())
}

fn arrive(state: &mut State, scenario: &Scenario, actor: usize) {
    let mut household = state.actors.at(actor);
    household.position = Position {
        x: state.get(Field::MoveX, actor) as u32,
        y: state.get(Field::MoveY, actor) as u32,
    };
    state.actors.set(actor, household);
    state.set(Field::MoveDue, actor, 0);
    state.set(Field::MoveTarget, actor, 0);
    match LandTenure::of(scenario) {
        LandTenure::Forfeited => forfeit_land(state, actor),
        LandTenure::Portable => (),
    }
}

fn depend_on_wages(state: &mut State, actor: usize) {
    state.set(Field::MoveTarget, actor, 0);
    forfeit_land(state, actor);
}

fn expand(state: &mut State, actor: usize, workers: u32) -> Result<()> {
    let mut firm = state.actors.at(actor);
    firm.capacity = firm
        .capacity
        .checked_add(workers)
        .context("firm capacity exhausted")?;
    state.actors.set(actor, firm);
    let pending = state
        .get(Field::PendingCapacity, actor)
        .checked_sub(workers.into())
        .context("firm opens more places than it built")?;
    state.set(Field::PendingCapacity, actor, pending);
    Ok(())
}

fn shrink(state: &mut State, actor: usize, lost: u32) -> Result<()> {
    let mut firm = state.actors.at(actor);
    let Establishments { open, .. } = firm.establishments;
    let written_off = state.get(Field::RentArrears, actor) * u64::from(open - open / 2);
    state.set(
        Field::RentArrears,
        actor,
        state.get(Field::RentArrears, actor) - written_off / u64::from(open.max(1)),
    );
    firm.capacity = firm
        .capacity
        .checked_sub(lost)
        .context("closing firms employ more workers than their group")?;
    firm.establishments = firm.establishments.halved();
    state.actors.set(actor, firm);
    state.set(Field::IdleDays, actor, 0);
    state.set_code(actor, EnterpriseState::Dormant);
    Ok(())
}

pub fn transitions_in_rows(
    state: &mut State,
    scenario: &Scenario,
    requests: &[RequestWord],
    global_row: impl Fn(usize) -> usize,
) -> Result<()> {
    settle_households(state, scenario, requests, global_row).map(drop)
}

pub fn settle_households(
    state: &mut State,
    scenario: &Scenario,
    requests: &[RequestWord],
    global_row: impl Fn(usize) -> usize,
) -> Result<Vec<HouseholdFormation>> {
    let formations = form_households(state, scenario, requests)?;
    if !state.people.is_empty() {
        formations
            .iter()
            .try_for_each(|formation| rehouse(state, formation))?;
    }
    let settlement = Settlement::new(scenario, state, requests)?;
    requests
        .iter()
        .enumerate()
        .try_for_each(|(actor, &request)| match request.decode() {
            Request::Move(destination) => depart(state, scenario, actor, destination),
            Request::Arrive => {
                arrive(state, scenario, actor);
                Ok(())
            }
            Request::WageDependency => {
                depend_on_wages(state, actor);
                Ok(())
            }
            Request::Expand(workers) => expand(state, actor, workers),
            Request::Shrink(lost) => shrink(state, actor, lost),
            Request::Invest(target) => settlement.invest(state, actor, target),
            Request::Join(target) => settlement.join(state, actor, target),
            Request::Close => settlement.close_firm(state, actor),
            Request::Estate => settlement.inherit(state, actor),
            Request::Malformed => Err(anyhow!("malformed registry request")),
            Request::None
            | Request::Produce(_)
            | Request::Household
            | Request::SourcedEntry(_)
            | Request::Purchase(_)
            | Request::Part(_) => Ok(()),
        })?;
    acquisitions::settle(state, scenario, requests, global_row)?;
    Ok(formations)
}
