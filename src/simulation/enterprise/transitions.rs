use super::{
    acquisitions, assets::forfeit_land, formation::form_households, settlement::Settlement,
};
use crate::{
    arithmetic::add,
    domain::{Economy, Field, Position, Scenario, State, demography::LivingState},
    simulation::{
        enterprise::HouseholdFormation,
        registry::request::{RequestKind, RequestWord},
    },
};
use anyhow::{Context, Result, anyhow};

const MIGRATION_FARE: u64 = 100;

#[derive(Clone, Copy)]
enum LandTenure {
    Portable,
    Forfeited,
}

impl LandTenure {
    fn of(scenario: &Scenario) -> Self {
        match scenario.config().property.is_some()
            || scenario.config().economy == Economy::Industrial
        {
            true => Self::Forfeited,
            false => Self::Portable,
        }
    }
}

pub(in crate::simulation) fn transitions(
    state: &mut State,
    scenario: &Scenario,
    requests: &[RequestWord],
) -> Result<()> {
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

fn depart(
    state: &mut State,
    scenario: &Scenario,
    actor: usize,
    request: RequestWord,
) -> Result<()> {
    let destination = request
        .checked_target()
        .context("missing migration destination")?;
    let position = state
        .actors
        .get(destination)
        .context("unknown migration destination")?
        .position;
    let cash = state
        .get(Field::Cash, actor)
        .checked_sub(MIGRATION_FARE)
        .context("unfunded migration")?;
    state.set(Field::Cash, actor, cash);
    state.set(
        Field::Cash,
        destination,
        add(state.get(Field::Cash, destination), MIGRATION_FARE)?,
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

fn expand(state: &mut State, actor: usize) -> Result<()> {
    let mut firm = state.actors.at(actor);
    firm.capacity = firm
        .capacity
        .checked_add(state.get(Field::PendingCapacity, actor) as u32)
        .context("firm capacity exhausted")?;
    state.actors.set(actor, firm);
    state.set(Field::PendingCapacity, actor, 0);
    Ok(())
}

pub(in crate::simulation) fn transitions_in_rows(
    state: &mut State,
    scenario: &Scenario,
    requests: &[RequestWord],
    global_row: impl Fn(usize) -> usize,
) -> Result<()> {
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
        .try_for_each(|(actor, &request)| match request.kind() {
            Some(RequestKind::Move) => depart(state, scenario, actor, request),
            Some(RequestKind::Arrive) => {
                arrive(state, scenario, actor);
                Ok(())
            }
            Some(RequestKind::WageDependency) => {
                depend_on_wages(state, actor);
                Ok(())
            }
            Some(RequestKind::Expand) => expand(state, actor),
            Some(RequestKind::Invest) => settlement.invest(state, actor, request.target()),
            Some(RequestKind::Close) => settlement.close_firm(state, actor),
            Some(RequestKind::Estate) => settlement.inherit(state, actor),
            _ => Ok(()),
        })?;
    acquisitions::settle(state, scenario, requests, global_row)
}
