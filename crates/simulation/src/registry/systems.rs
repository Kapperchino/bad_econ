use super::{
    records::{Petitions, requested},
    request::RequestKind,
};
use bad_econ_core::model::prelude::*;
use bad_econ_core::storage::{
    layout::{LOW_WORD, NO_ACTOR},
    words::*,
};
use bad_econ_core::table::Reading;
use bad_econ_core::{
    list::Listed,
    model,
    system::Clock,
    table,
    table::{Ref, Unique},
};
use bad_econ_domain::Economy;
use bad_econ_economy::households::moving_fare;
use bad_econ_world::clearing::{Arrivals, Incoming, Outgoing, pay_move};
use bad_econ_world::{
    configuration::{EconomyConfig, PropertyModel},
    location::Location,
    tables::{Actor, ActorRow, Actors, Profiles},
};

#[table]
pub struct MoveAccount {
    actor: Unique<Actor>,
}

#[calculation]
fn remit_fare<T: 'static>(
    mover: &mut ActorRow,
    config: &EconomyConfig,
    petitions: &Listed<Petitions>,
    arrivals: &mut Outgoing<Arrivals<T>>,
) {
    let destination = requested(petitions, mover.id().row()).destination(config.actors);
    if destination != NO_ACTOR {
        let fare = moving_fare(config, &mover.view());
        pay_move(mover, arrivals, destination, fare);
    }
}

#[model]
pub(super) fn pay_fares(
    mover: &mut Actor,
    config: EconomyConfig,
    petitions: Listed<Petitions>,
    mut arrivals: Outgoing<Arrivals<Actor>>,
) {
    remit_fare(&mut mover, &config, &petitions, &mut arrivals);
}

#[model]
pub(super) fn pay_independent_fares(
    account: &MoveAccount,
    actors: Actors,
    config: EconomyConfig,
    petitions: Listed<Petitions>,
    mut arrivals: Outgoing<Arrivals<MoveAccount>>,
) {
    let mut mover = actors.claim(account.actor);
    remit_fare(&mut mover, &config, &petitions, &mut arrivals);
}

#[calculation]
fn arrival(actors: &Actors, destination: u32) -> Location {
    let settler = actors.live(Ref::<Actor>::new(destination));
    Location::new(
        settler.move_x().extract(LOW_WORD),
        settler.move_y().extract(LOW_WORD),
    )
}

#[calculation]
fn relocate(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    actors: &Actors,
    mover: &mut ActorRow,
    petitions: &Listed<Petitions>,
    day: u32,
) {
    let actor = mover.id().row();
    let request = requested(petitions, actor);
    let destination = request.destination(config.actors);
    if destination != NO_ACTOR {
        let here = profiles.at(Ref::beside(mover.id())).location();
        let there = profiles.at(Ref::new(destination)).location();
        let arrived =
            requested(petitions, destination).is(RequestKind::Arrive) && destination < actor;
        let settled = arrival(actors, destination);
        let target = Location::new(
            select(arrived, settled.x, there.x),
            select(arrived, settled.y, there.y),
        );
        let duration = max(here.distance(&target).div_ceil(config.shipment_speed), 1);
        mover.previous_x = ticks(here.x, 0);
        mover.previous_y = ticks(here.y, 0);
        mover.move_x = ticks(target.x, 0);
        mover.move_y = ticks(target.y, 0);
        mover.move_due = plus(ticks(day, 0), ticks(duration, 0)).value;
    }
    if request.is(RequestKind::Arrive) || request.is(RequestKind::WageDependency) {
        mover.move_due = zero();
        mover.move_target = zero();
        if const { config.property == PropertyModel::Regional || config.economy == Economy::Industrial }
        {
            mover.land_plots = zero();
            mover.crop_work = zero();
        }
    }
}

#[model]
pub(super) fn apply_petitions(
    row: &mut Actor,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    clock: Clock,
    petitions: Listed<Petitions>,
    arrivals: Incoming<Arrivals<Actor>>,
) {
    let key = row.id().row();
    arrivals.collect(&mut row, key);
    relocate(
        &config,
        &profiles,
        &actors,
        &mut row,
        &petitions,
        clock.day(),
    );
    let request = requested(&petitions, row.id().row());
    if request.is(RequestKind::Expand) {
        let pending = row.pending_capacity;
        row.pending_capacity = positive(pending, ticks(request.places(), 0));
    }
}

#[model]
pub(super) fn settle_moves(
    account: &MoveAccount,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    clock: Clock,
    petitions: Listed<Petitions>,
    arrivals: Incoming<Arrivals<MoveAccount>>,
) {
    let mut mover = actors.claim(account.actor);
    let key = mover.id().row();
    arrivals.collect(&mut mover, key);
    relocate(
        &config,
        &profiles,
        &actors,
        &mut mover,
        &petitions,
        clock.day(),
    );
}
