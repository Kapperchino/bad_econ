use super::{
    records::{Petitions, requested},
    request::RequestKind,
};
use bad_econ_compute::storage::{
    flags::{FaultFlags, KernelFaults},
    layout::{LOW_WORD, NO_ACTOR},
    words::*,
};
use bad_econ_core::table::Reading;
use bad_econ_core::{
    list::Listed,
    system,
    system::{Clock, RowId},
    table,
    table::{Ref, Unique},
    tally::{Post, Sums, Tally},
};
use bad_econ_domain::Economy;
use bad_econ_economy::households::moving_fare;
use bad_econ_world::{
    configuration::{EconomyConfig, PropertyModel},
    host::Control,
    location::Location,
    tables::{Actor, ActorRow, Actors, Profiles},
};
use cubecl::prelude::*;

#[table]
pub struct MoveAccount {
    actor: Unique<Actor>,
}

pub(super) struct Arrivals;

impl Tally for Arrivals {
    type By = Actor;
}

#[system(over = Actor)]
pub(super) fn count_arrivals(
    id: RowId,
    mover: ActorRow,
    config: EconomyConfig,
    petitions: Listed<Petitions>,
    mut arrivals: Post<Arrivals>,
) {
    let destination = requested(&petitions, id.row).destination(config.actors);
    if destination != NO_ACTOR {
        arrivals.post_amount(destination, moving_fare(&config, &mover.view()));
    }
}

#[cube]
fn pay_fare(
    config: &EconomyConfig,
    mover: &mut ActorRow,
    petitions: &Listed<Petitions>,
    received: Ticks,
    control: &mut [u32],
) {
    let mut faults = KernelFaults::none();
    let available = plus(mover.cash(), received).accumulate(&mut faults);
    let leaves = requested(petitions, mover.id().row()).destination(config.actors) != NO_ACTOR;
    let fare = select(leaves, moving_fare(config, &mover.view()), zero());
    faults.insert(KernelFaults::when(
        lt(available, fare),
        KernelFaults::new(comptime!(FaultFlags::ARITHMETIC_OVERFLOW)),
    ));
    mover.set_cash(minus(available, fare));
    faults.record(control);
}

#[cube]
fn arrival(actors: &Actors, destination: u32) -> Location {
    let settler = actors.live(Ref::<Actor>::new(destination));
    Location::new(
        settler.move_x().extract(LOW_WORD),
        settler.move_y().extract(LOW_WORD),
    )
}

#[cube]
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
        mover.set_previous_x(ticks(here.x, 0));
        mover.set_previous_y(ticks(here.y, 0));
        mover.set_move_x(ticks(target.x, 0));
        mover.set_move_y(ticks(target.y, 0));
        mover.set_move_due(plus(ticks(day, 0), ticks(duration, 0)).value);
    }
    if request.is(RequestKind::Arrive) || request.is(RequestKind::WageDependency) {
        mover.set_move_due(zero());
        mover.set_move_target(zero());
        if comptime!(
            config.property == PropertyModel::Regional || config.economy == Economy::Industrial
        ) {
            mover.set_land_plots(zero());
            mover.set_crop_work(zero());
        }
    }
}

#[system(over = Actor)]
pub(super) fn apply_petitions(
    mut row: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    mut control: Control,
    clock: Clock,
    petitions: Listed<Petitions>,
    arrivals: Sums<Arrivals>,
) {
    let received = arrivals.amount(row.id().row());
    pay_fare(&config, &mut row, &petitions, received, &mut control.words);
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
        let pending = row.pending_capacity();
        row.set_pending_capacity(positive(pending, ticks(request.places(), 0)));
    }
}

#[system(over = MoveAccount)]
pub(super) fn settle_moves(
    account: MoveAccountRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    mut control: Control,
    clock: Clock,
    petitions: Listed<Petitions>,
    arrivals: Sums<Arrivals>,
) {
    let mut mover = actors.claim(account.actor());
    let received = arrivals.amount(mover.id().row());
    pay_fare(
        &config,
        &mut mover,
        &petitions,
        received,
        &mut control.words,
    );
    relocate(
        &config,
        &profiles,
        &actors,
        &mut mover,
        &petitions,
        clock.day(),
    );
}
