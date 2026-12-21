use super::{
    records::{Petitions, requested},
    request::RequestKind,
};
use bad_econ_compute::storage::{
    flags::{FaultFlags, KernelFaults},
    layout::NO_ACTOR,
    words::*,
};
use bad_econ_core::table::Reading;
use bad_econ_core::{
    list::Listed,
    system,
    system::{Clock, RowId},
    table,
    table::Ref,
    tally::{Post, Sums, Tally},
};
use bad_econ_domain::{Economy, Field, MOVING_FARE};
use bad_econ_world::{
    configuration::PropertyModel,
    host::{Books, Control},
    location::Location,
    state::Ledger,
    tables::{Actor, Profiles},
};
use cubecl::prelude::*;

#[table]
pub struct MoveAccount {
    actor: Ref<Actor>,
    earlier: u32,
    later: u32,
}

pub(super) struct Arrivals;

impl Tally for Arrivals {
    type By = Actor;
}

#[system(over = Actor)]
pub(super) fn count_arrivals(
    id: RowId,
    books: Books,
    petitions: Listed<Petitions>,
    mut arrivals: Post<Arrivals>,
) {
    let destination = requested(&petitions, id.row).destination(books.config.actors);
    if destination != NO_ACTOR {
        arrivals.post(destination, 1u32, 0u32);
    }
}

#[cube]
fn fares(count: u32) -> Ticks {
    times32(count, MOVING_FARE)
}

#[cube]
fn pay_fare(
    ledger: &mut Ledger<'_>,
    control: &mut [u32],
    petitions: &Listed<Petitions>,
    actor: u32,
    received: Ticks,
) {
    let mut faults = KernelFaults::none();
    let available = plus(ledger.value(Field::Cash, actor), received).accumulate(&mut faults);
    let leaves = requested(petitions, actor).destination(ledger.config.actors) != NO_ACTOR;
    let fare = select(leaves, ticks(MOVING_FARE, 0), zero());
    faults.insert(KernelFaults::when(
        lt(available, fare),
        KernelFaults::new(comptime!(FaultFlags::ARITHMETIC_OVERFLOW)),
    ));
    ledger.set(Field::Cash, actor, minus(available, fare));
    faults.record(control);
}

#[cube]
fn relocate(
    ledger: &mut Ledger<'_>,
    profiles: &Profiles<Reading>,
    petitions: &Listed<Petitions>,
    actor: u32,
    day: u32,
) {
    let config = ledger.config;
    let request = requested(petitions, actor);
    let destination = request.destination(config.actors);
    if destination != NO_ACTOR {
        let here = profiles.at(Ref::new(actor)).location();
        let there = profiles.at(Ref::new(destination)).location();
        let arrived =
            requested(petitions, destination).is(RequestKind::Arrive) && destination < actor;
        let target = Location::new(
            select(arrived, ledger.number(Field::MoveX, destination), there.x),
            select(arrived, ledger.number(Field::MoveY, destination), there.y),
        );
        let duration = max(here.distance(&target).div_ceil(config.shipment_speed), 1);
        ledger.set_number(Field::PreviousX, actor, here.x);
        ledger.set_number(Field::PreviousY, actor, here.y);
        ledger.set_number(Field::MoveX, actor, target.x);
        ledger.set_number(Field::MoveY, actor, target.y);
        ledger.set(
            Field::MoveDue,
            actor,
            plus(ticks(day, 0), ticks(duration, 0)).value,
        );
    }
    if request.is(RequestKind::Arrive) || request.is(RequestKind::WageDependency) {
        ledger.set(Field::MoveDue, actor, zero());
        ledger.set(Field::MoveTarget, actor, zero());
        if comptime!(
            config.property == PropertyModel::Regional || config.economy == Economy::Industrial
        ) {
            ledger.set(Field::LandPlots, actor, zero());
            ledger.set(Field::CropWork, actor, zero());
        }
    }
}

#[system(over = Actor)]
pub(super) fn apply_petitions(
    id: RowId,
    mut books: Books,
    mut control: Control,
    clock: Clock,
    petitions: Listed<Petitions>,
    arrivals: Sums<Arrivals>,
) {
    let actor = id.row;
    let mut ledger = Ledger::new(&books.words, &books.config);
    let received = fares(arrivals.first(actor));
    pay_fare(&mut ledger, &mut control.words, &petitions, actor, received);
    relocate(&mut ledger, &books.profiles, &petitions, actor, clock.day());
    if requested(&petitions, actor).is(RequestKind::Expand) {
        ledger.set(Field::PendingCapacity, actor, zero());
    }
}

#[system(over = MoveAccount)]
pub(super) fn settle_moves(
    account: MoveAccountRow,
    mut books: Books,
    mut control: Control,
    clock: Clock,
    petitions: Listed<Petitions>,
) {
    let actor = account.actor().row();
    let mut ledger = Ledger::new(&books.words, &books.config);
    let earlier = fares(account.earlier());
    pay_fare(&mut ledger, &mut control.words, &petitions, actor, earlier);
    ledger.increase(
        &mut control.words,
        Field::Cash,
        actor,
        fares(account.later()),
    );
    relocate(&mut ledger, &books.profiles, &petitions, actor, clock.day());
}
