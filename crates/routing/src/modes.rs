use anyhow::Result;
use bad_econ_cartage::{Roads, rate};
use bad_econ_compute::storage::codes::max_word;
use bad_econ_domain::Scenario;
use bad_econ_domain::enterprise::EnterpriseState;
use bad_econ_domain::railway::MAXIMUM_CREW_CAPACITY;
use bad_econ_freight::Railways;
use bad_econ_world::configuration::Configuration;
use bad_econ_world::firms::ShiftBudget;
use bad_econ_world::transport::{
    BookingPlan, BookingProgress, BookingStorage, Delivery, HaulBuffers, NetworkActivity, Route,
    TradeBooking, TradeSession, TransportMode, TransportRuntime, TransportStage, travel_days,
};
use bad_econ_world::world::World;
use bad_econ_world::*;
use core::marker::PhantomData;

pub type Modes = Both<Roads, Railways>;

pub struct Both<A: TransportMode, B: TransportMode> {
    modes: PhantomData<(A, B)>,
}

#[cube]
impl<A: TransportMode, B: TransportMode> TransportMode for Both<A, B> {
    fn networked(config: &EconomyConfig) -> bool {
        A::networked(config) || B::networked(config)
    }

    fn access(config: &EconomyConfig, actor: u32) -> u32 {
        min(reachable::<A>(config, actor), reachable::<B>(config, actor))
    }

    fn bound_days(config: &EconomyConfig, access: u32) -> u32 {
        min(bounded::<A>(config, access), bounded::<B>(config, access))
    }

    fn offer(config: &EconomyConfig, delivery: &Delivery) -> Route {
        let mut best = Route::road(travel_days(delivery.trip, config.shipment_speed));
        consider::<A>(config, delivery, &mut best);
        consider::<B>(config, delivery, &mut best);
        best
    }

    fn may_book(config: &EconomyConfig, delivery: &Delivery) -> bool {
        bookable::<A>(config, delivery) || bookable::<B>(config, delivery)
    }

    fn demand(economy: &mut EconomyView<'_>, actor: u32, good: u32) -> Ticks {
        let first = A::demand(economy, actor, good);
        let second = B::demand(economy, actor, good);
        plus(first, second).value
    }

    fn crews(economy: &EconomyView<'_>, firm: u32) -> u32 {
        A::crews(economy, firm) + B::crews(economy, firm)
    }

    fn workload(economy: &EconomyView<'_>, firm: u32) -> u32 {
        A::workload(economy, firm) + B::workload(economy, firm)
    }

    fn revenue(ledger: &Ledger<'_>, control: &mut [u32], firm: u32) -> Ticks {
        let first = A::revenue(ledger, control, firm);
        let second = B::revenue(ledger, control, firm);
        plus(first, second).record(control)
    }
}

impl<A, B> TransportRuntime for Both<A, B>
where
    A: TransportMode + TransportRuntime,
    B: TransportMode + TransportRuntime,
{
    fn run(world: &World, stage: TransportStage) -> Result<()> {
        A::run(world, stage)?;
        B::run(world, stage)
    }

    fn open_trade(world: &mut World, session: TradeSession) -> Result<NetworkActivity> {
        let first = A::open_trade(world, session)?;
        Ok(first.either(B::open_trade(world, session)?))
    }

    fn close_trade(world: &mut World, session: TradeSession) -> Result<()> {
        A::close_trade(world, session)?;
        B::close_trade(world, session)
    }

    fn haul(world: &World, buffers: HaulBuffers<'_>) -> Result<()> {
        A::haul(world, buffers)?;
        B::haul(world, buffers)
    }

    fn booking(scenario: &Scenario) -> BookingPlan {
        A::booking(scenario).either(B::booking(scenario))
    }

    fn plan(world: &World, trade: &TradeBooking<'_>) -> BookingPlan {
        A::plan(world, trade).either(B::plan(world, trade))
    }

    fn snapshot(world: &World, trade: &TradeBooking<'_>) -> Result<()> {
        A::snapshot(world, trade)?;
        B::snapshot(world, trade)
    }

    fn book(world: &mut World, trade: &TradeBooking<'_>) -> Result<()> {
        A::book(world, trade)?;
        B::book(world, trade)
    }

    fn finish(world: &mut World, trade: &TradeBooking<'_>) -> Result<BookingProgress> {
        let first = A::finish(world, trade)?;
        Ok(first.either(B::finish(world, trade)?))
    }

    fn storage(config: &Configuration) -> BookingStorage {
        A::storage(config).either(B::storage(config))
    }

    fn reserve(world: &mut World, bookings: u64) -> Result<()> {
        A::reserve(world, bookings)?;
        B::reserve(world, bookings)
    }

    fn memory_words(scenario: &Scenario, actors: u64) -> u64 {
        A::memory_words(scenario, actors) + B::memory_words(scenario, actors)
    }
}

#[cube]
fn reachable<M: TransportMode>(config: &EconomyConfig, actor: u32) -> u32 {
    let mut access = max_word();
    if M::networked(config) {
        access = M::access(config, actor);
    }
    access
}

#[cube]
fn bounded<M: TransportMode>(config: &EconomyConfig, access: u32) -> u32 {
    let mut days = max_word();
    if M::networked(config) {
        days = M::bound_days(config, access);
    }
    days
}

#[cube]
fn bookable<M: TransportMode>(config: &EconomyConfig, delivery: &Delivery) -> bool {
    let mut booked = false;
    if M::networked(config) {
        booked = M::may_book(config, delivery);
    }
    booked
}

#[cube]
fn consider<M: TransportMode>(config: &EconomyConfig, delivery: &Delivery, best: &mut Route) {
    if M::networked(config) {
        let offer = M::offer(config, delivery);
        let cost = select(best.networked(), best.fee, rate(config, best.days));
        if offer.networked() && offer.days < best.days && offer.fee < cost {
            best.replace(&offer);
        }
    }
}

#[cube]
pub fn networked(config: &EconomyConfig) -> bool {
    Modes::networked(config)
}

#[cube]
pub fn access(config: &EconomyConfig, actor: u32) -> u32 {
    Modes::access(config, actor)
}

#[cube]
pub fn network_days(config: &EconomyConfig, access: u32) -> u32 {
    Modes::bound_days(config, access)
}

#[cube]
pub fn route(config: &EconomyConfig, delivery: &Delivery) -> Route {
    let mut best = Route::road(travel_days(delivery.trip, config.shipment_speed));
    consider::<Modes>(config, delivery, &mut best);
    best
}

#[cube]
pub fn may_book(config: &EconomyConfig, delivery: &Delivery) -> bool {
    bookable::<Modes>(config, delivery)
}

#[cube]
pub fn operator_demand(economy: &mut EconomyView<'_>, actor: u32, good: u32) -> Ticks {
    Modes::demand(economy, actor, good)
}

#[cube]
pub fn operator_revenue(ledger: &Ledger<'_>, control: &mut [u32], firm: u32) -> Ticks {
    Modes::revenue(ledger, control, firm)
}

#[cube]
pub fn operator_workload(economy: &EconomyView<'_>, firm: u32) -> u32 {
    Modes::workload(economy, firm)
}

#[cube]
pub fn offer_crew_jobs(economy: &mut EconomyView<'_>, control: &mut [u32], firm: u32) {
    let requested = min(
        Modes::crews(&*economy, firm),
        comptime!(MAXIMUM_CREW_CAPACITY),
    );
    let limit = economy.actors.capacity(firm);
    let budget = ShiftBudget::new(&economy.ledger, control, firm);
    let funded = divide(budget.cash, max(budget.pay, 1));
    let operating = economy
        .ledger
        .code::<EnterpriseState>(firm)
        .is(EnterpriseState::Operating);
    let jobs = minimum(
        funded,
        ticks(select(operating, min(requested, limit), 0), 0),
    );
    let affordable = minimum(funded, ticks(requested, 0)).extract(LOW_WORD);
    economy.ledger.set_number(
        Field::PendingCapacity,
        firm,
        select(operating, max(affordable, limit) - limit, 0),
    );
    economy.ledger.set(Field::Plan, firm, jobs);
    economy.ledger.set(Field::Slots, firm, jobs);
}
