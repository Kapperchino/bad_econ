use anyhow::Result;
use bad_econ_cartage::{Roads, rail_cost, road_cost};
use bad_econ_domain::Scenario;
use bad_econ_domain::enterprise::EnterpriseState;
use bad_econ_domain::railway::MAXIMUM_CREW_CAPACITY;
use bad_econ_freight::Railways;
use bad_econ_world::business::{ShiftBudget, Workday};
use bad_econ_world::tables::{ActorRow, ActorView, Actors};
use bad_econ_world::transport::{
    BookingPlan, Delivery, NetworkActivity, Networks, OperatorDemand, Route, Timetables,
    TradeBooking, TransportMode, TransportRuntime, TransportStage, travel_days,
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
    fn networked(timetables: &Timetables) -> bool {
        A::networked(timetables) || B::networked(timetables)
    }

    fn offer(config: &EconomyConfig, timetables: &Timetables, delivery: &Delivery) -> Route {
        let mut best = Route::road(travel_days(delivery.trip, config.shipment_speed));
        consider::<A>(config, timetables, delivery, &mut best);
        consider::<B>(config, timetables, delivery, &mut best);
        best
    }

    fn demand(
        config: &EconomyConfig,
        profiles: &Profiles<Reading>,
        actors: &Actors,
        networks: &Networks,
        firm: &ActorView,
        good: u32,
    ) -> OperatorDemand {
        let first = A::demand(config, profiles, actors, networks, firm, good);
        let second = B::demand(config, profiles, actors, networks, firm, good);
        first.and(&second)
    }

    fn crews(networks: &Networks, firm: &ActorView) -> u32 {
        A::crews(networks, firm) + B::crews(networks, firm)
    }

    fn workload(firm: &ActorView) -> u32 {
        A::workload(firm) + B::workload(firm)
    }

    fn revenue(firm: &ActorView, control: &mut [u32]) -> Ticks {
        let first = A::revenue(firm, control);
        let second = B::revenue(firm, control);
        plus(first, second).record(control)
    }
}

impl<A, B> TransportRuntime for Both<A, B>
where
    A: TransportMode + TransportRuntime,
    B: TransportMode + TransportRuntime,
{
    fn run(world: &World, stage: TransportStage) {
        A::run(world, stage);
        B::run(world, stage);
    }

    fn open_trade(world: &mut World) -> Result<NetworkActivity> {
        let first = A::open_trade(world)?;
        Ok(first.either(B::open_trade(world)?))
    }

    fn close_trade(world: &mut World) {
        A::close_trade(world);
        B::close_trade(world);
    }

    fn haul(world: &World) -> Result<()> {
        A::haul(world)?;
        B::haul(world)
    }

    fn booking(scenario: &Scenario) -> BookingPlan {
        A::booking(scenario).either(B::booking(scenario))
    }

    fn consign(world: &mut World, trade: &TradeBooking<'_>) -> Result<()> {
        A::consign(world, trade)?;
        B::consign(world, trade)
    }

    fn memory_words(scenario: &Scenario, actors: u64) -> u64 {
        A::memory_words(scenario, actors) + B::memory_words(scenario, actors)
    }
}

#[cube]
fn consider<M: TransportMode>(
    config: &EconomyConfig,
    timetables: &Timetables,
    delivery: &Delivery,
    best: &mut Route,
) {
    if M::networked(timetables) {
        let offer = M::offer(config, timetables, delivery);
        let cheaper = (best.networked() && offer.fee < best.fee)
            || (!best.networked()
                && lt(
                    rail_cost(config, delivery.good, offer.fee),
                    road_cost(config, delivery.good, best.days),
                ));
        if offer.networked() && offer.days < best.days && cheaper {
            best.replace(&offer);
        }
    }
}

#[cube]
pub fn route(config: &EconomyConfig, timetables: &Timetables, delivery: &Delivery) -> Route {
    Modes::offer(config, timetables, delivery)
}

#[cube]
pub fn operator_demand(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    actors: &Actors,
    networks: &Networks,
    firm: &ActorView,
    good: u32,
) -> OperatorDemand {
    Modes::demand(config, profiles, actors, networks, firm, good)
}

#[cube]
pub fn operator_revenue(firm: &ActorView, control: &mut [u32]) -> Ticks {
    Modes::revenue(firm, control)
}

#[cube]
pub fn operator_workload(firm: &ActorView) -> u32 {
    Modes::workload(firm)
}

#[cube]
pub fn offer_crew_jobs(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    networks: &Networks,
    firm: &mut ActorRow,
    control: &mut [u32],
) {
    let view = firm.view();
    let crews = min(
        Modes::crews(networks, &view),
        comptime!(MAXIMUM_CREW_CAPACITY),
    );
    let limit = profiles.at(Ref::beside(firm.id())).capacity();
    let day = Workday::of(config, &view);
    let requested = day.workers_for(ticks(crews, 0));
    let budget = ShiftBudget::of(config, &view, control);
    let funded = divide(budget.cash, max(budget.pay, 1));
    let operating = view
        .code::<EnterpriseState>()
        .is(EnterpriseState::Operating);
    let staffed = minimum(requested, ticks(day.roster(limit), 0));
    let jobs = minimum(funded, select(operating, staffed, zero()));
    let affordable = minimum(
        day.positions_for(minimum(funded, requested)),
        ticks(comptime!(MAXIMUM_CREW_CAPACITY), 0),
    )
    .extract(LOW_WORD);
    firm.set_pending_capacity(ticks(
        select(operating, max(affordable, limit) - limit, 0),
        0,
    ));
    firm.set_plan(jobs);
    firm.set_slots(jobs);
}
