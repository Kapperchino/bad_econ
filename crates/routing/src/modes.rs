use anyhow::Result;
use bad_econ_cartage::{Roads, rail_cost, road_cost};
use bad_econ_domain::Scenario;
use bad_econ_domain::enterprise::EnterpriseState;
use bad_econ_domain::railway::MAXIMUM_CREW_CAPACITY;
use bad_econ_freight::Railways;
use bad_econ_world::firms::{ShiftBudget, Workday};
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
        economy: &EconomyView<'_>,
        networks: &Networks,
        actor: u32,
        good: u32,
    ) -> OperatorDemand {
        let first = A::demand(economy, networks, actor, good);
        let second = B::demand(economy, networks, actor, good);
        first.and(&second)
    }

    fn crews(economy: &EconomyView<'_>, networks: &Networks, firm: u32) -> u32 {
        A::crews(economy, networks, firm) + B::crews(economy, networks, firm)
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
    economy: &EconomyView<'_>,
    networks: &Networks,
    actor: u32,
    good: u32,
) -> OperatorDemand {
    Modes::demand(economy, networks, actor, good)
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
pub fn offer_crew_jobs(
    economy: &mut EconomyView<'_>,
    networks: &Networks,
    control: &mut [u32],
    firm: u32,
) {
    let crews = min(
        Modes::crews(&*economy, networks, firm),
        comptime!(MAXIMUM_CREW_CAPACITY),
    );
    let limit = economy.profiles.at(Ref::new(firm)).capacity();
    let day = Workday::of(&economy.ledger, firm);
    let requested = day.workers_for(ticks(crews, 0));
    let budget = ShiftBudget::new(&economy.ledger, control, firm);
    let funded = divide(budget.cash, max(budget.pay, 1));
    let operating = economy
        .ledger
        .code::<EnterpriseState>(firm)
        .is(EnterpriseState::Operating);
    let staffed = minimum(requested, ticks(day.roster(limit), 0));
    let jobs = minimum(funded, select(operating, staffed, zero()));
    let affordable = minimum(
        day.positions_for(minimum(funded, requested)),
        ticks(comptime!(MAXIMUM_CREW_CAPACITY), 0),
    )
    .extract(LOW_WORD);
    economy.ledger.set_number(
        Field::PendingCapacity,
        firm,
        select(operating, max(affordable, limit) - limit, 0),
    );
    economy.ledger.set(Field::Plan, firm, jobs);
    economy.ledger.set(Field::Slots, firm, jobs);
}
