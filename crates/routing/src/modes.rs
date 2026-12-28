use bad_econ_cartage::{carting_crews, fed_crews, feed_demand, most_crews, rail_cost, road_cost};
use bad_econ_freight::transport::railway::{self, FreightRequest};
use bad_econ_world::business::{ShiftBudget, Workday, expanding_firms, operating};
use bad_econ_world::tables::{ActorRow, ActorView, Actors};
use bad_econ_world::transport::{Delivery, Networks, Route, Timetables, travel_days};
use bad_econ_world::*;

#[cube]
pub fn route(config: &EconomyConfig, timetables: &Timetables, delivery: &Delivery) -> Route {
    let mut best = Route::road(travel_days(delivery.trip, config.shipment_speed));
    #[comptime]
    match timetables {
        ComptimeOption::Some(timetable) => {
            if timetable.serves() {
                let rail = FreightRequest::delivery(config, timetable, delivery)
                    .quoted(timetable)
                    .route();
                let cheaper = lt(
                    rail_cost(config, delivery.good, rail.fee),
                    road_cost(config, delivery.good, best.days),
                );
                if rail.networked() && rail.days < best.days && cheaper {
                    best.replace(&rail);
                }
            }
        }
        ComptimeOption::None => (),
    }
    best
}

#[derive(CubeType, Clone, Copy)]
pub struct OperatorDemand {
    pub wanted: Ticks,
    pub needed: Ticks,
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
    let needed = feed_demand(config, profiles, firm, good);
    let mut wanted = needed;
    #[comptime]
    match networks {
        ComptimeOption::Some(tracks) => {
            let materials = railway::demand(config, profiles, actors, tracks, firm, good);
            wanted = plus(needed, materials).value;
        }
        ComptimeOption::None => (),
    }
    OperatorDemand { wanted, needed }
}

#[cube]
pub fn operator_revenue(firm: &ActorView, control: &mut [u32]) -> Ticks {
    plus(firm.cartage_income(), firm.rail_revenue()).record(control)
}

#[cube]
pub fn operator_workload(firm: &ActorView, firms: u32) -> u32 {
    let minutes = plus(firm.cartage_minutes(), firm.unfilled()).value;
    let shift = max(firm.labor_minutes().extract(LOW_WORD), 1);
    minimum(
        CheckedTicks::ceiling_ratio(minutes, 1, shift).value,
        ticks(most_crews(firms), 0),
    )
    .extract(LOW_WORD)
}

#[cube]
pub fn offer_crew_jobs(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    networks: &Networks,
    actors: &Actors,
    firm: &mut ActorRow,
    control: &mut [u32],
) {
    let view = firm.view();
    let profile = profiles.at(Ref::beside(firm.id()));
    let firms = profile.firms();
    let crews = min(
        min(carting_crews(&view, firms), fed_crews(&view, firms))
            + railway::crews(
                networks,
                actors,
                &view,
                firms,
                expanding_firms(config, profiles, &view),
            ),
        most_crews(firms),
    );
    let limit = profile.capacity();
    let day = Workday::of(config, &view);
    let requested = day.workers_for(ticks(crews, 0));
    let budget = ShiftBudget::of(config, &view, control);
    let funded = divide(budget.cash, max(budget.pay, 1));
    let operating = operating(&view);
    let staffed = minimum(requested, ticks(day.roster(limit), 0));
    let jobs = minimum(funded, select(operating, staffed, zero()));
    let affordable = minimum(
        day.positions_for(minimum(funded, requested)),
        ticks(most_crews(firms), 0),
    )
    .extract(LOW_WORD);
    firm.set_pending_capacity(ticks(
        select(operating, max(affordable, limit) - limit, 0),
        0,
    ));
    firm.set_plan(jobs);
    firm.set_slots(jobs);
}
