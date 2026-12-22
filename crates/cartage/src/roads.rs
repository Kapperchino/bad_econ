use crate::haulage::haul;
use crate::road::{carting_crews, fed_crews, feed_demand};
use anyhow::Result;
use bad_econ_core::table::Reading;
use bad_econ_domain::railway::MAXIMUM_CREW_CAPACITY;
use bad_econ_world::tables::{ActorView, Actors};
use bad_econ_world::transport::{
    Delivery, Networks, OperatorDemand, Route, Timetables, TransportMode, TransportRuntime,
    travel_days,
};
use bad_econ_world::world::World;
use bad_econ_world::*;

pub struct Roads;

#[cube]
impl TransportMode for Roads {
    fn networked(_timetables: &Timetables) -> bool {
        false
    }

    fn offer(config: &EconomyConfig, _timetables: &Timetables, delivery: &Delivery) -> Route {
        Route::road(travel_days(delivery.trip, config.shipment_speed))
    }

    fn demand(
        config: &EconomyConfig,
        profiles: &Profiles<Reading>,
        _actors: &Actors,
        _networks: &Networks,
        firm: &ActorView,
        good: u32,
    ) -> OperatorDemand {
        feed_demand(config, profiles, firm, good)
    }

    fn crews(_networks: &Networks, firm: &ActorView) -> u32 {
        min(carting_crews(firm), fed_crews(firm))
    }

    fn workload(firm: &ActorView) -> u32 {
        let minutes = plus(firm.cartage_minutes(), firm.unfilled()).value;
        let shift = max(firm.labor_minutes().extract(LOW_WORD), 1);
        minimum(
            CheckedTicks::ceiling_ratio(minutes, 1, shift).value,
            ticks(comptime!(MAXIMUM_CREW_CAPACITY), 0),
        )
        .extract(LOW_WORD)
    }

    fn revenue(firm: &ActorView, _control: &mut [u32]) -> Ticks {
        firm.cartage_income()
    }
}

impl TransportRuntime for Roads {
    fn haul(world: &World) -> Result<()> {
        haul(world, world.scenario.config().seed as u32)
    }
}
