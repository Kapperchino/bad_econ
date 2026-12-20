use crate::haulage::haul;
use crate::road::{carting_crews, fed_crews, feed_demand};
use anyhow::Result;
use bad_econ_domain::railway::MAXIMUM_CREW_CAPACITY;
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
        economy: &EconomyView<'_>,
        _networks: &Networks,
        actor: u32,
        good: u32,
    ) -> OperatorDemand {
        feed_demand(economy, actor, good)
    }

    fn crews(economy: &EconomyView<'_>, _networks: &Networks, firm: u32) -> u32 {
        min(
            carting_crews(economy, firm),
            fed_crews(&economy.ledger, firm),
        )
    }

    fn workload(economy: &EconomyView<'_>, firm: u32) -> u32 {
        let minutes = plus(
            economy.ledger.value(Field::CartageMinutes, firm),
            economy.ledger.value(Field::Unfilled, firm),
        )
        .value;
        let shift = max(economy.ledger.number(Field::LaborMinutes, firm), 1);
        minimum(
            CheckedTicks::ceiling_ratio(minutes, 1, shift).value,
            ticks(comptime!(MAXIMUM_CREW_CAPACITY), 0),
        )
        .extract(LOW_WORD)
    }

    fn revenue(ledger: &Ledger<'_>, _control: &mut [u32], firm: u32) -> Ticks {
        ledger.value(Field::CartageIncome, firm)
    }
}

impl TransportRuntime for Roads {
    fn haul(world: &World) -> Result<()> {
        haul(world, world.scenario.config().seed as u32)
    }
}
