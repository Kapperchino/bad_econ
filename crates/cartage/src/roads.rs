use crate::road::dispatch;
use anyhow::Result;
use bad_econ_domain::railway::MAXIMUM_CREW_CAPACITY;
use bad_econ_world::transport::{
    Delivery, HaulBuffers, Route, TransportMode, TransportRuntime, travel_days,
};
use bad_econ_world::world::World;
use bad_econ_world::*;

pub struct Roads;

#[cube]
impl TransportMode for Roads {
    fn networked(_config: &EconomyConfig) -> bool {
        false
    }

    fn access(_config: &EconomyConfig, _actor: u32) -> u32 {
        0u32
    }

    fn bound_days(config: &EconomyConfig, access: u32) -> u32 {
        travel_days(access, config.shipment_speed)
    }

    fn offer(config: &EconomyConfig, delivery: &Delivery) -> Route {
        Route::road(travel_days(delivery.trip, config.shipment_speed))
    }

    fn may_book(_config: &EconomyConfig, _delivery: &Delivery) -> bool {
        false
    }

    fn demand(_economy: &mut EconomyView<'_>, _actor: u32, _good: u32) -> Ticks {
        zero()
    }

    fn crews(economy: &EconomyView<'_>, firm: u32) -> u32 {
        1 + min(
            economy.ledger.number(Field::Demand, firm),
            comptime!(MAXIMUM_CREW_CAPACITY),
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
    fn haul(world: &World, buffers: HaulBuffers<'_>) -> Result<()> {
        dispatch(
            world.gpu(),
            &world.economy.control,
            world.clock.kernel_day()?,
            world.scenario.config().seed,
            buffers.manifest,
            buffers.roster,
        );
        Ok(())
    }
}
