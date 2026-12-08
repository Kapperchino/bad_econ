use crate::road::dispatch;
use anyhow::Result;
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
        let shift = economy.ledger.number(Field::LaborMinutes, firm);
        1 + ceildiv(
            economy.ledger.number(Field::CartageMinutes, firm),
            max(shift, 1),
        )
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
