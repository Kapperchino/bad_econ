use super::*;
use crate::transport::{
    BookingPlan, NetworkActivity, OperatorDemand, RouteAvailability, TradeBooking,
    TransportRuntime, TransportStage,
};
use anyhow::Result;
use bad_econ_domain::Scenario;
use bad_econ_world::transport::{
    Networks, Timetables,
    rail::{RailRoute, Segment, Station, TrackRight},
};

pub struct Railways;

#[cube]
impl TransportMode for Railways {
    fn networked(timetables: &Timetables) -> bool {
        let mut serves = false;
        #[comptime]
        match timetables {
            ComptimeOption::Some(timetable) => serves = timetable.serves(),
            ComptimeOption::None => (),
        }
        serves
    }

    fn offer(config: &EconomyConfig, timetables: &Timetables, delivery: &Delivery) -> Route {
        let mut route = Route::road(travel_days(delivery.trip, config.shipment_speed));
        #[comptime]
        match timetables {
            ComptimeOption::Some(timetable) => {
                route.replace(
                    &FreightRequest::delivery(config, timetable, delivery)
                        .quoted(timetable)
                        .route(),
                );
            }
            ComptimeOption::None => (),
        }
        route
    }

    fn demand(
        economy: &EconomyView<'_>,
        networks: &Networks,
        actor: u32,
        good: u32,
    ) -> OperatorDemand {
        let mut wanted = zero();
        #[comptime]
        match networks {
            ComptimeOption::Some(tracks) => wanted = demand(economy, tracks, actor, good),
            ComptimeOption::None => (),
        }
        OperatorDemand::deferrable(wanted)
    }

    fn crews(economy: &EconomyView<'_>, networks: &Networks, firm: u32) -> u32 {
        let built = economy.ledger.number(Field::RailBuilt, firm);
        let mut segments = 0;
        #[comptime]
        match networks {
            ComptimeOption::Some(tracks) => {
                for carrier in 0..tracks.carriers.count() {
                    if tracks.firm(carrier) == firm {
                        segments += tracks.laid.count(carrier);
                    }
                }
            }
            ComptimeOption::None => (),
        }
        ceildiv(
            built,
            comptime!(bad_econ_domain::railway::SEGMENTS_PER_CREW),
        ) + u32::cast_from(segments > built)
    }

    fn workload(_economy: &EconomyView<'_>, _firm: u32) -> u32 {
        0u32
    }

    fn revenue(ledger: &Ledger<'_>, _control: &mut [u32], firm: u32) -> Ticks {
        ledger.value(Field::RailRevenue, firm)
    }
}

impl TransportRuntime for Railways {
    fn run(world: &World, stage: TransportStage) {
        match stage {
            TransportStage::Quotes => refresh_quotes(world),
            TransportStage::Operations => super::run(world, RailStage::Infrastructure),
            TransportStage::Close => super::run(world, RailStage::Close),
        }
    }

    fn open_trade(world: &mut World) -> Result<NetworkActivity> {
        let activity = match &world.config().transport.rail {
            None => NetworkActivity::Dormant,
            Some(_) => activity(world)?,
        };
        world.announce_routes(activity.availability());
        Ok(activity)
    }

    fn close_trade(world: &mut World) {
        super::run(world, RailStage::DormantDemand);
        world.announce_routes(RouteAvailability::Available);
    }

    fn booking(scenario: &Scenario) -> BookingPlan {
        match scenario.config().railway.companies.len() {
            0 => BookingPlan::Skipped,
            _ => BookingPlan::Booked,
        }
    }

    fn consign(world: &mut World, trade: &TradeBooking<'_>) -> Result<()> {
        let rail = world.config().transport.rail.as_ref();
        match rail.map(|network| network.availability) {
            Some(RouteAvailability::Available) => freight::consign(world, trade),
            Some(RouteAvailability::Dormant) | None => Ok(()),
        }
    }

    fn memory_words(scenario: &Scenario, actors: u64) -> u64 {
        memory_words(scenario, actors)
    }
}

fn activity(world: &World) -> Result<NetworkActivity> {
    let carriers = world.read::<Carrier>()?;
    let running = (0..carriers.cells.rows).any(|row| carriers.operating(row) != 0);
    Ok(match running {
        true => NetworkActivity::Active,
        false => NetworkActivity::Dormant,
    })
}

fn memory_words(scenario: &Scenario, actors: u64) -> u64 {
    let config = scenario.config();
    match config.railway.companies.as_slice() {
        [] => 0,
        companies => {
            let companies = companies.len() as u64;
            let stations = config.railway.stations().len() as u64;
            let stops = config.railway.route_origins() as u64;
            let segments = config.railway.segments.len() as u64;
            let regions = scenario.rail_geography().regions.len() as u64;
            let growth = (actors / 64).next_power_of_two().clamp(64, 16_384);
            let freight_actors = (actors + growth).next_multiple_of(growth);
            let saved = freight_actors * freight::row_words::<Terminal>()
                + companies * freight::row_words::<Carrier>()
                + stops * stations * freight::row_words::<RailRoute>()
                + stations.pow(2) * scenario.ring() as u64 * freight::row_words::<RailQuote>();
            freight::memory_words(freight_actors, regions)
                + 2 * saved
                + companies.pow(2) * freight::row_words::<TrackRight>()
                + stations * freight::row_words::<Station>()
                + stops * freight::row_words::<Stop>()
                + segments * freight::row_words::<Segment>()
                + regions * freight::row_words::<RailRegion>()
        }
    }
}
