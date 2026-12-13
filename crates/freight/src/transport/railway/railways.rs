use super::*;
use crate::subsystem::Trace;
use crate::transport::{
    BookingExecution, BookingPlan, BookingProgress, BookingStorage, NetworkActivity,
    RouteAvailability, TradeBooking, TradeSession, TransportRuntime, TransportStage,
};
use anyhow::Result;
use bad_econ_domain::Scenario;
use freight::{ClaimStorage, FreightTrade};

pub struct Railways;

#[cube]
impl TransportMode for Railways {
    fn networked(config: &EconomyConfig) -> bool {
        rail_network::has_routes(&config.transport.rail)
    }

    fn access(config: &EconomyConfig, actor: u32) -> u32 {
        rail_network::station_access(&config.transport.rail, actor, StationAccess::DISTANCE)
    }

    fn bound_days(config: &EconomyConfig, access: u32) -> u32 {
        ceildiv(access, config.shipment_speed) + 1
    }

    fn offer(config: &EconomyConfig, delivery: &Delivery) -> Route {
        FreightRequest::delivery(config, delivery).offer(config)
    }

    fn may_book(config: &EconomyConfig, delivery: &Delivery) -> bool {
        FreightRequest::delivery(config, delivery).may_book(config, delivery.buyer)
    }

    fn demand(economy: &mut EconomyView<'_>, actor: u32, good: u32) -> Ticks {
        demand(economy, actor, good)
    }

    fn crews(economy: &EconomyView<'_>, firm: u32) -> u32 {
        let config = economy.ledger.config;
        let built = economy.ledger.number(Field::RailBuilt, firm);
        let mut segments = 0;
        for company in 0..config.transport.rail.company_count {
            if rail_network::company(&config.transport.rail, company, CompanyRecord::FIRM) == firm {
                segments += rail_network::owned_segments(&config.transport.rail, company).len();
            }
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
    fn run(world: &World, stage: TransportStage) -> Result<()> {
        match stage {
            TransportStage::Quotes => refresh_quotes(world),
            TransportStage::Operations => super::run(world, RailStage::Infrastructure),
            TransportStage::Close => super::run(world, RailStage::Close),
        }
    }

    fn open_trade(world: &mut World, session: TradeSession) -> Result<NetworkActivity> {
        let activity = match world.scenario.config().railway.companies.len() {
            0 => NetworkActivity::Dormant,
            _ => observed(operating_counts(
                &world.economy.config.transport.rail,
                &world.device,
            )?),
        };
        if let (NetworkActivity::Active, BookingExecution::Buffered, Trace::Discard) =
            (activity, session.execution, session.trace)
        {
            freight::reserve_active_market(&world.device, &mut world.economy.config)?;
        }
        world
            .economy
            .config
            .transport
            .rail
            .replace_route_availability(activity.availability());
        Ok(activity)
    }

    fn close_trade(world: &mut World, session: TradeSession) -> Result<()> {
        if let (BookingExecution::Buffered, Trace::Discard) = (session.execution, session.trace) {
            super::run(world, RailStage::DormantDemand)?;
        }
        world
            .economy
            .config
            .transport
            .rail
            .replace_route_availability(RouteAvailability::Available);
        Ok(())
    }

    fn booking(scenario: &Scenario) -> BookingPlan {
        match scenario.config().railway.companies.len() {
            0 => BookingPlan::Skipped,
            _ => BookingPlan::Booked,
        }
    }

    fn plan(world: &World, trade: &TradeBooking<'_>) -> BookingPlan {
        FreightTrade::new(trade)
            .execution(world)
            .map_or(BookingPlan::Skipped, |_| BookingPlan::Booked)
    }

    fn snapshot(world: &World, trade: &TradeBooking<'_>) -> Result<()> {
        FreightTrade::new(trade).snapshot(world)
    }

    fn book(world: &mut World, trade: &TradeBooking<'_>) -> Result<()> {
        FreightTrade::new(trade).book(world)
    }

    fn finish(world: &mut World, trade: &TradeBooking<'_>) -> Result<BookingProgress> {
        match Self::booking(&world.scenario) {
            BookingPlan::Booked => FreightTrade::new(trade).finish(world),
            BookingPlan::Skipped => Ok(BookingProgress::Exhausted),
        }
    }

    fn storage(config: &Configuration) -> BookingStorage {
        match ClaimStorage::new(config) {
            ClaimStorage::Allocated => BookingStorage::Allocated,
            ClaimStorage::Unallocated => BookingStorage::Unallocated,
        }
    }

    fn reserve(world: &mut World, bookings: u64) -> Result<()> {
        freight::reserve_claims_for_replay(&world.device, &mut world.economy.config, bookings)
    }

    fn memory_words(scenario: &Scenario, actors: u64) -> u64 {
        memory_words(scenario, actors)
    }
}

fn observed(counts: Vec<u32>) -> NetworkActivity {
    counts
        .into_iter()
        .find(|&count| count != 0)
        .map_or(NetworkActivity::Dormant, |_| NetworkActivity::Active)
}

fn memory_words(scenario: &Scenario, actors: u64) -> u64 {
    let config = scenario.config();
    match config.railway.companies.as_slice() {
        [] => 0,
        companies => {
            let companies = companies.len() as u64;
            let stations = config.railway.stations().len() as u64;
            let growth = (actors / 64).next_power_of_two().clamp(64, 16_384);
            let freight_actors = (actors + growth).next_multiple_of(growth);
            (freight_actors + scenario.rail_geography().regions.len() as u64)
                * (freight::FREIGHT_RESOURCE_WORDS + 2) as u64
                + freight_actors
                    * (freight::FREIGHT_ACCOUNT_WORDS
                        + freight::FREIGHT_BOOKING_WORDS
                        + freight::FREIGHT_QUEUE_WORDS
                        + 4
                        + 2 * (freight::FREIGHT_CLAIM_WORDS + freight::FREIGHT_CLAIM_SORT_WORDS))
                        as u64
                + match config.railway.route_storage(stations as usize) {
                    RouteStorage::Indexed => {
                        let rows = config.railway.route_origins();
                        (rows as u64 + 1) * stations * RAIL_ROUTE_WORDS as u64
                            + companies * stations
                            + rows as u64
                            + stations
                    }
                    RouteStorage::Dense => companies * stations.pow(2) * RAIL_ROUTE_WORDS as u64,
                }
                + freight::freight_share_words(
                    scenario.rail_geography().regions.len() + companies as usize,
                ) as u64
                + 4 * stations.pow(2) * scenario.ring() as u64
                + companies.pow(2)
                + 2 * companies
                + 2
                + stations
                + 1
                + 2 * config.railway.segments.len() as u64
                + freight::FREIGHT_DISPATCH_WORDS as u64
                + freight::FREIGHT_PROGRESS_WORDS as u64
                + freight::FREIGHT_FUSED_WORDS as u64
                + freight::FREIGHT_TALLY_WORDS as u64
        }
    }
}
