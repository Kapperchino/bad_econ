use crate::transport::{Delivery, Mode, NetworkActivity, Route, travel_days};
use crate::world::World;

use crate::*;
use anyhow::Result;
use bad_econ_compute::storage::codes::{Code, code_word};
use bad_econ_core::{
    system,
    system::{Clock, Group, LaneMode, Lanes, RowId},
    table::{Link, Ref},
};
use bad_econ_domain::enterprise::EnterpriseState;
use bad_econ_domain::railway::RailCapacityField;
use bad_econ_world::{
    tables::{ActorRow, Actors, Profile, Profiles},
    transport::rail::{
        Carrier, CarrierRow, Carriers, RailQuote, RailQuoteRow, RailRoutes, RailTerms, Station,
        Stations, Stop, StopRow, Stops, Terminal, TerminalRow, TrackRights,
    },
};

pub mod freight;

pub const UNREACHABLE: u32 = u32::MAX / 4;

pub mod layout;
mod memory;
pub mod operations;
pub mod rail_network;
pub mod regional;
pub mod routing;

use layout::*;
use operations::{close_railways, fuel_burned, operate_railways, railway, record_use};
use rail_network::{RailMap, RouteTree, StopsAt, Survey};
use regional::RegionalCapacity;

pub use bad_econ_world::transport::rail::{Network, RailRegion, RouteCacheState};
pub use freight::consign;
pub use memory::memory_words;
pub use operations::{crews, demand};
pub use routing::{FreightRequest, FreightRoute};

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum RailStage {
    Infrastructure,
    Access,
    Routes,
    Quotes,
    Close,
}

#[system(over = Terminal)]
fn locate_nearest_stations(mut terminal: TerminalRow, profiles: Profiles, stations: Stations) {
    let profile = profiles.at(Ref::<Profile>::new(terminal.id().row()));
    let x = profile.x();
    let y = profile.y();
    if terminal.beyond_x() != x + 1 || terminal.y() != y {
        let station = rail_network::nearest_station(&stations, x, y);
        terminal.set_station(Ref::<Station>::new(station));
        terminal.set_distance(rail_network::station_distance(&stations, x, y, station));
        terminal.set_beyond_x(x + 1);
        terminal.set_y(y);
    }
}

#[system(over = Carrier, lanes = Search)]
fn flag_dirty_carriers(
    mut carrier: CarrierRow,
    carriers: Carriers,
    rights: TrackRights,
    actors: Actors,
    group: Group,
) {
    let unknown = carrier.routes().is(RouteCacheState::Unknown);
    let own = carrier.id().row();
    let changed = rail_network::track_changed(&carriers, &rights, &actors, own, &group);
    if group.leader() {
        carrier.set_routes(Code::<RouteCacheState>::select(
            unknown || changed,
            Code::<RouteCacheState>::of(RouteCacheState::Dirty),
            Code::<RouteCacheState>::of(RouteCacheState::Clean),
        ));
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum RouteStorage {
    Local(usize),
    Table,
}

#[bad_econ_core::parameters]
struct SearchPlan {
    #[cube(comptime)]
    storage: RouteStorage,
}

impl SearchPlan {
    fn of(world: &World) -> Self {
        let width = match world.lane_mode(Lanes::Search) {
            LaneMode::Plane => bad_econ_compute::capabilities::SIMDGROUP_WIDTH,
            LaneMode::Single | LaneMode::Shared => 1,
        };
        let count = world.rows::<Station>().div_ceil(width as usize);
        let storage = match count {
            1..=8 => RouteStorage::Local(count),
            _ => RouteStorage::Table,
        };
        Self { storage }
    }
}

#[system(over = Stop, lanes = Search)]
fn draw_carrier_routes(
    stop: StopRow,
    survey: Survey,
    mut routes: RailRoutes,
    group: Group,
    plan: SearchPlan,
) {
    let tree = RouteTree::of(&routes, &stop, survey.terms.stations);
    if tree.dirty(&survey.carriers) {
        match comptime!(plan.storage) {
            RouteStorage::Local(slots) => tree.propagate(&survey, &group, comptime!(slots)),
            RouteStorage::Table => tree.draw(&survey, &group),
        }
    }
}

#[system(over = Stop, lanes = Search)]
fn price_carrier_routes(stop: StopRow, map: RailMap, mut routes: RailRoutes, group: Group) {
    let tree = RouteTree::of(&routes, &stop, map.terms.stations);
    if tree.dirty(&map.carriers) {
        tree.price(&map, &group);
    }
}

#[system(over = Carrier)]
fn note_operating_track(mut carrier: CarrierRow, actors: Actors) {
    let operating = rail_network::operating_track(&actors, carrier.firm().target());
    carrier.set_operating(operating);
    if carrier.routes().is(RouteCacheState::Dirty) {
        carrier.set_quotes(Code::<RouteCacheState>::of(RouteCacheState::Dirty));
    }
}

#[system(over = RailQuote)]
fn quote_rail_routes(
    mut quote: RailQuoteRow,
    carriers: Carriers,
    stops: Stops,
    served: StopsAt,
    routes: RailRoutes,
    terms: RailTerms,
) {
    let row = quote.id().row();
    let limit = row % terms.ring;
    let pair = row / terms.ring;
    let origin = pair / terms.stations;
    let destination = pair % terms.stations;
    if rail_network::requoted(&carriers, &stops, &served, origin) {
        let mut selected = FreightRoute {
            days: u32::MAX,
            fee: u32::MAX,
            origin,
            destination,
            stop: ROAD,
            foreign_distance: u32::MAX,
        };
        for at in 0..served.count(origin) {
            let stop = served.nth(origin, at).row();
            let route = routing::route_to(&routes, &terms, stop, destination);
            let path = FreightRoute {
                days: travel_days(route.distance(), terms.speed),
                fee: route.fee(),
                origin,
                destination,
                stop,
                foreign_distance: route.foreign(),
            };
            if route.edge().is_some() && path.days <= limit && path.preferred_to(&selected) {
                selected.replace(&path);
            }
        }
        quote.set_stop(Link::<Stop>::stored(select(
            selected.railed(),
            selected.stop + 1,
            0,
        )));
        quote.set_days(selected.days);
        quote.set_fee(selected.fee);
        quote.set_foreign(selected.foreign_distance);
    }
}

#[system(over = Carrier)]
fn complete_rail_quotes(mut carrier: CarrierRow) {
    carrier.set_quotes(Code::<RouteCacheState>::of(RouteCacheState::Clean));
}

enum Track {
    Unfounded,
    Planned,
    Laid,
}

impl Track {
    fn of(network: Option<&Network>) -> Self {
        match network.map(|network| network.layout.stations) {
            None => Self::Unfounded,
            Some(0) => Self::Planned,
            Some(_) => Self::Laid,
        }
    }
}

pub fn run(world: &World, stage: RailStage) {
    let day = world.play();
    match (Track::of(world.config().railway.as_ref()), stage) {
        (Track::Unfounded, _)
        | (Track::Planned, RailStage::Access | RailStage::Routes | RailStage::Quotes) => &day,
        (_, RailStage::Infrastructure) => day.run(operate_railways),
        (_, RailStage::Access) => day.run(locate_nearest_stations),
        (_, RailStage::Routes) => day
            .lend::<SearchPlan>(|| SearchPlan::of(world).launch())
            .run(flag_dirty_carriers)
            .run(note_operating_track)
            .run(draw_carrier_routes)
            .run(price_carrier_routes),
        (_, RailStage::Quotes) => day.run(quote_rail_routes).run(complete_rail_quotes),
        (_, RailStage::Close) => day.run(close_railways),
    };
}

pub fn refresh_quotes(world: &World) {
    [RailStage::Access, RailStage::Routes, RailStage::Quotes]
        .into_iter()
        .for_each(|stage| run(world, stage));
}

pub fn open_trade(world: &mut World) -> Result<NetworkActivity> {
    let railway = world.config().railway.as_ref();
    let carriers = railway.map(|_| world.read::<Carrier>()).transpose()?;
    let activity = match carriers {
        Some(carriers) if (0..carriers.cells.rows).any(|row| carriers.operating(row) != 0) => {
            NetworkActivity::Active
        }
        _ => NetworkActivity::Dormant,
    };
    world.announce_routes(activity);
    Ok(activity)
}

pub fn close_trade(world: &mut World) {
    world.announce_routes(NetworkActivity::Active);
}

#[cfg(test)]
mod tests {
    use super::*;
    use bad_econ_compute::testing::device;
    use bad_econ_domain::{Experiment, Position, Scenario, railway::RailSegment};
    use bad_econ_world::{configuration::Configured, transport::rail::RailRoute, world::Opening};

    #[test]
    fn local_search_matches_table_routes_across_lane_boundaries_on_gpu() -> Result<()> {
        let device = device(64)?;
        let mut config = Scenario::industrial(1024, 42, Experiment::Baseline)?
            .config()
            .clone();
        let company = config.railway.companies[0].firm;
        config.railway.connections.clear();
        config.railway.segments = std::iter::once(RailSegment {
            company,
            from: Position { x: 0, y: 0 },
            to: Position { x: 33, y: 0 },
        })
        .chain((0..64).map(|x| RailSegment {
            company,
            from: Position { x, y: 0 },
            to: Position { x: x + 1, y: 0 },
        }))
        .collect();
        let scenario = Scenario::new(config)?;
        let mut state = scenario.initial()?;
        let firm = scenario.row_of(company).expect("railway operator").0;
        state.set(Field::RailBuilt, firm, 65);
        state.set(Field::RailOperating, firm, 64);
        let world = World::new(
            &device,
            Opening {
                config: Configured::new(&device, &scenario, &state),
                capacity: state.actors.len(),
                balances: Vec::new(),
                scenario,
                state,
            },
        )?;
        let plan = SearchPlan::of(&world);
        if world.lane_mode(Lanes::Search) == LaneMode::Plane {
            assert_eq!(plan.storage, RouteStorage::Local(3));
        }
        world
            .play()
            .tune(plan)
            .run(flag_dirty_carriers)
            .run(note_operating_track)
            .run(draw_carrier_routes);
        world.check()?;
        let routes = world.read::<RailRoute>()?;
        assert_eq!(routes.edge(33), Some(0));
        assert_eq!(routes.distance(63), 63);
        assert_eq!(routes.distance(64), UNREACHABLE);
        assert_eq!(routes.edge(64), None);
        world
            .play()
            .tune(SearchPlan {
                storage: RouteStorage::Table,
            })
            .run(draw_carrier_routes);
        world.check()?;
        assert_eq!(routes, world.read::<RailRoute>()?);
        Ok(())
    }
}
