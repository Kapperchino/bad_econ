use crate::transport::{Delivery, Mode, Route, TransportMode, travel_days};
use crate::world::World;

use crate::*;
use anyhow::Result;
use bad_econ_compute::Device;
use bad_econ_compute::storage::codes::{Code, code_word};
use bad_econ_core::{
    system,
    system::{Clock, Group, RowId},
    table::{Link, Ref, Unique},
};
use bad_econ_domain::enterprise::EnterpriseState;
use bad_econ_domain::railway::{MAINTENANCE_TRACK_UNITS, RailCapacityField};
use bad_econ_world::{
    tables::{Actor, ActorRow, Actors, Profile, Profiles},
    transport::rail::{
        Carrier, CarrierRow, Carriers, RailQuote, RailQuoteRow, RailRoutes, RailTerms, Station,
        Stations, Stop, StopRow, Stops, Terminal, TerminalRow, TrackRights, Tracks,
    },
};

pub mod freight;

pub const UNREACHABLE: u32 = u32::MAX / 4;

pub mod layout;
pub mod network;
pub mod operations;
pub mod rail_network;
mod railways;
pub mod regional;
pub mod routing;

use layout::*;
use operations::{close, dormant_demand, fuel_burned, infrastructure, railway, record_use};
use rail_network::{RailMap, RouteTree, StopsAt, Survey};
use regional::RegionalCapacity;

pub use bad_econ_world::transport::RouteAvailability;
pub use bad_econ_world::transport::rail::{Network, RailRegion, RouteCacheState};
pub use network::{build, updated};
pub use operations::demand;
pub use railways::Railways;
pub use routing::{FreightRequest, FreightRoute};

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum RailStage {
    Infrastructure,
    DormantDemand,
    Access,
    Routes,
    Quotes,
    Close,
}

#[cube]
fn operator(actors: &Actors, carrier: &CarrierRow) -> ActorRow {
    actors.claim(Unique::<Actor>::assume(carrier.firm()))
}

#[system(over = Carrier)]
fn operate_railways(
    carrier: CarrierRow,
    tracks: Tracks,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    clock: Clock,
) {
    infrastructure(
        &config,
        &profiles,
        &mut operator(&actors, &carrier),
        &actors,
        &tracks,
        carrier.id().row(),
        clock.day() % comptime!(MAINTENANCE_TRACK_UNITS),
    );
}

#[system(over = RailRegion)]
fn record_dormant_demand(region: RowId, terms: RailTerms, actors: Actors) {
    let capacity = RegionalCapacity::new(&terms, region.row);
    dormant_demand(
        &mut actors.claim(Unique::<Actor>::assume(capacity.holder())),
        &capacity,
        &terms,
    );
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

#[system(over = Stop, lanes = Search)]
fn draw_carrier_routes(stop: StopRow, survey: Survey, mut routes: RailRoutes, group: Group) {
    let tree = RouteTree::of(&routes, &stop, survey.terms.stations);
    if tree.dirty(&survey.carriers) {
        tree.draw(&survey, &group);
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
    let operating = rail_network::operating_track(&actors, carrier.firm());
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

#[system(over = Carrier)]
fn close_railways(carrier: CarrierRow, tracks: Tracks, actors: Actors) {
    close(
        &mut operator(&actors, &carrier),
        &actors,
        &tracks,
        carrier.id().row(),
    );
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
    match (Track::of(world.config().transport.rail.as_ref()), stage) {
        (Track::Unfounded, _)
        | (Track::Planned, RailStage::Access | RailStage::Routes | RailStage::Quotes) => &day,
        (_, RailStage::Infrastructure) => day.run(operate_railways),
        (_, RailStage::DormantDemand) => day.run(record_dormant_demand),
        (_, RailStage::Access) => day.run(locate_nearest_stations),
        (_, RailStage::Routes) => day
            .run(flag_dirty_carriers)
            .run(draw_carrier_routes)
            .run(price_carrier_routes)
            .run(note_operating_track),
        (_, RailStage::Quotes) => day.run(quote_rail_routes).run(complete_rail_quotes),
        (_, RailStage::Close) => day.run(close_railways),
    };
}

pub fn refresh_quotes(world: &World) {
    [RailStage::Access, RailStage::Routes, RailStage::Quotes]
        .into_iter()
        .for_each(|stage| run(world, stage));
}
