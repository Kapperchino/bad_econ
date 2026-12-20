use crate::transport::{Delivery, Mode, Route, TransportMode, travel_days};
use crate::world::World;

use crate::*;
use anyhow::Result;
use bad_econ_compute::Device;
use bad_econ_compute::storage::codes::{Code, code_word};
use bad_econ_core::{
    system,
    system::{Clock, Group, RowId},
};
use bad_econ_domain::enterprise::EnterpriseState;
use bad_econ_domain::railway::{MAINTENANCE_TRACK_UNITS, RailCapacityField, RouteStorage};
use bad_econ_world::{
    host::{Books, Control, EconomyHost},
    tables::{Actor, Carrier, CarrierRow, Carriers, RailQuote, RailRegion, RailRoute},
};
use burn_wgpu::CubeTensor;

fn retained(tensor: &CubeTensor, words: usize) -> Option<CubeTensor> {
    (tensor.meta.num_elements() >= words).then(|| tensor.clone())
}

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
use operations::{close, dormant_demand, fuel_burned, infrastructure, record_use};
use rail_network::RouteRow;
use regional::RegionalCapacity;

pub use bad_econ_world::transport::RouteAvailability;
pub use bad_econ_world::transport::rail::{
    CompanyBuffers, CompanyRecord, CompanyRecords, Network, RailNetwork, RailNetworkLaunch,
    RailService, RailTopology, RouteCacheState,
};
pub use network::{build, build_with_stations, operating_counts, updated};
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

#[system(over = Carrier)]
fn operate_railways(carrier: CarrierRow, mut books: Books, mut control: Control, clock: Clock) {
    let mut economy = EconomyView::of(&books);
    infrastructure(
        &mut economy,
        &mut control.words,
        carrier.id().row(),
        clock.day() % comptime!(MAINTENANCE_TRACK_UNITS),
    );
}

#[system(over = RailRegion)]
fn record_dormant_demand(region: RowId, mut books: Books) {
    dormant_demand(&mut Ledger::new(&books.words, &books.config), region.row);
}

#[system(over = Actor)]
fn locate_nearest_stations(id: RowId, mut books: Books) {
    rail_network::refresh_access(&mut books.config.transport.rail, &books.actors, id.row);
}

#[system(over = Carrier, lanes = Search)]
fn flag_dirty_carriers(mut carrier: CarrierRow, carriers: Carriers, books: Books, group: Group) {
    let levels = LedgerColumn::new(&books.words, &books.config, Field::RailOperating);
    let affected = rail_network::track_changed(
        &books.config.transport.rail,
        &levels,
        &carriers,
        carrier.id().row(),
        &group,
    );
    if group.leader() {
        carrier.set_routes(Code::<RouteCacheState>::select(
            affected,
            Code::<RouteCacheState>::of(RouteCacheState::Dirty),
            Code::<RouteCacheState>::of(RouteCacheState::Clean),
        ));
    }
}

#[system(over = RailRoute, lanes = Search)]
fn draw_carrier_routes(route: RowId, mut books: Books, carriers: Carriers, group: Group) {
    let levels = LedgerColumn::new(&books.words, &books.config, Field::RailOperating);
    let route = RouteRow::of(&books.config.transport.rail, route.row);
    if route.dirty(&carriers) {
        route.draw(&mut books.config.transport.rail, &levels, &group);
    }
}

#[system(over = RailRoute, lanes = Search)]
fn price_carrier_routes(route: RowId, mut books: Books, carriers: Carriers, group: Group) {
    let route = RouteRow::of(&books.config.transport.rail, route.row);
    if route.dirty(&carriers) {
        route.price(&mut books.config.transport.rail, &group);
    }
}

#[system(over = Carrier)]
fn note_operating_track(mut carrier: CarrierRow, books: Books) {
    let levels = LedgerColumn::new(&books.words, &books.config, Field::RailOperating);
    let operating = levels.number(carrier.firm().row());
    carrier.set_operating(operating);
    if carrier.routes().is(RouteCacheState::Dirty) {
        carrier.set_quotes(Code::<RouteCacheState>::of(RouteCacheState::Dirty));
    }
}

#[system(over = RailQuote)]
fn quote_rail_routes(quote: RowId, mut books: Books, carriers: Carriers) {
    let ring = books.config.ring;
    let speed = books.config.shipment_speed;
    rail_network::refresh_quotes(
        &mut books.config.transport.rail,
        &carriers,
        ring,
        speed,
        quote.row,
    );
}

#[system(over = Carrier)]
fn complete_rail_quotes(mut carrier: CarrierRow) {
    carrier.set_quotes(Code::<RouteCacheState>::of(RouteCacheState::Clean));
}

#[system(over = Carrier)]
fn close_railways(carrier: CarrierRow, mut books: Books, mut control: Control) {
    close(
        &mut Ledger::new(&books.words, &books.config),
        &mut control.words,
        carrier.id().row(),
    );
}

enum Track {
    Unfounded,
    Planned,
    Laid,
}

impl Track {
    fn of(topology: &RailTopology) -> Self {
        match (topology.company_count, topology.nodes) {
            (0, _) => Self::Unfounded,
            (_, 0) => Self::Planned,
            _ => Self::Laid,
        }
    }
}

pub fn launch(host: &EconomyHost<'_>, stage: RailStage) {
    match (Track::of(&host.config().transport.rail.topology), stage) {
        (Track::Unfounded, _)
        | (Track::Planned, RailStage::Access | RailStage::Routes | RailStage::Quotes) => (),
        (_, RailStage::Infrastructure) => host.run(operate_railways),
        (_, RailStage::DormantDemand) => host.run(record_dormant_demand),
        (_, RailStage::Access) => host.run(locate_nearest_stations),
        (_, RailStage::Routes) => {
            host.run(flag_dirty_carriers);
            host.run(draw_carrier_routes);
            host.run(price_carrier_routes);
            host.run(note_operating_track);
        }
        (_, RailStage::Quotes) => {
            host.run(quote_rail_routes);
            host.run(complete_rail_quotes);
        }
        (_, RailStage::Close) => host.run(close_railways),
    }
}

pub fn run(world: &World, stage: RailStage) -> Result<()> {
    launch(&world.hosted()?, stage);
    Ok(())
}

pub fn refresh_quotes(world: &World) -> Result<()> {
    [RailStage::Access, RailStage::Routes, RailStage::Quotes]
        .into_iter()
        .try_for_each(|stage| run(world, stage))
}
