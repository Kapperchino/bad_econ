use crate::configuration::Configuration;
use crate::transport::{Delivery, Mode, Route, TransportMode, travel_days};
use crate::world::World;

use crate::*;
use anyhow::Result;
use bad_econ_compute::Device;
use bad_econ_compute::capabilities::{Platform, SIMDGROUP_WIDTH};
use bad_econ_compute::storage::codes::code_word;
use bad_econ_core::{system, system::Clock};
use bad_econ_domain::enterprise::EnterpriseState;
use bad_econ_domain::railway::{MAINTENANCE_TRACK_UNITS, RailCapacityField, RouteStorage};
use bad_econ_world::{
    host::{Books, Control, EconomyHost},
    tables::actor,
};
use burn_wgpu::CubeTensor;

fn retained(tensor: &CubeTensor, words: usize) -> Option<CubeTensor> {
    (tensor.meta.num_elements() >= words).then(|| tensor.clone())
}

pub mod freight;

pub const UNREACHABLE: u32 = u32::MAX / 4;
const ROUTE_PLANE: u32 = SIMDGROUP_WIDTH;

pub mod layout;
pub mod network;
pub mod operations;
pub mod rail_network;
mod railways;
pub mod regional;
pub mod routing;

use layout::*;
use operations::{close, dormant_demand, infrastructure, record_use};
use regional::RegionalCapacity;

pub use bad_econ_world::transport::RouteAvailability;
pub use bad_econ_world::transport::rail::{
    CompanyBuffers, CompanyRecord, CompanyRecords, FreightBuffers, Network, RailNetwork,
    RailNetworkLaunch, RailService, RailTopology,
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

#[system(threads)]
#[access(
    reads(
        Actor::enterprise_model,
        Actor::enterprise_status,
        Actor::labor_minutes,
        Actor::occupied_plots,
        Actor::output_ticks,
        Actor::plan,
        Actor::slots
    ),
    writes(
        Actor::crew_minutes,
        Actor::goods_used,
        Actor::inventory,
        Actor::produced,
        Actor::rail_built,
        Actor::rail_capacity,
        Actor::rail_ledger,
        Actor::rail_operating,
        Actor::rail_revenue,
        Actor::unscaled_produced,
        Actor::used
    )
)]
fn operate_railways(books: Books, mut control: Control, clock: Clock, members: Members) {
    let mut economy = EconomyView::of(&books);
    infrastructure(
        &mut economy,
        &mut control.words,
        &members,
        clock.day() % comptime!(MAINTENANCE_TRACK_UNITS),
    );
}

#[system(threads)]
#[access(reads(Actor::inventory), writes(Actor::rail_ledger))]
fn record_dormant_demand(books: Books, members: Members) {
    dormant_demand(&mut Ledger::new(&books.words, &books.config), &members);
}

#[system(threads)]
fn locate_nearest_stations(mut books: Books, members: Members) {
    rail_network::refresh_access(
        &mut books.config.transport.rail,
        &books.actors,
        books.config.actors,
        &members,
    );
}

#[system(threads)]
#[access(reads(Actor::rail_operating))]
fn flag_dirty_carriers(mut books: Books, members: Members) {
    let levels = LedgerColumn::new(&books.words, &books.config, Field::RailOperating);
    rail_network::mark_dirty_carriers(&mut books.config.transport.rail, &levels, &members);
}

#[system(threads)]
#[access(reads(Actor::rail_operating))]
fn prepare_carrier_routes(mut books: Books, members: Members) {
    let levels = LedgerColumn::new(&books.words, &books.config, Field::RailOperating);
    rail_network::prepare_routes(&mut books.config.transport.rail, &levels, &members);
}

#[system(threads)]
#[access(reads(Actor::rail_operating))]
fn rebuild_carrier_routes(mut books: Books, members: Members) {
    let levels = LedgerColumn::new(&books.words, &books.config, Field::RailOperating);
    rail_network::rebuild_routes(&mut books.config.transport.rail, &levels, &members);
}

#[system(threads)]
#[access(reads(Actor::rail_operating))]
fn rebuild_carrier_routes_in_planes(mut books: Books, members: Members) {
    let levels = LedgerColumn::new(&books.words, &books.config, Field::RailOperating);
    rail_network::rebuild_routes_plane(&mut books.config.transport.rail, &levels, &members);
}

#[system(threads)]
fn quote_rail_routes(mut books: Books, members: Members) {
    rail_network::refresh_quotes(
        &mut books.config.transport.rail,
        books.config.ring,
        books.config.shipment_speed,
        &members,
    );
}

#[system(threads)]
fn mark_inbound_stations(mut books: Books, members: Members) {
    rail_network::refresh_inbound(
        &mut books.config.transport.rail,
        books.config.ring,
        &members,
    );
}

#[system(threads)]
fn complete_rail_quotes(mut books: Books, members: Members) {
    rail_network::complete_quotes(&mut books.config.transport.rail, &members);
}

#[system(threads)]
#[access(
    reads(Actor::enterprise_status),
    writes(
        Actor::goods_used,
        Actor::inventory,
        Actor::rail_ledger,
        Actor::rail_operating,
        Actor::used
    )
)]
fn close_railways(books: Books, mut control: Control, members: Members) {
    close(
        &mut Ledger::new(&books.words, &books.config),
        &mut control.words,
        &members,
    );
}

pub fn launch(host: &EconomyHost<'_>, stage: RailStage) {
    let device = host.device();
    let config = host.config();
    let topology = &config.transport.rail.topology;
    let workgroup = device.workgroup();
    let tiled = |count: u32| Tiling::whole(ITEMS, count as usize, workgroup);
    if topology.company_count > 0 {
        match stage {
            RailStage::Infrastructure => {
                host.run_tiled(operate_railways, tiled(topology.company_count * workgroup))
            }
            RailStage::DormantDemand => {
                host.run_tiled(record_dormant_demand, tiled(topology.region_count))
            }
            RailStage::Access => host.run_tiled(locate_nearest_stations, tiled(config.actors)),
            RailStage::Routes => {
                host.run_tiled(
                    flag_dirty_carriers,
                    tiled(topology.company_count * workgroup),
                );
                host.run_tiled(prepare_carrier_routes, tiled(1));
                match device.capabilities.platform {
                    Platform::MetalSimdgroups => host.run_tiled(
                        rebuild_carrier_routes_in_planes,
                        tiled(topology.route_rows * ROUTE_PLANE),
                    ),
                    Platform::Metal | Platform::Wgpu => {
                        host.run_tiled(rebuild_carrier_routes, tiled(topology.route_rows))
                    }
                }
            }
            RailStage::Quotes => {
                host.run_tiled(
                    quote_rail_routes,
                    tiled(topology.nodes * topology.nodes * config.ring),
                );
                match topology.indexing {
                    RouteStorage::Indexed => {
                        host.run_tiled(mark_inbound_stations, tiled(topology.nodes))
                    }
                    RouteStorage::Dense => (),
                }
                host.run_tiled(complete_rail_quotes, tiled(1));
            }
            RailStage::Close => host.run_tiled(close_railways, tiled(topology.company_count)),
        }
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
