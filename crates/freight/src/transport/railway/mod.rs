use crate::buffers::DeviceEconomy;
use crate::configuration::Configuration;
use crate::transport::{Transport, TransportNetworks};
use crate::world::World;
use bad_econ_domain::{Scenario, State};

use crate::*;
use bad_econ_compute::Device;
use bad_econ_compute::capabilities::{Platform, SIMDGROUP_WIDTH};
use bad_econ_compute::storage::codes::code_word;
use bad_econ_compute::system::{Kernel, Partitioning};
use bad_econ_domain::enterprise::EnterpriseState;
use bad_econ_domain::railway::{RailCapacityField, RouteStorage};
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
pub mod regional;
pub mod routing;

use layout::*;
use operations::{close, dormant_demand, infrastructure, record_use};
use regional::RegionalCapacity;

pub use bad_econ_world::transport::rail::{
    CompanyBuffers, CompanyRecord, CompanyRecords, FreightBuffers, Network, RailNetwork,
    RailNetworkLaunch, RailService, RailTopology, RouteAvailability,
};
pub use network::{build, build_with_stations, operating_counts, updated};
pub use operations::{demand, offer_crew_jobs};
pub use routing::{DeliveryRequest, FreightRequest, FreightRoute};

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum RailStage {
    Infrastructure,
    DormantDemand,
    Access,
    Routes,
    Quotes,
    Close,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum RailPass {
    Infrastructure,
    DormantDemand,
    Access,
    DirtyCarriers,
    PrepareRoutes,
    Routes,
    RoutesPlane,
    Quotes,
    Inbound,
    CompleteQuotes,
    Close,
}

#[derive(CubeType, CubeLaunch)]
struct RailInput {
    state: Words,
    actors: ActorTable,
    config: EconomyConfig,
    control: Box<[u32]>,
    #[cube(comptime)]
    stage: RailPass,
}

struct RailSystem;
#[cube]
impl Kernel for RailSystem {
    type Input = RailInput;

    fn execute(mut input: RailInput, space: &Partitioning) {
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let levels = LedgerColumn::new(&input.state, &input.config, Field::RailOperating);
                match comptime!(input.stage) {
                    RailPass::Infrastructure => infrastructure(
                        &mut EconomyView::new(&input.state, &input.actors, &input.config),
                        &mut input.control,
                        &members,
                    ),
                    RailPass::DormantDemand => {
                        dormant_demand(&mut Ledger::new(&input.state, &input.config), &members)
                    }
                    RailPass::Access => rail_network::refresh_access(
                        &mut input.config.transport.rail,
                        &input.actors,
                        input.config.actors,
                        &members,
                    ),
                    RailPass::DirtyCarriers => rail_network::mark_dirty_carriers(
                        &mut input.config.transport.rail,
                        &levels,
                        &members,
                    ),
                    RailPass::PrepareRoutes => rail_network::prepare_routes(
                        &mut input.config.transport.rail,
                        &levels,
                        &members,
                    ),
                    RailPass::Routes => rail_network::rebuild_routes(
                        &mut input.config.transport.rail,
                        &levels,
                        &members,
                    ),
                    RailPass::RoutesPlane => rail_network::rebuild_routes_plane(
                        &mut input.config.transport.rail,
                        &levels,
                        &members,
                    ),
                    RailPass::Quotes => rail_network::refresh_quotes(
                        &mut input.config.transport.rail,
                        input.config.ring,
                        input.config.shipment_speed,
                        &members,
                    ),
                    RailPass::Inbound => rail_network::refresh_inbound(
                        &mut input.config.transport.rail,
                        input.config.ring,
                        &members,
                    ),
                    RailPass::CompleteQuotes => {
                        rail_network::complete_quotes(&mut input.config.transport.rail, &members)
                    }
                    RailPass::Close => close(
                        &mut Ledger::new(&input.state, &input.config),
                        &mut input.control,
                        &members,
                    ),
                }
            }
        }
    }
}

pub fn launch(
    DeviceEconomy {
        device,
        state,
        actors,
        config,
    }: DeviceEconomy<'_>,
    control: &CubeTensor,
    stage: RailStage,
) {
    let topology = &config.transport.rail.topology;
    if topology.company_count > 0 {
        let routes = match device.capabilities.platform {
            Platform::MetalSimdgroups => RailPass::RoutesPlane,
            Platform::Metal | Platform::Wgpu => RailPass::Routes,
        };
        let planned = [RailPass::DirtyCarriers, RailPass::PrepareRoutes, routes];
        let passes: &[RailPass] = match stage {
            RailStage::Infrastructure => &[RailPass::Infrastructure],
            RailStage::DormantDemand => &[RailPass::DormantDemand],
            RailStage::Access => &[RailPass::Access],
            RailStage::Routes => &planned,
            RailStage::Quotes => match topology.indexing {
                RouteStorage::Indexed => &[
                    RailPass::Quotes,
                    RailPass::Inbound,
                    RailPass::CompleteQuotes,
                ],
                RouteStorage::Dense => &[RailPass::Quotes, RailPass::CompleteQuotes],
            },
            RailStage::Close => &[RailPass::Close],
        };
        for &stage in passes {
            let count = match stage {
                RailPass::Infrastructure | RailPass::DirtyCarriers => {
                    topology.company_count * device.workgroup()
                }
                RailPass::Close => topology.company_count,
                RailPass::DormantDemand => topology.region_count,
                RailPass::Access => config.actors,
                RailPass::Routes => topology.route_rows,
                RailPass::RoutesPlane => topology.route_rows * ROUTE_PLANE,
                RailPass::Inbound => topology.nodes,
                RailPass::Quotes => topology.nodes * topology.nodes * config.ring,
                RailPass::PrepareRoutes | RailPass::CompleteQuotes => 1,
            };
            RailSystem::launch_tiled(
                device,
                Tiling::whole(ITEMS, count as usize, device.workgroup()),
                |_| RailInputLaunch {
                    state: state.buffer_arg(),
                    actors: actors.buffer_arg(),
                    config: config.launch(),
                    control: control.buffer_arg(),
                    stage,
                },
            );
        }
    }
}

pub fn run(world: &World, stage: RailStage) {
    launch(world.gpu(), &world.economy.control, stage);
}

pub fn refresh_quotes(world: &World) {
    [RailStage::Access, RailStage::Routes, RailStage::Quotes]
        .into_iter()
        .for_each(|stage| run(world, stage));
}

pub struct Railways;

impl Transport for Railways {
    fn networks(&self, device: &Device, scenario: &Scenario, state: &State) -> TransportNetworks {
        TransportNetworks {
            rail: build(device, scenario, state),
        }
    }

    fn updated(
        &self,
        networks: &TransportNetworks,
        device: &Device,
        scenario: &Scenario,
        state: &State,
    ) -> TransportNetworks {
        TransportNetworks {
            rail: updated(&networks.rail, device, scenario, state),
        }
    }
}
