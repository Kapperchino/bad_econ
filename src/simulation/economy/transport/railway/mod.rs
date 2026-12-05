use crate::domain::enterprise::EnterpriseState;
use crate::domain::railway::{RailCapacityField, RouteStorage};
use crate::simulation::DeviceEconomy;
use crate::simulation::capabilities::{Backend, PlaneWidth};
use crate::simulation::economy::*;
use crate::simulation::storage::codes::code_word;
use crate::simulation::system::{Kernel, Partitioning};
use crate::simulation::{Device, economy::configuration::Configuration};
use burn_wgpu::CubeTensor;

#[cfg(test)]
mod tests;

fn retained(tensor: &CubeTensor, words: usize) -> Option<CubeTensor> {
    (tensor.meta.num_elements() >= words).then(|| tensor.clone())
}

pub(in crate::simulation) mod settlement;

const UNREACHABLE: u32 = u32::MAX / 4;
const ROUTE_PLANE: u32 = 32;

mod layout;
mod network;
mod operations;
mod regional;
mod route_table;
mod routing;

use layout::*;
use network::RailNetworkExpand;
use operations::{close, dormant_demand, infrastructure, record_use};
use regional::RegionalCapacity;

pub(in crate::simulation) use network::RouteAvailability;
pub use network::{Network, RailNetwork, RailSettings};
pub(in crate::simulation::economy) use operations::{demand, offer_crew_jobs};
pub(in crate::simulation::economy) use routing::{DeliveryRequest, FreightRequest, FreightRoute};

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
    state: Box<[u32]>,
    actors: Box<[u32]>,
    config: EconomySettings,
    control: Box<[Atomic<u32>]>,
    #[cube(comptime)]
    stage: RailPass,
}

#[derive(CubeType)]
struct RailTiles {
    state: Words,
    actors: ActorTable,
    config: EconomyConfig,
    control: Box<[Atomic<u32>]>,
    #[cube(comptime)]
    stage: RailPass,
}

#[cube]
impl RailTiles {
    fn of(input: RailInput) -> RailTiles {
        RailTiles {
            state: Words::buffer(&input.state),
            actors: ActorTable::buffer(&input.actors),
            config: EconomyConfig::of(input.config),
            control: input.control,
            stage: comptime!(input.stage),
        }
    }
}

struct RailSystem;
#[cube]
impl Kernel for RailSystem {
    type Input = RailInput;

    fn execute(input: RailInput, space: &Partitioning) {
        let mut input = RailTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let levels = LedgerColumn::new(&input.state, &input.config, Field::RailOperating);
                match comptime!(input.stage) {
                    RailPass::Infrastructure => infrastructure(
                        &mut EconomyView::new(&input.state, &input.actors, &input.config),
                        &input.control,
                        &members,
                    ),
                    RailPass::DormantDemand => {
                        dormant_demand(&mut Ledger::new(&input.state, &input.config), &members)
                    }
                    RailPass::Access => input.config.railway.refresh_access(
                        &input.actors,
                        input.config.actors,
                        &members,
                    ),
                    RailPass::DirtyCarriers => {
                        input.config.railway.mark_dirty_carriers(&levels, &members)
                    }
                    RailPass::PrepareRoutes => {
                        input.config.railway.prepare_routes(&levels, &members)
                    }
                    RailPass::Routes => input.config.railway.rebuild_routes(&levels, &members),
                    RailPass::RoutesPlane => {
                        input.config.railway.rebuild_routes_plane(&levels, &members)
                    }
                    RailPass::Quotes => input.config.railway.refresh_quotes(
                        input.config.ring,
                        input.config.shipment_speed,
                        &members,
                    ),
                    RailPass::Inbound => input
                        .config
                        .railway
                        .refresh_inbound(input.config.ring, &members),
                    RailPass::CompleteQuotes => input.config.railway.complete_quotes(&members),
                    RailPass::Close => close(
                        &mut Ledger::new(&input.state, &input.config),
                        &input.control,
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
    let topology = &config.railway.topology;
    if topology.company_count > 0 {
        let routes = match (
            device.capabilities.backend,
            device.capabilities.plane_width(),
        ) {
            (Backend::Metal, PlaneWidth::Fixed(ROUTE_PLANE)) => RailPass::RoutesPlane,
            _ => RailPass::Routes,
        };
        let planned = [RailPass::DirtyCarriers, RailPass::PrepareRoutes, routes];
        let passes: &[RailPass] = match stage {
            RailStage::Infrastructure => &[RailPass::Infrastructure],
            RailStage::DormantDemand => &[RailPass::DormantDemand],
            RailStage::Access => &[RailPass::Access],
            RailStage::Routes => &planned,
            RailStage::Quotes => match topology.indexing {
                RouteIndexing::Indexed => &[
                    RailPass::Quotes,
                    RailPass::Inbound,
                    RailPass::CompleteQuotes,
                ],
                RouteIndexing::Dense => &[RailPass::Quotes, RailPass::CompleteQuotes],
            },
            RailStage::Close => &[RailPass::Close],
        };
        for &stage in passes {
            let count = match stage {
                RailPass::Infrastructure | RailPass::DirtyCarriers => {
                    topology.company_count * device.workgroup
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
                Tiling::whole(ITEMS, count as usize, device.workgroup),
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
