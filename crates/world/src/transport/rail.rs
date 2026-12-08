use bad_econ_compute::Device;
use bad_econ_compute::storage::rows::word_layout;
use bad_econ_compute::storage::tiles::Words;
use bad_econ_compute::system::AsBufferArg;
use bad_econ_domain::Identity;
use bad_econ_domain::railway::RouteStorage;
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum RailService {
    Absent,
    Operating,
}

#[derive(CubeType, CubeLaunch)]
pub struct RailNetwork {
    #[cube(comptime)]
    pub service: RailService,
    #[cube(comptime)]
    pub indexing: RouteStorage,
    pub route_nodes: u32,
    pub nodes: u32,
    pub route_index: u32,
    pub route_rows: u32,
    pub company_count: u32,
    pub segment_count: u32,
    pub speed_multiplier: u32,
    pub length_unit: u32,
    pub stations: Words,
    pub access: Words,
    pub companies: Words,
    pub station_companies: Words,
    pub access_rights: Words,
    pub segments: Words,
    pub materials: Words,
    pub routes: Words,
    pub quotes: Words,
    pub regions: Words,
    pub segment_regions: Words,
    pub region_count: u32,
    pub region_base: u32,
    pub region_blocks: u32,
    pub initial_actors: u32,
    pub units_per_level: u32,
}

#[derive(Clone)]
pub struct RailTopology {
    pub indexing: RouteStorage,
    pub nodes: u32,
    pub route_index: u32,
    pub route_rows: u32,
    pub company_count: u32,
    pub segment_count: u32,
    pub speed_multiplier: u32,
    pub length_unit: u32,
    pub stations: CubeTensor,
    pub station_companies: CubeTensor,
    pub segments: CubeTensor,
    pub materials: CubeTensor,
    pub routes: CubeTensor,
    pub quotes: CubeTensor,
    pub regions: CubeTensor,
    pub segment_regions: CubeTensor,
    pub region_count: u32,
    pub region_base: u32,
    pub region_blocks: u32,
    pub initial_actors: u32,
    pub units_per_level: u32,
}

pub struct Network {
    pub availability: RouteAvailability,
    pub freight: FreightBuffers,
    pub firms: u32,
    pub topology: RailTopology,
    pub companies: CompanyBuffers,
    pub access: CubeTensor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouteAvailability {
    Available,
    Dormant,
}

pub struct CompanyBuffers {
    pub companies: CubeTensor,
    pub access_rights: CubeTensor,
    pub records: CompanyRecords,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompanyRecords {
    pub companies: Vec<CompanyRecord>,
    pub identities: Vec<Identity>,
}

word_layout!(#[derive(Debug, PartialEq, Eq)] pub struct CompanyRecord {
    firm: u32 => FIRM,
    freight_rate: u32 => FREIGHT_RATE,
    access_fee: u32 => ACCESS_FEE,
    founder: u32 => FOUNDER,
});

pub struct FreightBuffers {
    pub sorting: SortMethod,
    pub resources: CubeTensor,
    pub accounts: CubeTensor,
    pub bookings: CubeTensor,
    pub queue: CubeTensor,
    pub claims: CubeTensor,
    pub claim_capacity: usize,
    pub counters: CubeTensor,
    pub dispatches: CubeTensor,
    pub progress: CubeTensor,
    pub share_chunks: usize,
}

pub const SORT_TILE: usize = 2048;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SortMethod {
    Merge,
    Block2048,
}

impl SortMethod {
    pub fn tile(self) -> usize {
        match self {
            Self::Merge => 1,
            Self::Block2048 => SORT_TILE,
        }
    }

    pub fn for_device(self, device: &Device) -> Self {
        let hardware = &device.client.properties().hardware;
        match (
            hardware.max_shared_memory_size >= self.tile() * 12,
            hardware.max_units_per_cube >= 256,
            hardware.max_cube_dim.0 >= 256,
        ) {
            (true, true, true) => self,
            _ => Self::Merge,
        }
    }
}

impl Network {
    #[cfg(test)]
    pub fn absent(device: &Device) -> Self {
        let empty = || device.empty(1);
        Network {
            availability: RouteAvailability::Dormant,
            freight: FreightBuffers {
                sorting: SortMethod::Merge,
                resources: empty(),
                accounts: empty(),
                bookings: empty(),
                queue: empty(),
                claims: empty(),
                claim_capacity: 0,
                counters: empty(),
                dispatches: empty(),
                progress: empty(),
                share_chunks: 0,
            },
            firms: 0,
            topology: RailTopology {
                indexing: RouteStorage::Dense,
                nodes: 0,
                route_index: 0,
                route_rows: 0,
                company_count: 0,
                segment_count: 0,
                speed_multiplier: 1,
                length_unit: 1,
                stations: empty(),
                station_companies: empty(),
                segments: empty(),
                materials: empty(),
                routes: empty(),
                quotes: empty(),
                regions: empty(),
                segment_regions: empty(),
                region_count: 0,
                region_base: 0,
                region_blocks: 0,
                initial_actors: 0,
                units_per_level: 1,
            },
            companies: CompanyBuffers {
                companies: empty(),
                access_rights: empty(),
                records: CompanyRecords {
                    companies: Vec::new(),
                    identities: Vec::new(),
                },
            },
            access: empty(),
        }
    }

    pub fn route_availability(&self) -> RouteAvailability {
        self.availability
    }

    pub fn replace_route_availability(
        &mut self,
        availability: RouteAvailability,
    ) -> RouteAvailability {
        std::mem::replace(&mut self.availability, availability)
    }

    pub fn launch(&self) -> RailNetworkLaunch {
        let topology = &self.topology;
        RailNetworkLaunch {
            service: match topology.company_count {
                0 => RailService::Absent,
                _ => RailService::Operating,
            },
            indexing: topology.indexing,
            route_nodes: match self.availability {
                RouteAvailability::Available => topology.nodes,
                RouteAvailability::Dormant => 0,
            },
            nodes: topology.nodes,
            route_index: topology.route_index,
            route_rows: topology.route_rows,
            company_count: topology.company_count,
            segment_count: topology.segment_count,
            speed_multiplier: topology.speed_multiplier,
            length_unit: topology.length_unit,
            stations: topology.stations.buffer_arg(),
            access: self.access.buffer_arg(),
            companies: self.companies.companies.buffer_arg(),
            station_companies: topology.station_companies.buffer_arg(),
            access_rights: self.companies.access_rights.buffer_arg(),
            segments: topology.segments.buffer_arg(),
            materials: topology.materials.buffer_arg(),
            routes: topology.routes.buffer_arg(),
            quotes: topology.quotes.buffer_arg(),
            regions: topology.regions.buffer_arg(),
            segment_regions: topology.segment_regions.buffer_arg(),
            region_count: topology.region_count,
            region_base: topology.region_base,
            region_blocks: topology.region_blocks,
            initial_actors: topology.initial_actors,
            units_per_level: topology.units_per_level,
        }
    }
}
