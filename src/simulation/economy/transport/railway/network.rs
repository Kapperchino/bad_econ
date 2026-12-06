mod topology;

use super::*;
use crate::simulation::storage::tiles::Words;
use crate::simulation::system::AsBufferArg;
use std::cell::OnceCell;
use std::collections::{BTreeMap, BTreeSet};
use topology::NetworkTopology;

#[derive(CubeType, CubeLaunch)]
pub struct RailSettings {
    #[cube(comptime)]
    pub enabled: Feature,
    #[cube(comptime)]
    pub indexing: RouteIndexing,
    pub route_nodes: u32,
    pub nodes: u32,
    pub route_index: u32,
    pub route_rows: u32,
    pub company_count: u32,
    pub segment_count: u32,
    pub speed_multiplier: u32,
    pub length_unit: u32,
    pub stations: Box<[u32]>,
    pub access: Box<[u32]>,
    pub companies: Box<[u32]>,
    pub station_companies: Box<[u32]>,
    pub access_rights: Box<[u32]>,
    pub segments: Box<[u32]>,
    pub materials: Box<[u32]>,
    pub routes: Box<[u32]>,
    pub quotes: Box<[u32]>,
    pub regions: Box<[u32]>,
    pub segment_regions: Box<[u32]>,
    pub region_count: u32,
    pub region_base: u32,
    pub region_blocks: u32,
    pub initial_actors: u32,
    pub units_per_level: u32,
}

#[derive(CubeType)]
pub struct RailNetwork {
    #[cube(comptime)]
    pub enabled: Feature,
    #[cube(comptime)]
    pub indexing: RouteIndexing,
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

#[cube]
impl RailNetwork {
    pub fn of(settings: RailSettings) -> RailNetwork {
        RailNetwork {
            enabled: comptime!(settings.enabled),
            indexing: comptime!(settings.indexing),
            route_nodes: settings.route_nodes,
            nodes: settings.nodes,
            route_index: settings.route_index,
            route_rows: settings.route_rows,
            company_count: settings.company_count,
            segment_count: settings.segment_count,
            speed_multiplier: settings.speed_multiplier,
            length_unit: settings.length_unit,
            stations: Words::buffer(&settings.stations),
            access: Words::buffer(&settings.access),
            companies: Words::buffer(&settings.companies),
            station_companies: Words::buffer(&settings.station_companies),
            access_rights: Words::buffer(&settings.access_rights),
            segments: Words::buffer(&settings.segments),
            materials: Words::buffer(&settings.materials),
            routes: Words::buffer(&settings.routes),
            quotes: Words::buffer(&settings.quotes),
            regions: Words::buffer(&settings.regions),
            segment_regions: Words::buffer(&settings.segment_regions),
            region_count: settings.region_count,
            region_base: settings.region_base,
            region_blocks: settings.region_blocks,
            initial_actors: settings.initial_actors,
            units_per_level: settings.units_per_level,
        }
    }
}

#[derive(Clone)]
pub(super) struct RailTopology {
    pub(super) indexing: RouteIndexing,
    pub(super) nodes: u32,
    pub(super) route_index: u32,
    pub(super) route_rows: u32,
    pub(super) company_count: u32,
    pub(super) segment_count: u32,
    speed_multiplier: u32,
    pub(super) length_unit: u32,
    pub(super) stations: CubeTensor,
    pub(super) station_companies: CubeTensor,
    pub(super) segments: CubeTensor,
    pub(super) materials: CubeTensor,
    pub(super) routes: CubeTensor,
    pub(super) quotes: CubeTensor,
    pub(super) regions: CubeTensor,
    pub(super) segment_regions: CubeTensor,
    pub(super) region_count: u32,
    region_base: u32,
    region_blocks: u32,
    initial_actors: u32,
    units_per_level: u32,
}

pub struct Network {
    availability: RouteAvailability,
    pub(super) freight: settlement::Buffers,
    pub(super) firms: u32,
    pub(super) topology: RailTopology,
    pub(super) companies: CompanyBuffers,
    pub(super) access: CubeTensor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::simulation) enum RouteAvailability {
    Available,
    Dormant,
}

pub(super) struct CompanyBuffers {
    pub(super) companies: CubeTensor,
    pub(super) access_rights: CubeTensor,
    records: CompanyRecords,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct CompanyRecords {
    companies: Vec<CompanyRecord>,
    identities: Vec<u64>,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct TrackRight {
    owner: u64,
    carrier: u64,
}

impl CompanyRecords {
    fn new(scenario: &crate::domain::Scenario, state: &crate::domain::State) -> Self {
        let config = &scenario.config().railway;
        let company_identities = state.company_founders();
        let identities = config
            .companies
            .iter()
            .map(|company| {
                company_identities
                    .get(&company.firm)
                    .copied()
                    .unwrap_or(company.firm)
            })
            .collect::<Vec<_>>();
        let fallback = OnceCell::new();
        let site = |identity| {
            scenario
                .index_of(identity)
                .filter(|&row| state.actors.identities().get(row) == Some(&identity))
                .map(|row| row as u32)
                .unwrap_or_else(|| {
                    fallback.get_or_init(|| {
                        state
                            .actors
                            .firm_indices()
                            .map(|row| (state.actors.at(row).identity, row as u32))
                            .collect::<BTreeMap<_, _>>()
                    })[&identity]
                })
        };
        let companies = config
            .companies
            .iter()
            .zip(&identities)
            .map(|(company, identity)| CompanyRecord {
                firm: site(company.firm),
                freight_rate: company.freight_rate,
                access_fee: company.access_fee,
                founder: site(*identity),
            })
            .collect::<Vec<_>>();
        Self {
            companies,
            identities,
        }
    }

    fn words(&self) -> Vec<u32> {
        let unknown = u32::from(RouteCacheState::Unknown);
        bytemuck::cast_slice::<CompanyRecord, u32>(&self.companies)
            .iter()
            .copied()
            .chain(
                bytemuck::cast_slice::<RouteCacheHeader, u32>(&[RouteCacheHeader {
                    routes: unknown,
                    quotes: unknown,
                }])
                .iter()
                .copied(),
            )
            .chain(std::iter::repeat_n(0, self.companies.len()))
            .chain(std::iter::repeat_n(unknown, self.companies.len()))
            .collect()
    }
}

impl CompanyBuffers {
    fn new(device: &Device, scenario: &crate::domain::Scenario, records: CompanyRecords) -> Self {
        let config = &scenario.config().railway;
        let agreements = config
            .sharing_agreements
            .iter()
            .map(|agreement| TrackRight {
                owner: agreement.owner,
                carrier: agreement.carrier,
            })
            .collect::<BTreeSet<_>>();
        let identities = &records.identities;
        let agreements = &agreements;
        let access_rights = config
            .companies
            .iter()
            .enumerate()
            .flat_map(|(carrier_index, carrier)| {
                config
                    .companies
                    .iter()
                    .enumerate()
                    .map(move |(owner_index, owner)| {
                        u32::from(
                            owner.sharing == crate::domain::railway::RailSharing::Shared
                                || identities[owner_index] == identities[carrier_index]
                                || agreements.contains(&TrackRight {
                                    owner: owner.firm,
                                    carrier: carrier.firm,
                                }),
                        )
                    })
            })
            .collect::<Vec<_>>();
        Self {
            companies: device.tensor(&records.words()),
            access_rights: device.tensor(&access_rights),
            records,
        }
    }

    fn updated(
        &self,
        device: &Device,
        scenario: &crate::domain::Scenario,
        records: CompanyRecords,
    ) -> Self {
        match records == self.records {
            true => Self {
                companies: self.companies.clone(),
                access_rights: self.access_rights.clone(),
                records,
            },
            false => Self::new(device, scenario, records),
        }
    }
}

fn freight_actors(companies: usize, actors: usize) -> usize {
    match companies {
        0 => 0,
        _ => actors,
    }
}

impl Network {
    fn station_access(device: &Device, actors: usize) -> CubeTensor {
        let capacity = crate::simulation::registry::entries::state_capacity(actors);
        device.tensor(&vec![0; 2 * StationAccess::WORDS * capacity])
    }

    pub(in crate::simulation) fn operating_counts(
        &self,
        device: &Device,
    ) -> anyhow::Result<Vec<u32>> {
        let companies = self.topology.company_count as usize;
        device.read_range(
            &self.companies.companies,
            companies * CompanyRecord::WORDS + RouteCacheHeader::WORDS,
            companies,
        )
    }

    pub(in crate::simulation) fn route_availability(&self) -> RouteAvailability {
        self.availability
    }

    pub(in crate::simulation) fn replace_route_availability(
        &mut self,
        availability: RouteAvailability,
    ) -> RouteAvailability {
        std::mem::replace(&mut self.availability, availability)
    }

    pub fn new(
        device: &Device,
        scenario: &crate::domain::Scenario,
        state: &crate::domain::State,
    ) -> Self {
        let stations = scenario.config().railway.stations();
        let storage = scenario.config().railway.route_storage(stations.len());
        Self::with_stations(device, scenario, state, &stations, storage)
    }

    pub(super) fn with_stations(
        device: &Device,
        scenario: &crate::domain::Scenario,
        state: &crate::domain::State,
        stations: &[crate::domain::Position],
        storage: RouteStorage,
    ) -> Self {
        let config = &scenario.config().railway;
        let geography = scenario.rail_geography();
        let companies = CompanyBuffers::new(device, scenario, CompanyRecords::new(scenario, state));
        let topology = NetworkTopology::new(config, geography, stations);
        let tables = topology.route_tables(device, config.companies.len(), storage);
        let freight = settlement::Buffers::new(
            device,
            freight_actors(config.companies.len(), state.actors.len()),
            geography.regions.len(),
            config.companies.len(),
        );
        let station_positions = device.tensor(
            &stations
                .iter()
                .flat_map(|position| [position.x, position.y])
                .collect::<Vec<_>>(),
        );
        let access = Self::station_access(device, state.actors.len());
        Self {
            availability: RouteAvailability::Available,
            firms: state.actors.firms() as u32,
            freight,
            topology: RailTopology {
                indexing: tables.indexing,
                nodes: stations.len() as u32,
                route_index: tables.index as u32,
                route_rows: tables.rows as u32,
                company_count: config.companies.len() as u32,
                segment_count: config.segments.len() as u32,
                speed_multiplier: config.speed_multiplier,
                length_unit: config.length_unit,
                stations: station_positions,
                station_companies: device.tensor(&tables.offsets),
                segments: device.tensor(&topology.segments),
                materials: device.tensor(
                    &config
                        .construction
                        .quantities()
                        .into_iter()
                        .chain(config.maintenance.quantities())
                        .collect::<Vec<_>>(),
                ),
                routes: tables.routes,
                quotes: device.tensor(&vec![
                    0;
                    (4 * stations.len() * stations.len() * scenario.ring()
                        + stations.len())
                    .max(1)
                ]),
                regions: device.tensor(&topology.regions),
                segment_regions: device.tensor(&topology.segment_regions),
                region_count: geography.regions.len() as u32,
                region_base: crate::domain::StateColumn::ring_end(scenario.ring()) as u32,
                region_blocks: geography.blocks(scenario.actors()) as u32,
                initial_actors: scenario.actors() as u32,
                units_per_level: config.units_per_level,
            },
            companies,
            access,
        }
    }

    pub fn updated(
        &self,
        device: &Device,
        scenario: &crate::domain::Scenario,
        state: &crate::domain::State,
    ) -> Self {
        Self {
            availability: RouteAvailability::Available,
            firms: state.actors.firms() as u32,
            companies: self.companies.updated(
                device,
                scenario,
                CompanyRecords::new(scenario, state),
            ),
            access: retained(&self.access, state.actors.len() * StationAccess::WORDS * 2)
                .unwrap_or_else(|| Self::station_access(device, state.actors.len())),
            freight: self.freight.updated(
                device,
                freight_actors(self.topology.company_count as usize, state.actors.len()),
                self.topology.region_count as usize,
                self.topology.company_count as usize,
            ),
            topology: self.topology.clone(),
        }
    }

    pub fn launch(&self) -> RailSettingsLaunch {
        let topology = &self.topology;
        RailSettingsLaunch {
            enabled: match topology.company_count {
                0 => Feature::Disabled,
                _ => Feature::Enabled,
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
