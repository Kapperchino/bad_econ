mod topology;

use super::*;
use bad_econ_domain::{Identity, Row};
use std::cell::OnceCell;
use std::collections::{BTreeMap, BTreeSet};
use topology::NetworkTopology;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct TrackRight {
    owner: Identity,
    carrier: Identity,
}

pub fn company_records(
    scenario: &bad_econ_domain::Scenario,
    state: &bad_econ_domain::State,
) -> CompanyRecords {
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
    let site = |identity: Identity| {
        scenario
            .row_of(identity)
            .filter(|&Row(row)| state.actors.identities().get(row) == Some(&identity))
            .map(Row::word)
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
    CompanyRecords {
        companies,
        identities,
    }
}

pub fn company_words(records: &CompanyRecords) -> Vec<u32> {
    let unknown = u32::from(RouteCacheState::Unknown);
    bytemuck::cast_slice::<CompanyRecord, u32>(&records.companies)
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
        .chain(std::iter::repeat_n(0, records.companies.len()))
        .chain(std::iter::repeat_n(unknown, records.companies.len()))
        .collect()
}

pub fn company_buffers(
    device: &Device,
    scenario: &bad_econ_domain::Scenario,
    records: CompanyRecords,
) -> CompanyBuffers {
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
                        owner.sharing == bad_econ_domain::railway::RailSharing::Shared
                            || identities[owner_index] == identities[carrier_index]
                            || agreements.contains(&TrackRight {
                                owner: owner.firm,
                                carrier: carrier.firm,
                            }),
                    )
                })
        })
        .collect::<Vec<_>>();
    CompanyBuffers {
        companies: device.tensor(&self::company_words(&records)),
        access_rights: device.tensor(&access_rights),
        records,
    }
}

pub fn updated_companies(
    companies: &CompanyBuffers,
    device: &Device,
    scenario: &bad_econ_domain::Scenario,
    records: CompanyRecords,
) -> CompanyBuffers {
    match records == companies.records {
        true => CompanyBuffers {
            companies: companies.companies.clone(),
            access_rights: companies.access_rights.clone(),
            records,
        },
        false => self::company_buffers(device, scenario, records),
    }
}

fn freight_actors(companies: usize, actors: usize) -> usize {
    match companies {
        0 => 0,
        _ => actors,
    }
}

fn access_buffer(device: &Device, actors: usize) -> CubeTensor {
    let capacity = crate::buffers::state_capacity(actors);
    device.tensor(&vec![0; 2 * StationAccess::WORDS * capacity])
}

pub fn operating_counts(network: &Network, device: &Device) -> anyhow::Result<Vec<u32>> {
    let companies = network.topology.company_count as usize;
    device.read_range(
        &network.companies.companies,
        companies * CompanyRecord::WORDS + RouteCacheHeader::WORDS,
        companies,
    )
}

pub fn build(
    device: &Device,
    scenario: &bad_econ_domain::Scenario,
    state: &bad_econ_domain::State,
) -> Network {
    let stations = scenario.config().railway.stations();
    let storage = scenario.config().railway.route_storage(stations.len());
    self::build_with_stations(device, scenario, state, &stations, storage)
}

pub fn build_with_stations(
    device: &Device,
    scenario: &bad_econ_domain::Scenario,
    state: &bad_econ_domain::State,
    stations: &[bad_econ_domain::Position],
    storage: RouteStorage,
) -> Network {
    let config = &scenario.config().railway;
    let geography = scenario.rail_geography();
    let companies = self::company_buffers(device, scenario, self::company_records(scenario, state));
    let topology = NetworkTopology::new(config, geography, stations);
    let tables = topology.route_tables(device, config.companies.len(), storage);
    let freight = freight::freight_buffers(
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
    let access = self::access_buffer(device, state.actors.len());
    Network {
        availability: RouteAvailability::Available,
        firms: state.actors.firms() as u32,
        freight,
        topology: RailTopology {
            indexing: storage,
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
                    .chain([config.fuel])
                    .collect::<Vec<_>>(),
            ),
            routes: tables.routes,
            quotes: device.tensor(&vec![
                0;
                (4 * stations.len() * stations.len() * scenario.ring())
                    .max(1)
            ]),
            regions: device.tensor(&topology.regions),
            segment_regions: device.tensor(&topology.segment_regions),
            region_count: geography.regions.len() as u32,
            region_base: scenario.layout().ring_end() as u32,
            region_blocks: geography.blocks(scenario.actors()) as u32,
            initial_actors: scenario.actors() as u32,
            units_per_level: config.units_per_level,
        },
        companies,
        access,
    }
}

pub fn updated(
    network: &Network,
    device: &Device,
    scenario: &bad_econ_domain::Scenario,
    state: &bad_econ_domain::State,
) -> Network {
    Network {
        availability: RouteAvailability::Available,
        firms: state.actors.firms() as u32,
        companies: self::updated_companies(
            &network.companies,
            device,
            scenario,
            self::company_records(scenario, state),
        ),
        access: retained(
            &network.access,
            state.actors.len() * StationAccess::WORDS * 2,
        )
        .unwrap_or_else(|| self::access_buffer(device, state.actors.len())),
        freight: freight::updated_buffers(
            &network.freight,
            device,
            freight_actors(network.topology.company_count as usize, state.actors.len()),
            network.topology.region_count as usize,
            network.topology.company_count as usize,
        ),
        topology: network.topology.clone(),
    }
}
