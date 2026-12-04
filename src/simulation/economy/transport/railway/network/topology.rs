use super::{Device, RegionRecord, RouteCell, RouteIndexing, SegmentRecord};
use crate::domain::{
    Position,
    railway::{RailGeography, RailwayConfig, RouteStorage},
};
use crate::simulation::storage::segments::{Member, Segmented};
use burn_wgpu::CubeTensor;
use std::collections::BTreeSet;

pub(super) struct NetworkTopology {
    pub(super) segments: Vec<u32>,
    pub(super) segment_regions: Vec<u32>,
    pub(super) regions: Vec<u32>,
    station_companies: Segmented<u32>,
    incident_segments: Segmented<u32>,
}

pub(super) struct RouteTables {
    pub(super) indexing: RouteIndexing,
    pub(super) index: usize,
    pub(super) rows: usize,
    pub(super) offsets: Vec<u32>,
    pub(super) routes: CubeTensor,
}

fn members(owners: impl Iterator<Item = u32>, groups: usize) -> Segmented<u32> {
    Segmented::grouped(
        groups,
        owners.enumerate().map(|(id, owner)| Member {
            group: owner as usize,
            entry: id as u32,
        }),
    )
}

struct SegmentPlacement {
    company: u32,
    from: u32,
    to: u32,
}

fn station(stations: &[Position], position: Position) -> u32 {
    stations
        .iter()
        .position(|station| *station == position)
        .expect("station") as u32
}

impl NetworkTopology {
    pub(super) fn new(
        config: &RailwayConfig,
        geography: &RailGeography,
        stations: &[Position],
    ) -> Self {
        let companies = config.companies.len();
        let placements = config
            .segments
            .iter()
            .map(|segment| SegmentPlacement {
                company: config
                    .companies
                    .iter()
                    .position(|company| company.firm == segment.company)
                    .expect("railway company") as u32,
                from: station(stations, segment.from),
                to: station(stations, segment.to),
            })
            .collect::<Vec<_>>();
        let ordinals = placements
            .iter()
            .scan(vec![0u32; companies], |counts, placement| {
                let ordinal = counts[placement.company as usize];
                counts[placement.company as usize] += 1;
                Some(ordinal)
            })
            .collect::<Vec<_>>();
        let region_offsets = geography
            .segments
            .iter()
            .scan(0usize, |offset, regions| {
                let start = *offset;
                *offset += regions.len();
                Some(start as u32)
            })
            .collect::<Vec<_>>();
        let first_segments = geography.segments.iter().zip(&ordinals).fold(
            vec![u32::MAX; geography.regions.len()],
            |mut first, (regions, &ordinal)| {
                regions
                    .iter()
                    .for_each(|&region| first[region] = first[region].min(ordinal));
                first
            },
        );
        let records = config
            .segments
            .iter()
            .zip(&placements)
            .zip(ordinals.iter().zip(&region_offsets))
            .zip(&geography.segments)
            .map(
                |(((segment, placement), (&ordinal, &regions)), segment_regions)| SegmentRecord {
                    from: placement.from,
                    to: placement.to,
                    owner: placement.company,
                    length: segment.from.distance(segment.to),
                    ordinal,
                    regions,
                    region_count: segment_regions.len() as u32,
                },
            )
            .collect::<Vec<_>>();
        let region_records = geography
            .regions
            .iter()
            .zip(&first_segments)
            .map(|(region, &first_segment)| RegionRecord {
                company: region.company as u32,
                region: region.region as u32,
                first_segment,
            })
            .collect::<Vec<_>>();
        let station_companies = placements.iter().fold(
            vec![BTreeSet::new(); stations.len()],
            |mut owners, placement| {
                owners[placement.from as usize].insert(placement.company);
                owners[placement.to as usize].insert(placement.company);
                owners
            },
        );
        Self {
            segments: Self::indexed_by_company(
                bytemuck::cast_slice(&records),
                members(records.iter().map(|record| record.owner), companies),
            ),
            segment_regions: geography
                .segments
                .iter()
                .flatten()
                .map(|&region| region as u32)
                .collect(),
            regions: Self::indexed_by_company(
                bytemuck::cast_slice(&region_records),
                members(
                    region_records.iter().map(|record| record.company),
                    companies,
                ),
            ),
            station_companies: Segmented::new(station_companies, |owners| owners),
            incident_segments: Segmented::grouped(
                stations.len(),
                placements
                    .iter()
                    .enumerate()
                    .flat_map(|(index, placement)| {
                        [placement.from, placement.to].map(|station| Member {
                            group: station as usize,
                            entry: index as u32,
                        })
                    }),
            ),
        }
    }

    fn indexed_by_company(records: &[u32], members: Segmented<u32>) -> Vec<u32> {
        records
            .iter()
            .copied()
            .chain(members.table_at(records.len()))
            .collect()
    }

    pub(super) fn route_tables(
        &self,
        device: &Device,
        companies: usize,
        storage: RouteStorage,
    ) -> RouteTables {
        let stations = self.station_companies.segments.len();
        let carriers = self.station_companies.table_at(0).collect::<Vec<_>>();
        let offsets = carriers
            .iter()
            .copied()
            .chain(self.incident_segments.table_at(carriers.len()))
            .collect::<Vec<_>>();
        let dense = stations * companies;
        let indexing = RouteIndexing::from(&storage);
        match storage {
            RouteStorage::Indexed => {
                let index = offsets.len();
                let stations_count = stations as u32;
                let origins = self
                    .station_companies
                    .groups()
                    .enumerate()
                    .flat_map(|(origin, owners)| {
                        owners
                            .iter()
                            .map(move |&company| company * stations_count + origin as u32)
                    })
                    .collect::<Vec<_>>();
                let rows = origins.len();
                let lookup = origins.iter().enumerate().fold(
                    vec![rows as u32; dense],
                    |mut lookup, (row, &pair)| {
                        lookup[pair as usize] = row as u32;
                        lookup
                    },
                );
                RouteTables {
                    indexing,
                    index,
                    rows,
                    offsets: offsets.into_iter().chain(lookup).chain(origins).collect(),
                    routes: device.tensor(bytemuck::cast_slice(&vec![
                        RouteCell::EMPTY;
                        (rows + 1) * stations
                    ])),
                }
            }
            RouteStorage::Dense => RouteTables {
                indexing,
                index: 0,
                rows: dense,
                offsets,
                routes: device.empty((dense * stations * RouteCell::WORDS).max(1)),
            },
        }
    }
}
