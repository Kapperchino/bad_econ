use super::{Device, RegionRecord, RouteCell, RouteIndexing, SegmentRecord};
use crate::domain::{
    Position,
    railway::{RailGeography, RailwayConfig, RouteStorage},
};
use burn_wgpu::CubeTensor;
use std::collections::BTreeSet;

pub(super) struct NetworkTopology {
    pub(super) segments: Vec<u32>,
    pub(super) segment_regions: Vec<u32>,
    pub(super) regions: Vec<u32>,
    station_companies: Vec<Vec<u32>>,
    incident_segments: Vec<Vec<u32>>,
}

pub(super) struct RouteTables {
    pub(super) indexing: RouteIndexing,
    pub(super) index: usize,
    pub(super) rows: usize,
    pub(super) offsets: Vec<u32>,
    pub(super) routes: CubeTensor,
}

struct Csr;

impl Csr {
    fn from_groups<G: AsRef<[u32]>>(base: usize, groups: &[G]) -> impl Iterator<Item = u32> + '_ {
        let first = base + groups.len() + 1;
        std::iter::once(first as u32)
            .chain(groups.iter().scan(first, |offset, group| {
                *offset += group.as_ref().len();
                Some(*offset as u32)
            }))
            .chain(
                groups
                    .iter()
                    .flat_map(|group| group.as_ref().iter().copied()),
            )
    }

    fn members(owners: impl Iterator<Item = u32>, groups: usize) -> Vec<Vec<u32>> {
        owners
            .enumerate()
            .fold(vec![Vec::new(); groups], |mut members, (id, owner)| {
                members[owner as usize].push(id as u32);
                members
            })
    }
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
        let (station_companies, incident_segments) = placements.iter().enumerate().fold(
            (
                vec![BTreeSet::new(); stations.len()],
                vec![Vec::new(); stations.len()],
            ),
            |(mut owners, mut incident), (index, placement)| {
                owners[placement.from as usize].insert(placement.company);
                owners[placement.to as usize].insert(placement.company);
                incident[placement.from as usize].push(index as u32);
                incident[placement.to as usize].push(index as u32);
                (owners, incident)
            },
        );
        Self {
            segments: Self::indexed_by_company(
                bytemuck::cast_slice(&records),
                Csr::members(records.iter().map(|record| record.owner), companies),
            ),
            segment_regions: geography
                .segments
                .iter()
                .flatten()
                .map(|&region| region as u32)
                .collect(),
            regions: Self::indexed_by_company(
                bytemuck::cast_slice(&region_records),
                Csr::members(
                    region_records.iter().map(|record| record.company),
                    companies,
                ),
            ),
            station_companies: station_companies
                .into_iter()
                .map(|owners| owners.into_iter().collect())
                .collect(),
            incident_segments,
        }
    }

    fn indexed_by_company(records: &[u32], members: Vec<Vec<u32>>) -> Vec<u32> {
        records
            .iter()
            .copied()
            .chain(Csr::from_groups(records.len(), &members))
            .collect()
    }

    pub(super) fn route_tables(
        &self,
        device: &Device,
        companies: usize,
        storage: RouteStorage,
    ) -> RouteTables {
        let stations = self.station_companies.len();
        let carriers = Csr::from_groups(0, &self.station_companies).collect::<Vec<_>>();
        let offsets = carriers
            .iter()
            .copied()
            .chain(Csr::from_groups(carriers.len(), &self.incident_segments))
            .collect::<Vec<_>>();
        let dense = stations * companies;
        let indexing = RouteIndexing::from(&storage);
        match storage {
            RouteStorage::Indexed => {
                let index = offsets.len();
                let stations_count = stations as u32;
                let origins = self
                    .station_companies
                    .iter()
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
