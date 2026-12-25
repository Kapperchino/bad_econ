use crate::transport::rail::{
    Crossing, CrossingMirror, Junction, JunctionMirror, RailRegion, RailRegionMirror, Segment,
    SegmentMirror, Station, StationMirror, StationPair, Stop, StopMirror, TrackMaterial,
    TrackMaterialMirror,
};
use bad_econ_compute::Device;
use bad_econ_core::world::{Store, TableStore};
use bad_econ_domain::{
    Good, Position,
    codes::WordCode,
    railway::{RailGeography, RailwayConfig},
};
use std::collections::BTreeSet;

const TRACKS: &str = "Tracks";

pub(super) struct NetworkTopology {
    placements: Vec<SegmentPlacement>,
    stops: BTreeSet<Call>,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Call {
    station: u32,
    carrier: u32,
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

fn ordinals(placements: &[SegmentPlacement], companies: usize) -> Vec<u32> {
    placements
        .iter()
        .scan(vec![0u32; companies], |counts, placement| {
            let ordinal = counts[placement.company as usize];
            counts[placement.company as usize] += 1;
            Some(ordinal)
        })
        .collect()
}

impl NetworkTopology {
    pub(super) fn new(config: &RailwayConfig, stations: &[Position]) -> Self {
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
        Self {
            stops: placements
                .iter()
                .flat_map(|placement| {
                    [placement.from, placement.to].map(|station| Call {
                        station,
                        carrier: placement.company,
                    })
                })
                .collect(),
            placements,
        }
    }

    pub(super) fn stops(&self) -> usize {
        self.stops.len()
    }

    pub(super) fn tracks(
        &self,
        device: &Device,
        config: &RailwayConfig,
        geography: &RailGeography,
        stations: &[Position],
    ) -> Store {
        let ordinals = ordinals(&self.placements, config.companies.len());
        Store::gathered(
            device,
            TRACKS,
            [
                self.segments(device, config, geography, &ordinals),
                regions(device, geography, &ordinals),
                crossings(device, geography),
                self.junctions(device, stations.len()),
                TableStore::numbered::<StationPair>(device, stations.len() * stations.len()),
                self.calls(device),
                stands(device, stations),
                materials(device, config),
            ],
        )
    }

    fn segments(
        &self,
        device: &Device,
        config: &RailwayConfig,
        geography: &RailGeography,
        ordinals: &[u32],
    ) -> TableStore {
        TableStore::written::<Segment, SegmentMirror>(device, self.placements.len(), |segments| {
            self.placements
                .iter()
                .zip(&config.segments)
                .zip(ordinals)
                .zip(&geography.segments)
                .enumerate()
                .fold(
                    0,
                    |first, (row, (((placement, segment), &ordinal), regions))| {
                        let crossings = regions.len() as u32;
                        segments.set_from(row, placement.from);
                        segments.set_to(row, placement.to);
                        segments.set_owner(row, placement.company);
                        segments.set_length(row, segment.from.distance(segment.to));
                        segments.set_ordinal(row, ordinal);
                        segments.set_first_crossing(row, first);
                        segments.set_crossings(row, crossings);
                        first + crossings
                    },
                );
        })
    }

    fn junctions(&self, device: &Device, stations: usize) -> TableStore {
        let ends = self
            .placements
            .iter()
            .enumerate()
            .flat_map(|(segment, placement)| {
                let SegmentPlacement { from, to, .. } = *placement;
                [(from, to), (to, from)]
                    .map(|(near, far)| (near * stations as u32 + far, segment as u32))
            })
            .collect::<Vec<_>>();
        TableStore::filled::<Junction, JunctionMirror, _>(
            device,
            ends,
            |junctions, row, (pair, segment)| {
                junctions.set_stations(row, pair);
                junctions.set_segment(row, segment);
            },
        )
    }

    fn calls(&self, device: &Device) -> TableStore {
        TableStore::filled::<Stop, StopMirror, _>(device, &self.stops, |stops, row, call| {
            stops.set_station(row, call.station);
            stops.set_carrier(row, call.carrier);
        })
    }
}

fn regions(device: &Device, geography: &RailGeography, ordinals: &[u32]) -> TableStore {
    let first_segments = geography.segments.iter().zip(ordinals).fold(
        vec![u32::MAX; geography.regions.len()],
        |mut first, (regions, &ordinal)| {
            regions
                .iter()
                .for_each(|&region| first[region] = first[region].min(ordinal));
            first
        },
    );
    TableStore::filled::<RailRegion, RailRegionMirror, _>(
        device,
        geography
            .regions
            .iter()
            .zip(first_segments)
            .collect::<Vec<_>>(),
        |regions, row, (region, first_segment)| {
            regions.set_owner(row, region.company as u32);
            regions.set_region(row, region.region as u32);
            regions.set_first_segment(row, first_segment);
        },
    )
}

fn crossings(device: &Device, geography: &RailGeography) -> TableStore {
    let crossed = geography.segments.iter().flatten().collect::<Vec<_>>();
    TableStore::filled::<Crossing, CrossingMirror, _>(device, crossed, |crossings, row, &region| {
        crossings.set_region(row, region as u32)
    })
}

fn stands(device: &Device, stations: &[Position]) -> TableStore {
    TableStore::filled::<Station, StationMirror, _>(device, stations, |stands, row, position| {
        stands.set_x(row, position.x);
        stands.set_y(row, position.y);
    })
}

fn materials(device: &Device, config: &RailwayConfig) -> TableStore {
    let goods = [Good::Coal, Good::Steel, Good::Locomotives];
    let construction = config.construction.quantities();
    let maintenance = config.maintenance.quantities();
    TableStore::filled::<TrackMaterial, TrackMaterialMirror, _>(
        device,
        goods,
        |materials, row, good| {
            materials.set_good(row, good.word());
            materials.set_construction(row, construction[row]);
            materials.set_maintenance(row, maintenance[row]);
        },
    )
}
