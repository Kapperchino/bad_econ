use super::*;
use crate::domain::codes::word_codes;
use crate::domain::railway::RAIL_ROUTE_WORDS;
use crate::simulation::storage::rows::word_layout;

pub(super) const ROAD: u32 = u32::MAX;
pub(super) const MAX_TRACK_LEVEL: u32 = 1000;

word_layout!(#[derive(Debug, PartialEq, Eq)] pub(super) struct CompanyRecord {
    firm: u32 => FIRM,
    freight_rate: u32 => FREIGHT_RATE,
    access_fee: u32 => ACCESS_FEE,
    founder: u32 => FOUNDER,
});

word_layout!(pub(super) struct RouteCacheHeader {
    routes: u32 => ROUTES,
    quotes: u32 => QUOTES,
});

word_layout!(pub(super) struct SegmentRecord {
    from: u32 => FROM,
    to: u32 => TO,
    owner: u32 => OWNER,
    length: u32 => LENGTH,
    ordinal: u32 => ORDINAL,
    regions: u32 => REGIONS,
    region_count: u32 => REGION_COUNT,
});

word_layout!(pub(super) struct RegionRecord {
    company: u32 => COMPANY,
    region: u32 => REGION,
    first_segment: u32 => FIRST_SEGMENT,
});

word_layout!(pub(super) struct RouteCell {
    distance: u32 => DISTANCE,
    edge: u32 => EDGE,
    carrier: u32 => CARRIER,
    fee: u32 => FEE,
    visits: u32 => VISITS,
    foreign: u32 => FOREIGN,
});

word_layout!(pub(super) struct StationAccess {
    station: u32 => STATION,
    distance: u32 => DISTANCE,
});

impl RouteCell {
    pub(super) const SETTLED: usize = Self::VISITS;
    pub(super) const EMPTY: Self = Self {
        distance: UNREACHABLE,
        edge: u32::MAX,
        carrier: ROAD,
        fee: 0,
        visits: 0,
        foreign: UNREACHABLE,
    };
}

const _: () = assert!(RouteCell::WORDS == RAIL_ROUTE_WORDS);

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RouteCacheState { Unknown = 0, Dirty = 1, Clean = 2 }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum RouteIndexing {
    Dense,
    Indexed,
}

impl From<&RouteStorage> for RouteIndexing {
    fn from(storage: &RouteStorage) -> Self {
        match storage {
            RouteStorage::Dense => Self::Dense,
            RouteStorage::Indexed => Self::Indexed,
        }
    }
}

#[derive(CubeType, Clone, Copy)]
pub(super) struct RouteCacheWords {
    base: usize,
    companies: usize,
}

#[cube]
impl RouteCacheWords {
    pub(super) fn new(companies: u32) -> RouteCacheWords {
        RouteCacheWords {
            base: companies as usize * CompanyRecord::WORDS,
            companies: companies as usize,
        }
    }

    pub(super) fn routes(&self) -> usize {
        self.base + RouteCacheHeader::ROUTES
    }

    pub(super) fn quotes(&self) -> usize {
        self.base + RouteCacheHeader::QUOTES
    }

    pub(super) fn operating(&self, owner: u32) -> usize {
        self.base + RouteCacheHeader::WORDS + owner as usize
    }

    pub(super) fn carrier(&self, carrier: u32) -> usize {
        self.base + RouteCacheHeader::WORDS + self.companies + carrier as usize
    }
}

#[derive(CubeType, Clone, Copy)]
pub(super) struct TableSpan {
    pub(super) start: u32,
    pub(super) end: u32,
}

#[derive(CubeType, Clone, Copy)]
pub(super) struct QuoteTable {
    cells: usize,
    nodes: usize,
}

#[cube]
impl QuoteTable {
    pub(super) fn new(nodes: u32, ring: u32) -> QuoteTable {
        QuoteTable {
            cells: (nodes * nodes * ring) as usize,
            nodes: nodes as usize,
        }
    }

    pub(super) fn days(&self, index: usize) -> usize {
        self.cells + self.nodes + index
    }

    pub(super) fn fee(&self, index: usize) -> usize {
        self.cells + self.nodes + self.cells + index
    }

    pub(super) fn foreign(&self, index: usize) -> usize {
        self.cells + self.nodes + 2 * self.cells + index
    }

    pub(super) fn inbound(&self, node: u32) -> usize {
        self.cells + node as usize
    }
}

#[cube]
pub(super) fn travel_days(distance: u32, speed: u32) -> u32 {
    max(ceildiv(distance, speed), 1)
}

#[cube]
impl RailNetwork {
    pub(super) fn company(&self, company: u32, #[comptime] word: usize) -> u32 {
        self.companies[company as usize * CompanyRecord::WORDS + word]
    }

    pub(super) fn segment(&self, edge: u32, #[comptime] word: usize) -> u32 {
        self.segments[edge as usize * SegmentRecord::WORDS + word]
    }

    pub(super) fn region(&self, record: u32, #[comptime] word: usize) -> u32 {
        self.regions[record as usize * RegionRecord::WORDS + word]
    }

    pub(super) fn track_length(&self, edge: u32) -> u32 {
        ceildiv(self.segment(edge, SegmentRecord::LENGTH), self.length_unit)
    }

    pub(super) fn owned_segments(&self, company: u32) -> TableSpan {
        let index = self.segment_count as usize * SegmentRecord::WORDS + company as usize;
        TableSpan {
            start: self.segments[index],
            end: self.segments[index + 1],
        }
    }

    pub(super) fn owned_regions(&self, company: u32) -> TableSpan {
        let index = self.region_count as usize * RegionRecord::WORDS + company as usize;
        TableSpan {
            start: self.regions[index],
            end: self.regions[index + 1],
        }
    }

    pub(super) fn segment_region(&self, entry: u32) -> u32 {
        self.segment_regions[entry as usize]
    }

    pub(super) fn shares_track(&self, carrier: u32, owner: u32) -> bool {
        self.access_rights[(carrier * self.company_count + owner) as usize] > 0
    }

    pub(super) fn station_access(&self, actor: u32, #[comptime] word: usize) -> u32 {
        self.access[actor as usize * StationAccess::WORDS + word]
    }

    pub(super) fn foreign_owner(&self, owner: u32, carrier: u32) -> bool {
        self.company(owner, CompanyRecord::FOUNDER) != self.company(carrier, CompanyRecord::FOUNDER)
    }

    pub(super) fn station_carriers(&self, station: u32) -> TableSpan {
        TableSpan {
            start: self.station_companies[station as usize],
            end: self.station_companies[station as usize + 1],
        }
    }

    pub(super) fn incidence(&self) -> u32 {
        self.station_companies[self.nodes as usize]
    }

    pub(super) fn incident_segments(&self, incidence: u32, station: u32) -> TableSpan {
        TableSpan {
            start: self.station_companies[(incidence + station) as usize],
            end: self.station_companies[(incidence + station + 1) as usize],
        }
    }

    pub(super) fn table_entry(&self, entry: u32) -> u32 {
        self.station_companies[entry as usize]
    }

    pub(super) fn indexed_pair(&self, row: u32) -> u32 {
        self.station_companies[(self.route_index + self.nodes * self.company_count + row) as usize]
    }

    pub(super) fn route_row(&self, carrier: u32, origin: u32) -> u32 {
        let mut row = carrier * self.nodes + origin;
        match comptime!(self.indexing) {
            RouteIndexing::Indexed => {
                row = self.station_companies[(self.route_index + row) as usize];
            }
            RouteIndexing::Dense => (),
        }
        row
    }

    pub(super) fn route_cell(&self, carrier: u32, origin: u32, destination: u32) -> usize {
        (self.route_row(carrier, origin) * self.nodes + destination) as usize * RouteCell::WORDS
    }

    pub(super) fn route_word(
        &self,
        carrier: u32,
        origin: u32,
        destination: u32,
        #[comptime] word: usize,
    ) -> u32 {
        self.routes[self.route_cell(carrier, origin, destination) + word]
    }
}
