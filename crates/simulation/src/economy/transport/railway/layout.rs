use super::*;
use bad_econ_compute::storage::rows::word_layout;
use bad_econ_domain::codes::word_codes;

pub(crate) const RAIL_ROUTE_WORDS: usize = 6;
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

#[derive(CubeType, Clone, Copy)]
pub(super) struct RouteCacheWords {
    base: u32,
    companies: u32,
}

#[cube]
impl RouteCacheWords {
    pub(super) fn new(companies: u32) -> RouteCacheWords {
        RouteCacheWords {
            base: companies * CompanyRecord::WORDS as u32,
            companies,
        }
    }

    pub(super) fn routes(&self) -> u32 {
        self.base + RouteCacheHeader::ROUTES as u32
    }

    pub(super) fn quotes(&self) -> u32 {
        self.base + RouteCacheHeader::QUOTES as u32
    }

    pub(super) fn operating(&self, owner: u32) -> u32 {
        self.base + RouteCacheHeader::WORDS as u32 + owner
    }

    pub(super) fn carrier(&self, carrier: u32) -> u32 {
        self.base + RouteCacheHeader::WORDS as u32 + self.companies + carrier
    }
}

#[derive(CubeType, Clone, Copy)]
pub(super) struct TableSpan {
    pub(super) start: u32,
    pub(super) end: u32,
}

#[cube]
impl TableSpan {
    pub(super) fn len(&self) -> u32 {
        self.end - self.start
    }
}

#[derive(CubeType, Clone, Copy)]
pub(super) struct QuoteTable {
    cells: u32,
    nodes: u32,
}

#[cube]
impl QuoteTable {
    pub(super) fn new(nodes: u32, ring: u32) -> QuoteTable {
        QuoteTable {
            cells: nodes * nodes * ring,
            nodes,
        }
    }

    pub(super) fn days(&self, index: u32) -> u32 {
        self.cells + self.nodes + index
    }

    pub(super) fn fee(&self, index: u32) -> u32 {
        self.cells + self.nodes + self.cells + index
    }

    pub(super) fn foreign(&self, index: u32) -> u32 {
        self.cells + self.nodes + 2 * self.cells + index
    }

    pub(super) fn inbound(&self, node: u32) -> u32 {
        self.cells + node
    }
}

#[cube]
pub(super) fn travel_days(distance: u32, speed: u32) -> u32 {
    max(ceildiv(distance, speed), 1)
}
