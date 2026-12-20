use super::RouteAvailability;
use crate::tables::Actor;
use bad_econ_compute::{Device, storage::codes::Code};
use bad_econ_core::{
    bundle,
    index::Partition,
    parameters, table,
    table::Ref,
    world::{Store, TableStore},
};
use bad_econ_domain::Identity;
use bad_econ_domain::codes::word_codes;
use cubecl::prelude::*;

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouteCacheState { Unknown = 0, Dirty = 1, Clean = 2 }
}

#[table]
pub struct Carrier {
    firm: Ref<Actor>,
    founder: Ref<Actor>,
    freight_rate: u32,
    access_fee: u32,
    operating: u32,
    routes: Code<RouteCacheState>,
    quotes: Code<RouteCacheState>,
}

#[table]
pub struct TrackRight {
    granted: bool,
}

#[table]
pub struct Station {
    x: u32,
    y: u32,
}

#[table]
pub struct Segment {
    from: Ref<Station>,
    to: Ref<Station>,
    owner: Ref<Carrier>,
    length: u32,
    ordinal: u32,
    first_crossing: u32,
    crossings: u32,
}

#[table]
pub struct RailRegion {
    owner: Ref<Carrier>,
    region: u32,
    first_segment: u32,
}

#[table]
pub struct Crossing {
    region: Ref<RailRegion>,
}

#[table]
pub struct Stop {
    station: Ref<Station>,
    carrier: Ref<Carrier>,
}

#[table]
pub struct Junction {
    station: Ref<Station>,
    segment: Ref<Segment>,
}

#[table]
pub struct TrackMaterial {
    good: u32,
    construction: u32,
    maintenance: u32,
}

#[table]
pub struct RailRoute {
    distance: u32,
    foreign: u32,
    edge: Option<Ref<Segment>>,
    fee: u32,
    visits: u32,
}

#[table]
pub struct RailQuote {
    stop: Option<Ref<Stop>>,
    days: u32,
    fee: u32,
    foreign: u32,
}

#[table]
pub struct Terminal {
    station: Ref<Station>,
    distance: u32,
    beyond_x: u32,
    y: u32,
}

#[parameters]
pub struct RailTerms {
    pub open: u32,
    pub stations: u32,
    pub ring: u32,
    pub speed: u32,
    pub length_unit: u32,
    pub units_per_level: u32,
    pub fuel: u32,
    pub first_block: u32,
    pub blocks: u32,
    pub block_rows: u32,
}

#[bundle]
pub struct Timetable {
    pub terminals: Terminals,
    pub quotes: RailQuotes,
    pub terms: RailTerms,
}

#[cube]
impl Timetable {
    pub fn serves(&self) -> bool {
        self.terms.open > 0 && self.terms.stations > 0
    }

    pub fn terminal(&self, actor: u32) -> TerminalView {
        self.terminals.at(Ref::<Terminal>::new(actor))
    }

    pub fn quote(&self, origin: u32, destination: u32, limit: u32) -> RailQuoteView {
        let pair = origin * self.terms.stations + destination;
        self.quotes
            .at(Ref::<RailQuote>::new(pair * self.terms.ring + limit))
    }
}

#[bundle]
pub struct Tracks {
    pub carriers: Carriers,
    pub segments: Segments,
    pub regions: RailRegions,
    pub materials: TrackMaterials,
    pub laid: Partition<segment::owner>,
    pub held: Partition<rail_region::owner>,
    pub terms: RailTerms,
}

#[cube]
impl Tracks {
    pub fn firm(&self, carrier: u32) -> u32 {
        self.carriers.at(Ref::<Carrier>::new(carrier)).firm().row()
    }
}

pub type Timetables = ComptimeOption<Timetable>;
pub type Networks = ComptimeOption<Tracks>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompanyRecord {
    pub firm: u32,
    pub founder: u32,
    pub freight_rate: u32,
    pub access_fee: u32,
    pub identity: Identity,
}

#[derive(Clone)]
pub struct Companies {
    pub records: Vec<CompanyRecord>,
    pub carriers: TableStore,
    pub rights: TableStore,
}

#[derive(Clone)]
pub struct Network {
    pub availability: RouteAvailability,
    pub companies: Companies,
    pub tracks: Store,
    pub routes: TableStore,
    pub quotes: TableStore,
    pub layout: RailTerms,
}

impl Network {
    pub fn terms(&self) -> RailTerms {
        RailTerms {
            open: match self.availability {
                RouteAvailability::Available => 1,
                RouteAvailability::Dormant => 0,
            },
            ..self.layout
        }
    }

    pub fn geography(&self) -> impl Iterator<Item = &TableStore> {
        self.tracks.tables().iter().chain([&self.companies.rights])
    }

    pub fn service(&self) -> [&TableStore; 3] {
        [&self.companies.carriers, &self.routes, &self.quotes]
    }

    pub fn terminals(device: &Device, actors: usize) -> TableStore {
        TableStore::cleared::<Terminal>(device, actors)
    }
}
