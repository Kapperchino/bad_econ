mod network;

use crate::tables::Actor;
use bad_econ_core::model::prelude::*;
use bad_econ_core::storage::codes::Code;
use bad_econ_core::{
    bundle,
    index::Partition,
    parameters, table,
    table::{Ref, TableName, Unique},
};
use bad_econ_domain::codes::word_codes;

pub use network::{Companies, Network};

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouteCacheState { Unknown = 0, Dirty = 1, Clean = 2 }
}

#[table]
pub struct Carrier {
    firm: Unique<Actor>,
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

pub struct StationPair;

impl TableName for StationPair {
    const NAME: &'static str = "StationPair";
}

#[table]
pub struct Junction {
    stations: Ref<StationPair>,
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
    pub block_rows: u32,
}

#[bundle]
pub struct Timetable {
    pub terminals: Terminals,
    pub quotes: RailQuotes,
    pub terms: RailTerms,
}

#[calculation]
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

#[calculation]
impl Tracks {
    pub fn firm(&self, carrier: u32) -> u32 {
        self.carriers.at(Ref::<Carrier>::new(carrier)).firm().row()
    }
}

#[value]
pub type Timetables = Option<Timetable>;
#[value]
pub type Networks = Option<Tracks>;
