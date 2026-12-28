use super::{
    ActorKind, ActorRows, Field, Good, Identity, LayoutColumn, Position, Row, Scenario, State,
    actors::Axis, property::PropertyConfig,
};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub const DEFAULT_CREW_CAPACITY: u32 = 32;
pub const MAXIMUM_CREW_CAPACITY: u32 = 10_000;
pub const MOST_CREWED_FIRMS: u32 = crate::ScenarioConfig::MOST_WORKERS / MAXIMUM_CREW_CAPACITY;
pub const CART_LOAD_KILOGRAMS: u32 = crate::Vehicle::Cart.payload_kilograms();
pub const CART_FEED_PER_SHIFT: u32 = 7;
pub const GENERATED_FREIGHT_RATE: u32 = 2;

pub fn most_crews(firms: u32) -> u32 {
    firms.clamp(1, MOST_CREWED_FIRMS) * MAXIMUM_CREW_CAPACITY
}

pub const fn opening_feed(crews: u64, days: u32) -> u64 {
    crews * CART_FEED_PER_SHIFT as u64 * days as u64
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Carting {
    minutes: u32,
}

impl Carting {
    pub const fn of(shifts: crate::shifts::ShiftLengths) -> Self {
        Self {
            minutes: shifts.railway_minutes(),
        }
    }

    pub const fn minutes(self) -> u32 {
        self.minutes
    }

    pub const fn billable_minutes(self) -> u32 {
        self.minutes * 3 / 2
    }

    pub const fn nominal_fare(self, wage: u32) -> u32 {
        self.billable_minutes() * wage
    }

    pub fn fare(self, wage: u32, good: Good, days: u32) -> u64 {
        Self::carriage(self.nominal_fare(wage), good, days)
    }

    pub fn carriage(load_fare: u32, good: Good, days: u32) -> u64 {
        (u64::from(days)
            * u64::from(load_fare)
            * u64::from(crate::Vehicle::Cart.freight_grams(good)))
        .div_ceil(u64::from(CART_LOAD_KILOGRAMS) * u64::from(crate::measures::GRAMS_PER_KILOGRAM))
    }
}
pub const SEGMENTS_PER_CREW: u32 = 4;
pub const MAINTENANCE_TRACK_UNITS: u32 = 10_000;
pub const MAX_TRACK_LEVEL: u32 = 10_000;
const LEVELS_PER_TRAIN: u32 = 5;
pub const FUEL_UNITS: u32 = 1000;

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct RailMaterials {
    pub coal: u32,
    pub steel: u32,
    pub locomotives: u32,
}

impl RailMaterials {
    pub const GOODS: [Good; 3] = [Good::Coal, Good::Steel, Good::Locomotives];

    pub fn quantities(self) -> [u32; 3] {
        [self.coal, self.steel, self.locomotives]
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct RailUpkeep {
    pub steel: u32,
    pub locomotives: u32,
}

impl RailUpkeep {
    pub fn quantities(self) -> [u32; 3] {
        [0, self.steel, self.locomotives]
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub enum RailSharing {
    #[default]
    Shared,
    Private,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct RailAgreement {
    pub owner: Identity,
    pub carrier: Identity,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct RailConnection {
    pub firm: Identity,
    pub company: Identity,
    pub station: Position,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct RailwayCompany {
    pub firm: Identity,
    pub freight_rate: u32,
    pub access_fee: u32,
    #[serde(default)]
    pub sharing: RailSharing,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct RailSegment {
    pub company: Identity,
    pub from: Position,
    pub to: Position,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Track {
    company: Identity,
    lower: Position,
    upper: Position,
}

impl RailSegment {
    fn track(&self) -> Track {
        Track {
            company: self.company,
            lower: self.from.min(self.to),
            upper: self.from.max(self.to),
        }
    }
}

struct PlannedTrack {
    turn: usize,
    segment: RailSegment,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FirmSite {
    pub identity: Identity,
    pub operator: Identity,
    pub good: Good,
    pub position: Position,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Neighbour {
    distance: u32,
    identity: Identity,
    position: Position,
}

impl FirmSite {
    const NEIGHBOURS: usize = 6;

    fn nearest(&self, firms: &[Self]) -> Vec<Position> {
        firms
            .iter()
            .filter(|firm| firm.position != self.position)
            .map(|firm| Neighbour {
                distance: self.position.distance(firm.position),
                identity: firm.identity,
                position: firm.position,
            })
            .fold(BTreeSet::new(), |mut nearest, neighbour| {
                match nearest.last() {
                    Some(farthest)
                        if nearest.len() == Self::NEIGHBOURS && neighbour > *farthest => {}
                    _ => {
                        nearest.insert(neighbour);
                    }
                }
                match nearest.len() > Self::NEIGHBOURS {
                    true => nearest.pop_last(),
                    false => None,
                };
                nearest
            })
            .into_iter()
            .map(|neighbour| neighbour.position)
            .collect()
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct RailwayConfig {
    pub speed_multiplier: u32,
    pub length_unit: u32,
    pub units_per_level: u32,
    pub construction: RailMaterials,
    pub maintenance: RailUpkeep,
    pub fuel: u32,
    pub companies: Vec<RailwayCompany>,
    pub segments: Vec<RailSegment>,
    pub connections: Vec<RailConnection>,
    pub sharing_agreements: Vec<RailAgreement>,
}

impl Default for RailwayConfig {
    fn default() -> Self {
        Self {
            speed_multiplier: 8,
            length_unit: 100,
            units_per_level: 100,
            construction: RailMaterials {
                coal: 20,
                steel: 40,
                locomotives: 5,
            },
            maintenance: RailUpkeep {
                steel: 200,
                locomotives: 20,
            },
            fuel: 9,
            companies: Vec::new(),
            segments: Vec::new(),
            connections: Vec::new(),
            sharing_agreements: Vec::new(),
        }
    }
}

impl RailwayConfig {
    pub fn generated(firms: &[FirmSite], actors: &ActorRows, map_size: u32) -> Self {
        let railways = firms
            .iter()
            .filter(|firm| firm.good == Good::Railway)
            .collect::<Vec<_>>();
        let station = |position: Position| Position {
            x: (position.x * 8 / map_size * map_size / 8 + map_size / 16).min(map_size - 1),
            y: (position.y * 8 / map_size * map_size / 8 + map_size / 16).min(map_size - 1),
        };
        let mut planned = railways
            .iter()
            .enumerate()
            .flat_map(|(index, firm)| {
                let from = station(firm.position);
                firm.nearest(firms)
                    .into_iter()
                    .chain(railways.get(index + 1).map(|next| next.position))
                    .map(station)
                    .filter(|&to| to != from)
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .enumerate()
                    .map(move |(turn, to)| PlannedTrack {
                        turn,
                        segment: RailSegment {
                            company: firm.operator,
                            from,
                            to,
                        },
                    })
            })
            .collect::<Vec<_>>();
        planned.sort_by_key(|track| (track.segment.company, track.turn));
        let mut laid = BTreeSet::new();
        let segments = planned
            .into_iter()
            .map(|track| track.segment)
            .filter(|segment| laid.insert(segment.track()))
            .collect();
        let usual = Self::default();
        let mut config = Self {
            length_unit: (map_size / 10).max(1),
            units_per_level: crate::Vehicle::goods_train_kilograms() / LEVELS_PER_TRAIN,
            construction: RailMaterials {
                coal: usual.construction.coal / LEVELS_PER_TRAIN,
                steel: usual.construction.steel / LEVELS_PER_TRAIN,
                locomotives: usual.construction.locomotives / LEVELS_PER_TRAIN,
            },
            maintenance: RailUpkeep {
                steel: usual.maintenance.steel / LEVELS_PER_TRAIN,
                locomotives: usual.maintenance.locomotives / LEVELS_PER_TRAIN,
            },
            companies: railways
                .iter()
                .map(|firm| firm.operator)
                .collect::<BTreeSet<_>>()
                .into_iter()
                .map(|firm| RailwayCompany {
                    firm,
                    freight_rate: GENERATED_FREIGHT_RATE,
                    access_fee: 1,
                    sharing: RailSharing::Shared,
                })
                .collect(),
            segments,
            ..usual
        };
        let sites = actors.firm_actors().collect::<Vec<_>>();
        let stations = config.stations();
        config.connections = sites
            .iter()
            .filter(|firm| firm.capacity >= 20 && firm.kind != ActorKind::Firm(Good::Railway))
            .filter(|firm| !stations.contains(&firm.position))
            .take(256usize.saturating_sub(stations.len()))
            .filter_map(|firm| {
                stations
                    .iter()
                    .min_by_key(|station| firm.position.distance(**station))
                    .and_then(|station| {
                        config
                            .segments
                            .iter()
                            .find(|segment| segment.from == *station || segment.to == *station)
                            .map(|segment| RailConnection {
                                firm: firm.identity,
                                company: segment.company,
                                station: *station,
                            })
                    })
            })
            .collect();
        config
    }

    pub fn new(mut config: Self, actors: &ActorRows, map_size: u32) -> Result<Self> {
        let identities = config
            .companies
            .iter()
            .map(|company| company.firm)
            .collect::<BTreeSet<_>>();
        let stations = config.stations();
        let mut connections = BTreeSet::new();
        for connection in &config.connections {
            let firm = actors
                .firm_actors()
                .find(|actor| actor.identity == connection.firm)
                .context("rail connection requires an existing firm")?;
            (identities.contains(&connection.company)
                && stations.contains(&connection.station)
                && connections.insert(connection.firm))
            .then_some(())
            .context(
                "rail connection requires a known operator, a network station, and a unique firm",
            )?;
            let existing = config.segments.iter().any(|segment| {
                segment.company == connection.company
                    && ((segment.from == firm.position && segment.to == connection.station)
                        || (segment.to == firm.position && segment.from == connection.station))
            });
            if firm.position != connection.station && !existing {
                config.segments.push(RailSegment {
                    company: connection.company,
                    from: firm.position,
                    to: connection.station,
                });
            }
        }
        let mut agreements = BTreeSet::new();
        let sharing = config.sharing_agreements.iter().all(|agreement| {
            identities.contains(&agreement.owner)
                && identities.contains(&agreement.carrier)
                && agreement.owner != agreement.carrier
                && agreements.insert((agreement.owner, agreement.carrier))
        });
        let rates = config.companies.iter().all(|company| {
            (1..=1000).contains(&company.freight_rate)
                && (1..=1000).contains(&company.access_fee)
                && actors.firm_actors().any(|actor| {
                    actor.identity == company.firm && actor.kind == ActorKind::Firm(Good::Railway)
                })
        });
        let mut edges = BTreeSet::new();
        let segments = config.segments.iter().all(|segment| {
            let RailSegment { from, to, .. } = *segment;
            identities.contains(&segment.company)
                && from != to
                && from.on_map(map_size)
                && to.on_map(map_size)
                && edges.insert(segment.track())
        });
        let materials = [
            (config.construction.steel, config.maintenance.steel),
            (
                config.construction.locomotives,
                config.maintenance.locomotives,
            ),
        ]
        .into_iter()
        .all(|(build, upkeep)| (1..build * MAINTENANCE_TRACK_UNITS).contains(&upkeep))
            && config
                .construction
                .quantities()
                .into_iter()
                .all(|build| build <= 1000)
            && (1..=FUEL_UNITS).contains(&config.fuel);
        let units = config
            .segments
            .iter()
            .map(|segment| {
                (u64::from(segment.from.x.abs_diff(segment.to.x))
                    + u64::from(segment.from.y.abs_diff(segment.to.y)))
                .div_ceil(u64::from(config.length_unit.max(1)))
            })
            .sum::<u64>();
        (identities.len() == config.companies.len()
            && rates
            && sharing
            && segments
            && materials
            && (2..=100).contains(&config.speed_multiplier)
            && config.length_unit > 0
            && (1..=100_000).contains(&config.units_per_level)
            && units <= 100_000
            && config.stations().len() <= 256)
            .then_some(config)
            .context(
                "invalid railway companies, track endpoints, rates, materials, or network bounds",
            )
    }

    pub fn route_origins(&self) -> usize {
        self.segments
            .iter()
            .flat_map(|segment| {
                [
                    (segment.company, segment.from),
                    (segment.company, segment.to),
                ]
            })
            .collect::<BTreeSet<_>>()
            .len()
    }

    pub fn stations(&self) -> Vec<Position> {
        self.segments
            .iter()
            .flat_map(|segment| [segment.from, segment.to])
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    }

    pub fn audit(&self, state: &State) -> Result<()> {
        let mut counts = BTreeMap::<Identity, u64>::new();
        for segment in &self.segments {
            *counts.entry(segment.company).or_default() += 1;
        }
        for (index, actor) in state.actors.iter().enumerate() {
            let segments = counts.get(&actor.identity).copied().unwrap_or(0);
            let built = state.get(Field::RailBuilt, index);
            let operating = state.get(Field::RailOperating, index);
            (built <= segments
                && (operating == 0 || operating == built)
                && state.get(Field::FreightEscrow, index) == 0)
                .then_some(())
                .context("invalid railway construction, operation, or unpaid freight")?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum RailStatus {
    Planned,
    Operating,
    Suspended,
}

#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct RailwayBusiness {
    pub built_segments: u64,
    pub operating_segments: u64,
    pub daily_receipts: u64,
    pub daily_capacity: u64,
    pub scheduled_units: u64,
    pub carried_units: u64,
    pub available_units: u64,
}

impl RailwayBusiness {
    pub fn status(&self) -> RailStatus {
        match (self.built_segments, self.operating_segments) {
            (0, _) => RailStatus::Planned,
            (_, 0) => RailStatus::Suspended,
            _ => RailStatus::Operating,
        }
    }
}

enumerated! {
#[repr(u32)]
#[derive(Clone, Copy, Debug)]
pub enum RailCapacityField {
    Level,
    Available,
    Demand,
    Offered,
}
}

impl RailCapacityField {
    pub const COUNT: usize = Self::ALL.len();
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RailRegion {
    pub company: usize,
    pub region: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RailGeography {
    pub regions: Vec<RailRegion>,
    pub segments: Vec<Vec<usize>>,
}

impl RailGeography {
    pub fn new(config: &RailwayConfig, property: Option<&PropertyConfig>) -> Result<Self> {
        let mut geography = Self::default();
        let mut regions = BTreeMap::new();
        let mut records = BTreeMap::new();
        for segment in &config.segments {
            let company = config
                .companies
                .iter()
                .position(|company| company.firm == segment.company)
                .context("unknown railway company")?;
            let corner = Position {
                x: segment.to.x,
                y: segment.from.y,
            };
            let mut positions = Vec::new();
            for (from, to) in [(segment.from, corner), (corner, segment.to)] {
                let axis = Axis::between(from, to);
                let coordinate = |position: Position| axis.coordinate(position);
                let low = coordinate(from).min(coordinate(to));
                let high = coordinate(from).max(coordinate(to));
                let boundaries = match property {
                    Some(property) => property
                        .regions
                        .iter()
                        .flat_map(|region| [coordinate(region.lower), coordinate(region.upper)])
                        .collect::<BTreeSet<_>>(),
                    None => ((low / config.length_unit + 1)..=high / config.length_unit)
                        .map(|cell| cell * config.length_unit)
                        .collect(),
                };
                let mut points = boundaries
                    .into_iter()
                    .filter(|boundary| low < *boundary && *boundary <= high)
                    .flat_map(|boundary| [boundary - 1, boundary])
                    .chain([low, high])
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .collect::<Vec<_>>();
                if coordinate(from) > coordinate(to) {
                    points.reverse();
                }
                positions.extend(points.into_iter().map(|point| axis.position(point, from)));
            }
            let mut path = Vec::new();
            for position in positions {
                let key = match property {
                    Some(property) => (property.region(position)?.0 as u32, 0),
                    None => (
                        position.x / config.length_unit,
                        position.y / config.length_unit,
                    ),
                };
                let next_region = regions.len();
                let region = *regions.entry(key).or_insert(next_region);
                let next_record = geography.regions.len();
                let record = *records.entry((company, region)).or_insert_with(|| {
                    geography.regions.push(RailRegion { company, region });
                    next_record
                });
                if path.last() != Some(&record) {
                    path.push(record);
                }
            }
            geography.segments.push(path);
        }
        (geography.regions.len() <= 100_000
            && geography.segments.iter().map(Vec::len).sum::<usize>() <= 200_000)
            .then_some(geography)
            .context("railway network exceeds regional capacity bounds")
    }

    pub fn blocks(&self, initial_actors: usize) -> usize {
        self.regions.len().div_ceil(initial_actors)
    }

    pub fn coordinate(
        &self,
        scenario: &Scenario,
        state: &State,
        field: RailCapacityField,
        region: usize,
    ) -> usize {
        let stride = scenario.actors();
        state.position(
            scenario.layout().column(LayoutColumn::RailCapacity(
                field as usize * self.blocks(stride) + region / stride,
            )),
            region % stride,
        )
    }

    pub fn audit(&self, scenario: &Scenario, state: &State) -> Result<()> {
        let mut stocks = vec![0u64; scenario.config().railway.companies.len()];
        for (region, record) in self.regions.iter().enumerate() {
            let value = |field| {
                state
                    .values
                    .at(self.coordinate(scenario, state, field, region))
            };
            let level = value(RailCapacityField::Level);
            let stock = value(RailCapacityField::Available);
            (level <= u64::from(MAX_TRACK_LEVEL)
                && stock <= level * u64::from(scenario.config().railway.units_per_level))
            .then_some(())
            .context("invalid regional railway capacity")?;
            stocks[record.company] += stock;
        }
        for (company, stock) in scenario.config().railway.companies.iter().zip(stocks) {
            let Row(firm) = state
                .actors
                .row_of(company.firm)
                .context("unknown railway operator")?;
            (state.get(Field::Railway, firm) == stock)
                .then_some(())
                .context("regional rail supply disagrees with railway inventory")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Experiment, Scenario, ScenarioConfig};
    use serde_json::json;

    #[test]
    fn track_wears_as_it_did_when_an_older_scenario_was_saved() -> Result<()> {
        let mut document =
            serde_json::to_value(Scenario::baseline(3, 42, Experiment::Baseline)?.config())?;
        document["railway"]["maintenance"] = json!({ "steel": 20, "locomotives": 2 });
        let current: ScenarioConfig = serde_json::from_value(document.clone())?;
        assert_eq!(current.railway.maintenance.quantities(), [0, 20, 2]);
        document["version"] = json!(10);
        let old: ScenarioConfig = serde_json::from_value(document)?;
        assert_eq!(
            old.railway.maintenance,
            RailwayConfig::default().maintenance
        );
        Ok(())
    }
}
