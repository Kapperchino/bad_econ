use super::codes::{StateCode, word_codes};
use super::{
    ActorKind, Field, Good, GoodKind, Identity, Position, Row, Scenario, State,
    enterprise::{EnterpriseModel, EnterpriseState},
};
use crate::arithmetic::accumulate;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

pub const CONSTRUCTION_WORK_PER_PLOT: u32 = 263;
pub const REPAIR_CYCLE_DAYS: u32 = 365;
pub const REPAIRS_PER_MILLE: u32 = 15;
pub const BUILDERS_PER_MILLION_PEOPLE: u64 = 24_190;

pub const fn yearly_repairs(work: u32) -> u32 {
    (work * REPAIRS_PER_MILLE).div_ceil(1000)
}

pub fn first_repair_day(site: usize) -> u64 {
    1 + site as u64 % u64::from(REPAIR_CYCLE_DAYS)
}

word_codes! {
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum PropertyUse {
    Housing = 1,
    Farm = 2,
    Factory = 3,
    Store = 4,
}
}

impl StateCode for PropertyUse {
    const FIELD: Field = Field::PropertyUse;
}

impl PropertyUse {
    pub const fn construction_days(self) -> u32 {
        match self {
            Self::Housing => 3 * 7,
            Self::Farm => 2 * 7,
            Self::Factory => 8 * 7,
            Self::Store => 0,
        }
    }

    pub fn for_site(state: &State, site: usize) -> Self {
        match (
            state.actors.kind(site),
            EnterpriseModel::at(state, site).is_merchant(),
        ) {
            (ActorKind::Household | ActorKind::Firm(Good::Housing), _) => Self::Housing,
            (_, true) => Self::Store,
            (ActorKind::Firm(good), false) => match good.kind() {
                GoodKind::Natural => Self::Farm,
                GoodKind::Manufactured => Self::Factory,
            },
        }
    }
}

word_codes! {
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub enum ProjectStatus {
    #[default]
    None = 0,
    Requested = 1,
    Building = 2,
    Completed = 3,
    Cancelled = 4,
}
}

impl StateCode for ProjectStatus {
    const FIELD: Field = Field::ProjectStatus;
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum Development {
    NewBuilding,
    Extension,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct RegionIndex(pub usize);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct AssignedRegion(u64);

impl AssignedRegion {
    pub fn word(self) -> u64 {
        self.0
    }

    pub fn region(self) -> Option<RegionIndex> {
        self.0
            .checked_sub(1)
            .and_then(|region| usize::try_from(region).ok())
            .map(RegionIndex)
    }
}

impl From<u64> for AssignedRegion {
    fn from(word: u64) -> Self {
        Self(word)
    }
}

impl From<RegionIndex> for AssignedRegion {
    fn from(RegionIndex(region): RegionIndex) -> Self {
        Self(region as u64 + 1)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct PropertyRegion {
    pub lower: Position,
    pub upper: Position,
    #[serde(alias = "space")]
    pub plots: u32,
    pub landowner: Identity,
}

impl PropertyRegion {
    pub fn contains(&self, position: Position) -> bool {
        position.within(self.lower, self.upper)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Building {
    pub site: Identity,
    #[serde(alias = "space")]
    pub plots: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ConstructionOrder {
    pub landowner: Identity,
    pub site: Identity,
    #[serde(alias = "space")]
    pub plots: u32,
    pub work: u32,
    pub development: Development,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct PropertyConfig {
    pub regions: Vec<PropertyRegion>,
    #[serde(default)]
    pub buildings: Vec<Building>,
    #[serde(default)]
    pub orders: Vec<ConstructionOrder>,
}

impl PropertyConfig {
    pub fn new(config: Self, map_size: u32) -> Result<Self> {
        let rectangles = config.regions.iter().all(|region| {
            region.lower.x < region.upper.x
                && region.lower.y < region.upper.y
                && region.upper.x <= map_size
                && region.upper.y <= map_size
                && region.plots > 0
                && region.landowner.0 > 0
        });
        let separate = config.regions.iter().enumerate().all(|(index, region)| {
            config.regions[..index].iter().all(|other| {
                region.upper.x <= other.lower.x
                    || other.upper.x <= region.lower.x
                    || region.upper.y <= other.lower.y
                    || other.upper.y <= region.lower.y
            })
        });
        let area = config
            .regions
            .iter()
            .map(|region| {
                u128::from(region.upper.x.saturating_sub(region.lower.x))
                    * u128::from(region.upper.y.saturating_sub(region.lower.y))
            })
            .sum::<u128>();
        let unique_buildings = config
            .buildings
            .iter()
            .map(|building| building.site)
            .collect::<BTreeSet<_>>();
        let unique_orders = config
            .orders
            .iter()
            .map(|order| order.site)
            .collect::<BTreeSet<_>>();
        let orders = config
            .orders
            .iter()
            .all(|order| order.plots > 0 && order.work > 0 && order.landowner.0 > 0);
        (rectangles
            && separate
            && area == u128::from(map_size).pow(2)
            && unique_buildings.len() == config.buildings.len()
            && unique_orders.len() == config.orders.len()
            && orders)
            .then_some(config)
            .context(
                "property regions must partition the map with positive plots; building sites and valid construction orders must be unique",
            )
    }

    pub fn region(&self, position: Position) -> Result<RegionIndex> {
        self.regions
            .iter()
            .position(|region| region.contains(position))
            .map(RegionIndex)
            .context("property site is outside its regions")
    }

    pub fn at(&self, RegionIndex(region): RegionIndex) -> &PropertyRegion {
        &self.regions[region]
    }

    pub fn initialize(&self, state: &mut State) -> Result<()> {
        let rental_regions = state
            .actors
            .iter()
            .filter(|actor| actor.kind == ActorKind::Firm(Good::Housing))
            .map(|actor| self.region(actor.position))
            .collect::<Result<BTreeSet<_>>>()?;
        for region in &self.regions {
            state
                .actors
                .iter()
                .any(|actor| actor.identity == region.landowner && actor.kind.is_household())
                .then_some(())
                .context("property region references a missing landowner household")?;
        }
        for index in 0..state.actors.len() {
            let actor = state.actors.at(index);
            let region = self.region(actor.position)?;
            state.set(
                Field::PropertyRegion,
                index,
                AssignedRegion::from(region).word(),
            );
            state.set_code(index, PropertyUse::for_site(state, index));
            let plots = match (
                actor.kind,
                rental_regions.contains(&region),
                state.get(Field::LandPlots, index),
            ) {
                (ActorKind::Household, true, 0) => 0,
                (ActorKind::Household, _, _) => u64::from(actor.capacity),
                _ => 1,
            };
            state.set(Field::OccupiedPlots, index, plots);
            state.set(
                Field::WorkersPerPlot,
                index,
                match actor.kind {
                    ActorKind::Household | ActorKind::Firm(Good::Railway) => 0,
                    ActorKind::Firm(_) => u64::from(actor.capacity),
                },
            );
        }
        for building in &self.buildings {
            let Row(site) = state
                .actors
                .row_of(building.site)
                .context("building references a missing site")?;
            state.set(Field::OccupiedPlots, site, building.plots.into());
        }
        for order in &self.orders {
            let Row(site) = state
                .actors
                .row_of(order.site)
                .context("construction order references a missing site")?;
            let actor = state.actors.at(site);
            let region = self.at(self.region(actor.position)?);
            let owner = match actor.kind {
                ActorKind::Household => actor.identity,
                ActorKind::Firm(_) => state.actors.at(actor.owner.0).identity,
            };
            (region.landowner == order.landowner && owner == order.landowner)
                .then_some(())
                .context("construction requires the region landowner to own its site")?;
            let plots = match order.development {
                Development::NewBuilding => u64::from(order.plots),
                Development::Extension => {
                    state.get(Field::OccupiedPlots, site) + u64::from(order.plots)
                }
            };
            (plots * state.get(Field::WorkersPerPlot, site) <= 10_000)
                .then_some(())
                .context("construction extension exceeds firm capacity")?;
            match order.development {
                Development::NewBuilding => {
                    state.set(Field::OccupiedPlots, site, 0);
                    if actor.kind.is_firm() {
                        state.set_code(site, EnterpriseState::Forming);
                    }
                }
                Development::Extension => (state.get(Field::OccupiedPlots, site) > 0)
                    .then_some(())
                    .context("an extension requires an existing building")?,
            }
            state.set(Field::RequestedPlots, site, order.plots.into());
            state.set(Field::RequestedWork, site, order.work.into());
            state.set(
                Field::ConstructionDaysRemaining,
                site,
                PropertyUse::for_site(state, site)
                    .construction_days()
                    .into(),
            );
            state.set_code(site, ProjectStatus::Requested);
        }
        for site in 0..state.actors.len() {
            let mut actor = state.actors.at(site);
            let capacity = match actor.kind {
                ActorKind::Household | ActorKind::Firm(Good::Railway) => u64::from(actor.capacity),
                ActorKind::Firm(_) => {
                    state.get(Field::WorkersPerPlot, site)
                        * state.get(Field::OccupiedPlots, site).max(1)
                }
            };
            (capacity <= 10_000 && (capacity > 0 || actor.kind == ActorKind::Firm(Good::Housing)))
                .then_some(())
                .context("building plots exceed staffing capacity")?;
            actor.capacity = capacity as u32;
            state.actors.set(site, actor);
        }
        for (region_index, region) in self.regions.iter().enumerate() {
            let occupied = (0..state.actors.len())
                .filter(|&actor| {
                    AssignedRegion::from(state.get(Field::PropertyRegion, actor)).region()
                        == Some(RegionIndex(region_index))
                })
                .map(|actor| state.get(Field::OccupiedPlots, actor))
                .sum::<u64>();
            let mut free = u64::from(region.plots)
                .checked_sub(occupied)
                .context("initial buildings exceed regional plots")?;
            for actor in 0..state.actors.len() {
                if state.actors.kind(actor).is_household()
                    && region.contains(state.actors.at(actor).position)
                {
                    let plots = state.get(Field::LandPlots, actor);
                    let retained = if plots <= free { plots } else { 0 };
                    state.set(Field::LandPlots, actor, retained);
                    state.set(Field::DisplacedPlots, actor, plots - retained);
                    free -= retained;
                    let work = match retained {
                        0 => 0,
                        _ => state.get(Field::CropWork, actor),
                    };
                    state.set(Field::CropWork, actor, work);
                }
            }
        }
        PropertySnapshot::new(self, state)?;
        Ok(())
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct RegionAllocation {
    pub plots: u64,
    pub housing: u64,
    pub farms: u64,
    pub factories: u64,
    pub stores: u64,
    pub reserved: u64,
    pub subsistence: u64,
    pub free: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct PropertySnapshot {
    pub regions: Vec<RegionAllocation>,
    pub displaced_plots: u64,
}

impl PropertySnapshot {
    pub fn new(config: &PropertyConfig, state: &State) -> Result<Self> {
        let mut regions = config
            .regions
            .iter()
            .map(|region| RegionAllocation {
                plots: region.plots.into(),
                ..RegionAllocation::default()
            })
            .collect::<Vec<_>>();
        let mut displaced_plots = 0;
        for index in 0..state.actors.len() {
            let actor = state.actors.at(index);
            let usage = PropertyUse::for_site(state, index);
            (state.get(Field::PropertyUse, index) == u64::from(usage))
                .then_some(())
                .context("property use does not match its site")?;
            let number = AssignedRegion::from(state.get(Field::PropertyRegion, index));
            let plots = state.get(Field::OccupiedPlots, index);
            let reserved = state.get(Field::ReservedPlots, index);
            let requested = state.get(Field::RequestedPlots, index);
            let remaining = state.get(Field::ConstructionRemaining, index);
            let requested_work = state.get(Field::RequestedWork, index);
            let days = state.get(Field::ConstructionDaysRemaining, index);
            let status = state.code::<ProjectStatus>(index)?;
            let project = match status {
                ProjectStatus::None | ProjectStatus::Completed | ProjectStatus::Cancelled => {
                    requested == 0
                        && requested_work == 0
                        && reserved == 0
                        && remaining == 0
                        && days == 0
                }
                ProjectStatus::Requested => {
                    requested > 0 && requested_work > 0 && reserved == 0 && remaining == 0
                }
                ProjectStatus::Building => {
                    (requested == 0) == (requested_work == 0) && reserved > 0
                }
            };
            (project && days <= u64::from(usage.construction_days()))
                .then_some(())
                .context("invalid property project state")?;
            let built = actor.kind.is_household()
                || plots > 0
                || state.get(Field::EnterpriseStatus, index)
                    != u64::from(EnterpriseState::Operating);
            built
                .then_some(())
                .context("an operating firm requires a completed building")?;
            let workers = state.get(Field::WorkersPerPlot, index);
            let expected = u128::from(workers) * u128::from(plots.max(1));
            let capacity = u64::from(actor.capacity) + state.get(Field::PendingCapacity, index);
            let staffing = match actor.kind {
                ActorKind::Household => workers == 0,
                ActorKind::Firm(Good::Housing) => workers == 0 && capacity == 0,
                ActorKind::Firm(Good::Railway) => workers == 0 && (1..=10_000).contains(&capacity),
                ActorKind::Firm(_) => {
                    workers > 0 && expected <= 10_000 && u128::from(capacity) == expected
                }
            };
            staffing
                .then_some(())
                .context("facility staffing does not match its developed plots")?;
            let produced = u128::from(state.get(Field::Produced, index));
            let unscaled = u128::from(state.get(Field::UnscaledProduced, index));
            let scaled = state.get(Field::ScaleRemainder, index) < 1000
                && produced >= unscaled
                && produced * 1000 <= unscaled * 1150;
            scaled
                .then_some(())
                .context("invalid scale production accounting")?;
            let region = number
                .region()
                .and_then(|RegionIndex(number)| regions.get_mut(number))
                .context("invalid property region")?;
            match state
                .code::<PropertyUse>(index)
                .context("invalid property use")?
            {
                PropertyUse::Housing => accumulate(&mut region.housing, plots)?,
                PropertyUse::Farm => accumulate(&mut region.farms, plots)?,
                PropertyUse::Factory => accumulate(&mut region.factories, plots)?,
                PropertyUse::Store => accumulate(&mut region.stores, plots)?,
            }
            accumulate(&mut region.reserved, reserved)?;
            let RegionIndex(current) = config.region(actor.position)?;
            accumulate(
                &mut regions[current].subsistence,
                state.get(Field::LandPlots, index),
            )?;
            accumulate(
                &mut displaced_plots,
                state.get(Field::DisplacedPlots, index),
            )?;
        }
        for region in &mut regions {
            let occupied = u128::from(region.housing)
                + u128::from(region.farms)
                + u128::from(region.factories)
                + u128::from(region.stores)
                + u128::from(region.reserved)
                + u128::from(region.subsistence);
            region.free = u64::try_from(
                u128::from(region.plots)
                    .checked_sub(occupied)
                    .context("regional land capacity exceeded")?,
            )?;
        }
        Ok(Self {
            regions,
            displaced_plots,
        })
    }

    pub fn from_state(scenario: &Scenario, state: &State) -> Result<Option<Self>> {
        scenario
            .config()
            .property
            .as_ref()
            .map(|config| Self::new(config, state))
            .transpose()
    }
}
