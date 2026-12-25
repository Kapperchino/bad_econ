use super::{
    Actor, ActorKind, ActorRows, Establishments, Field, Good, Position, Row, Scenario, State,
    Technique,
    actors::Axis,
    enterprise::{EnterpriseState, Ownership},
    property::{AssignedRegion, PropertyUse, RegionIndex, first_repair_day},
};
use anyhow::{Context, Result};
use serde::Serialize;
use std::collections::BTreeMap;
use std::sync::Arc;

pub const HOUSEHOLDS_PER_BUILDING: usize = 32;
pub const DEFAULT_HOUSING_UNITS: u32 = 8;
pub const COMMUTE_LIMIT_MINUTES: u32 = 60;
pub const UNINHABITED_PER_THOUSAND_INHABITED: u64 = 47;

#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct RentalBusiness {
    pub homes: u64,
    pub income: u64,
}

struct RentalAccount {
    landlord: usize,
    tenants: Vec<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tenancy {
    pub tenant: usize,
    pub landlord: usize,
}

struct Building {
    landlord: usize,
    position: Position,
}

struct Buildings {
    standing: Vec<Building>,
    regions: BTreeMap<RegionIndex, RentalRegion>,
}

#[derive(Clone)]
pub struct RentalRegistry {
    buildings: Arc<Buildings>,
    first_firm: usize,
    premises: Vec<Option<usize>>,
}

struct RentalSite {
    account: usize,
    ordinal: usize,
    position: Position,
}

enum RentalTree {
    Empty,
    Site {
        site: RentalSite,
        axis: Axis,
        lower: Box<RentalTree>,
        upper: Box<RentalTree>,
    },
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct RentalMatch {
    distance: u32,
    priority: usize,
    account: usize,
}

impl RentalTree {
    fn new(mut sites: Vec<RentalSite>, axis: Axis) -> Self {
        match sites.len() {
            0 => Self::Empty,
            count => {
                let middle = count / 2;
                sites.select_nth_unstable_by_key(middle, |site| {
                    (axis.coordinate(site.position), site.account)
                });
                let upper = sites.split_off(middle + 1);
                let site = sites.pop().expect("rental tree median");
                Self::Site {
                    site,
                    axis,
                    lower: Box::new(Self::new(sites, axis.next())),
                    upper: Box::new(Self::new(upper, axis.next())),
                }
            }
        }
    }

    fn nearest(
        &self,
        position: Position,
        start: usize,
        count: usize,
        best: RentalMatch,
    ) -> RentalMatch {
        match self {
            Self::Empty => best,
            Self::Site {
                site,
                axis,
                lower,
                upper,
            } => {
                let candidate = RentalMatch {
                    distance: position.distance(site.position),
                    priority: (site.ordinal + count - start) % count,
                    account: site.account,
                };
                let coordinate = axis.coordinate(position);
                let split = axis.coordinate(site.position);
                let (near, far) = if coordinate < split {
                    (lower, upper)
                } else {
                    (upper, lower)
                };
                let nearest = near.nearest(position, start, count, best.min(candidate));
                if coordinate.abs_diff(split) <= nearest.distance {
                    far.nearest(position, start, count, nearest)
                } else {
                    nearest
                }
            }
        }
    }
}

struct RentalRegion {
    tree: RentalTree,
    count: usize,
}

impl RentalRegion {
    fn new(sites: Vec<RentalSite>) -> Self {
        Self {
            count: sites.len(),
            tree: RentalTree::new(sites, Axis::Horizontal),
        }
    }

    fn account(&self, position: Position, household: usize) -> usize {
        self.tree
            .nearest(
                position,
                household % self.count,
                self.count,
                RentalMatch {
                    distance: u32::MAX,
                    priority: usize::MAX,
                    account: usize::MAX,
                },
            )
            .account
    }
}

fn opening_homes(occupants: u64) -> u64 {
    (occupants * (1000 + UNINHABITED_PER_THOUSAND_INHABITED)).div_ceil(1000)
}

fn region(scenario: &Scenario, position: Position) -> RegionIndex {
    scenario
        .config()
        .region(position)
        .expect("validated property region")
}

impl Buildings {
    fn of(scenario: &Scenario, actors: &ActorRows) -> Self {
        let standing = actors
            .firm_indices()
            .filter(|&index| actors.kind(index) == ActorKind::Firm(Good::Housing))
            .map(|landlord| Building {
                landlord,
                position: actors.position(landlord),
            })
            .collect::<Vec<_>>();
        let regions = standing.iter().enumerate().fold(
            BTreeMap::<RegionIndex, Vec<RentalSite>>::new(),
            |mut regions, (account, building)| {
                let sites = regions
                    .entry(region(scenario, building.position))
                    .or_default();
                sites.push(RentalSite {
                    account,
                    ordinal: sites.len(),
                    position: building.position,
                });
                regions
            },
        );
        Self {
            standing,
            regions: regions
                .into_iter()
                .map(|(region, sites)| (region, RentalRegion::new(sites)))
                .collect(),
        }
    }

    fn account(&self, scenario: &Scenario, index: usize, actor: &Actor) -> Option<usize> {
        let household = match actor.kind {
            ActorKind::Household => Some(index),
            ActorKind::Firm(Good::Housing) => None,
            ActorKind::Firm(_) => Some(actor.owner.0),
        }?;
        self.regions
            .get(&region(scenario, actor.position))
            .map(|sites| sites.account(actor.position, household))
    }

    fn landlord(&self, scenario: &Scenario, index: usize, actor: &Actor) -> Option<usize> {
        self.account(scenario, index, actor)
            .map(|account| self.standing[account].landlord)
    }

    fn keep(&self, index: usize, actor: &Actor) -> bool {
        let found = self
            .standing
            .binary_search_by_key(&index, |building| building.landlord);
        match (found, actor.kind) {
            (Ok(at), ActorKind::Firm(Good::Housing)) => {
                self.standing[at].position == actor.position
            }
            (Err(_), ActorKind::Firm(Good::Housing)) | (Ok(_), _) => false,
            (Err(_), _) => true,
        }
    }

    fn accounts(&self, scenario: &Scenario, actors: &ActorRows) -> Vec<RentalAccount> {
        let accounts = self
            .standing
            .iter()
            .map(|building| RentalAccount {
                landlord: building.landlord,
                tenants: Vec::new(),
            })
            .collect::<Vec<_>>();
        actors
            .iter()
            .enumerate()
            .filter_map(|(tenant, actor)| Some((tenant, self.account(scenario, tenant, &actor)?)))
            .fold(accounts, |mut accounts, (tenant, account)| {
                accounts[account].tenants.push(tenant);
                accounts
            })
    }
}

impl RentalRegistry {
    pub fn new(scenario: &Scenario, actors: &ActorRows) -> Self {
        let buildings = Buildings::of(scenario, actors);
        let first_firm = actors.first_firm();
        Self {
            premises: (first_firm..)
                .zip(actors.iter_from(first_firm))
                .map(|(index, actor)| match actor.kind {
                    ActorKind::Household => None,
                    ActorKind::Firm(_) => buildings.landlord(scenario, index, &actor),
                })
                .collect(),
            buildings: Arc::new(buildings),
            first_firm,
        }
    }

    pub fn landlords(&self) -> impl ExactSizeIterator<Item = usize> + '_ {
        self.buildings
            .standing
            .iter()
            .map(|building| building.landlord)
    }

    pub fn tenancies(&self) -> impl Iterator<Item = Tenancy> + '_ {
        (self.first_firm..)
            .zip(&self.premises)
            .filter_map(|(tenant, landlord)| landlord.map(|landlord| Tenancy { tenant, landlord }))
    }

    pub fn revised(
        &self,
        scenario: &Scenario,
        actors: &ActorRows,
        changes: impl IntoIterator<Item = usize>,
    ) -> Option<Self> {
        let added = self.first_firm + self.premises.len()..actors.len();
        let changed = changes
            .into_iter()
            .chain(added)
            .filter(|&index| actors.kind(index).is_firm())
            .collect::<Vec<_>>();
        let kept = changed
            .iter()
            .all(|&index| self.buildings.keep(index, &actors.at(index)));
        match kept {
            true => self.relet(scenario, actors, &changed),
            false => Some(Self::new(scenario, actors)),
        }
    }

    fn relet(&self, scenario: &Scenario, actors: &ActorRows, changed: &[usize]) -> Option<Self> {
        let mut premises = self.premises.clone();
        premises.resize(actors.len() - self.first_firm, None);
        changed.iter().for_each(|&index| {
            premises[index - self.first_firm] =
                self.buildings.landlord(scenario, index, &actors.at(index));
        });
        (premises != self.premises).then(|| Self {
            buildings: self.buildings.clone(),
            first_firm: self.first_firm,
            premises,
        })
    }
}

pub fn initialize(scenario: &Scenario, state: &mut State) -> Result<()> {
    let config = scenario.config();
    let mut households = BTreeMap::<RegionIndex, Vec<usize>>::new();
    for (index, actor) in state.actors.iter().enumerate() {
        if actor.kind.is_household() && config.rent.is_some() {
            households
                .entry(region(scenario, actor.position))
                .or_default()
                .push(index);
        }
    }
    let mut additions = Vec::new();
    for (region_index, members) in households {
        let existing = state.actors.iter().any(|actor| {
            actor.kind == ActorKind::Firm(Good::Housing)
                && region(scenario, actor.position) == region_index
        });
        if !existing {
            let sites: Vec<_> = match scenario.cohorts() {
                Some(layout) => layout
                    .rental_sites
                    .get(&region_index)
                    .cloned()
                    .unwrap_or_default(),
                None => members
                    .chunks(HOUSEHOLDS_PER_BUILDING)
                    .map(|group| group[0])
                    .collect(),
            };
            for site in sites {
                let owner = match &config.property {
                    Some(property) => state
                        .actors
                        .row_of(property.at(region_index).landowner)
                        .context("missing landowner")?,
                    None => Row(site),
                };
                additions.push(Actor {
                    identity: state.next_identity.actor(),
                    position: state.actors.at(site).position,
                    kind: ActorKind::Firm(Good::Housing),
                    owner,
                    capacity: 0,
                    establishments: Establishments::ONE,
                });
                state.next_identity = state
                    .next_identity
                    .advanced(1)
                    .context("rental identity capacity exhausted")?;
            }
        }
    }
    let before = state.actors.len();
    let after = before + additions.len();
    if after > before {
        state.values = state.values.with_rows(scenario.fields(), before, after);
        state.actors.extend(additions);
    }
    for index in before..after {
        let actor = state.actors.at(index);
        state.set_recipe(
            index,
            super::industry::Recipe {
                technique: Technique::housing(match config.property {
                    Some(_) => 1,
                    None => DEFAULT_HOUSING_UNITS,
                })?,
                inputs: Good::Housing.inputs(),
            },
        );
        state.retain_basic_recipe(index);
        state.set_code(index, EnterpriseState::Operating);
        state.set(Field::EquipmentCondition, index, 1000);
        state.set(
            Field::Price,
            index,
            config
                .rent
                .map_or(1, |rent| {
                    rent.household_daily
                        .clamp(config.minimum_price.get(), crate::arithmetic::PRICE_LIMIT)
                })
                .into(),
        );
        state.set(Field::Wage, index, 1);
        state.set(
            Field::FirstInputCost,
            index,
            Good::Construction.initial_price().into(),
        );
        if config.people.is_some() && state.get(Field::InvestmentFirm, actor.owner.0) == 0 {
            state.assign(Field::InvestmentFirm, actor.owner.0, index);
        }
        let owner = state.actors.at(actor.owner.0).identity;
        state.ownership.push(Ownership::sole(actor.identity, owner));
        if config.property.is_some() {
            state.set(
                Field::PropertyRegion,
                index,
                AssignedRegion::from(region(scenario, actor.position)).word(),
            );
            state.set_code(index, PropertyUse::Housing);
        }
    }
    for account in Buildings::of(scenario, &state.actors).accounts(scenario, &state.actors) {
        let automatic = account.landlord >= before
            || (config.population.is_none() && config.property.is_none());
        let mut plots = 0;
        for tenant in account.tenants {
            state.assign(Field::Landlord, tenant, account.landlord);
            if let (true, ActorKind::Household, 0) = (
                automatic,
                state.actors.at(tenant).kind,
                state.get(Field::LandPlots, tenant),
            ) {
                plots += match config.property {
                    Some(_) => state.get(Field::OccupiedPlots, tenant),
                    None => u64::from(state.actors.at(tenant).capacity),
                };
                state.set(Field::OccupiedPlots, tenant, 0);
            }
        }
        let site = account.landlord;
        let occupied = match (automatic, &config.property) {
            (true, Some(_)) => plots,
            (true, None) => opening_homes(plots).div_ceil(state.get(Field::OutputTicks, site)),
            (false, Some(_)) => state.get(Field::OccupiedPlots, site),
            (false, None) => state.get(Field::OccupiedPlots, site).max(1),
        };
        state.set(Field::OccupiedPlots, site, occupied);
        state.set(Field::MaintenanceDays, site, first_repair_day(site));
        state.set(
            Field::Demand,
            site,
            occupied * state.get(Field::OutputTicks, site),
        );
    }
    Ok(())
}
