use super::{
    Actor, ActorKind, ActorRows, Field, Good, Position, Row, Scenario, State, Technique,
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

#[derive(Clone)]
pub struct RentalAccount {
    pub landlord: usize,
    pub tenants: Vec<usize>,
}

#[derive(Clone)]
pub struct RentalRegistry {
    pub accounts: Vec<RentalAccount>,
    pub assignments: Vec<Option<usize>>,
    locations: Vec<RentalLocation>,
    regions: Arc<BTreeMap<RegionIndex, RentalRegion>>,
}

pub enum RentalPlan {
    Current,
    Moved(RentalMoves),
    Rebuilt(RentalRegistry),
}

pub enum RentalChanges<'a> {
    #[cfg(any(test, feature = "testing"))]
    Compared,
    Selected(&'a [usize]),
}

pub struct RentalMoves {
    moves: Vec<RentalMove>,
    accounts: Vec<TenantList>,
}

impl RentalMoves {
    fn new(registry: &RentalRegistry, moves: Vec<RentalMove>) -> Self {
        let mut changes = moves
            .iter()
            .flat_map(|movement| {
                [movement.previous, movement.current]
                    .into_iter()
                    .flatten()
                    .map(|account| TenantChange {
                        account,
                        tenant: movement.actor,
                    })
            })
            .collect::<Vec<_>>();
        changes.sort_unstable();
        let accounts = changes
            .chunk_by(|change, next| change.account == next.account)
            .map(|changes| TenantList::changed(registry, changes))
            .collect();
        Self { moves, accounts }
    }
}

struct RentalMove {
    actor: usize,
    previous: Option<usize>,
    current: Option<usize>,
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct TenantChange {
    account: usize,
    tenant: usize,
}

struct TenantList {
    account: usize,
    tenants: Vec<usize>,
}

impl TenantList {
    fn changed(registry: &RentalRegistry, changes: &[TenantChange]) -> Self {
        let account = changes[0].account;
        let mut members = registry.accounts[account]
            .tenants
            .iter()
            .copied()
            .chain(changes.iter().map(|change| change.tenant))
            .collect::<Vec<_>>();
        members.sort();
        Self {
            account,
            tenants: members
                .chunk_by(|member, next| member == next)
                .filter(|listed| listed.len() == 1)
                .map(|listed| listed[0])
                .collect(),
        }
    }
}

#[derive(Clone, PartialEq, Eq)]
struct RentalLocation {
    landlord: usize,
    position: Position,
}

#[derive(PartialEq, Eq)]
struct RentalTenant {
    position: Position,
    household: usize,
    kind: ActorKind,
}

impl RentalTenant {
    fn new(index: usize, actor: &Actor) -> Self {
        Self {
            position: actor.position,
            household: match actor.kind {
                ActorKind::Household => index,
                ActorKind::Firm(_) => actor.owner.0,
            },
            kind: actor.kind,
        }
    }

    fn assignment(
        &self,
        scenario: &Scenario,
        regions: &BTreeMap<RegionIndex, RentalRegion>,
    ) -> Option<usize> {
        match (self.kind, regions.get(&region(scenario, self.position))) {
            (kind, Some(sites)) if kind != ActorKind::Firm(Good::Housing) => {
                Some(sites.account(self.position, self.household))
            }
            _ => None,
        }
    }
}

struct RentalHistory<'a> {
    registry: &'a RentalRegistry,
    actors: &'a ActorRows,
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

impl RentalRegistry {
    pub fn new(scenario: &Scenario, state: &State) -> Self {
        Self::build(scenario, &state.actors, None)
    }

    pub fn updated(
        &self,
        scenario: &Scenario,
        previous: &ActorRows,
        state: &State,
        changes: RentalChanges<'_>,
    ) -> Self {
        let housing = state
            .actors
            .iter_from(previous.len())
            .any(|actor| actor.kind == ActorKind::Firm(Good::Housing));
        match (state.actors.len() >= previous.len(), housing) {
            (true, false) => {
                let additions = state
                    .actors
                    .iter_from(previous.len())
                    .enumerate()
                    .map(|(offset, actor)| {
                        let index = previous.len() + offset;
                        RentalTenant::new(index, &actor).assignment(scenario, &self.regions)
                    })
                    .collect::<Vec<_>>();
                let mut counts = vec![0; self.accounts.len()];
                for &account in additions.iter().flatten() {
                    counts[account] += 1;
                }
                let mut assignments = Vec::with_capacity(state.actors.len());
                assignments.extend_from_slice(&self.assignments);
                let accounts = self
                    .accounts
                    .iter()
                    .enumerate()
                    .map(|(index, account)| {
                        let mut tenants = Vec::with_capacity(account.tenants.len() + counts[index]);
                        tenants.extend_from_slice(&account.tenants);
                        RentalAccount {
                            landlord: account.landlord,
                            tenants,
                        }
                    })
                    .collect();
                let mut current = Self {
                    accounts,
                    assignments,
                    locations: self.locations.clone(),
                    regions: self.regions.clone(),
                };
                for (offset, &assignment) in additions.iter().enumerate() {
                    if let Some(account) = assignment {
                        current.accounts[account]
                            .tenants
                            .push(previous.len() + offset);
                    }
                }
                current.assignments.extend_from_slice(&additions);
                let changes = match changes {
                    #[cfg(any(test, feature = "testing"))]
                    RentalChanges::Compared => previous.rental_changes(&state.actors),
                    RentalChanges::Selected(changes) => changes.to_vec(),
                };
                let plan = current.plan(scenario, &state.actors, changes);
                current.apply(plan);
                current
            }
            _ => Self::build(
                scenario,
                &state.actors,
                Some(RentalHistory {
                    registry: self,
                    actors: previous,
                }),
            ),
        }
    }

    pub fn plan(
        &self,
        scenario: &Scenario,
        actors: &ActorRows,
        changes: impl IntoIterator<Item = usize>,
    ) -> RentalPlan {
        let mut changes = changes.into_iter().collect::<Vec<_>>();
        changes.sort_unstable();
        changes.dedup();
        let located = self.assignments.len() == actors.len()
            && changes.iter().all(|&index| {
                let actor = actors.at(index);
                match (
                    self.locations
                        .binary_search_by_key(&index, |site| site.landlord),
                    actor.kind == ActorKind::Firm(Good::Housing),
                ) {
                    (Ok(site), true) => self.locations[site].position == actor.position,
                    (Err(_), false) => true,
                    _ => false,
                }
            });
        match located {
            true => {
                let moves = changes
                    .iter()
                    .filter_map(|&index| {
                        let assignment = RentalTenant::new(index, &actors.at(index))
                            .assignment(scenario, &self.regions);
                        (self.assignments[index] != assignment).then_some(RentalMove {
                            actor: index,
                            previous: self.assignments[index],
                            current: assignment,
                        })
                    })
                    .collect::<Vec<_>>();
                match moves.as_slice() {
                    [] => RentalPlan::Current,
                    _ => RentalPlan::Moved(RentalMoves::new(self, moves)),
                }
            }
            false => RentalPlan::Rebuilt(Self::build(scenario, actors, None)),
        }
    }

    pub fn apply(&mut self, plan: RentalPlan) {
        match plan {
            RentalPlan::Current => (),
            RentalPlan::Moved(RentalMoves { moves, accounts }) => {
                for movement in moves {
                    self.assignments[movement.actor] = movement.current;
                }
                for TenantList { account, tenants } in accounts {
                    self.accounts[account].tenants = tenants;
                }
            }
            RentalPlan::Rebuilt(registry) => *self = registry,
        }
    }

    fn build(scenario: &Scenario, actors: &ActorRows, history: Option<RentalHistory<'_>>) -> Self {
        let mut buildings = BTreeMap::<RegionIndex, Vec<RentalSite>>::new();
        let mut accounts = Vec::<RentalAccount>::new();
        for index in actors.firm_indices() {
            let actor = actors.at(index);
            if actor.kind == ActorKind::Firm(Good::Housing) {
                let sites = buildings
                    .entry(region(scenario, actor.position))
                    .or_default();
                sites.push(RentalSite {
                    account: accounts.len(),
                    ordinal: sites.len(),
                    position: actor.position,
                });
                accounts.push(RentalAccount {
                    landlord: index,
                    tenants: Vec::new(),
                });
            }
        }
        let buildings = buildings
            .into_iter()
            .map(|(region, sites)| (region, RentalRegion::new(sites)))
            .collect::<BTreeMap<_, _>>();
        let locations = accounts
            .iter()
            .map(|account| RentalLocation {
                landlord: account.landlord,
                position: actors.at(account.landlord).position,
            })
            .collect::<Vec<_>>();
        let history = history.filter(|history| history.registry.locations == locations);
        let mut assignments = Vec::with_capacity(actors.len());
        for (index, actor) in actors.iter().enumerate() {
            let tenant = RentalTenant::new(index, &actor);
            let cached = history.as_ref().and_then(|history| {
                history
                    .actors
                    .get(index)
                    .filter(|previous| RentalTenant::new(index, previous) == tenant)
                    .map(|_| history.registry.assignments[index])
            });
            let assignment = cached.unwrap_or_else(|| tenant.assignment(scenario, &buildings));
            if let Some(account) = assignment {
                accounts[account].tenants.push(index);
            }
            assignments.push(assignment);
        }
        Self {
            accounts,
            assignments,
            locations,
            regions: Arc::new(buildings),
        }
    }

    pub fn words(&self) -> Vec<u32> {
        let mut words = vec![0; (self.accounts.len() * 3).max(1)];
        for (index, account) in self.accounts.iter().enumerate() {
            words[index * 3] = account.landlord as u32;
            words[index * 3 + 1] = words.len() as u32;
            words.extend(account.tenants.iter().map(|&tenant| tenant as u32));
            words[index * 3 + 2] = words.len() as u32;
        }
        words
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
        let mut values = vec![0; after * scenario.fields()];
        for field in 0..scenario.fields() {
            values[field * after..field * after + before]
                .copy_from_slice(&state.values[field * before..(field + 1) * before]);
        }
        values.extend_from_slice(&state.values[before * scenario.fields()..]);
        state.values = values;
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
    for account in RentalRegistry::new(scenario, state).accounts {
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
