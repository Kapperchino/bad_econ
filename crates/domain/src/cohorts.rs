use super::{
    Field, Identity, Row, Scenario, State, StateLayout,
    demography::DAYS_PER_YEAR,
    employment::InitialSettlement,
    enterprise::HouseholdProduction,
    property::RegionIndex,
    scenario::{ScenarioBasis, SourceIndex},
};
use crate::arithmetic::accumulate;
use anyhow::{Context, Result, anyhow};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU32;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CohortSizes {
    pub workers: NonZeroU32,
    pub farmers: NonZeroU32,
}

impl Default for CohortSizes {
    fn default() -> Self {
        Self {
            workers: NonZeroU32::new(10).unwrap(),
            farmers: NonZeroU32::new(10).unwrap(),
        }
    }
}

impl CohortSizes {
    pub fn parse_setting(value: &str) -> Result<NonZeroU32> {
        let size = value.parse::<NonZeroU32>()?;
        match size.get() {
            10..=100 => Ok(size),
            _ => Err(anyhow!("cohort size must be between 10 and 100")),
        }
    }

    pub(super) fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Role {
    Worker,
    Farmer,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Cohort {
    first: u32,
    pub count: u32,
    pub farmers: u32,
    pub cash: u64,
    ages: [u32; 5],
    female: [u32; 5],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct CohortLayout {
    pub rows: Vec<Cohort>,
    assignments: Vec<u32>,
    grants: BTreeMap<u32, usize>,
    population: u32,
    pub rental_sites: BTreeMap<RegionIndex, Vec<usize>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Cell {
    x: u32,
    y: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct CohortKey {
    role: Role,
    region: RegionIndex,
    cell: Cell,
    employer: Option<SourceIndex>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MemberIndex {
    Recorded,
    Searched,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Group {
    first: u32,
    count: u32,
}

struct CohortPlan<'s> {
    basis: &'s ScenarioBasis,
    sizes: CohortSizes,
    settlement: InitialSettlement,
    individuals: BTreeSet<Identity>,
    housing: BTreeSet<RegionIndex>,
    grants: Option<BTreeSet<Identity>>,
    grant_ids: BTreeSet<Identity>,
    index: MemberIndex,
}

#[derive(Default)]
struct CohortRows {
    rows: Vec<Cohort>,
    assignments: Vec<u32>,
    open: BTreeMap<CohortKey, usize>,
    rental_sites: BTreeMap<RegionIndex, Vec<usize>>,
    tenants: BTreeMap<RegionIndex, usize>,
    grants: BTreeMap<u32, usize>,
}

impl CohortRows {
    fn insert(mut self, plan: &CohortPlan, source: u32, weight: u32) -> Result<Self> {
        let basis = plan.basis;
        let config = &basis.config;
        let index = SourceIndex(source as usize);
        let actor = basis.source_actor(index);
        let settled_farmer = plan.settlement.worker(index).is_none();
        let farmer = match &plan.grants {
            Some(grants) => grants.contains(&actor.identity),
            None => {
                config.population.is_none()
                    && config.household_production != HouseholdProduction::Unavailable
                    && settled_farmer
            }
        };
        let role = if farmer { Role::Farmer } else { Role::Worker };
        let limit = match role {
            Role::Farmer => plan.sizes.farmers,
            Role::Worker => plan.sizes.workers,
        }
        .get();
        let region = config.region(actor.position)?;
        let tenant = self.tenants.entry(region).or_default();
        let rental_site = config.rent.is_some()
            && !plan.housing.contains(&region)
            && (*tenant).is_multiple_of(super::landlords::HOUSEHOLDS_PER_BUILDING);
        *tenant += 1;
        let key = CohortKey {
            role,
            region,
            cell: Cell {
                x: actor.position.x / config.search_radius,
                y: actor.position.y / config.search_radius,
            },
            employer: basis.initial_employment.employer(index),
        };
        let row = if rental_site || plan.individuals.contains(&actor.identity) || weight > 1 {
            self.rows.len()
        } else {
            *self.open.entry(key).or_insert(self.rows.len())
        };
        if row == self.rows.len() {
            self.rows.push(Cohort {
                first: source,
                count: 0,
                farmers: 0,
                cash: 0,
                ages: [0; 5],
                female: [0; 5],
            });
        }
        let cohort = &mut self.rows[row];
        cohort.count += weight;
        let ages = match &config.population {
            None => config.demography.starting_ages(weight, source),
            Some(_) => config.demography.adult_ages(weight, source),
        };
        cohort.ages = std::array::from_fn(|band| cohort.ages[band] + ages[band]);
        cohort.female = std::array::from_fn(|band| {
            cohort.female[band]
                + ages[band] / 2
                + (ages[band] % 2) * u32::from((source + band as u32).is_multiple_of(2))
        });
        cohort.farmers += weight * u32::from(settled_farmer);
        if config.population.is_none() {
            let cash = basis.initial_employment.cash(config, index)?;
            accumulate(
                &mut cohort.cash,
                cash.checked_mul(u64::from(weight))
                    .context("cohort opening cash overflow")?,
            )?;
        }
        if self.open.get(&key) == Some(&row) && self.rows[row].count == limit {
            self.open.remove(&key);
        }
        if rental_site {
            self.rental_sites.entry(region).or_default().push(row);
        }
        if plan.grant_ids.contains(&actor.identity) {
            self.grants.insert(source, row);
        }
        if plan.index == MemberIndex::Recorded {
            self.assignments.push(row as u32);
        }
        Ok(self)
    }

    fn insert_span(self, plan: &CohortPlan, span: Span) -> Result<Self> {
        let grouped = generated_groups(plan, span)
            .into_iter()
            .try_fold(self, |rows, group| {
                rows.insert(plan, group.first, group.count)
            })?;
        if span.stop < plan.basis.config.population_size() {
            grouped.insert(plan, span.stop, 1)
        } else {
            Ok(grouped)
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Span {
    start: u32,
    stop: u32,
}

impl CohortLayout {
    pub fn new(basis: &ScenarioBasis) -> Result<Self> {
        let config = &basis.config;
        let sizes = config.cohort_sizes;
        (sizes.workers.get().max(sizes.farmers.get()) <= 16_384)
            .then_some(())
            .context("cohort sizes must be in 1..=16384")?;
        let count = config.population_size();
        let sites = (count..count + config.firms)
            .map(|firm| basis.source_actor(SourceIndex(firm as usize)))
            .collect::<Vec<_>>();
        let housing = sites
            .iter()
            .filter(|site| site.kind == super::ActorKind::Firm(super::Good::Housing))
            .map(|site| config.region(site.position))
            .collect::<Result<BTreeSet<_>>>()?;
        let individuals = sites
            .iter()
            .map(|site| basis.source_actor(site.owner).identity)
            .chain(
                config
                    .ownership
                    .iter()
                    .flat_map(|entry| entry.shares.iter().map(|share| share.household)),
            )
            .chain(config.research.iter().flat_map(|research| {
                research
                    .labs
                    .iter()
                    .map(|lab| lab.researcher)
                    .chain(research.strikes.iter().map(|strike| strike.household))
            }))
            .chain(config.finance.iter().flat_map(|finance| {
                finance.loans.iter().map(|loan| loan.borrower).chain(
                    finance.support.iter().flat_map(|policy| {
                        policy
                            .recipients
                            .iter()
                            .map(|recipient| recipient.household)
                    }),
                )
            }))
            .chain(config.property.iter().flat_map(|property| {
                property
                    .regions
                    .iter()
                    .map(|region| region.landowner)
                    .chain(property.buildings.iter().map(|building| building.site))
                    .chain(property.orders.iter().map(|order| order.site))
            }))
            .collect::<BTreeSet<_>>();
        let grants = config.land_access.as_ref().map(|land| {
            land.allocations
                .iter()
                .filter(|grant| grant.plots > 0)
                .map(|grant| grant.household)
                .collect::<BTreeSet<_>>()
        });
        let settlement = InitialSettlement::new(config);
        let index = if config.population.is_some() || !config.demography.people.is_empty() {
            MemberIndex::Recorded
        } else {
            MemberIndex::Searched
        };
        let grant_ids: BTreeSet<_> = config
            .land_access
            .iter()
            .flat_map(|land| land.allocations.iter().map(|grant| grant.household))
            .collect();
        let stride = StateLayout::ring_end_for(config.ring()) * 2;
        let farmers = match (config.household_production, &grants) {
            (_, Some(grants)) => grants.len() as u32,
            (HouseholdProduction::Unavailable, _) => 0,
            _ if config.population.is_some() => 0,
            _ => settlement.farmers(count),
        };
        let minimum_rows = u64::from(farmers.div_ceil(sizes.farmers.get()))
            + u64::from((count - farmers.min(count)).div_ceil(sizes.workers.get()))
            + u64::from(config.firms);
        (minimum_rows * stride as u64 <= u64::from(u32::MAX))
            .then_some(())
            .context(
                "population exceeds GPU address space at these cohort sizes; increase worker and farmer cohort sizes",
            )?;
        let plan = CohortPlan {
            basis,
            sizes,
            settlement,
            individuals,
            housing,
            grants,
            grant_ids,
            index,
        };
        let built = match (count, index) {
            (0..=1_000_000, _) | (_, MemberIndex::Recorded) => (0..count)
                .try_fold(CohortRows::default(), |rows, source| {
                    rows.insert(&plan, source, 1)
                })?,
            _ => plan
                .individuals
                .union(&plan.grant_ids)
                .filter_map(|id| u32::try_from(id.0).ok())
                .filter(|&id| (1..=count).contains(&id))
                .chain(std::iter::once(count + 1))
                .scan(0, |start, end| {
                    let span = Span {
                        start: *start,
                        stop: end - 1,
                    };
                    *start = end;
                    Some(span)
                })
                .try_fold(CohortRows::default(), |rows, span| {
                    rows.insert_span(&plan, span)
                })?,
        };
        Ok(Self {
            rows: built.rows,
            assignments: built.assignments,
            grants: built.grants,
            population: count,
            rental_sites: built.rental_sites,
        })
    }

    pub fn source(&self, row: Row) -> SourceIndex {
        SourceIndex(match self.rows.get(row.0) {
            Some(cohort) => cohort.first as usize,
            None => self.population as usize + (row.0 - self.rows.len()),
        })
    }

    pub fn row(&self, source: SourceIndex) -> Option<Row> {
        match source.0.checked_sub(self.population as usize) {
            Some(firm) => Some(self.rows.len() + firm),
            None => self
                .assignments
                .get(source.0)
                .map(|&row| row as usize)
                .or_else(|| self.grants.get(&(source.0 as u32)).copied())
                .or_else(|| {
                    self.rows
                        .binary_search_by_key(&(source.0 as u32), |row| row.first)
                        .ok()
                }),
        }
        .map(Row)
    }

    pub fn initialize(&self, scenario: &Scenario, state: &mut State) -> Result<()> {
        let policy = &scenario.config().demography;
        let fields = super::demography::AGE_FIELDS;
        let female = super::demography::FEMALE_FIELDS;
        match policy.people.as_slice() {
            [] => {
                for (row, cohort) in self.rows.iter().enumerate() {
                    for (field, count) in fields
                        .into_iter()
                        .zip(cohort.ages)
                        .chain(female.into_iter().zip(cohort.female))
                    {
                        state.set(field, row, u64::from(count));
                    }
                }
            }
            people => {
                let mut identities = state
                    .actors
                    .identities()
                    .iter()
                    .map(|identity| identity.0)
                    .collect::<BTreeSet<_>>();
                let mut households = BTreeSet::new();
                for seed in people {
                    let Row(row) = scenario
                        .member_row(seed.household)
                        .filter(|&Row(row)| row < self.rows.len())
                        .context("unknown cohort member")?;
                    let valid = (1..u64::MAX).contains(&seed.identity.0)
                        && identities.insert(seed.identity.0)
                        && households.insert(seed.household)
                        && seed.age_days <= 150 * DAYS_PER_YEAR;
                    valid
                        .then_some(())
                        .context("invalid demographic age, identity, or duplicate cohort member")?;
                    let band = policy.cohort_band(seed.age_days);
                    let field = fields[band];
                    if seed.sex == super::demography::Sex::Female {
                        state.set(female[band], row, state.get(female[band], row) + 1);
                    }
                    state.set(field, row, state.get(field, row) + 1);
                }
                (households.len() == self.population as usize)
                    .then_some(())
                    .context(
                        "a person-based population requires one demographic seed per starting person",
                    )?;
            }
        }
        for (row, cohort) in self.rows.iter().enumerate() {
            let workers = state.get(Field::YoungAdults, row) + state.get(Field::OlderAdults, row);
            state.set(Field::EligibleWorkers, row, workers);
            state.set(Field::LivingMembers, row, u64::from(cohort.count));
            state.set(
                Field::Worker,
                row,
                match workers {
                    0 => u64::from(u32::MAX),
                    _ => row as u64,
                },
            );
        }
        state.initial_population = u64::from(self.population);
        Ok(())
    }
}

fn generated_groups(plan: &CohortPlan, Span { start, stop: end }: Span) -> Vec<Group> {
    let basis = plan.basis;
    let config = &basis.config;
    let sizes = plan.sizes;
    let block = plan.settlement.block();
    match config.household_production {
        HouseholdProduction::Unavailable => (start..end)
            .step_by(sizes.workers.get() as usize)
            .map(|first| Group {
                first,
                count: (end - first).min(sizes.workers.get()),
            })
            .collect(),
        HouseholdProduction::Available { .. } => {
            let farmer_start = block.farmers_before(start);
            let farmer_end = block.farmers_before(end);
            let size = match config.land_access {
                Some(_) => sizes.workers.get(),
                None => sizes.farmers.get(),
            };
            let farmers = (farmer_start..farmer_end)
                .step_by(size as usize)
                .map(|ordinal| Group {
                    first: block.farmer_source(ordinal),
                    count: (farmer_end - ordinal).min(size),
                });
            let workers_start = block.workers_before(start);
            let workers_end = block.workers_before(end);
            let source = move |ordinal: u32, offset: u32| block.worker_source(ordinal + offset);
            let worker_run = |ordinal: u32| {
                let employer = basis
                    .initial_employment
                    .employer(SourceIndex(source(ordinal, 0) as usize));
                let count = last_matching(
                    1,
                    (workers_end - ordinal).min(sizes.workers.get()),
                    &|length| {
                        basis
                            .initial_employment
                            .employer(SourceIndex(source(ordinal, length - 1) as usize))
                            == employer
                    },
                );
                WorkerRun { ordinal, count }
            };
            let workers = std::iter::successors(
                (workers_start < workers_end).then(|| worker_run(workers_start)),
                |run| {
                    let next = run.ordinal + run.count;
                    (next < workers_end).then(|| worker_run(next))
                },
            )
            .map(|run| Group {
                first: source(run.ordinal, 0),
                count: run.count,
            });
            let mut groups = farmers.chain(workers).collect::<Vec<_>>();
            groups.sort_unstable_by_key(|group| group.first);
            groups
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct WorkerRun {
    ordinal: u32,
    count: u32,
}

fn last_matching(low: u32, high: u32, matches: &impl Fn(u32) -> bool) -> u32 {
    let middle = (low < high).then(|| (low + high).div_ceil(2));
    match middle.map(|middle| (middle, matches(middle))) {
        None => low,
        Some((middle, true)) => last_matching(middle, high, matches),
        Some((middle, false)) => last_matching(low, middle - 1, matches),
    }
}
