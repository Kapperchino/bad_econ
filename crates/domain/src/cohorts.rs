use super::{
    Field, Identity, Row, Scenario, State,
    demography::DAYS_PER_YEAR,
    employment::InitialSettlement,
    enterprise::{EstateStatus, HouseholdProduction},
    groups::{Home, Kinship, PURSE_WORDS, Wealth},
    labor::UnionStanding,
    property::RegionIndex,
    savings::{Layer, Savings},
    scenario::{ScenarioBasis, SourceIndex},
};
use crate::arithmetic::accumulate;
use anyhow::{Context, Result};
use bad_econ_words::attributes::{Member, Traits, grouped};
use std::collections::{BTreeMap, BTreeSet};

const FULLY_LISTED_PEOPLE: u32 = 1_000_000;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Cohort {
    first: u32,
    pub count: u32,
    pub farmers: u32,
    pub cash: u64,
    ages: [u32; 5],
    female: [u32; 5],
}

impl Cohort {
    fn of(plan: &CohortPlan, members: &[Member<Kinship>]) -> Result<Self> {
        members.iter().try_fold(
            Self {
                first: u32::MAX,
                ..Self::default()
            },
            |cohort, member| cohort.joined(plan, member),
        )
    }

    fn joined(mut self, plan: &CohortPlan, member: &Member<Kinship>) -> Result<Self> {
        let config = &plan.basis.config;
        let Member {
            order: source,
            count: people,
            ..
        } = *member;
        let index = SourceIndex(source as usize);
        let ages = plan.ages(people, source);
        self.first = self.first.min(source);
        self.count += people;
        self.farmers += people * u32::from(plan.settlement.worker(index).is_none());
        self.ages = std::array::from_fn(|band| self.ages[band] + ages[band]);
        self.female = std::array::from_fn(|band| {
            self.female[band] + ages[band] / 2 + (ages[band] % 2) * odd_woman(source, band)
        });
        if config.population.is_none() {
            let cash = plan
                .basis
                .initial_employment
                .cash(config, index)?
                .checked_mul(u64::from(people))
                .context("cohort opening cash overflow")?;
            accumulate(&mut self.cash, cash)?;
        }
        Ok(self)
    }
}

fn odd_woman(source: u32, band: usize) -> u32 {
    u32::from((source + band as u32).is_multiple_of(2))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct CohortLayout {
    pub rows: Vec<Cohort>,
    savings: Vec<Savings>,
    assignments: Vec<u32>,
    grants: BTreeMap<u32, usize>,
    population: u32,
    pub rental_sites: BTreeMap<RegionIndex, Vec<usize>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MemberIndex {
    Recorded,
    Searched,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Run {
    first: u32,
    people: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Standing {
    Shared,
    Alone,
    RentalSite(RegionIndex),
}

struct Settler {
    member: Member<Kinship>,
    standing: Standing,
}

struct CohortPlan<'s> {
    basis: &'s ScenarioBasis,
    run: u32,
    settlement: InitialSettlement,
    individuals: BTreeSet<Identity>,
    housing: BTreeSet<RegionIndex>,
    grants: Option<BTreeSet<Identity>>,
    grant_ids: BTreeSet<Identity>,
}

impl<'s> CohortPlan<'s> {
    fn new(basis: &'s ScenarioBasis, run: u32) -> Result<Self> {
        let config = &basis.config;
        let sites = basis.firm_actors().collect::<Vec<_>>();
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
        Ok(Self {
            basis,
            run,
            settlement: InitialSettlement::new(config),
            individuals,
            housing,
            grants,
            grant_ids: config
                .land_access
                .iter()
                .flat_map(|land| land.allocations.iter().map(|grant| grant.household))
                .collect(),
        })
    }

    fn ages(&self, people: u32, source: u32) -> [u32; 5] {
        let config = &self.basis.config;
        match config.population {
            None => config.demography.starting_ages(people, source),
            Some(_) => config.demography.adult_ages(people, source),
        }
    }

    fn runs(&self) -> Vec<Run> {
        let count = self.basis.config.population_size();
        match self.run {
            1 => (0..count).map(|first| Run { first, people: 1 }).collect(),
            _ => self
                .individuals
                .union(&self.grant_ids)
                .filter_map(|id| u32::try_from(id.0).ok())
                .filter(|id| (1..=count).contains(id))
                .chain(std::iter::once(count + 1))
                .scan(0, |start, end| {
                    let span = Span {
                        start: *start,
                        stop: end - 1,
                    };
                    *start = end;
                    Some(span)
                })
                .flat_map(|span| {
                    let apart = (span.stop < count).then_some(Run {
                        first: span.stop,
                        people: 1,
                    });
                    generated_runs(self, span).into_iter().chain(apart)
                })
                .collect(),
        }
    }

    fn status(&self, identity: Identity, source: SourceIndex) -> Status {
        let config = &self.basis.config;
        let farmer = match &self.grants {
            Some(grants) => grants.contains(&identity),
            None => {
                config.population.is_none()
                    && config.household_production != HouseholdProduction::Unavailable
                    && self.settlement.worker(source).is_none()
            }
        };
        match farmer {
            true => Status::Farmer,
            false => Status::Worker,
        }
    }

    fn cash(&self, source: SourceIndex) -> Result<u64> {
        match &self.basis.config.population {
            Some(population) => Ok(population.households[source.0].cash),
            None => self
                .basis
                .initial_employment
                .cash(&self.basis.config, source),
        }
    }

    fn savings(&self, members: &[Member<Kinship>]) -> Result<Savings> {
        let people = members
            .iter()
            .map(|member| {
                let cash = self.cash(SourceIndex(member.order as usize))?;
                Ok(Layer::alike(member.count, cash))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Savings::of(people))
    }

    fn traits(&self, run: Run, home: Home, status: Status) -> Result<Traits<Kinship>> {
        let source = SourceIndex(run.first as usize);
        let employment = &self.basis.initial_employment;
        let wealth = Wealth(self.cash(source)?);
        let ages = self.ages(run.people, run.first);
        let RegionIndex(region) = self.basis.config.region(home.position)?;
        let person = ages
            .iter()
            .position(|&count| count == 1)
            .filter(|_| run.people == 1);
        Ok(Traits::of(|attribute| match attribute {
            Kinship::Status => status as u64,
            Kinship::Ability => Ability::of(&ages) as u64,
            Kinship::Region => region as u64,
            Kinship::District => home.district(),
            Kinship::Employer => employment
                .employer(source)
                .map_or(0, |SourceIndex(employer)| employer as u64 + 1),
            Kinship::Union => UnionStanding::Working.into(),
            Kinship::Landlord => 0,
            Kinship::Wealth => wealth.doublings(),
            Kinship::Town => home.town(),
            Kinship::FineWealth => wealth.fine(),
            Kinship::Home => home.exact(),
            Kinship::Age => person.map_or(0, |band| band as u64 + 1),
            Kinship::Sex => person.map_or(0, |band| odd_woman(run.first, band).into()),
        }))
    }

    fn settler(&self, tenants: &mut BTreeMap<RegionIndex, usize>, run: Run) -> Result<Settler> {
        let config = &self.basis.config;
        let source = SourceIndex(run.first as usize);
        let actor = self.basis.source_actor(source);
        let region = config.region(actor.position)?;
        let tenant = tenants.entry(region).or_default();
        let site = config.rent.is_some()
            && !self.housing.contains(&region)
            && tenant.is_multiple_of(super::landlords::HOUSEHOLDS_PER_BUILDING);
        *tenant += 1;
        let home = Home {
            position: actor.position,
            map_size: config.map_size,
        };
        Ok(Settler {
            member: Member {
                traits: self.traits(run, home, self.status(actor.identity, source))?,
                order: run.first,
                count: run.people,
            },
            standing: match (site, self.individuals.contains(&actor.identity)) {
                (true, _) => Standing::RentalSite(region),
                (false, true) => Standing::Alone,
                (false, false) => Standing::Shared,
            },
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Status {
    Worker,
    Farmer,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ability {
    Dependent,
    Worker,
}

impl Ability {
    fn of([infants, children, young, older, seniors]: &[u32; 5]) -> Self {
        match young + older >= infants + children + seniors {
            true => Self::Worker,
            false => Self::Dependent,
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
        let population = config.population_size();
        let groups = config
            .groups
            .context("a population of people needs a number of groups")?;
        let target = groups.get();
        let vacancies = groups.vacancies(population) as usize;
        let index = match (&config.population, config.demography.people.as_slice()) {
            (None, []) => MemberIndex::Searched,
            _ => MemberIndex::Recorded,
        };
        let run = match index {
            MemberIndex::Recorded => 1,
            MemberIndex::Searched => {
                population.div_ceil(target.saturating_mul(2).max(FULLY_LISTED_PEOPLE))
            }
        };
        let plan = CohortPlan::new(basis, run)?;
        let mut tenants = BTreeMap::new();
        let settlers = plan
            .runs()
            .into_iter()
            .map(|run| plan.settler(&mut tenants, run))
            .collect::<Result<Vec<_>>>()?;
        let (shared, apart) = settlers
            .into_iter()
            .partition::<Vec<_>, _>(|settler| settler.standing == Standing::Shared);
        let mut members = shared
            .into_iter()
            .map(|settler| settler.member)
            .collect::<Vec<_>>();
        let room = (target as usize)
            .saturating_sub(apart.len() + vacancies)
            .max(1);
        let mut groups = grouped(&mut members, room)
            .into_iter()
            .chain(
                apart
                    .iter()
                    .map(|settler| std::slice::from_ref(&settler.member)),
            )
            .map(|members| {
                Ok(Settled {
                    cohort: Cohort::of(&plan, members)?,
                    members,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        groups.extend(vacant(&groups, vacancies));
        groups.sort_unstable_by_key(|group| group.cohort.first);
        let row_of = |source: u32| {
            groups
                .binary_search_by_key(&source, |group| group.cohort.first)
                .expect("a rental site has its own row")
        };
        let rental_sites = apart.iter().fold(
            BTreeMap::<RegionIndex, Vec<usize>>::new(),
            |mut sites, settler| {
                if let Standing::RentalSite(region) = settler.standing {
                    sites
                        .entry(region)
                        .or_default()
                        .push(row_of(settler.member.order));
                }
                sites
            },
        );
        let placed = || {
            groups.iter().enumerate().flat_map(|(row, group)| {
                group.members.iter().map(move |member| (member.order, row))
            })
        };
        let grants = match plan.grant_ids.is_empty() {
            true => BTreeMap::new(),
            false => placed()
                .filter(|&(source, _)| {
                    let identity = basis.source_actor(SourceIndex(source as usize)).identity;
                    plan.grant_ids.contains(&identity)
                })
                .collect(),
        };
        let assignments = match index {
            MemberIndex::Searched => Vec::new(),
            MemberIndex::Recorded => placed().fold(
                vec![0; population as usize],
                |mut assignments, (source, row)| {
                    assignments[source as usize] = row as u32;
                    assignments
                },
            ),
        };
        let savings = match groups.len() < population as usize {
            true => groups
                .iter()
                .map(|group| plan.savings(group.members))
                .collect::<Result<_>>()?,
            false => Vec::new(),
        };
        Ok(Self {
            savings,
            assignments,
            grants,
            population,
            rental_sites,
            rows: groups.into_iter().map(|group| group.cohort).collect(),
        })
    }

    pub fn source(&self, row: Row) -> SourceIndex {
        SourceIndex(self.rows[row.0].first as usize)
    }

    pub fn row(&self, source: SourceIndex) -> Option<Row> {
        self.assignments
            .get(source.0)
            .map(|&row| row as usize)
            .or_else(|| self.grants.get(&(source.0 as u32)).copied())
            .or_else(|| {
                self.rows
                    .binary_search_by_key(&(source.0 as u32), |row| row.first)
                    .ok()
            })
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
                Field::EstateSettled,
                row,
                u64::from(match cohort.count {
                    0 => EstateStatus::Transferred,
                    _ => EstateStatus::Open,
                }),
            );
            state.set(
                Field::Worker,
                row,
                match workers {
                    0 => u64::from(u32::MAX),
                    _ => row as u64,
                },
            );
        }
        state.purses = self
            .savings
            .iter()
            .flat_map(Savings::words)
            .chain(std::iter::repeat(0))
            .take(scenario.purses(state.actors.len()) * PURSE_WORDS)
            .collect();
        state.initial_population = u64::from(self.population);
        Ok(())
    }
}

struct Settled<'m> {
    cohort: Cohort,
    members: &'m [Member<Kinship>],
}

fn vacant<'m>(groups: &[Settled<'_>], vacancies: usize) -> Vec<Settled<'m>> {
    let spare = groups
        .iter()
        .flat_map(|group| {
            group
                .members
                .iter()
                .map(|member| member.order)
                .filter(|&order| order != group.cohort.first)
        })
        .collect::<Vec<_>>();
    let vacancies = vacancies.min(spare.len());
    (0..vacancies)
        .map(|vacancy| Settled {
            cohort: Cohort {
                first: spare[vacancy * spare.len() / vacancies],
                ..Cohort::default()
            },
            members: &[],
        })
        .collect()
}

fn generated_runs(plan: &CohortPlan, Span { start, stop: end }: Span) -> Vec<Run> {
    let basis = plan.basis;
    let config = &basis.config;
    let size = plan.run;
    let mix = plan.settlement.mix();
    match config.household_production {
        HouseholdProduction::Unavailable => (start..end)
            .step_by(size as usize)
            .map(|first| Run {
                first,
                people: (end - first).min(size),
            })
            .collect(),
        HouseholdProduction::Available { .. } => {
            let farmer_start = mix.farmers_before(start);
            let farmer_end = mix.farmers_before(end);
            let farmers = (farmer_start..farmer_end)
                .step_by(size as usize)
                .map(|ordinal| Run {
                    first: mix.farmer_source(ordinal),
                    people: (farmer_end - ordinal).min(size),
                });
            let workers_start = mix.workers_before(start);
            let workers_end = mix.workers_before(end);
            let employer = |ordinal: u32| {
                basis
                    .initial_employment
                    .employer(SourceIndex(mix.worker_source(ordinal) as usize))
            };
            let worker_run = |ordinal: u32| {
                let hired = employer(ordinal);
                let count = last_matching(1, (workers_end - ordinal).min(size), &|length| {
                    employer(ordinal + length - 1) == hired
                });
                WorkerRun { ordinal, count }
            };
            let workers = std::iter::successors(
                (workers_start < workers_end).then(|| worker_run(workers_start)),
                |run| {
                    let next = run.ordinal + run.count;
                    (next < workers_end).then(|| worker_run(next))
                },
            )
            .map(|run| Run {
                first: mix.worker_source(run.ordinal),
                people: run.count,
            });
            let mut runs = farmers.chain(workers).collect::<Vec<_>>();
            runs.sort_unstable_by_key(|run| run.first);
            runs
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
