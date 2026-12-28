use super::{
    Field, Good, GroundSurvey, Identity, OccupiedGround, PerGood, Position, Row, Scenario, State,
    demography::DAYS_PER_YEAR,
    employment::InitialSettlement,
    enterprise::{EstateStatus, HouseholdProduction},
    groups::{Home, Kinship, PURSE_WORDS, Wealth},
    property::RegionIndex,
    savings::{Layer, Savings},
    scenario::{ScenarioBasis, SourceIndex},
};
use crate::arithmetic::accumulate;
use anyhow::{Context, Result};
use bad_econ_words::attributes::{Member, Traits, grouped};
use std::collections::{BTreeMap, BTreeSet};

const FULLY_LISTED_PEOPLE: u32 = 1_000_000;
const LISTED_RUNS: u32 = 250_000;
const AGE_BANDS: usize = 5;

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
        let ages = ages_of(member);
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

fn ages_of(member: &Member<Kinship>) -> [u32; AGE_BANDS] {
    let held = member.traits.value(Kinship::Age);
    std::array::from_fn(|band| member.count * u32::from(held == band as u64 + 1))
}

fn odd_woman(source: u32, band: usize) -> u32 {
    u32::from((source + band as u32).is_multiple_of(2))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct CohortLayout {
    pub rows: Vec<Cohort>,
    savings: Vec<Savings>,
    ground: Vec<OccupiedGround>,
    staffs: Vec<BTreeMap<u32, u32>>,
    farms: Vec<BTreeMap<Position, u32>>,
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
    band: usize,
    house: Option<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Standing {
    Shared,
    Alone,
    RentalSite(RegionIndex),
}

struct Household {
    runs: Vec<Run>,
    end: u32,
}

struct Kind<B, S> {
    before: B,
    source: S,
}

fn at_home(head: u32, runs: Vec<Run>) -> Vec<Run> {
    runs.into_iter()
        .map(|run| Run {
            house: Some(head),
            ..run
        })
        .collect()
}

struct Settler {
    member: Member<Kinship>,
    standing: Standing,
    house: u32,
}

struct CohortPlan<'s> {
    basis: &'s ScenarioBasis,
    run: u32,
    settlement: InitialSettlement,
    reserves: PerGood<u64>,
    survey: Option<GroundSurvey>,
    individuals: BTreeSet<Identity>,
    partners: BTreeMap<u32, u32>,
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
        let grouped = config
            .groups
            .is_some_and(|groups| groups.get() < config.population_size());
        let survey = grouped.then(|| {
            let mut survey = GroundSurvey::new(config.map_size);
            for site in &sites {
                survey.record(site.position, 1);
            }
            survey
        });
        let sharing = sites.iter().filter(|_| grouped);
        let partners = sharing.fold(BTreeMap::new(), |mut partners, site| {
            *partners.entry(site.owner.0 as u32).or_insert(0) += site.establishments.open.max(1);
            partners
        });
        let sizes = sites
            .iter()
            .filter(|_| grouped)
            .map(|site| (site.identity, site.establishments.open.max(1)))
            .collect::<BTreeMap<_, _>>();
        let labs = config.research.iter().flat_map(|research| &research.labs);
        let partners = labs
            .filter_map(|lab| Some((lab.researcher.0.checked_sub(1)?, sizes.get(&lab.owner)?)))
            .fold(partners, |mut partners, (researcher, &size)| {
                *partners.entry(researcher as u32).or_insert(0) += size;
                partners
            });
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
        let mut reserves = PerGood::default();
        for stock in super::supply::StartingReserves::new(config).household(1) {
            stock.add_to(&mut reserves)?;
        }
        Ok(Self {
            basis,
            run,
            settlement: InitialSettlement::new(config),
            reserves,
            survey,
            individuals,
            partners,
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

    fn person(&self, source: u32) -> Run {
        let ages = self.ages(1, source);
        Run {
            first: source,
            people: 1,
            band: ages.iter().position(|&count| count > 0).unwrap_or(0),
            house: None,
        }
    }

    fn banded(&self, people: u32, source: impl Fn(u32) -> u32) -> Vec<Run> {
        let ages = self.ages(people, source(0));
        ages.into_iter()
            .enumerate()
            .scan(0, |before, (band, people)| {
                let first = *before;
                *before += people;
                Some((first, band, people))
            })
            .filter(|&(_, _, people)| people > 0)
            .map(|(first, band, people)| Run {
                first: source(first),
                people,
                band,
                house: None,
            })
            .collect()
    }

    fn strangers(&self, span: Span) -> Vec<Run> {
        match self.run {
            1 => (span.start..span.stop)
                .map(|first| self.person(first))
                .collect(),
            _ => generated_runs(self, span),
        }
    }

    fn housed(&self, head: u32, next: u32) -> Household {
        let partners = self.partners.get(&head).copied().unwrap_or(1);
        let mix = self.settlement.mix();
        let farmers = Kind {
            before: |source| mix.farmers_before(source),
            source: |ordinal| mix.farmer_source(ordinal),
        };
        let workers = Kind {
            before: |source| mix.workers_before(source),
            source: |ordinal| mix.worker_source(ordinal),
        };
        let alone = SourceIndex(head as usize);
        match (
            self.basis.config.household_production,
            self.settlement.worker(alone),
        ) {
            (HouseholdProduction::Unavailable, _) => {
                let people = partners.min(next - head);
                Household {
                    runs: at_home(head, self.banded(people, |place| head + place)),
                    end: head + people,
                }
            }
            (_, None) => self.among(head, next, partners, &farmers, &workers),
            (_, Some(_)) => self.among(head, next, partners, &workers, &farmers),
        }
    }

    fn among(
        &self,
        head: u32,
        next: u32,
        partners: u32,
        own: &Kind<impl Fn(u32) -> u32, impl Fn(u32) -> u32>,
        others: &Kind<impl Fn(u32) -> u32, impl Fn(u32) -> u32>,
    ) -> Household {
        let first = (own.before)(head);
        let people = partners.min((own.before)(next) - first).max(1);
        let end = (own.source)(first + people - 1) + 1;
        let passed = (others.before)(head);
        let strangers = match (others.before)(end) - passed {
            0 => Vec::new(),
            between => self.banded(between, |place| (others.source)(passed + place)),
        };
        let house = self.banded(people, |place| (own.source)(first + place));
        let mut runs = at_home(head, house);
        runs.extend(strangers);
        runs.sort_unstable_by_key(|run| run.first);
        Household { runs, end }
    }

    fn runs(&self) -> Vec<Run> {
        let count = self.basis.config.population_size();
        let heads = self
            .individuals
            .union(&self.grant_ids)
            .filter_map(|id| u32::try_from(id.0).ok())
            .filter(|id| (1..=count).contains(id))
            .map(|id| id - 1)
            .collect::<Vec<_>>();
        let ends = heads.iter().copied().skip(1).chain([count]);
        let (mut runs, start) = heads.iter().copied().zip(ends).fold(
            (Vec::new(), 0),
            |(mut runs, start), (head, next)| {
                let Household { runs: house, end } = self.housed(head, next);
                runs.extend(self.strangers(Span { start, stop: head }));
                runs.extend(house);
                (runs, end)
            },
        );
        runs.extend(self.strangers(Span { start, stop: count }));
        runs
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

    fn staffs(&self, members: &[Member<Kinship>]) -> BTreeMap<u32, u32> {
        members
            .iter()
            .filter_map(|member| {
                let source = SourceIndex(member.order as usize);
                let [_, _, young, older, _] = ages_of(member);
                let SourceIndex(employer) = self.basis.initial_employment.employer(source)?;
                Some((employer as u32, young + older))
            })
            .fold(BTreeMap::new(), |mut staffs, (employer, workers)| {
                *staffs.entry(employer).or_default() += workers;
                staffs
            })
    }

    fn farms(&self, members: &[Member<Kinship>]) -> BTreeMap<Position, u32> {
        members
            .iter()
            .filter(|member| member.traits.value(Kinship::Status) == Status::Farmer as u64)
            .fold(BTreeMap::new(), |mut farms, member| {
                let farmer = self.basis.source_actor(SourceIndex(member.order as usize));
                *farms.entry(farmer.position).or_default() += member.count;
                farms
            })
    }

    fn inventory(&self, source: SourceIndex) -> &PerGood<u64> {
        self.basis
            .config
            .population
            .as_ref()
            .map_or(&self.reserves, |population| {
                &population.households[source.0].inventories
            })
    }

    fn savings(&self, members: &[Member<Kinship>]) -> Result<Savings> {
        let people = members
            .iter()
            .map(|member| {
                let source = SourceIndex(member.order as usize);
                let held = self.inventory(source);
                let mut layer = Layer::alike(member.count, self.cash(source)?);
                layer.bread = held[Good::Bread] * u64::from(member.count);
                layer.coal = held[Good::Coal] * u64::from(member.count);
                layer.wood = held[Good::Wood] * u64::from(member.count);
                let [_, _, young, older, _] = ages_of(member);
                layer.working = match self.basis.initial_employment.employer(source) {
                    Some(_) => young + older,
                    None => 0,
                };
                Ok(layer)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Savings::of(people))
    }

    fn traits(&self, run: Run, home: Home, status: Status) -> Result<Traits<Kinship>> {
        let source = SourceIndex(run.first as usize);
        let employment = &self.basis.initial_employment;
        let wealth = Wealth(self.cash(source)?);
        let RegionIndex(region) = self.basis.config.region(home.position)?;
        let ages = std::array::from_fn(|band| run.people * u32::from(band == run.band));
        Ok(Traits::of(|attribute| match attribute {
            Kinship::Status => status as u64,
            Kinship::Ability => Ability::of(&ages) as u64,
            Kinship::Region => region as u64,
            Kinship::District => home.district(),
            Kinship::Contract => match self.basis.config.staffs_by_crews() {
                true => 0,
                false => employment
                    .employer(source)
                    .map_or(0, |SourceIndex(employer)| employer as u64 + 1),
            },
            Kinship::Workplace => employment
                .employer(source)
                .map_or(0, |SourceIndex(employer)| employer as u64 + 1),
            Kinship::Landlord => 0,
            Kinship::Wealth => wealth.doublings(),
            Kinship::Town => home.town(),
            Kinship::FineWealth => wealth.shopping_band(
                &self.basis.config,
                self.inventory(source)[Good::Bread],
                u64::from(self.basis.config.prices[Good::Bread.index()]),
                run.first,
            ),
            Kinship::Home => home.exact(),
            Kinship::Age => run.band as u64 + 1,
            Kinship::Sex => match run.people {
                1 => odd_woman(run.first, run.band).into(),
                _ => 0,
            },
        }))
    }

    fn settler(&mut self, tenants: &mut BTreeMap<RegionIndex, usize>, run: Run) -> Result<Settler> {
        let config = &self.basis.config;
        let source = SourceIndex(run.first as usize);
        let actor = self.basis.source_actor(source);
        if let Some(survey) = &mut self.survey {
            survey.record(actor.position, run.people);
        }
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
            standing: match (site, run.house) {
                (true, _) => Standing::RentalSite(region),
                (false, Some(_)) => Standing::Alone,
                (false, None) => Standing::Shared,
            },
            house: run.house.unwrap_or(run.first),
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
    pub fn overflow(&self, inline: usize) -> usize {
        self.savings
            .iter()
            .filter(|purse| purse.required_bands() > inline)
            .count()
    }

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
            MemberIndex::Searched => match population <= target.max(FULLY_LISTED_PEOPLE) {
                true => 1,
                false => population
                    .div_ceil(target.saturating_mul(2).max(LISTED_RUNS))
                    .max(AGE_BANDS as u32),
            },
        };
        let mut plan = CohortPlan::new(basis, run)?;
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
        let mut apart = apart;
        apart.sort_by_key(|settler| settler.house);
        let homes = apart
            .chunk_by(|one, next| one.house == next.house)
            .map(|home| {
                home.iter()
                    .map(|settler| settler.member)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let room = (target as usize)
            .saturating_sub(homes.len() + vacancies)
            .max(homes.len() / 2)
            .max(1);
        let mut groups = grouped(&mut members, room)
            .into_iter()
            .chain(homes.iter().map(Vec::as_slice))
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
                    sites.entry(region).or_default().push(row_of(settler.house));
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
        let staffs = match config.staffs_by_crews() {
            true => groups
                .iter()
                .map(|group| plan.staffs(group.members))
                .collect(),
            false => Vec::new(),
        };
        let farms = match config.staffs_by_crews() {
            true => groups
                .iter()
                .map(|group| plan.farms(group.members))
                .collect(),
            false => Vec::new(),
        };
        Ok(Self {
            ground: plan.survey.map(GroundSurvey::occupied).unwrap_or_default(),
            savings,
            staffs,
            farms,
            assignments,
            grants,
            population,
            rental_sites,
            rows: groups.into_iter().map(|group| group.cohort).collect(),
        })
    }

    pub fn staffs(&self) -> &[BTreeMap<u32, u32>] {
        &self.staffs
    }

    pub fn farms(&self, row: usize) -> Option<&BTreeMap<Position, u32>> {
        self.farms.get(row).filter(|farms| !farms.is_empty())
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
        state.ground.clone_from(&self.ground);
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
            .flat_map(|first| plan.banded((end - first).min(size), |place| first + place))
            .collect(),
        HouseholdProduction::Available { .. } => {
            let farmer_start = mix.farmers_before(start);
            let farmer_end = mix.farmers_before(end);
            let farmers = (farmer_start..farmer_end)
                .step_by(size as usize)
                .flat_map(|ordinal| {
                    plan.banded((farmer_end - ordinal).min(size), |place| {
                        mix.farmer_source(ordinal + place)
                    })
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
            .flat_map(|run| plan.banded(run.count, |place| mix.worker_source(run.ordinal + place)));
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
