use super::{
    Actor, ActorKind, BASE_FIELDS, Field, Good, Identity, LayoutColumn, Position, RetailAccount,
    Row, Scenario, ScenarioConfig, State, StateColumn, StateValues,
    clusters::Cluster,
    commerce::{PORTFOLIO_HEADER, PORTFOLIO_WORDS, RELATIONSHIP_WORDS, TURNOVER},
    crews::{self, Cell, Link},
    enterprise::{Ambition, EnterpriseState, Ownership},
    labor::CHAPTER_WORDS,
    property::ProjectStatus,
    state::CommercialAccount,
};
use rayon::prelude::*;
use std::{
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet},
    ops::Range,
};

const NEIGHBOURS: usize = 32;
const CONTACT_GOOD: usize = 0;
const CONTACT_PEER: usize = 1;
const UNMOVED: [Good; 3] = [Good::Housing, Good::Railway, Good::Construction];

const RECIPE: [Field; 8] = [
    Field::ActiveMethod,
    Field::BasicLaborMinutes,
    Field::BasicFirstInputTicks,
    Field::BasicSecondInputTicks,
    Field::BasicOutputTicks,
    Field::BasicFirstInput,
    Field::BasicSecondInput,
    Field::BasicBatchCrew,
];

const UNSETTLED: [Field; 10] = [
    Field::Dispute,
    Field::StruckFirms,
    Field::StruckMembers,
    Field::AgreedFirms,
    Field::BeatenFirms,
    Field::ConstructionRemaining,
    Field::PendingCapacity,
    Field::RequestedPlots,
    Field::RequestedWork,
    Field::ReservedPlots,
];

const PLANNED: [Field; 2] = [Field::Plan, Field::Slots];

const AWAITED: [Field; 4] = [
    Field::Transit,
    Field::RoadFreight,
    Field::CartagePayable,
    Field::DeliveryEscrow,
];

const DESCRIBED: [Field; 60] = [
    Field::Price,
    Field::PriceQuote,
    Field::Wage,
    Field::LaborMinutes,
    Field::FirstInputTicks,
    Field::SecondInputTicks,
    Field::OutputTicks,
    Field::FirstInput,
    Field::SecondInput,
    Field::BatchCrew,
    Field::ActiveMethod,
    Field::Worker,
    Field::FoodFraction,
    Field::EquipmentCondition,
    Field::SafetyProvision,
    Field::HarvestYear,
    Field::EnterpriseStatus,
    Field::IdleDays,
    Field::PlantMethod,
    Field::EnterpriseModel,
    Field::StockCoverage,
    Field::RetailMargin,
    Field::ReplacementCost,
    Field::MoveDue,
    Field::MoveX,
    Field::MoveY,
    Field::PreviousX,
    Field::PreviousY,
    Field::EstateSettled,
    Field::BasicLaborMinutes,
    Field::BasicFirstInputTicks,
    Field::BasicSecondInputTicks,
    Field::BasicOutputTicks,
    Field::BasicFirstInput,
    Field::BasicSecondInput,
    Field::BasicBatchCrew,
    Field::FirstInputCost,
    Field::SecondInputCost,
    Field::PropertyRegion,
    Field::PropertyUse,
    Field::ProjectStatus,
    Field::HousingStatus,
    Field::RentOverdueDays,
    Field::WorkersPerPlot,
    Field::ScaleRemainder,
    Field::Landlord,
    Field::MaintenanceDays,
    Field::FoodPrice,
    Field::FoodAccess,
    Field::GrainQuote,
    Field::UncappedWage,
    Field::MillSteamAccess,
    Field::StorageSpace,
    Field::ForeignPrice,
    Field::OpeningMinutes,
    Field::DisputeDays,
    Field::AgreedWage,
    Field::EmployerTactic,
    Field::Intimidation,
    Field::Notoriety,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Keeping {
    Added,
    Awaited,
    Described,
    Planned,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Column {
    index: usize,
    keeping: Keeping,
}

impl Column {
    fn all(scenario: &Scenario) -> Vec<Self> {
        let layout = scenario.layout();
        let accounts = [
            RetailAccount::Quote,
            RetailAccount::Cost,
            RetailAccount::Rival,
            RetailAccount::Position,
        ];
        let quotes = accounts.into_iter().flat_map(|account| {
            Good::ALL
                .into_iter()
                .map(move |good| layout.column(LayoutColumn::Retail { account, good }).get())
        });
        let described = DESCRIBED
            .into_iter()
            .chain([Field::UnionClustering])
            .map(|field| field as usize)
            .chain(quotes)
            .collect::<BTreeSet<_>>();
        let planned = PLANNED.map(|field| field as usize);
        let awaited = AWAITED
            .into_iter()
            .map(|field| field as usize)
            .chain(Good::ALL.map(|good| StateColumn::Transit(good).index()))
            .chain(BASE_FIELDS..layout.ring_end())
            .collect::<BTreeSet<_>>();
        let accounts = LayoutColumn::Commercial(CommercialAccount::BrokerageUnits);
        (0..layout.ring_end())
            .chain(layout.column(accounts).get()..layout.fields())
            .map(|index| Self {
                index,
                keeping: match index {
                    index if planned.contains(&index) => Keeping::Planned,
                    index if described.contains(&index) => Keeping::Described,
                    index if awaited.contains(&index) => Keeping::Awaited,
                    _ => Keeping::Added,
                },
            })
            .collect()
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Trade {
    kind: ActorKind,
    model: u64,
    region: u64,
    ambition: Ambition,
    recipe: [u64; RECIPE.len()],
}

impl Trade {
    fn of(config: &ScenarioConfig, state: &State, row: usize) -> Self {
        let Row(owner) = state.actors.at(row).owner;
        Self {
            ambition: config
                .expansion
                .ambition(config.seed, state.actors.at(owner).identity),
            kind: state.actors.kind(row),
            model: state.get(Field::EnterpriseModel, row),
            region: state.get(Field::PropertyRegion, row),
            recipe: RECIPE.map(|field| state.get(field, row)),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tie {
    Loose,
    Bound,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Pace {
    Idle,
    Working,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Fortune(u64);

impl Fortune {
    const ALIKE: u64 = 3;
    const MODEST: u64 = 16;

    fn of(cash: u64, firms: u64) -> Self {
        Self(cash / firms.max(1))
    }

    fn doublings(self) -> u64 {
        u64::from(u64::BITS - self.0.leading_zeros())
    }

    fn apart(self, other: Self) -> u64 {
        self.doublings().abs_diff(other.doublings())
    }

    fn weight(self) -> u64 {
        self.doublings().saturating_sub(Self::MODEST) + 1
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Standing {
    Vacant,
    Trading,
    Unsettled,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Production {
    demand: u64,
    available: u64,
    work: u64,
    vacancies: u64,
}

impl Production {
    fn of(state: &State, row: usize) -> Self {
        let stock = state
            .actors
            .kind(row)
            .good()
            .map_or(0, |good| state.get(StateColumn::Inventory(good), row));
        Self {
            demand: state.get(Field::Demand, row),
            available: stock.saturating_add(state.get(Field::Pipeline, row)),
            work: state.get(Field::CropWork, row),
            vacancies: state.get(Field::Slots, row),
        }
    }

    fn shortage(self) -> u64 {
        self.demand.saturating_sub(self.available)
    }

    fn loss(self, other: Self, capacity: u64, other_capacity: u64) -> u128 {
        let total = u128::from(capacity) + u128::from(other_capacity);
        let divergence = |a: u64, b: u64| {
            let left = u128::from(a) * u128::from(other_capacity);
            let right = u128::from(b) * u128::from(capacity);
            total * left.abs_diff(right) / left.max(right).max(1)
        };
        let combined = Self {
            demand: self.demand.saturating_add(other.demand),
            available: self.available.saturating_add(other.available),
            ..Self::default()
        };
        let separate = self.shortage().saturating_add(other.shortage());
        let concealed = separate.saturating_sub(combined.shortage());
        let pressure = total * u128::from(concealed) / u128::from(combined.demand.max(1));
        let scale = total.max(1);
        let weighted = u128::from(capacity) * u128::from(other_capacity);
        (pressure + divergence(self.work, other.work) + divergence(self.vacancies, other.vacancies))
            * weighted
            / scale
            / scale
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Site {
    row: usize,
    firms: u64,
    capacity: u64,
    staff: u64,
    production: Production,
    fortune: Fortune,
    pace: Pace,
    status: u64,
    position: Position,
    company: Option<Identity>,
    tie: Tie,
}

impl Site {
    fn each(&self) -> u64 {
        self.capacity / self.firms.max(1)
    }

    fn gain(&self) -> u64 {
        Cluster::COMPANY * self.each() * self.fortune.weight()
    }

    fn loss_beside(&self, other: &Self) -> u64 {
        let capacity = u128::from((self.capacity + other.capacity).max(1));
        let distance = u128::from(self.position.distance(other.position));
        let mixed = u128::from(self.capacity) * u128::from(other.capacity);
        let moved = mixed * distance / capacity;
        let unlike = mixed * u128::from(self.fortune.apart(other.fortune)) / capacity;
        let staffed = |one: &Self, other: &Self| u128::from(one.staff) * u128::from(other.capacity);
        let uneven = staffed(self, other).abs_diff(staffed(other, self)) / capacity;
        let together = (self.capacity + other.capacity) / (self.firms + other.firms).max(1);
        let shared = u128::from((self.each() + other.each()).saturating_sub(together));
        let weight = self.fortune.max(other.fortune).weight();
        let production = self
            .production
            .loss(other.production, self.capacity, other.capacity);
        let loss =
            moved + u128::from(Cluster::COMPANY * weight) * (uneven + shared + unlike + production);
        u64::try_from(loss).unwrap_or(u64::MAX)
    }

    fn joins(&self, host: &Self, most: Crowd) -> bool {
        self.tie == Tie::Loose
            && self.company == host.company
            && self.status == host.status
            && self.pace == host.pace
            && self.fortune.apart(host.fortune) <= Fortune::ALIKE
            && self.firms + host.firms <= most.firms
            && self.capacity + host.capacity <= most.workers
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Crowd {
    firms: u64,
    workers: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Room {
    loss: u64,
    guest: usize,
    host: Option<usize>,
}

impl Room {
    fn rows(&self) -> impl Iterator<Item = usize> + '_ {
        [Some(self.guest), self.host].into_iter().flatten()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Swap {
    host: Option<usize>,
    guest: usize,
    crowded: usize,
}

#[derive(Default)]
struct Market {
    vacant: Vec<Site>,
    trading: Vec<Site>,
}

impl Market {
    fn rooms(&self, most: Crowd) -> Vec<Room> {
        let along = [
            |site: &Site| (site.pace, site.position.x.into(), site.position.y.into()),
            |site: &Site| (site.pace, site.position.y.into(), site.position.x.into()),
            |site: &Site| (site.pace, site.fortune.0, site.capacity),
        ];
        let mut nearest = vec![None::<Room>; self.trading.len()];
        let mut sites = (0..self.trading.len()).collect::<Vec<_>>();
        for order in along {
            sites.sort_unstable_by_key(|&index| {
                let site = &self.trading[index];
                (order(site), site.row)
            });
            for (at, &one) in sites.iter().enumerate() {
                for &other in sites[at + 1..].iter().take(NEIGHBOURS) {
                    self.offer_room(one, other, most, &mut nearest);
                }
            }
        }
        let mut rooms = self
            .vacant
            .iter()
            .filter(|site| site.tie == Tie::Loose)
            .map(|site| Room {
                loss: 0,
                guest: site.row,
                host: None,
            })
            .chain(nearest.into_iter().flatten())
            .collect::<Vec<_>>();
        rooms.sort_unstable();
        rooms
    }

    fn offer_room(&self, one: usize, other: usize, most: Crowd, nearest: &mut [Option<Room>]) {
        let mut pair = [one, other];
        pair.sort_unstable_by_key(|&index| {
            let site = &self.trading[index];
            (site.capacity, Reverse(site.row))
        });
        let [smaller, larger] = pair;
        let offered = [(smaller, larger), (larger, smaller)]
            .into_iter()
            .find(|&(guest, host)| self.trading[guest].joins(&self.trading[host], most));
        if let Some((guest, host)) = offered {
            let room = Room {
                loss: self.trading[guest].loss_beside(&self.trading[host]),
                guest: self.trading[guest].row,
                host: Some(self.trading[host].row),
            };
            nearest[guest] = Some(nearest[guest].map_or(room, |held| room.min(held)));
        }
    }

    fn swaps(&self, most: Crowd) -> Vec<Swap> {
        let mut crowded = self
            .trading
            .iter()
            .copied()
            .filter(|site| site.firms > 1)
            .collect::<Vec<_>>();
        crowded.sort_unstable_by_key(|site| (Reverse((site.gain(), site.firms)), site.row));
        self.rooms(most)
            .into_iter()
            .fold(
                Draft {
                    crowded: &crowded,
                    taken: BTreeSet::new(),
                    swaps: Vec::new(),
                },
                Draft::offered,
            )
            .swaps
    }
}

struct Draft<'a> {
    crowded: &'a [Site],
    taken: BTreeSet<usize>,
    swaps: Vec<Swap>,
}

impl Draft<'_> {
    fn offered(mut self, room: Room) -> Self {
        let used = self
            .crowded
            .iter()
            .take_while(|site| self.taken.contains(&site.row))
            .count();
        self.crowded = &self.crowded[used..];
        let free = room.rows().all(|row| !self.taken.contains(&row));
        let next = self
            .crowded
            .iter()
            .take_while(|site| free && site.gain() > room.loss)
            .find(|site| !self.taken.contains(&site.row) && room.rows().all(|row| row != site.row))
            .map(|site| site.row);
        if let Some(crowded) = next {
            self.taken.extend(room.rows().chain([crowded]));
            self.swaps.push(Swap {
                host: room.host,
                guest: room.guest,
                crowded,
            });
        }
        self
    }
}

#[derive(Clone, Copy)]
struct Share {
    moved: u64,
    whole: u64,
}

impl Share {
    fn of(self, amount: u64) -> u64 {
        (u128::from(amount) * u128::from(self.moved) / u128::from(self.whole.max(1))) as u64
    }

    fn rest(self) -> Self {
        Self {
            moved: self.whole - self.moved,
            ..self
        }
    }
}

struct Ledger<'a> {
    values: &'a mut StateValues,
    rows: usize,
}

impl Ledger<'_> {
    fn at(&self, column: usize, row: usize) -> u64 {
        self.values.at(column * self.rows + row)
    }

    fn set(&mut self, column: usize, row: usize, value: u64) {
        self.values.set(column * self.rows + row, value);
    }

    fn add(&mut self, column: usize, row: usize, value: u64) {
        self.set(column, row, self.at(column, row) + value);
    }

    fn fold(&mut self, column: Column, guest: usize, host: usize) {
        match column.keeping {
            Keeping::Added | Keeping::Awaited => {
                self.add(column.index, host, self.at(column.index, guest));
                self.set(column.index, guest, 0);
            }
            Keeping::Described | Keeping::Planned => (),
        }
    }

    fn divide(&mut self, column: Column, from: usize, to: usize, shares: Shares) {
        let held = self.at(column.index, from);
        match column.keeping {
            Keeping::Added => {
                let moved = shares.firms.of(held);
                self.set(column.index, from, held - moved);
                self.add(column.index, to, moved);
            }
            Keeping::Awaited => (),
            Keeping::Described => self.set(column.index, to, held),
            Keeping::Planned => {
                self.set(column.index, from, shares.capacity.rest().of(held));
                self.set(column.index, to, shares.capacity.of(held));
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Shares {
    firms: Share,
    capacity: Share,
}

impl Shares {
    fn halving(actor: &Actor) -> Self {
        let firms = Share {
            moved: u64::from(actor.establishments.surviving()),
            whole: u64::from(actor.establishments.open),
        };
        let capacity = u64::from(actor.capacity);
        Self {
            firms,
            capacity: Share {
                moved: firms.of(capacity),
                whole: capacity,
            },
        }
    }
}

fn row_words(first: usize, chapters: usize, row: usize) -> Range<usize> {
    let words = chapters * CHAPTER_WORDS;
    let start = (row - first) * words;
    start..start + words
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Workplace([u32; CHAPTER_WORDS]);

impl Workplace {
    const MEMBERS: usize = 0;

    fn listed(state: &State, words: Range<usize>) -> Vec<Self> {
        let chapters = words.len() / CHAPTER_WORDS;
        let held = state.chapters.get(words).into_iter();
        held.flat_map(|words| words.chunks_exact(CHAPTER_WORDS))
            .map(|words| Self(std::array::from_fn(|word| words[word])))
            .chain(std::iter::repeat(Self::default()))
            .take(chapters)
            .collect()
    }

    fn beside(self, other: Self) -> Self {
        Self(std::array::from_fn(|word| match word {
            Self::MEMBERS => self.0[word] + other.0[word],
            _ => self.0[word].max(other.0[word]),
        }))
    }

    fn part(self, share: Share) -> Self {
        Self(std::array::from_fn(|word| match word {
            Self::MEMBERS => share.of(self.0[word].into()) as u32,
            _ => self.0[word],
        }))
    }
}

struct Routes {
    merged: BTreeMap<u32, u32>,
    divided: BTreeMap<u32, Branch>,
}

#[derive(Clone, Copy)]
struct Branch {
    to: u32,
    share: Share,
}

#[derive(Clone, Copy)]
enum Redirections {
    All,
    Changes,
}

impl Routes {
    fn followed(&self, links: Vec<Link>, output: Redirections) -> Vec<Link> {
        let mut parting = BTreeMap::<u32, Vec<Link>>::new();
        let mut settled = Vec::new();
        for link in links {
            match self.merged.get(&link.firm) {
                Some(&firm) => settled.push(Link { firm, ..link }),
                None if self.divided.contains_key(&link.firm) => {
                    parting.entry(link.firm).or_default().push(link);
                }
                None if matches!(output, Redirections::All) => settled.push(link),
                None => (),
            }
        }
        parting
            .into_iter()
            .flat_map(|(firm, links)| self.divided[&firm].parted(links, output))
            .chain(settled)
            .collect()
    }
}

impl Branch {
    fn parted(&self, mut links: Vec<Link>, output: Redirections) -> Vec<Link> {
        match output {
            Redirections::All => links.sort_by_key(|link| Reverse(link.people)),
            Redirections::Changes => {
                links.sort_unstable_by_key(|link| (Reverse(link.people), link.cell));
            }
        }
        let people = links.iter().map(|link| link.people).sum();
        let mut left = self.share.of(people);
        links.retain_mut(|link| {
            let moved = link.people < 2 * left;
            if moved {
                left = left.saturating_sub(link.people);
                link.firm = self.to;
            }
            moved || matches!(output, Redirections::All)
        });
        links
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Review {
    Due,
    Resting,
}

impl Review {
    const DAYS: u64 = 10;

    pub fn on(scenario: &Scenario, actors: usize, day: u64) -> Self {
        match Self::begun(scenario, actors, day) && day.is_multiple_of(Self::DAYS) {
            true => Self::Due,
            false => Self::Resting,
        }
    }

    pub(super) fn begun(scenario: &Scenario, actors: usize, day: u64) -> bool {
        let config = scenario.config();
        config.firm_target() < config.firms
            && config.finance.is_none()
            && scenario.crews(actors) > 0
            && day >= Self::DAYS
    }
}

pub struct Mergers<'s> {
    scenario: &'s Scenario,
    state: &'s State,
    swaps: Vec<Swap>,
}

#[derive(Default)]
pub struct FirmLinks {
    pub jobs: Vec<Link>,
    pub mills: Vec<Link>,
    pub shops: Vec<Link>,
    pub fixed: Vec<Link>,
}

impl<'s> Mergers<'s> {
    pub fn review_columns() -> impl Iterator<Item = super::ColumnIndex> {
        [
            Field::Workforce,
            Field::Cash,
            Field::EnterpriseStatus,
            Field::EnterpriseModel,
            Field::PropertyRegion,
            Field::ProjectStatus,
            Field::Demand,
            Field::Pipeline,
            Field::CropWork,
            Field::Slots,
        ]
        .into_iter()
        .chain(RECIPE)
        .chain(UNSETTLED)
        .map(super::ColumnIndex::from)
        .chain(Good::ALL.map(|good| StateColumn::Inventory(good).into()))
    }

    pub fn of(scenario: &'s Scenario, state: &'s State) -> Self {
        let config = scenario.config();
        let most = Crowd {
            firms: config.most_firms_together().into(),
            workers: ScenarioConfig::MOST_WORKERS.into(),
        };
        let founders = state.company_founders();
        let bound = config
            .research
            .iter()
            .flat_map(|research| research.labs.iter().map(|lab| lab.owner))
            .chain(state.companies.iter().map(|company| company.identity))
            .collect::<BTreeSet<_>>();
        let swaps = state
            .actors
            .firm_indices()
            .filter(|&row| {
                UNMOVED
                    .map(ActorKind::Firm)
                    .iter()
                    .all(|&kind| kind != state.actors.kind(row))
            })
            .fold(BTreeMap::<Trade, Market>::new(), |mut trades, row| {
                let actor = state.actors.at(row);
                let site = Site {
                    row,
                    firms: actor.establishments.open.into(),
                    capacity: actor.capacity.into(),
                    staff: state.get(Field::Workforce, row).min(actor.capacity.into()),
                    production: Production::of(state, row),
                    fortune: Fortune::of(
                        state.get(Field::Cash, row),
                        actor.establishments.open.into(),
                    ),
                    pace: match state.get(Field::Workforce, row) {
                        0 => Pace::Idle,
                        _ => Pace::Working,
                    },
                    status: state.get(Field::EnterpriseStatus, row),
                    position: actor.position,
                    company: founders.get(&actor.identity).copied(),
                    tie: match bound.contains(&actor.identity) {
                        true => Tie::Bound,
                        false => Tie::Loose,
                    },
                };
                let market = trades.entry(Trade::of(config, state, row)).or_default();
                match Self::standing(scenario, state, &actor, row) {
                    Standing::Vacant => market.vacant.push(site),
                    Standing::Trading => market.trading.push(site),
                    Standing::Unsettled => (),
                }
                trades
            })
            .into_values()
            .collect::<Vec<_>>()
            .into_par_iter()
            .flat_map_iter(|market| market.swaps(most))
            .collect();
        Self {
            scenario,
            state,
            swaps,
        }
    }

    pub fn len(&self) -> usize {
        self.swaps.len()
    }

    pub fn is_empty(&self) -> bool {
        self.swaps.is_empty()
    }

    fn standing(scenario: &Scenario, state: &State, actor: &Actor, row: usize) -> Standing {
        let words = scenario.config().chapters() as usize * CHAPTER_WORDS;
        let firm = row - scenario.population_rows();
        let quarrels = state
            .chapters
            .get(firm * words..(firm + 1) * words)
            .into_iter()
            .flat_map(|chapters| chapters.chunks_exact(CHAPTER_WORDS))
            .any(|chapter| chapter[1] > 0);
        let status = state.get(Field::EnterpriseStatus, row);
        let project = state.get(Field::ProjectStatus, row);
        let building = [ProjectStatus::Requested, ProjectStatus::Building]
            .into_iter()
            .any(|status| project == status as u64);
        let unsettled =
            quarrels || building || UNSETTLED.into_iter().any(|field| state.get(field, row) > 0);
        let running = [EnterpriseState::Operating, EnterpriseState::Dormant]
            .into_iter()
            .any(|state| status == state as u64);
        let closed = status == EnterpriseState::Closed as u64;
        match (unsettled, closed, running) {
            (false, true, _) => Standing::Vacant,
            (false, false, true) if actor.capacity > 0 && actor.establishments.open > 0 => {
                Standing::Trading
            }
            _ => Standing::Unsettled,
        }
    }

    pub fn settled(&self) -> State {
        let mut state = self.settled_firms();
        self.redirect(&mut state);
        state
    }

    pub fn sites(&self) -> Vec<usize> {
        self.swaps.iter().flat_map(Swap::sites).collect()
    }

    pub fn link_sources(&self) -> impl Iterator<Item = usize> {
        self.swaps.iter().flat_map(|swap| {
            swap.host
                .map(|_| swap.guest)
                .into_iter()
                .chain([swap.crowded])
        })
    }

    pub fn settled_firms(&self) -> State {
        let columns = Column::all(self.scenario);
        self.settled_with(|swap, state, shares| {
            let mut ledger = Ledger {
                values: &mut state.values,
                rows: state.actors.len(),
            };
            swap.move_values(
                &mut ledger,
                &columns,
                shares,
                state.actors.position(swap.crowded),
            );
        })
    }

    pub fn settle_sites(&self, values: &mut StateValues) -> State {
        let columns = Column::all(self.scenario);
        let mut ledger = Ledger {
            rows: self.swaps.iter().map(|swap| swap.sites().count()).sum(),
            values,
        };
        let mut rows = 0..ledger.rows;
        self.settled_with(|swap, state, shares| {
            let mut next = || rows.next().expect("one ledger row per site");
            let local = Swap {
                host: swap.host.map(|_| next()),
                guest: next(),
                crowded: next(),
            };
            local.move_values(
                &mut ledger,
                &columns,
                shares,
                state.actors.position(swap.crowded),
            );
        })
    }

    fn settled_with(&self, mut transfer: impl FnMut(&Swap, &mut State, Shares)) -> State {
        let mut state = self.state.clone();
        let owners = state
            .ownership
            .iter()
            .enumerate()
            .map(|(index, entry)| (entry.firm, index))
            .collect::<BTreeMap<_, _>>();
        self.swaps.iter().for_each(|swap| {
            let shares = Shares::halving(&state.actors.at(swap.crowded));
            transfer(swap, &mut state, shares);
            swap.move_chapters(&mut state, self.scenario, shares.firms);
            swap.move_owners(&mut state, &owners);
            swap.move_firms(&mut state, shares);
        });
        self.redirect_contacts(&mut state);
        state
    }

    fn routes(&self) -> Routes {
        let word = |row: usize| row as u32 + 1;
        Routes {
            merged: self
                .swaps
                .iter()
                .filter_map(|swap| Some((word(swap.guest), word(swap.host?))))
                .collect(),
            divided: self
                .swaps
                .iter()
                .map(|swap| {
                    let branch = Branch {
                        to: word(swap.guest),
                        share: Shares::halving(&self.state.actors.at(swap.crowded)).firms,
                    };
                    (word(swap.crowded), branch)
                })
                .collect(),
        }
    }

    fn redirect(&self, state: &mut State) {
        let households = (0..state.actors.len())
            .filter(|&row| state.actors.kind(row).is_household())
            .collect::<Vec<_>>();
        let named = |state: &State, field: Field| {
            households
                .iter()
                .map(|&row| Link {
                    cell: Cell::Value(field, row),
                    firm: state.get(field, row) as u32,
                    people: state.get(Field::LivingMembers, row).max(1),
                })
                .filter(|link| link.firm > 0)
                .collect::<Vec<_>>()
        };
        let links = FirmLinks {
            jobs: crews::jobs(state),
            mills: crews::rounds(state),
            shops: named(state, Field::BreadShop),
            fixed: [Field::Employer, Field::InvestmentFirm]
                .into_iter()
                .flat_map(|field| named(state, field))
                .collect(),
        };
        self.redirected(links)
            .for_each(|link| link.cell.assign(state, link.firm));
        crews::report_links(state, &households);
    }

    pub fn redirected(&self, links: FirmLinks) -> impl Iterator<Item = Link> {
        self.routed(links, Redirections::All)
    }

    pub fn changed_links(&self, links: FirmLinks) -> impl Iterator<Item = Link> {
        self.routed(links, Redirections::Changes)
    }

    fn routed(&self, links: FirmLinks, output: Redirections) -> impl Iterator<Item = Link> {
        let routes = self.routes();
        let staying = Routes {
            merged: routes.merged.clone(),
            divided: BTreeMap::new(),
        };
        [links.jobs, links.mills, links.shops]
            .into_iter()
            .flat_map(move |book| routes.followed(book, output))
            .chain(staying.followed(links.fixed, output))
    }

    fn redirect_contacts(&self, state: &mut State) {
        let routes = self.routes();
        state
            .commercial_history
            .chunks_exact_mut(PORTFOLIO_WORDS)
            .flat_map(|portfolio| {
                portfolio[PORTFOLIO_HEADER..TURNOVER].chunks_exact_mut(RELATIONSHIP_WORDS)
            })
            .filter(|contact| contact[CONTACT_GOOD] > 0)
            .for_each(|contact| {
                contact[CONTACT_PEER] = routes
                    .merged
                    .get(&(contact[CONTACT_PEER] + 1))
                    .map_or(contact[CONTACT_PEER], |host| host - 1);
            });
    }
}

impl Swap {
    fn sites(&self) -> impl Iterator<Item = usize> {
        self.host.into_iter().chain([self.guest, self.crowded])
    }

    fn move_values(
        &self,
        ledger: &mut Ledger<'_>,
        columns: &[Column],
        shares: Shares,
        position: Position,
    ) {
        columns.iter().for_each(|&column| {
            self.host
                .into_iter()
                .for_each(|host| ledger.fold(column, self.guest, host));
            ledger.divide(column, self.crowded, self.guest, shares);
        });
        ledger.set(Field::MoveX as usize, self.guest, position.x.into());
        ledger.set(Field::MoveY as usize, self.guest, position.y.into());
        for row in [self.guest, self.crowded] {
            let used = Good::ALL
                .into_iter()
                .map(|good| ledger.at(StateColumn::Used(good).index(), row))
                .sum();
            ledger.set(Field::Used as usize, row, used);
        }
    }

    fn move_chapters(&self, state: &mut State, scenario: &Scenario, share: Share) {
        let first = scenario.population_rows();
        let chapters = scenario.config().chapters() as usize;
        let sites = |state: &State, row: usize| {
            let firms = state.actors.at(row).establishments.open as usize;
            firms.min(chapters).max(1)
        };
        let joined = self.host.map(|host| {
            let held = Workplace::listed(state, row_words(first, chapters, host));
            let arriving = Workplace::listed(state, row_words(first, chapters, self.guest));
            let [staying, moving] = [host, self.guest].map(|row| sites(state, row));
            let firms = [host, self.guest].map(|row| state.actors.at(row).establishments.open);
            let together = (firms[0] + firms[1]).min(chapters as u32).max(1) as usize;
            let all = held[..staying].iter().chain(&arriving[..moving]);
            let joined = all.enumerate().fold(
                vec![Workplace::default(); chapters],
                |mut joined, (place, &workplace)| {
                    let seat = &mut joined[place % together];
                    *seat = seat.beside(workplace);
                    joined
                },
            );
            (host, joined)
        });
        let whole = Workplace::listed(state, row_words(first, chapters, self.crowded));
        let staying = (share.whole - share.moved) as usize;
        let [stay, leave] = match share.whole as usize <= chapters {
            true => {
                let [stay, leave] = [&whole[..staying], &whole[staying..]];
                [stay, leave].map(|part| {
                    let vacant = std::iter::repeat(Workplace::default());
                    let part = part.iter().copied().chain(vacant);
                    part.take(chapters).collect::<Vec<_>>()
                })
            }
            false => [share.rest(), share]
                .map(|share| whole.iter().map(|place| place.part(share)).collect()),
        };
        joined
            .into_iter()
            .chain([(self.crowded, stay), (self.guest, leave)])
            .for_each(|(row, workplaces)| {
                state
                    .chapters
                    .get_mut(row_words(first, chapters, row))
                    .into_iter()
                    .flat_map(|words| words.chunks_exact_mut(CHAPTER_WORDS))
                    .zip(workplaces)
                    .for_each(|(words, Workplace(kept))| words.copy_from_slice(&kept));
            });
        let firm = |row: usize| (row - first) * PORTFOLIO_WORDS;
        if state.commercial_history.len() >= firm(self.guest) + PORTFOLIO_WORDS {
            let from = firm(self.crowded);
            state
                .commercial_history
                .copy_within(from..from + PORTFOLIO_WORDS, firm(self.guest));
        }
    }

    fn move_owners(&self, state: &mut State, owners: &BTreeMap<Identity, usize>) {
        let shares = |state: &State, row: usize| {
            let firm = state.actors.at(row).identity;
            state.ownership[owners[&firm]].shares.clone()
        };
        let owned = self.host.map(|host| {
            let owner = state.actors.at(state.actors.at(host).owner.0).identity;
            let firms = |row: usize| u64::from(state.actors.at(row).establishments.open);
            Ownership::pooled(
                state.actors.at(host).identity,
                owner,
                [
                    (shares(state, host), firms(host)),
                    (shares(state, self.guest), firms(self.guest)),
                ],
            )
        });
        let guest = state.actors.at(self.guest).identity;
        let branch = Ownership {
            firm: guest,
            shares: shares(state, self.crowded),
        };
        owned.into_iter().chain([branch]).for_each(|owned| {
            let index = owners[&owned.firm];
            state.ownership[index] = owned;
        });
        let crowded = state.actors.at(self.crowded).identity;
        state.companies.iter_mut().for_each(|company| {
            company.sites.retain(|&site| site != guest);
            if company.sites.contains(&crowded) {
                company.sites.push(guest);
                company.sites.sort_unstable();
            }
        });
        state.companies.retain(|company| company.sites.len() > 1);
    }

    fn move_firms(&self, state: &mut State, shares: Shares) {
        let guest = state.actors.at(self.guest);
        let closed = self.host.map_or(guest.establishments.founded(), |host| {
            let actor = state.actors.at(host);
            state.actors.set(
                host,
                Actor {
                    capacity: actor.capacity + guest.capacity,
                    establishments: actor.establishments.plus(guest.establishments),
                    ..actor
                },
            );
            0
        });
        let crowded = state.actors.at(self.crowded);
        let leaving = shares.firms.moved as u32;
        let capacity = shares.capacity.moved as u32;
        state.actors.set(
            self.crowded,
            Actor {
                capacity: crowded.capacity - capacity,
                establishments: super::Establishments {
                    open: crowded.establishments.open - leaving,
                    ..crowded.establishments
                },
                ..crowded.clone()
            },
        );
        let Row(owner) = crowded.owner;
        state.actors.set(
            self.guest,
            Actor {
                identity: guest.identity,
                owner: Row(owner),
                capacity,
                establishments: super::Establishments {
                    open: leaving,
                    closed,
                },
                ..crowded
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Checkpoint, Detail, Economy, Establishments, Experiment, GroupTarget, StateAudit};
    use anyhow::{Context, Result};

    fn world(rows: u32) -> Result<(Scenario, State)> {
        let detail = Detail {
            people: GroupTarget::at_least_one(400),
            firms: GroupTarget::at_least_one(rows),
            ..Detail::from(GroupTarget::at_least_one(400))
        };
        let scenario = Scenario::for_people(
            100_000,
            detail,
            Economy::Industrial,
            42,
            Experiment::Baseline,
        )?;
        let state = scenario.initial()?;
        Ok((scenario, state))
    }

    fn bakeries(state: &State) -> Vec<usize> {
        state
            .actors
            .firm_indices()
            .filter(|&row| {
                state.actors.kind(row) == ActorKind::Firm(Good::Bread)
                    && state.get(Field::EnterpriseModel, row) == 0
            })
            .collect()
    }

    fn grown(state: &mut State, row: usize, times: u32) {
        let actor = state.actors.at(row);
        state.set(Field::InstalledCapital, row, 1);
        state.actors.set(
            row,
            Actor {
                capacity: actor.capacity * times,
                ..actor
            },
        );
    }

    fn shipping(scenario: &Scenario, state: &mut State, row: usize) {
        let layout = scenario.layout();
        let day = state.day as usize;
        let slots = (0..layout.ring() - 1).map(|ahead| (day + ahead) % layout.ring());
        let ordered = slots
            .map(|slot| {
                let amount = 2 * slot as u64 + 1;
                let column = LayoutColumn::Shipment {
                    good: Good::Flour,
                    slot,
                };
                state.set(layout.column(column), row, amount);
                amount
            })
            .sum::<u64>();
        let stock = state.get(Field::Flour, row);
        state.set(Field::Flour, row, stock - ordered);
        state.set(StateColumn::Transit(Good::Flour), row, ordered);
        state.set(Field::Transit, row, ordered);
    }

    fn close(state: &mut State, row: usize) {
        let actor = state.actors.at(row);
        state.set(Field::EnterpriseStatus, row, EnterpriseState::Closed as u64);
        state.actors.set(
            row,
            Actor {
                establishments: Establishments {
                    open: 1,
                    closed: actor.establishments.open - 1,
                },
                ..actor
            },
        );
    }

    fn totals(scenario: &Scenario, state: &State) -> Vec<u64> {
        let rows = state.actors.len();
        let columns = Column::all(scenario);
        let held = columns
            .iter()
            .filter(|column| column.index != Field::InvestmentFirm as usize)
            .filter(|column| matches!(column.keeping, Keeping::Added | Keeping::Awaited))
            .map(|column| {
                let start = column.index * rows;
                state.values.read(start..start + rows).iter().sum()
            });
        let actors = || {
            let trading = |row: &usize| {
                state.get(Field::EnterpriseStatus, *row) != EnterpriseState::Closed as u64
            };
            let firms = state.actors.firm_indices().filter(trading);
            firms.map(|row| state.actors.at(row))
        };
        let staff = crews::jobs(state).iter().map(|link| link.people).sum();
        held.chain([
            staff,
            actors().map(|actor| u64::from(actor.capacity)).sum(),
            actors()
                .map(|actor| u64::from(actor.establishments.open))
                .sum(),
            state
                .actors
                .iter()
                .map(|actor| u64::from(actor.establishments.founded()))
                .sum(),
        ])
        .collect()
    }

    #[test]
    fn firms_share_a_row_only_with_firms_as_rich_and_as_busy() {
        let most = Crowd {
            firms: 100,
            workers: 10_000,
        };
        let site = |cash: u64, pace: Pace| Site {
            row: 0,
            firms: 10,
            capacity: 100,
            staff: 50,
            production: Production::default(),
            fortune: Fortune::of(cash, 10),
            pace,
            status: EnterpriseState::Operating as u64,
            position: Position { x: 0, y: 0 },
            company: None,
            tie: Tie::Loose,
        };
        let modest = site(1_000_000, Pace::Working);
        assert!(modest.joins(&site(4_000_000, Pace::Working), most));
        assert!(!modest.joins(&site(100_000_000, Pace::Working), most));
        assert!(!modest.joins(&site(1_000_000, Pace::Idle), most));
        assert!(site(100_000_000, Pace::Working).gain() > modest.gain());
        assert!(modest.loss_beside(&site(4_000_000, Pace::Working)) > modest.loss_beside(&modest));
    }

    #[test]
    fn a_closed_row_takes_half_of_the_row_with_the_biggest_companies() -> Result<()> {
        let (scenario, mut state) = world(400)?;
        let bakeries = bakeries(&state);
        let trade = |row: usize| Trade::of(scenario.config(), &state, row);
        let &empty = bakeries.first().context("no bakeries")?;
        let mut alike = bakeries.iter().skip(1);
        let &big = alike
            .find(|&&row| trade(row) == trade(empty))
            .context("too few bakeries of one trade")?;
        close(&mut state, empty);
        grown(&mut state, big, 3);
        shipping(&scenario, &mut state, big);
        StateAudit::new(&scenario, &state)?;
        let firms = state.actors.at(big).establishments.open;
        let mergers = Mergers::of(&scenario, &state);
        assert_eq!(
            mergers.swaps,
            [Swap {
                host: None,
                guest: empty,
                crowded: big
            }]
        );
        let settled = mergers.settled();
        Checkpoint::new(&scenario, &settled)?;
        StateAudit::new(&scenario, &settled)?;
        assert_eq!(totals(&scenario, &settled), totals(&scenario, &state));
        assert_eq!(settled.actors.at(empty).establishments.open, firms / 2);
        assert_eq!(settled.actors.position(empty), state.actors.position(big));
        Ok(())
    }

    #[test]
    fn small_firms_share_a_row_so_that_grown_companies_get_their_own() -> Result<()> {
        let (scenario, mut state) = world(120)?;
        let bakeries = bakeries(&state);
        let &big = bakeries.first().context("no bakeries")?;
        grown(&mut state, big, 50);
        let (_, last) = (0..6).try_fold((state, usize::MAX), |(state, _), _| -> Result<_> {
            let mergers = Mergers::of(&scenario, &state);
            let settled = mergers.settled();
            Checkpoint::new(&scenario, &settled)?;
            StateAudit::new(&scenario, &settled)?;
            assert_eq!(totals(&scenario, &settled), totals(&scenario, &state));
            assert!(settled.actors.at(big).establishments.open >= 1);
            Ok((settled, mergers.len()))
        })?;
        assert_eq!(last, 0, "the rows never settle");
        Ok(())
    }

    #[test]
    fn a_world_as_it_opens_needs_no_regrouping() -> Result<()> {
        let (scenario, state) = world(120)?;
        assert!(Mergers::of(&scenario, &state).is_empty());
        Ok(())
    }
}
