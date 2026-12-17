use super::policy::policy_document;
use super::{
    ActorKind, Field, Good, Identity, NextIdentity, PerGood, PerMille, Position, Row, Scenario,
    ScenarioConfig, State,
    scenario::{SourceActor, SourceIndex},
};
use crate::arithmetic::add;
use crate::inputs::InputTicks;
use anyhow::{Context, Result, anyhow};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Technique {
    pub labor_minutes: u32,
    pub input_ticks: InputTicks,
    pub output_ticks: u32,
    #[serde(
        default = "Technique::single",
        skip_serializing_if = "Technique::is_single"
    )]
    pub crew: u32,
}
impl Technique {
    pub const SINGLE: u32 = 1;
    pub const LARGEST_CREW: u32 = 1_000;

    fn single() -> u32 {
        Self::SINGLE
    }

    fn is_single(crew: &u32) -> bool {
        *crew == Self::SINGLE
    }

    pub fn railway() -> Self {
        Self {
            labor_minutes: 60,
            input_ticks: InputTicks::NONE,
            output_ticks: 1,
            crew: Self::SINGLE,
        }
    }

    pub fn housing(units: u32) -> Result<Self> {
        (1..=100)
            .contains(&units)
            .then_some(Self {
                labor_minutes: 0,
                input_ticks: InputTicks::each(crate::property::yearly_repairs(
                    crate::property::CONSTRUCTION_WORK_PER_PLOT,
                )),
                output_ticks: units,
                crew: Self::SINGLE,
            })
            .context("housing requires one to one hundred units per plot")
    }

    pub fn for_good(self, good: Good) -> Result<Self> {
        match good {
            Good::Railway => {
                (self.input_ticks.is_none() && self.output_ticks == 1 && self.labor_minutes <= 1440)
                    .then_some(self)
                    .context("railways use infrastructure rather than production packets")
            }
            Good::Housing => (self.labor_minutes == 0
                && (1..=100).contains(&self.input_ticks.first())
                && (1..=100).contains(&self.output_ticks))
            .then_some(self)
            .context("housing requires maintenance inputs and zero workers"),
            _ => Self::batch(
                self.labor_minutes,
                self.crew,
                self.input_ticks,
                self.output_ticks,
            ),
        }
    }

    pub fn new(labor_minutes: u32, input_ticks: u32, output_ticks: u32) -> Result<Self> {
        Self::with_inputs(labor_minutes, InputTicks::each(input_ticks), output_ticks)
    }

    pub fn with_inputs(
        labor_minutes: u32,
        input_ticks: InputTicks,
        output_ticks: u32,
    ) -> Result<Self> {
        Self::batch(labor_minutes, Self::SINGLE, input_ticks, output_ticks)
    }

    pub fn batch(
        labor_minutes: u32,
        crew: u32,
        input_ticks: InputTicks,
        output_ticks: u32,
    ) -> Result<Self> {
        ((1..=1440).contains(&labor_minutes)
            && (Self::SINGLE..=Self::LARGEST_CREW).contains(&crew)
            && input_ticks.largest() <= crate::shifts::MAXIMUM_BATCH_UNITS
            && (1..=crate::shifts::MAXIMUM_BATCH_UNITS).contains(&output_ticks))
        .then_some(Self {
            labor_minutes,
            input_ticks,
            output_ticks,
            crew,
        })
        .context("technique exceeds batch bounds")
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(try_from = "u32", into = "u32")]
pub struct ShopDiscovery(PerMille);

impl ShopDiscovery {
    pub const COMPLETE: Self = Self(PerMille::WHOLE);

    pub fn per_mille(self) -> u32 {
        self.0.get()
    }

    pub fn is_complete(&self) -> bool {
        *self == Self::COMPLETE
    }
}

impl Default for ShopDiscovery {
    fn default() -> Self {
        Self::COMPLETE
    }
}

impl TryFrom<u32> for ShopDiscovery {
    type Error = anyhow::Error;

    fn try_from(per_mille: u32) -> Result<Self> {
        PerMille::try_from(per_mille)
            .map(Self)
            .map_err(|_| anyhow!("shop discovery must be between 0 and 1000 per mille"))
    }
}

impl From<ShopDiscovery> for u32 {
    fn from(discovery: ShopDiscovery) -> Self {
        discovery.per_mille()
    }
}

policy_document! {
    #[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
    #[serde(try_from = "BehaviorDocument")]
    pub struct BehaviorPolicy from #[serde(deny_unknown_fields)] BehaviorDocument {
        pub work_fatigue: PerMille,
        pub rest_recovery: PerMille,
        pub wage_increment: u32,
        pub price_response: PerMille,
        #[serde(default, skip_serializing_if = "ShopDiscovery::is_complete")]
        pub shop_discovery: ShopDiscovery,
    }
}
impl Default for BehaviorPolicy {
    fn default() -> Self {
        Self {
            work_fatigue: PerMille::literal(10),
            rest_recovery: PerMille::literal(20),
            wage_increment: 1,
            price_response: PerMille::WHOLE,
            shop_discovery: ShopDiscovery::COMPLETE,
        }
    }
}
impl TryFrom<BehaviorDocument> for BehaviorPolicy {
    type Error = anyhow::Error;

    fn try_from(document: BehaviorDocument) -> Result<Self> {
        let policy = document.policy();
        (policy.wage_increment <= 10_000)
            .then_some(policy)
            .context("behavior policy exceeds fixed-point bounds")
    }
}
impl BehaviorPolicy {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct HouseholdSeed {
    pub identity: Identity,
    pub position: Position,
    pub cash: u64,
    #[serde(deserialize_with = "PerGood::legacy")]
    pub inventories: PerGood<u64>,
    pub fatigue: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct FirmSeed {
    pub identity: Identity,
    pub position: Position,
    pub owner: Identity,
    pub good: Good,
    pub cash: u64,
    #[serde(deserialize_with = "PerGood::legacy")]
    pub inventories: PerGood<u64>,
    pub capacity: u32,
    pub technique: Technique,
    pub wage: u32,
    pub price: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Population {
    pub households: Vec<HouseholdSeed>,
    pub firms: Vec<FirmSeed>,
}
impl Population {
    pub fn new(mut population: Self, config: &ScenarioConfig) -> Result<Self> {
        population.households.sort_by_key(|actor| actor.identity);
        population.firms.sort_by_key(|actor| actor.identity);
        let identities = population
            .households
            .iter()
            .map(|actor| actor.identity)
            .chain(population.firms.iter().map(|actor| actor.identity))
            .collect::<BTreeSet<_>>();
        let households = population
            .households
            .iter()
            .all(|actor| actor.position.on_map(config.map_size) && actor.fatigue <= 1000);
        let firms = population.firms.iter().all(|actor| {
            let input = match actor.good.inputs() {
                [None, _] => actor.technique.input_ticks.is_none(),
                [Some(_), _] => actor.technique.input_ticks.first() > 0,
            };
            actor.position.on_map(config.map_size)
                && population
                    .households
                    .binary_search_by_key(&actor.owner, |owner| owner.identity)
                    .is_ok()
                && match actor.good {
                    Good::Housing => actor.capacity == 0,
                    Good::Railway => actor.capacity <= 10_000,
                    _ => (1..=10_000).contains(&actor.capacity),
                }
                && (1..=10_000).contains(&actor.wage)
                && (config.minimum_price.get()..=crate::arithmetic::PRICE_LIMIT)
                    .contains(&actor.price)
                && actor.technique.labor_minutes <= config.work_cap
                && actor.technique.for_good(actor.good).is_ok()
                && input
        });
        let bounds = [
            population.households.len() == config.population_size() as usize,
            population.firms.len() == config.firms as usize,
            identities.len() == population.households.len() + population.firms.len(),
            identities.iter().all(|id| (1..u64::MAX).contains(&id.0)),
            households,
            firms,
        ];
        bounds
            .into_iter()
            .all(std::convert::identity)
            .then_some(population)
            .context("invalid population identities, ownership, positions, or resources")
    }
    pub(super) fn source_of(&self, identity: Identity) -> Option<SourceIndex> {
        self.households
            .binary_search_by_key(&identity, |actor| actor.identity)
            .ok()
            .or_else(|| {
                self.firms
                    .binary_search_by_key(&identity, |actor| actor.identity)
                    .ok()
                    .map(|index| self.households.len() + index)
            })
            .map(SourceIndex)
    }
    pub fn next_identity(&self) -> Option<NextIdentity> {
        let household = self.households.last().map(|actor| actor.identity);
        let firm = self.firms.last().map(|actor| actor.identity);
        NextIdentity::after(household.max(firm).unwrap_or_default().0)
    }
    pub(super) fn actor(&self, source: SourceIndex) -> SourceActor {
        match source.0.checked_sub(self.households.len()) {
            None => {
                let seed = &self.households[source.0];
                SourceActor {
                    identity: seed.identity,
                    position: seed.position,
                    kind: ActorKind::Household,
                    owner: source,
                    capacity: 1,
                }
            }
            Some(firm) => {
                let seed = &self.firms[firm];
                SourceActor {
                    identity: seed.identity,
                    position: seed.position,
                    kind: ActorKind::Firm(seed.good),
                    owner: SourceIndex(
                        self.households
                            .binary_search_by_key(&seed.owner, |actor| actor.identity)
                            .expect("validated household owner"),
                    ),
                    capacity: match (seed.good, seed.capacity) {
                        (Good::Railway, 0) => super::railway::DEFAULT_CREW_CAPACITY,
                        _ => seed.capacity,
                    },
                }
            }
        }
    }
    pub fn initial(&self, scenario: &Scenario) -> Result<State> {
        let mut state = scenario.empty_opening_state(
            self.next_identity()
                .context("actor identity capacity exhausted")?,
        );
        for (source, seed) in self.households.iter().enumerate() {
            let Row(row) = scenario.row(SourceIndex(source));
            for (field, value) in [
                (Field::Cash, seed.cash),
                (Field::Fatigue, u64::from(seed.fatigue)),
            ]
            .into_iter()
            .chain(
                seed.inventories
                    .iter()
                    .map(|(good, &value)| (Field::inventory(good), value)),
            ) {
                state.set(field, row, add(state.get(field, row), value)?);
            }
        }
        for row in 0..scenario.population_rows() {
            state.set(
                Field::Fatigue,
                row,
                state.get(Field::Fatigue, row) / u64::from(state.actors.at(row).capacity),
            );
        }
        self.firms.iter().enumerate().for_each(|(offset, seed)| {
            let index = offset + scenario.population_rows();
            state.set(Field::Cash, index, seed.cash);
            state.set(Field::Wage, index, seed.wage.into());
            state.set(Field::Price, index, seed.price.into());
            state.set(
                Field::Demand,
                index,
                u64::from(seed.capacity) * u64::from(seed.technique.output_ticks),
            );
            seed.inventories
                .iter()
                .for_each(|(good, &value)| state.set(Field::inventory(good), index, value));
        });
        let totals = self.totals()?;
        state.initial_cash = totals.cash;
        state.initial_goods = totals.goods;
        Ok(state)
    }
    pub fn totals(&self) -> Result<InitialTotals> {
        self.households
            .iter()
            .map(|actor| InitialTotals {
                cash: actor.cash,
                goods: actor.inventories,
            })
            .chain(self.firms.iter().map(|actor| InitialTotals {
                cash: actor.cash,
                goods: actor.inventories,
            }))
            .try_fold(InitialTotals::default(), InitialTotals::plus)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct InitialTotals {
    pub cash: u64,
    pub goods: PerGood<u64>,
}

impl InitialTotals {
    fn plus(self, other: Self) -> Result<Self> {
        Good::ALL.into_iter().try_fold(
            Self {
                cash: add(self.cash, other.cash)?,
                ..self
            },
            |mut total, good| {
                total.goods[good] = add(total.goods[good], other.goods[good])?;
                Ok(total)
            },
        )
    }
}
