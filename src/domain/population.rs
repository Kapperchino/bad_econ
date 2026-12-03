use super::{Actor, Field, Good, Position, Scenario, ScenarioConfig, State};
use crate::arithmetic::add;
use anyhow::{Result, anyhow};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Technique {
    pub labor_minutes: u32,
    pub input_ticks: u32,
    pub output_ticks: u32,
}
impl Technique {
    pub fn railway() -> Self {
        Self {
            labor_minutes: 60,
            input_ticks: 0,
            output_ticks: 1,
        }
    }

    pub fn housing(units: u32) -> Result<Self> {
        match (1..=100).contains(&units) {
            true => Ok(Self {
                labor_minutes: 0,
                input_ticks: 1,
                output_ticks: units,
            }),
            false => Err(anyhow!(
                "housing requires one to one hundred units per plot"
            )),
        }
    }

    pub fn for_good(self, good: Good) -> Result<Self> {
        match good {
            Good::Railway => {
                match self.input_ticks == 0 && self.output_ticks == 1 && self.labor_minutes <= 1440
                {
                    true => Ok(self),
                    false => Err(anyhow!(
                        "railways use infrastructure rather than production packets"
                    )),
                }
            }
            Good::Housing => match self.labor_minutes == 0
                && (1..=100).contains(&self.input_ticks)
                && (1..=100).contains(&self.output_ticks)
            {
                true => Ok(self),
                false => Err(anyhow!(
                    "housing requires maintenance inputs and zero workers"
                )),
            },
            _ => Self::new(self.labor_minutes, self.input_ticks, self.output_ticks),
        }
    }

    pub fn new(labor_minutes: u32, input_ticks: u32, output_ticks: u32) -> Result<Self> {
        match (1..=1440).contains(&labor_minutes)
            && input_ticks <= 100
            && (1..=100).contains(&output_ticks)
        {
            true => Ok(Self {
                labor_minutes,
                input_ticks,
                output_ticks,
            }),
            false => Err(anyhow!("technique exceeds packet bounds")),
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(try_from = "u32", into = "u32")]
pub struct ShopDiscovery(u32);

impl ShopDiscovery {
    pub const COMPLETE: Self = Self(1000);

    pub fn per_mille(self) -> u32 {
        self.0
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
        match per_mille {
            0..=1000 => Ok(Self(per_mille)),
            _ => Err(anyhow!(
                "shop discovery must be between 0 and 1000 per mille"
            )),
        }
    }
}

impl From<ShopDiscovery> for u32 {
    fn from(discovery: ShopDiscovery) -> Self {
        discovery.0
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct BehaviorPolicy {
    pub work_fatigue: u32,
    pub rest_recovery: u32,
    pub wage_increment: u32,
    pub price_response: u32,
    #[serde(default, skip_serializing_if = "ShopDiscovery::is_complete")]
    pub shop_discovery: ShopDiscovery,
}
impl Default for BehaviorPolicy {
    fn default() -> Self {
        Self {
            work_fatigue: 10,
            rest_recovery: 20,
            wage_increment: 1,
            price_response: 1000,
            shop_discovery: ShopDiscovery::COMPLETE,
        }
    }
}
impl BehaviorPolicy {
    pub fn new(policy: Self) -> Result<Self> {
        let scaled = [
            policy.work_fatigue,
            policy.rest_recovery,
            policy.price_response,
        ];
        match scaled.into_iter().all(|value| value <= 1000) && policy.wage_increment <= 10_000 {
            true => Ok(policy),
            false => Err(anyhow!("behavior policy exceeds fixed-point bounds")),
        }
    }
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct HouseholdSeed {
    pub identity: u64,
    pub position: Position,
    pub cash: u64,
    #[serde(deserialize_with = "super::industry::goods_array")]
    pub inventories: [u64; Good::COUNT],
    pub fatigue: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct FirmSeed {
    pub identity: u64,
    pub position: Position,
    pub owner: u64,
    pub good: Good,
    pub cash: u64,
    #[serde(deserialize_with = "super::industry::goods_array")]
    pub inventories: [u64; Good::COUNT],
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
        let position = |p: Position| p.x < config.map_size && p.y < config.map_size;
        let households = population
            .households
            .iter()
            .all(|actor| position(actor.position) && actor.fatigue <= 1000);
        let firms = population.firms.iter().all(|actor| {
            let input = match actor.good.inputs()[0] {
                None => actor.technique.input_ticks == 0,
                Some(_) => actor.technique.input_ticks > 0,
            };
            position(actor.position)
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
                && (config.minimum_price..=config.maximum_price).contains(&actor.price)
                && actor.technique.labor_minutes <= config.work_cap
                && actor.technique.for_good(actor.good).is_ok()
                && input
        });
        let bounds = [
            population.households.len() == config.population_size() as usize,
            population.firms.len() == config.firms as usize,
            identities.len() == population.households.len() + population.firms.len(),
            identities.iter().all(|id| (1..u64::MAX).contains(id)),
            households,
            firms,
        ];
        match bounds.into_iter().all(std::convert::identity) {
            true => Ok(population),
            false => Err(anyhow!(
                "invalid population identities, ownership, positions, or resources"
            )),
        }
    }
    pub fn index_of(&self, identity: u64) -> Option<usize> {
        self.households
            .binary_search_by_key(&identity, |actor| actor.identity)
            .ok()
            .or_else(|| {
                self.firms
                    .binary_search_by_key(&identity, |actor| actor.identity)
                    .ok()
                    .map(|index| self.households.len() + index)
            })
    }
    pub fn identity(&self, index: usize) -> Option<u64> {
        match index < self.households.len() {
            true => self.households.get(index).map(|actor| actor.identity),
            false => self
                .firms
                .get(index - self.households.len())
                .map(|actor| actor.identity),
        }
    }
    pub fn next_identity(&self) -> u64 {
        self.households
            .last()
            .map(|actor| actor.identity)
            .unwrap_or(0)
            .max(self.firms.last().map(|actor| actor.identity).unwrap_or(0))
            + 1
    }
    pub fn actor(&self, index: usize) -> Actor {
        match index < self.households.len() {
            true => {
                let seed = &self.households[index];
                Actor {
                    identity: seed.identity,
                    position: seed.position,
                    kind: 0,
                    owner: index as u32,
                    capacity: 1,
                }
            }
            false => {
                let seed = &self.firms[index - self.households.len()];
                Actor {
                    identity: seed.identity,
                    position: seed.position,
                    kind: seed.good as u32,
                    owner: self
                        .households
                        .binary_search_by_key(&seed.owner, |actor| actor.identity)
                        .expect("validated household owner") as u32,
                    capacity: match (seed.good, seed.capacity) {
                        (Good::Railway, 0) => super::railway::DEFAULT_CREW_CAPACITY,
                        _ => seed.capacity,
                    },
                }
            }
        }
    }
    pub fn initial(&self, scenario: &Scenario) -> Result<State> {
        let mut state = scenario.empty_opening_state(self.next_identity());
        for (source, seed) in self.households.iter().enumerate() {
            let row = scenario.row(source);
            for (field, value) in [
                (Field::Cash, seed.cash),
                (Field::Fatigue, u64::from(seed.fatigue)),
            ]
            .into_iter()
            .chain(
                Good::ALL
                    .map(Field::inventory)
                    .into_iter()
                    .zip(seed.inventories),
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
            Good::ALL
                .map(Field::inventory)
                .into_iter()
                .zip(seed.inventories)
                .for_each(|(field, value)| state.set(field, index, value));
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
            .try_fold(InitialTotals::default(), |total, next| {
                let cash = add(total.cash, next.cash)?;
                let mut goods = total.goods;
                goods
                    .iter_mut()
                    .zip(next.goods)
                    .try_for_each(|(total, next)| {
                        *total = add(*total, next)?;
                        Ok::<_, anyhow::Error>(())
                    })?;
                Ok(InitialTotals { cash, goods })
            })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct InitialTotals {
    pub cash: u64,
    pub goods: [u64; Good::COUNT],
}
