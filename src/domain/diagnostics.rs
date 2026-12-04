use super::codes::WordCode;
use super::{
    ActorKind, Economy, Field, Good, Scenario, State,
    enterprise::{EnterpriseModel, EnterpriseState},
};
use crate::arithmetic::add;
use anyhow::Result;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct BusinessAccount {
    pub opening_cash: u64,
    pub closing_cash: u64,
    pub revenue: u64,
}
impl BusinessAccount {
    fn including(self, state: &State, index: usize) -> Result<Self> {
        Ok(Self {
            opening_cash: add(
                self.opening_cash,
                state.get(Field::BusinessOpeningCash, index),
            )?,
            closing_cash: add(
                self.closing_cash,
                state.get(Field::BusinessClosingCash, index),
            )?,
            revenue: add(self.revenue, state.get(Field::BusinessRevenue, index))?,
        })
    }

    pub fn profit(self) -> i128 {
        i128::from(self.closing_cash) - i128::from(self.opening_cash)
    }
    pub fn outlays(self) -> i128 {
        i128::from(self.revenue) - self.profit()
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct EconomyObservation {
    pub workforce: u64,
    pub subsistence: u64,
    pub inactive: u64,
    #[serde(default)]
    pub rural_employed: u64,
    #[serde(default)]
    pub transport_workers: u64,
    #[serde(default)]
    pub cartage_minutes: u64,
    #[serde(default)]
    pub cartage_receipts: u64,
    #[serde(default)]
    pub awaiting_pickup: u64,
    pub household_cash: u64,
    pub active_by_good: [u64; Good::COUNT],
    #[serde(deserialize_with = "read_business_types")]
    pub business_types: [u64; 4],
    pub business_states: [u64; 4],
    pub firm_cash: [u64; Good::COUNT],
    pub accounts: [BusinessAccount; Good::COUNT],
}

fn read_business_types<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<[u64; 4], D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Counts {
        Current([u64; 4]),
        Legacy([u64; 3]),
    }

    Ok(match Counts::deserialize(deserializer)? {
        Counts::Current(counts) => counts,
        Counts::Legacy([producers, distributors, landlords]) => {
            [producers, distributors, 0, landlords]
        }
    })
}

impl EconomyObservation {
    pub fn from_state(scenario: &Scenario, state: &State) -> Result<Self> {
        state
            .actors
            .iter()
            .enumerate()
            .try_fold(Self::default(), |observation, (index, actor)| {
                observation.with_actor(scenario, state, index, actor.kind)
            })
    }

    pub fn wage_employed(&self, employed: u64) -> u64 {
        employed.saturating_sub(self.rural_employed)
    }

    fn with_actor(
        self,
        scenario: &Scenario,
        state: &State,
        index: usize,
        kind: ActorKind,
    ) -> Result<Self> {
        let carried = self
            .with_cartage(state, index)?
            .with_transport_work(state, index)?;
        match kind {
            ActorKind::Household => carried.with_household(scenario, state, index),
            ActorKind::Firm(output) => carried.with_firm(state, index, output),
        }
    }

    fn with_cartage(self, state: &State, index: usize) -> Result<Self> {
        Ok(Self {
            cartage_minutes: add(
                self.cartage_minutes,
                state.get(Field::CartageMinutes, index),
            )?,
            cartage_receipts: add(
                self.cartage_receipts,
                state.get(Field::CartageIncome, index),
            )?,
            awaiting_pickup: add(self.awaiting_pickup, state.get(Field::RoadFreight, index))?,
            ..self
        })
    }

    fn with_transport_work(self, state: &State, index: usize) -> Result<Self> {
        let employer = state
            .assigned(Field::Employer, index)
            .row()
            .and_then(|row| state.actors.get(row))
            .map(|firm| firm.kind);
        match employer {
            Some(ActorKind::Firm(Good::Railway)) => Ok(Self {
                transport_workers: add(self.transport_workers, state.get(Field::Employed, index))?,
                ..self
            }),
            _ => Ok(self),
        }
    }

    fn with_household(self, scenario: &Scenario, state: &State, index: usize) -> Result<Self> {
        let household_cash = add(self.household_cash, state.get(Field::Cash, index))?;
        let working = state.get(Field::Worker, index) != u64::from(u32::MAX)
            && state.get(Field::LivingMembers, index) > 0;
        let livelihood = Livelihood::of(scenario, state, index);
        let labor = match scenario.config().people {
            Some(_) => HouseholdLabor {
                population: state.get(Field::LivingMembers, index),
                participants: state
                    .get(Field::EligibleWorkers, index)
                    .min(state.get(Field::LivingMembers, index)),
            },
            None => HouseholdLabor {
                population: 1,
                participants: u64::from(working),
            },
        };
        let counted = Self {
            household_cash,
            rural_employed: self.rural_employed + livelihood.employed(state, index),
            inactive: self.inactive + (labor.population - labor.participants),
            ..self
        };
        Ok(match working.then_some(livelihood) {
            Some(Livelihood::Wages) => Self {
                workforce: counted.workforce + labor.participants,
                ..counted
            },
            Some(Livelihood::Subsistence) => Self {
                subsistence: counted.subsistence + labor.participants,
                ..counted
            },
            None => counted,
        })
    }

    fn with_firm(mut self, state: &State, index: usize, output: Good) -> Result<Self> {
        let good = output.index();
        let status = state.get(Field::EnterpriseStatus, index);
        let business = match (output, EnterpriseModel::at(state, index)) {
            (Good::Housing, _) => 3,
            (_, model) => model.word() as usize,
        };
        if status < EnterpriseState::Closed as u64 {
            self.active_by_good[good] += 1;
            self.business_types[business] += 1;
            self.business_states[status as usize] += 1;
        }
        self.firm_cash[good] = add(self.firm_cash[good], state.get(Field::Cash, index))?;
        self.accounts[good] = self.accounts[good].including(state, index)?;
        Ok(self)
    }
}

#[derive(Clone, Copy)]
enum Livelihood {
    Wages,
    Subsistence,
}

impl Livelihood {
    fn of(scenario: &Scenario, state: &State, index: usize) -> Self {
        match scenario.config().economy {
            Economy::Industrial if state.get(Field::LandPlots, index) > 0 => Self::Subsistence,
            _ => Self::Wages,
        }
    }

    fn employed(self, state: &State, index: usize) -> u64 {
        match self {
            Self::Wages => 0,
            Self::Subsistence => state.get(Field::Employed, index),
        }
    }
}

struct HouseholdLabor {
    population: u64,
    participants: u64,
}
