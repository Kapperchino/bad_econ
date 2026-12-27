use super::codes::{Counts, word_codes};
use super::crews::Duties;
use super::{
    ActorKind, Economy, Field, Good, PerGood, Scenario, State,
    enterprise::{EnterpriseModel, EnterpriseState},
    labor::{Dispute, UnionStanding},
};
use crate::arithmetic::add;
use anyhow::Result;
use serde::Serialize;

#[derive(Clone, Copy, Debug, Default, Serialize, PartialEq, Eq)]
pub struct BusinessAccount {
    pub opening_cash: u64,
    pub closing_cash: u64,
    pub revenue: u64,
}
impl BusinessAccount {
    pub(super) fn read(value: impl Fn(Field) -> u64) -> Self {
        Self {
            opening_cash: value(Field::BusinessOpeningCash),
            closing_cash: value(Field::BusinessClosingCash),
            revenue: value(Field::BusinessRevenue),
        }
    }

    fn plus(self, other: Self) -> Result<Self> {
        Ok(Self {
            opening_cash: add(self.opening_cash, other.opening_cash)?,
            closing_cash: add(self.closing_cash, other.closing_cash)?,
            revenue: add(self.revenue, other.revenue)?,
        })
    }

    pub fn profit(self) -> i128 {
        i128::from(self.closing_cash) - i128::from(self.opening_cash)
    }
    pub fn outlays(self) -> i128 {
        i128::from(self.revenue) - self.profit()
    }
}

#[derive(Clone, Debug, Default, Serialize, PartialEq, Eq)]
pub struct EconomyObservation {
    pub workforce: u64,
    pub subsistence: u64,
    pub inactive: u64,
    pub rural_employed: u64,
    pub transport_workers: u64,
    pub medical_officers: u64,
    pub cartage_minutes: u64,
    pub cartage_receipts: u64,
    pub awaiting_pickup: u64,
    pub household_cash: u64,
    pub active_by_good: PerGood<u64>,
    pub business_types: Counts<BusinessType, { BusinessType::ALL.len() }>,
    pub business_states: Counts<EnterpriseState, { EnterpriseState::Closed as usize }>,
    pub firm_cash: PerGood<u64>,
    pub accounts: PerGood<BusinessAccount>,
    pub labor: LaborObservation,
}

#[derive(Clone, Debug, Default, Serialize, PartialEq, Eq)]
pub struct LaborObservation {
    pub union_members: u64,
    pub strikers: u64,
    pub strikebreakers: u64,
    pub blacklisted: u64,
    pub strike_funds: u64,
    pub disputes: Counts<Dispute, { Dispute::ALL.len() }>,
}

impl LaborObservation {
    fn with_household(self, state: &State, index: usize) -> Result<Self> {
        match Duties::of(state, index) {
            Some(duties) => Ok(Self {
                blacklisted: add(self.blacklisted, duties.blacklisted)?,
                strikebreakers: add(self.strikebreakers, duties.crossing)?,
                ..self
            }),
            None => self.with_worker(state, index),
        }
    }

    fn with_worker(self, state: &State, index: usize) -> Result<Self> {
        let standing = state.code::<UnionStanding>(index)?;
        let workers = match standing {
            UnionStanding::Blacklisted => state.get(Field::EligibleWorkers, index).max(1),
            _ => 0,
        };
        let strikebreakers = match state.assigned(Field::Employer, index).row() {
            Some(firm)
                if state.code::<Dispute>(firm)? == Dispute::Strike
                    && state.assigned(Field::Job, index).row() != Some(firm) =>
            {
                state.get(Field::Employed, index)
            }
            _ => 0,
        };
        Ok(Self {
            blacklisted: add(self.blacklisted, workers)?,
            strikebreakers: add(self.strikebreakers, strikebreakers)?,
            ..self
        })
    }

    fn with_firm(mut self, state: &State, index: usize) -> Result<Self> {
        let members = state.get(Field::UnionMembers, index);
        let firms = u64::from(state.actors.at(index).establishments.open);
        let involved = [
            (Dispute::Strike, Field::StruckFirms),
            (Dispute::Agreement, Field::AgreedFirms),
            (Dispute::Defeat, Field::BeatenFirms),
        ]
        .into_iter()
        .fold(0, |involved, (dispute, field)| {
            let disputing = state.get(field, index).min(firms - involved);
            self.disputes[dispute] += disputing;
            involved + disputing
        });
        self.disputes[Dispute::Peace] += firms - involved;
        Ok(Self {
            union_members: add(self.union_members, members)?,
            strikers: add(self.strikers, state.get(Field::StruckMembers, index))?,
            strike_funds: add(self.strike_funds, state.get(Field::StrikeFund, index))?,
            ..self
        })
    }
}

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BusinessType {
    Producer = 0,
    Distributor = 1,
    Store = 2,
    Landlord = 3,
}
}

impl BusinessType {
    fn of(output: Good, model: EnterpriseModel) -> Self {
        match (output, model) {
            (Good::Housing, _) => Self::Landlord,
            (_, EnterpriseModel::Producer) => Self::Producer,
            (_, EnterpriseModel::Distributor) => Self::Distributor,
            (_, EnterpriseModel::Store) => Self::Store,
        }
    }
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
        match Duties::of(state, index) {
            Some(duties) => Ok(Self {
                transport_workers: add(self.transport_workers, duties.railway)?,
                ..self
            }),
            None => self.with_carrier(state, index),
        }
    }

    fn with_carrier(self, state: &State, index: usize) -> Result<Self> {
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
                participants: (state.get(Field::EligibleWorkers, index)
                    + state.get(Field::MedicalOfficers, index))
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
            medical_officers: self.medical_officers + state.get(Field::MedicalOfficers, index),
            inactive: self.inactive + (labor.population - labor.participants),
            labor: self.labor.with_household(state, index)?,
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
        match state.code::<EnterpriseState>(index)? {
            EnterpriseState::Closed => (),
            status => {
                let firms = u64::from(state.actors.at(index).establishments.open);
                self.active_by_good[output] += firms;
                self.business_types[BusinessType::of(output, EnterpriseModel::at(state, index))] +=
                    firms;
                self.business_states[status] += firms;
            }
        }
        self.labor = self.labor.with_firm(state, index)?;
        self.firm_cash[output] = add(self.firm_cash[output], state.get(Field::Cash, index))?;
        self.accounts[output] =
            self.accounts[output].plus(BusinessAccount::read(|field| state.get(field, index)))?;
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
