use super::codes::WordCode;
use super::{
    Actor, ActorKind, Field, Good, HousingState, PerGood, Scenario, State, StateAudit, StateColumn,
    calendar, demography, diagnostics, enterprise, finance, railway, research,
};
use crate::arithmetic::add;
use anyhow::{Context, Result};
use serde::Serialize;

#[derive(Clone, Copy, Debug, Default, Serialize, PartialEq, Eq)]
pub struct QuoteDistribution {
    pub count: u64,
    pub minimum: u64,
    pub maximum: u64,
    pub total: u64,
    pub squares: u64,
}
impl QuoteDistribution {
    pub fn include(&mut self, quote: u64) -> Result<()> {
        self.minimum = match self.count {
            0 => quote,
            _ => self.minimum.min(quote),
        };
        self.maximum = self.maximum.max(quote);
        self.count = add(self.count, 1)?;
        self.total = add(self.total, quote)?;
        self.squares = add(
            self.squares,
            quote.checked_mul(quote).context("quote square overflow")?,
        )?;
        Ok(())
    }
    pub fn mean(&self) -> f64 {
        self.total as f64 / self.count.max(1) as f64
    }
}
#[derive(Clone, Copy, Debug, Default, Serialize, PartialEq, Eq)]
pub struct MarketObservation {
    pub wages: QuoteDistribution,
    pub prices: QuoteDistribution,
}

#[derive(Clone, Debug, Default, Serialize, PartialEq, Eq)]
pub struct ObservationSnapshot {
    pub economy: diagnostics::EconomyObservation,
    pub day: u64,
    pub weather: calendar::Weather,
    pub cash: u64,
    pub payroll_reserves: u64,
    pub income_tax: u64,
    pub employee_charges: u64,
    pub rent_collected: u64,
    pub rent_arrears: u64,
    pub financial_cash: u64,
    pub loan_principal: u64,
    pub loan_interest: u64,
    pub active_loans: u64,
    pub overdue_loans: u64,
    pub research: research::ResearchSummary,
    pub employed: u64,
    pub households: u64,
    pub homeless_households: u64,
    pub firms: u64,
    pub firm_entries: u64,
    pub firm_closures: u64,
    pub distributors: u64,
    pub household_production: PerGood<u64>,
    pub shortages: u64,
    pub population: demography::PopulationObservation,
    pub inventories: PerGood<u64>,
    pub transit: PerGood<u64>,
    pub produced: PerGood<u64>,
    pub used: PerGood<u64>,
    pub consumed: u64,
    pub consumption: PerGood<u64>,
    pub minimum_wage: u64,
    pub maximum_wage: u64,
    pub minimum_price: u64,
    pub maximum_price: u64,
    pub markets: PerGood<MarketObservation>,
    pub wealth_bins: Vec<u64>,
    pub regions: Vec<u64>,
}
impl ObservationSnapshot {
    pub fn from_state(scenario: &Scenario, state: &State) -> Result<Self> {
        let state = StateAudit::new(scenario, state)?.state;
        let mut snapshot = Self {
            day: state.day,
            weather: scenario.weather(state.day),
            economy: diagnostics::EconomyObservation::from_state(scenario, state)?,
            research: state
                .research
                .as_ref()
                .map(|research| research.summary.clone())
                .unwrap_or_default(),
            population: demography::PopulationObservation::for_scenario(state, scenario),
            minimum_wage: u64::MAX,
            minimum_price: u64::MAX,
            wealth_bins: vec![0; 64],
            regions: vec![0; 256],
            ..Self::default()
        };
        for (row, actor) in state.actors.iter().enumerate() {
            snapshot.include_actor(scenario, state, row, &actor)?;
        }
        let snapshot = snapshot
            .with_observed_extremes()
            .with_finance(scenario, state)?;
        snapshot.audit(state.initial_cash, state.initial_goods)?;
        Ok(snapshot)
    }

    fn include_actor(
        &mut self,
        scenario: &Scenario,
        state: &State,
        i: usize,
        actor: &Actor,
    ) -> Result<()> {
        self.include_balances(state, i)?;
        let mut freight = FreightTally::default();
        for good in Good::ALL {
            self.inventories[good] = add(
                self.inventories[good],
                state.get(StateColumn::Inventory(good), i),
            )?;
            let transit = freight.include_good(scenario, state, i, actor, good)?;
            self.transit[good] = add(self.transit[good], transit)?;
            let output = state.get(StateColumn::HouseholdOutput(good), i);
            self.household_production[good] = add(self.household_production[good], output)?;
            self.produced[good] = add(self.produced[good], output)?;
            self.used[good] = add(self.used[good], state.get(StateColumn::Used(good), i))?;
            self.consumption[good] = add(
                self.consumption[good],
                state.get(StateColumn::Consumption(good), i),
            )?;
        }
        match actor.kind {
            ActorKind::Household => self.include_household(scenario, state, i, actor)?,
            ActorKind::Firm(output) => self.include_firm(scenario, state, i, output)?,
        }
        freight.audit(state, i, actor)
    }

    fn include_balances(&mut self, state: &State, i: usize) -> Result<()> {
        self.cash = add(
            self.cash,
            add(state.get(Field::Cash, i), state.get(Field::Escrow, i))?,
        )?;
        let rent = state.get(Field::RentTreasury, i);
        self.rent_collected = add(self.rent_collected, rent)?;
        self.rent_arrears = add(self.rent_arrears, state.get(Field::RentArrears, i))?;
        self.cash = add(self.cash, state.get(Field::RentPending, i))?;
        self.cash = add(self.cash, state.get(Field::DeliveryEscrow, i))?;
        let reserve = state.get(Field::PayrollReserve, i);
        let tax = state.get(Field::TaxTreasury, i);
        let charge = state.get(Field::ChargeTreasury, i);
        self.payroll_reserves = add(self.payroll_reserves, reserve)?;
        self.income_tax = add(self.income_tax, tax)?;
        self.employee_charges = add(self.employee_charges, charge)?;
        self.cash = add(self.cash, add(reserve, add(tax, charge)?)?)?;
        Ok(())
    }

    fn include_household(
        &mut self,
        scenario: &Scenario,
        state: &State,
        i: usize,
        actor: &Actor,
    ) -> Result<()> {
        self.households += 1;
        self.employed += state.get(Field::Employed, i);
        self.homeless_households += u64::from(
            state.get(Field::LivingMembers, i) > 0
                && state.get(Field::HousingStatus, i) == HousingState::Homeless as u64,
        );
        self.shortages = add(self.shortages, state.get(Field::Shortage, i))?;
        self.consumed = add(self.consumed, state.get(Field::Consumed, i))?;
        let members = match scenario.config().people {
            Some(_) => state.get(Field::LivingMembers, i),
            None => 1,
        };
        let personal_cash = state.get(Field::Cash, i) / members.max(1);
        self.wealth_bins[(64 - personal_cash.leading_zeros() as usize).min(63)] += members;
        let x = actor.position.x * 16 / scenario.config().map_size;
        let y = actor.position.y * 16 / scenario.config().map_size;
        self.regions[(y * 16 + x) as usize] += state.get(Field::Shortage, i);
        Ok(())
    }

    fn include_firm(
        &mut self,
        scenario: &Scenario,
        state: &State,
        i: usize,
        output: Good,
    ) -> Result<()> {
        let status = state.code::<enterprise::EnterpriseState>(i)?;
        self.firms += 1;
        self.firm_entries += u64::from(i >= scenario.actors());
        self.firm_closures += u64::from(status == enterprise::EnterpriseState::Closed);
        self.distributors += u64::from(
            state.get(Field::EnterpriseModel, i) == enterprise::EnterpriseModel::Distributor as u64
                && status != enterprise::EnterpriseState::Closed,
        );
        if matches!(
            status,
            enterprise::EnterpriseState::Operating | enterprise::EnterpriseState::Dormant
        ) {
            self.include_quotes(scenario, state, i, output)?;
        }
        self.produced[output] = add(self.produced[output], state.get(Field::Produced, i))?;
        self.inventories[output] = add(self.inventories[output], state.get(Field::Pipeline, i))?;
        Ok(())
    }

    fn include_quotes(
        &mut self,
        scenario: &Scenario,
        state: &State,
        i: usize,
        output: Good,
    ) -> Result<()> {
        let wage = state.get(Field::Wage, i);
        self.markets[output].wages.include(wage)?;
        self.minimum_wage = self.minimum_wage.min(wage);
        self.maximum_wage = self.maximum_wage.max(wage);
        let dealer =
            state.get(Field::EnterpriseModel, i) != enterprise::EnterpriseModel::Producer as u64;
        for good in Good::ALL {
            let stock = state.get(Field::inventory(good), i);
            let price = match good {
                primary if primary == output => (stock > 0
                    || matches!(primary, Good::Housing | Good::Railway))
                .then(|| state.get(Field::Price, i)),
                _ if dealer && stock > 0 => {
                    let quote = state.get(
                        StateColumn::Retail {
                            account: super::RetailAccount::Quote,
                            good,
                            fields: scenario.fields(),
                        },
                        i,
                    );
                    (quote > 0).then_some(quote)
                }
                _ => None,
            };
            if let Some(price) = price {
                self.markets[good].prices.include(price)?;
                self.minimum_price = self.minimum_price.min(price);
                self.maximum_price = self.maximum_price.max(price);
            }
        }
        Ok(())
    }

    fn with_observed_extremes(self) -> Self {
        Self {
            minimum_wage: match self.minimum_wage {
                u64::MAX => 0,
                value => value,
            },
            minimum_price: match self.minimum_price {
                u64::MAX => 0,
                value => value,
            },
            ..self
        }
    }

    fn with_finance(self, scenario: &Scenario, state: &State) -> Result<Self> {
        match &scenario.config().finance {
            Some(finance) => {
                let view = finance::FinanceStateView::new(
                    finance,
                    finance.layout(state.actors.len() * scenario.fields())?,
                    &state.values,
                    state.day,
                )?;
                Ok(Self {
                    financial_cash: view.cash,
                    loan_principal: view.principal,
                    loan_interest: view.interest_due,
                    active_loans: view.active_loans,
                    overdue_loans: view.overdue_loans,
                    cash: add(self.cash, view.cash)?,
                    ..self
                })
            }
            None => Ok(self),
        }
    }
    pub fn audit(&self, initial_cash: u64, initial_goods: PerGood<u64>) -> Result<()> {
        (self.cash == initial_cash)
            .then_some(())
            .context("cash conservation failed")?;
        Good::ALL.into_iter().try_for_each(|good| {
            let sources = u128::from(initial_goods[good]) + u128::from(self.produced[good]);
            let uses = u128::from(self.inventories[good])
                + u128::from(self.transit[good])
                + u128::from(self.used[good])
                + u128::from(self.research.consumed[good])
                + u128::from(self.consumption[good]);
            (sources == uses).then_some(()).with_context(|| {
                format!(
                    "goods conservation failed for good {}: {sources} != {uses}",
                    good.word()
                )
            })
        })
    }
}

#[derive(Default)]
struct FreightTally {
    shipped: u64,
    payable: u64,
}

impl FreightTally {
    fn include_good(
        &mut self,
        scenario: &Scenario,
        state: &State,
        i: usize,
        actor: &Actor,
        good: Good,
    ) -> Result<u64> {
        let ring = scenario.ring();
        let deliveries = (0..ring).try_fold(0, |total, slot| {
            let in_transit = state.get(StateColumn::Shipment { good, slot, ring }, i);
            let awaiting_carriage = state.get(
                StateColumn::Cartage {
                    good,
                    days: slot,
                    ring,
                },
                i,
            );
            let rate = slot as u64
                * u64::from(railway::CART_BILLABLE_MINUTES_PER_UNIT_DAY * scenario.config().wage);
            self.shipped = add(self.shipped, in_transit)?;
            self.payable = add(
                self.payable,
                crate::arithmetic::mul(awaiting_carriage, rate)?,
            )?;
            add(total, add(in_transit, awaiting_carriage)?)
        })?;
        let transit = state.get(StateColumn::Transit(good), i);
        (deliveries == transit).then_some(transit).with_context(|| {
            format!(
                "shipment ownership mismatch for actor {} and {:?}",
                actor.identity, good
            )
        })
    }

    fn audit(self, state: &State, i: usize, actor: &Actor) -> Result<()> {
        (add(self.shipped, state.get(Field::RoadFreight, i))? == state.get(Field::Transit, i)
            && self.payable
                == add(
                    state.get(Field::CartagePayable, i),
                    state.get(Field::DeliveryEscrow, i),
                )?)
        .then_some(())
        .with_context(|| format!("transit ownership audit failed for {}", actor.identity))
    }
}
