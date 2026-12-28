use super::codes::WordCode;
use super::{
    Actor, ActorKind, BAND_WORDS, CASH_WORDS, Field, Good, HousingState, LayoutColumn, PURSE_WORDS,
    PerGood, Scenario, State, StateAudit, StateColumn, calendar, demography, diagnostics,
    enterprise, finance, railway, research,
};
use crate::arithmetic::{accumulate, add, mul};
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
        accumulate(&mut self.count, 1)?;
        accumulate(&mut self.total, quote)?;
        accumulate(
            &mut self.squares,
            quote.checked_mul(quote).context("quote square overflow")?,
        )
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
    pub public_funds: u64,
    pub public_revenue: u64,
    pub public_benefits: u64,
    pub public_wages: u64,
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
    pub homeless: u64,
    pub firms: u64,
    pub firm_groups: u64,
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
    pub income_bins: Vec<u64>,
    pub food_by_savings: Vec<u64>,
    pub firms_by_revenue: Vec<u64>,
    pub revenue_by_size: Vec<u64>,
    pub arrivals_due: u64,
    pub regions: Vec<u64>,
}
fn amount_bin(amount: u64, people: u64) -> usize {
    let each = amount / people.max(1);
    (64 - each.leading_zeros() as usize).min(63)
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
            income_bins: vec![0; 64],
            food_by_savings: vec![0; 64],
            firms_by_revenue: vec![0; 64],
            revenue_by_size: vec![0; 64],
            regions: vec![0; 256],
            ..Self::default()
        };
        for (row, actor) in state.actors.iter().enumerate() {
            snapshot.include_actor(scenario, state, row, &actor)?;
        }
        let opened = u64::from(scenario.config().firms);
        snapshot.firm_entries = snapshot.firms.saturating_sub(opened);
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
            let value = |column: StateColumn| state.get(column, i);
            accumulate(
                &mut self.inventories[good],
                value(StateColumn::Inventory(good)),
            )?;
            let transit = freight.include_good(scenario, state, i, actor, good)?;
            accumulate(&mut self.transit[good], transit)?;
            let output = value(StateColumn::HouseholdOutput(good));
            let home = match actor.kind {
                ActorKind::Household => output,
                ActorKind::Firm(_) => 0,
            };
            accumulate(&mut self.household_production[good], home)?;
            accumulate(&mut self.produced[good], output)?;
            accumulate(&mut self.used[good], value(StateColumn::Used(good)))?;
            accumulate(
                &mut self.consumption[good],
                value(StateColumn::Consumption(good)),
            )?;
        }
        match actor.kind {
            ActorKind::Household => self.include_household(scenario, state, i, actor)?,
            ActorKind::Firm(output) => self.include_firm(scenario, state, i, output)?,
        }
        freight.audit(state, i, actor)
    }

    fn include_balances(&mut self, state: &State, i: usize) -> Result<()> {
        let value = |field: Field| state.get(field, i);
        accumulate(&mut self.rent_collected, value(Field::RentTreasury))?;
        accumulate(&mut self.rent_arrears, value(Field::RentArrears))?;
        accumulate(&mut self.payroll_reserves, value(Field::PayrollReserve))?;
        accumulate(&mut self.income_tax, value(Field::TaxTreasury))?;
        accumulate(&mut self.employee_charges, value(Field::ChargeTreasury))?;
        accumulate(&mut self.public_funds, value(Field::PublicFunds))?;
        accumulate(&mut self.public_revenue, value(Field::PublicRevenue))?;
        accumulate(&mut self.public_benefits, value(Field::PoorRelief))?;
        accumulate(&mut self.public_wages, value(Field::PublicWages))?;
        [
            Field::Cash,
            Field::Escrow,
            Field::RentPending,
            Field::DeliveryEscrow,
            Field::ForeignCredit,
            Field::StrikeFund,
            Field::PayrollReserve,
            Field::TaxTreasury,
            Field::ChargeTreasury,
            Field::PublicFunds,
        ]
        .into_iter()
        .try_for_each(|field| accumulate(&mut self.cash, value(field)))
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
        accumulate(&mut self.shortages, state.get(Field::Shortage, i))?;
        accumulate(&mut self.consumed, state.get(Field::Consumed, i))?;
        let members = match scenario.config().people {
            Some(_) => state.get(Field::LivingMembers, i),
            None => 1,
        };
        self.homeless += homeless(state, i, members)?;
        let cash = state.get(Field::Cash, i);
        let meals = state
            .get(Field::FoodNeed, i)
            .saturating_sub(state.get(Field::Shortage, i));
        self.arrivals_due += members * u64::from(state.get(Field::MoveDue, i) == state.day + 1);
        let mut count = |members: u64, amount: u64, income: u64, eaten: u64| {
            let savings = amount_bin(amount, members);
            self.wealth_bins[savings] += members;
            self.income_bins[amount_bin(income, members)] += members;
            self.food_by_savings[savings] += eaten * u64::from(members > 0);
        };
        let saved = state
            .purses
            .get(i * PURSE_WORDS..i * PURSE_WORDS + PURSE_WORDS);
        match saved {
            None => count(members, cash, state.get(Field::IncomeForecast, i), meals),
            Some(words) => {
                let layers = || words[1..CASH_WORDS].chunks_exact(4);
                let served =
                    |rank: usize| u64::from(words[CASH_WORDS + (rank + 1) * BAND_WORDS - 1]);
                let earnings = |rank: usize| {
                    let at = CASH_WORDS + rank * BAND_WORDS + 4;
                    u64::from(words[at]) | u64::from(words[at + 1]) << 32
                };
                let amount = |layer: &[u32]| u64::from(layer[1]) | u64::from(layer[2]) << 32;
                let broke = u64::from(words[0]);
                let people = broke + layers().map(|l| u64::from(l[0])).sum::<u64>();
                let held = layers().map(amount).sum::<u64>();
                match (people, held) {
                    totals if totals == (members, cash) => {
                        count(broke, 0, earnings(0), served(0));
                        layers().enumerate().for_each(|(rank, l)| {
                            count(
                                u64::from(l[0]),
                                amount(l),
                                earnings(rank + 1),
                                served(rank + 1),
                            )
                        });
                    }
                    _ => count(members, cash, state.get(Field::IncomeForecast, i), meals),
                }
            }
        }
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
        let establishments = state.actors.at(i).establishments;
        let founded = u64::from(establishments.founded());
        let (open, closed): (u64, u64) = match status {
            enterprise::EnterpriseState::Closed => (0, founded),
            _ => (establishments.open.into(), establishments.closed.into()),
        };
        self.firms += founded;
        self.firm_groups += 1;
        if status != enterprise::EnterpriseState::Closed {
            let firms = open.max(1);
            let revenue = state.get(Field::BusinessRevenue, i);
            let size = amount_bin(revenue, firms);
            self.firms_by_revenue[size] += firms;
            accumulate(&mut self.revenue_by_size[size], revenue)?;
        }
        self.firm_closures += closed;
        self.distributors += match enterprise::EnterpriseModel::at(state, i) {
            enterprise::EnterpriseModel::Distributor => open,
            _ => 0,
        };
        if matches!(
            status,
            enterprise::EnterpriseState::Operating | enterprise::EnterpriseState::Dormant
        ) {
            self.include_quotes(scenario, state, i, output)?;
        }
        accumulate(&mut self.produced[output], state.get(Field::Produced, i))?;
        accumulate(&mut self.inventories[output], state.get(Field::Pipeline, i))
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
        let dealer = enterprise::EnterpriseModel::at(state, i).is_merchant();
        for good in Good::ALL {
            let stock = state.get(Field::inventory(good), i);
            let price = match good {
                primary if primary == output => (stock > 0
                    || matches!(primary, Good::Housing | Good::Railway))
                .then(|| state.get(Field::Price, i)),
                _ if dealer && stock > 0 => {
                    let quote = state.get(
                        scenario.layout().column(LayoutColumn::Retail {
                            account: super::RetailAccount::Quote,
                            good,
                        }),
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
        let observed = |minimum| match minimum {
            u64::MAX => 0,
            value => value,
        };
        Self {
            minimum_wage: observed(self.minimum_wage),
            minimum_price: observed(self.minimum_price),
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
        let spending = u128::from(self.public_benefits) + u128::from(self.public_wages);
        (u128::from(self.public_revenue) == spending + u128::from(self.public_funds))
            .then_some(())
            .context("public accounts do not balance")?;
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
        let layout = scenario.layout();
        let deliveries = (0..layout.ring()).try_fold(0, |total, slot| {
            let in_transit = state.get(layout.column(LayoutColumn::Shipment { good, slot }), i);
            let awaiting_carriage =
                state.get(layout.column(LayoutColumn::Cartage { good, days: slot }), i);
            let rate = railway::Carting::of(scenario.config().shifts).fare(
                scenario.config().wage,
                good,
                slot as u32,
            );
            accumulate(&mut self.shipped, in_transit)?;
            accumulate(&mut self.payable, mul(awaiting_carriage, rate)?)?;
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

fn homeless(state: &State, household: usize, people: u64) -> Result<u64> {
    let housed = state.get(Field::HousingAvailable, household).min(people);
    Ok(
        match (
            state.get(Field::LivingMembers, household),
            state.code::<HousingState>(household)?,
            housed,
        ) {
            (0, _, _) | (_, HousingState::Housed, 0) => 0,
            _ => people - housed,
        },
    )
}
