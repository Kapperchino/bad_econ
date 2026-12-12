use super::Scenario;
use crate::{
    ActorKind, AssignedRow, Economy, Field, Good, HiringTerm, LayoutColumn, NextIdentity,
    RetailAccount, Row, State, StoreNetwork, Technique, arithmetic::add, codes::WordCode, company,
    employment, enterprise, food, industry, landlords, supply,
};
use anyhow::{Context, Result};

pub(super) struct Opening<'a> {
    scenario: &'a Scenario,
}

impl<'a> Opening<'a> {
    pub(super) fn new(scenario: &'a Scenario) -> Self {
        Self { scenario }
    }

    pub(super) fn state(&self) -> Result<State> {
        let state = match &self.scenario.basis.config.population {
            Some(population) => population.initial(self.scenario),
            None => self.generated(),
        }?;
        OpeningStep::ALL
            .into_iter()
            .try_fold(state, |state, step| self.open(step, state))
    }

    fn generated(&self) -> Result<State> {
        let actors = self.scenario.actors();
        let config = &self.scenario.basis.config;
        let food_reserve = supply::StartingReserves::new(config);
        let settlement = employment::InitialSettlement::new(config);
        let mut state = self.scenario.empty_opening_state(
            self.scenario
                .next_identity()
                .context("actor identity capacity exhausted")?,
        );
        (0..actors).try_for_each(|actor| -> Result<()> {
            let entry = state.actors.at(actor);
            let kind = entry.kind;
            let merchant = self.scenario.merchant(entry.identity);
            let cash = match kind {
                ActorKind::Household => match &self.scenario.cohorts {
                    Some(layout) => layout.rows[actor].cash,
                    None => self
                        .scenario
                        .basis
                        .initial_employment
                        .cash(config, self.scenario.source(Row(actor)))?,
                },
                ActorKind::Firm(_) => self
                    .scenario
                    .basis
                    .production
                    .working_cash(config, merchant)?,
            };
            state.set(Field::Cash, actor, cash);
            let farmers = match (kind, &self.scenario.cohorts) {
                (ActorKind::Household, Some(layout)) => Some(layout.rows[actor].farmers),
                (ActorKind::Household, None) => Some(u32::from(
                    settlement
                        .worker(self.scenario.source(Row(actor)))
                        .is_none(),
                )),
                _ => None,
            };
            if let Some(farm) =
                farmers.and_then(|farmers| supply::StartingFarm::new(config, farmers))
            {
                state.set(Field::LandPlots, actor, farm.plots);
                for stock in farm.inventory {
                    stock.seed(&mut state, actor)?;
                }
            }
            state.set_code(actor, enterprise::EnterpriseState::Operating);
            state.set(Field::Wage, actor, u64::from(config.wage));
            match kind {
                ActorKind::Household => {
                    state.set(Field::Price, actor, config.prices[2].into());
                    for stock in food_reserve.household(u64::from(entry.capacity)) {
                        stock.seed(&mut state, actor)?;
                    }
                }
                ActorKind::Firm(output) => {
                    for stock in self.scenario.basis.production.inventory(
                        config,
                        &food_reserve,
                        output,
                        merchant,
                    ) {
                        stock.seed(&mut state, actor)?;
                    }
                    state.set(
                        Field::Price,
                        actor,
                        u64::from(match merchant {
                            Some(store) => {
                                self.scenario.basis.starting_prices.retail(store, config)
                            }
                            None => self.scenario.initial_price(output),
                        }),
                    );
                    state.set(
                        Field::Demand,
                        actor,
                        match config.economy {
                            Economy::Agrarian => {
                                u64::from(entry.capacity) * u64::from(config.packet_output)
                            }
                            Economy::Industrial => {
                                self.scenario.basis.production.daily(output, merchant)
                            }
                        },
                    );
                }
            }
            state.initial_cash = add(state.initial_cash, cash)?;
            Ok(())
        })?;
        Ok(state)
    }

    fn open(&self, step: OpeningStep, state: State) -> Result<State> {
        match step {
            OpeningStep::Finance => self.open_finance(state),
            OpeningStep::ProductionRecipes => self.open_production_recipes(state),
            OpeningStep::Ownership => self.open_ownership(state),
            OpeningStep::Companies => self.open_companies(state),
            OpeningStep::RailwayCompanies => self.audit_railway_companies(state),
            OpeningStep::Enterprises => self.open_enterprises(state),
            OpeningStep::Merchants => self.open_merchants(state),
            OpeningStep::InputCosts => self.open_input_costs(state),
            OpeningStep::LandAccess => self.open_land_access(state),
            OpeningStep::Demography => self.open_demography(state),
            OpeningStep::Workplaces => self.open_workplaces(state),
            OpeningStep::WorkingConditions => self.open_working_conditions(state),
            OpeningStep::Identities => self.open_identities(state),
            OpeningStep::Property => self.open_property(state),
            OpeningStep::Landlords => self.open_landlords(state),
            OpeningStep::FarmLand => self.open_farm_land(state),
            OpeningStep::ConstructionStock => self.open_construction_stock(state),
        }
    }

    fn open_finance(&self, mut state: State) -> Result<State> {
        if let Some(finance) = &self.scenario.basis.config.finance {
            state.values.extend(finance.initial_values());
            state.initial_cash = add(state.initial_cash, finance.initial_cash()?)?;
        }
        Ok(state)
    }

    fn open_production_recipes(&self, mut state: State) -> Result<State> {
        for actor in self.scenario.population_rows()..self.scenario.actors() {
            state.set_recipe(actor, self.scenario.production_recipe(actor, None)?);
        }
        Ok(state)
    }

    fn open_ownership(&self, mut state: State) -> Result<State> {
        state.ownership = state
            .actors
            .firm_actors()
            .map(|actor| enterprise::Ownership {
                firm: actor.identity,
                shares: vec![enterprise::OwnershipShare {
                    household: state.actors.at(actor.owner.0).identity,
                    units: 1_000_000,
                }],
            })
            .collect();
        for ownership in &self.scenario.basis.config.ownership {
            let index = state
                .ownership
                .iter()
                .position(|entry| entry.firm == ownership.firm)
                .context("unknown ownership firm")?;
            for share in &ownership.shares {
                self.scenario
                    .row_of(share.household)
                    .is_some_and(|Row(index)| state.actors.kind(index).is_household())
                    .then_some(())
                    .context("ownership references a missing household")?;
            }
            state.ownership[index] = ownership.clone();
        }
        Ok(state)
    }

    fn open_companies(&self, mut state: State) -> Result<State> {
        state.companies = self.scenario.basis.config.companies.clone();
        for company in &self.scenario.basis.config.companies {
            company.initialize(&mut state)?;
        }
        company::CompanyRegistry::new(&state)?;
        Ok(state)
    }

    fn audit_railway_companies(&self, state: State) -> Result<State> {
        self.scenario.basis.config.railway.audit(&state)?;
        Ok(state)
    }

    fn open_enterprises(&self, mut state: State) -> Result<State> {
        for actor in self.scenario.population_rows()..self.scenario.actors() {
            state.set_code(actor, enterprise::EnterpriseState::Operating);
            let Row(owner) = state.actors.at(actor).owner;
            state.set(
                Field::InvestmentFirm,
                owner,
                AssignedRow::from(Some(actor)).word(),
            );
        }
        Ok(state)
    }

    fn open_merchants(&self, mut state: State) -> Result<State> {
        for (model, merchant) in self
            .scenario
            .basis
            .config
            .distributors
            .iter()
            .map(|site| (enterprise::EnterpriseModel::Distributor, site))
            .chain(
                self.scenario
                    .basis
                    .config
                    .stores
                    .iter()
                    .map(|site| (enterprise::EnterpriseModel::Store, site)),
            )
        {
            let Row(firm) = self
                .scenario
                .row_of(merchant.firm)
                .context("unknown merchant identity")?;
            (state.actors.kind(firm) == ActorKind::Firm(merchant.good))
                .then_some(())
                .context("merchant inventory good must match its firm")?;
            state.set_code(firm, model);
            state.set(Field::StockCoverage, firm, merchant.reserve_days.into());
            state.set(Field::RetailMargin, firm, merchant.margin_per_mille.into());
            state.set(
                Field::ReplacementCost,
                firm,
                self.scenario.initial_price(merchant.good).into(),
            );
            state.set(
                Field::Demand,
                firm,
                match &self.scenario.basis.config.population {
                    None => self
                        .scenario
                        .basis
                        .production
                        .daily(merchant.good, Some(merchant)),
                    Some(_) => {
                        u64::from(state.actors.at(firm).capacity)
                            * u64::from(merchant.units_per_shift)
                    }
                },
            );
            if self.scenario.basis.config.population.is_none()
                && self.scenario.basis.config.store_network() == StoreNetwork::Separate
            {
                let demand = self
                    .scenario
                    .basis
                    .production
                    .shelf_demand(&self.scenario.basis.config, merchant);
                let layout = self.scenario.layout();
                for (good, &daily) in demand.iter() {
                    let shelf = layout.column(LayoutColumn::Retail {
                        account: RetailAccount::Demand,
                        good,
                    });
                    state.set(shelf, firm, daily);
                    let position = layout.column(LayoutColumn::Retail {
                        account: RetailAccount::Position,
                        good,
                    });
                    state.set(
                        position,
                        firm,
                        match daily > 0 && good != merchant.good {
                            true => crate::position::PositionState::Trading.opening_word(),
                            false => crate::position::PositionState::Absent.opening_word(),
                        },
                    );
                    if model == enterprise::EnterpriseModel::Store {
                        let cost = u64::from(self.scenario.basis.starting_prices.wholesale(good));
                        let account = layout.column(LayoutColumn::Retail {
                            account: RetailAccount::Cost,
                            good,
                        });
                        state.set(account, firm, cost);
                        if good == merchant.good {
                            state.set(Field::ReplacementCost, firm, cost);
                        }
                    }
                }
            }
            state.set_recipe(
                firm,
                industry::Recipe {
                    technique: Technique::new(
                        merchant.handling_minutes,
                        0,
                        merchant.units_per_shift,
                    )?,
                    inputs: [None, None],
                },
            );
        }
        Ok(state)
    }

    fn open_input_costs(&self, mut state: State) -> Result<State> {
        for actor in self.scenario.population_rows()..self.scenario.actors() {
            state.retain_basic_recipe(actor);
            for (field, input) in [
                (Field::FirstInputCost, Field::FirstInput),
                (Field::SecondInputCost, Field::SecondInput),
            ] {
                if let Some(good) = Good::optional(state.get(input, actor))? {
                    let price = self.scenario.initial_price(good);
                    state.set(field, actor, price.into());
                }
            }
        }
        Ok(state)
    }

    fn open_land_access(&self, mut state: State) -> Result<State> {
        if let Some(land) = &self.scenario.basis.config.land_access {
            for index in 0..state.actors.len() {
                state.set(Field::LandPlots, index, 0);
            }
            for grant in &land.allocations {
                let Row(index) = self
                    .scenario
                    .member_row(grant.household)
                    .filter(|&Row(index)| state.actors.kind(index).is_household())
                    .context("land grant references a missing household")?;
                state.set(
                    Field::LandPlots,
                    index,
                    add(state.get(Field::LandPlots, index), grant.plots.into())?,
                );
            }
        }
        Ok(state)
    }

    fn open_demography(&self, mut state: State) -> Result<State> {
        match &self.scenario.cohorts {
            Some(layout) => layout.initialize(self.scenario, &mut state)?,
            None => {
                state.people = self.scenario.basis.config.demography.initial(&state)?;
                state.initial_population = state.people.len() as u64;
            }
        }
        Ok(state)
    }

    fn open_workplaces(&self, mut state: State) -> Result<State> {
        for actor in 0..state.actors.len() {
            state.set(Field::EquipmentCondition, actor, 1000);
            if let Some(Row(firm)) = self
                .scenario
                .basis
                .initial_employment
                .employer(self.scenario.source(Row(actor)))
                .map(|source| self.scenario.row(source))
            {
                let employer = state.actors.at(firm);
                let term = HiringTerm::at_firm(&state, firm, state.get(Field::LandPlots, actor))?;
                state.set(Field::Job, actor, AssignedRow::from(Some(firm)).word());
                state.set(
                    Field::JobDaysRemaining,
                    actor,
                    term.opening_days(self.scenario.basis.config.seed, employer.identity),
                );
            }
            if state.actors.kind(actor).is_household() {
                state.set(
                    Field::Price,
                    actor,
                    self.scenario.basis.config.prices[2].into(),
                );
                state.set(
                    Field::FoodPrice,
                    actor,
                    self.scenario.basis.config.prices[2].into(),
                );
            }
        }
        Ok(state)
    }

    fn open_working_conditions(&self, mut state: State) -> Result<State> {
        for setting in &self.scenario.basis.config.working_conditions {
            let Row(firm) = self
                .scenario
                .row_of(setting.firm)
                .filter(|&Row(index)| state.actors.is_firm(index))
                .context("working conditions reference a missing firm")?;
            state.set(
                Field::EquipmentCondition,
                firm,
                setting.conditions.equipment_condition.into(),
            );
            state.set(
                Field::SafetyProvision,
                firm,
                setting.conditions.safety_provision.into(),
            );
        }
        Ok(state)
    }

    fn open_identities(&self, mut state: State) -> Result<State> {
        state.next_identity = NextIdentity::after(
            state
                .people
                .iter()
                .map(|person| person.identity.0)
                .max()
                .unwrap_or(0)
                .max(state.next_identity.word() - 1),
        )
        .context("person identity capacity exhausted")?;
        Ok(state)
    }

    fn open_property(&self, mut state: State) -> Result<State> {
        if let Some(property) = &self.scenario.basis.config.property {
            property.initialize(&mut state)?;
        }
        Ok(state)
    }

    fn open_landlords(&self, mut state: State) -> Result<State> {
        landlords::initialize(self.scenario, &mut state)?;
        Ok(state)
    }

    fn open_farm_land(&self, mut state: State) -> Result<State> {
        if let (Some(food), None) = (
            self.scenario.basis.config.food,
            &self.scenario.basis.config.property,
        ) {
            let mut land = food::FarmLand::new(self.scenario.basis.config.land_access.as_ref());
            let farms = (self.scenario.population_rows()..state.actors.len())
                .filter(|&actor| {
                    state.actors.kind(actor) == ActorKind::Firm(Good::Grain)
                        && state.get(Field::EnterpriseModel, actor) == 0
                })
                .collect::<Vec<_>>();
            for actor in farms {
                let hectares = land.allocate(food.hectares(
                    state.actors.at(actor).capacity,
                    self.scenario.technique(actor),
                ));
                state.set(Field::FarmHectares, actor, hectares);
            }
        }
        Ok(state)
    }

    fn open_construction_stock(&self, mut state: State) -> Result<State> {
        state.retire_construction_stock(self.scenario.layout(), self.scenario.basis.config.wage)?;
        Ok(state)
    }
}

enumerated! {
    #[derive(Clone, Copy, Debug)]
    enum OpeningStep {
        Finance,
        ProductionRecipes,
        Ownership,
        Companies,
        RailwayCompanies,
        Enterprises,
        Merchants,
        InputCosts,
        LandAccess,
        Demography,
        Workplaces,
        WorkingConditions,
        Identities,
        Property,
        Landlords,
        FarmLand,
        ConstructionStock,
    }
}
