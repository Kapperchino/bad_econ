use super::Scenario;
use crate::{
    arithmetic::add,
    domain::{
        ActorKind, AssignedRow, Field, Good, HiringTerm, RetailAccount, State, StateColumn,
        Technique, codes::WordCode, company, enterprise, food, industry, landlords,
    },
};
use anyhow::{Context, Result, anyhow};

impl Scenario {
    pub(in crate::domain) fn empty_opening_state(&self, next_identity: u64) -> State {
        State {
            day: 0,
            next_identity,
            actors: self.initial_actors.as_ref().clone(),
            values: vec![0; self.fields() * self.actors()],
            initial_cash: 0,
            initial_goods: [0; Good::COUNT],
            research: None,
            people: Vec::new(),
            initial_population: 0,
            ownership: Vec::new(),
            companies: Vec::new(),
            commercial_history: Vec::new(),
            shop_discovery: self.config.behavior.shop_discovery,
        }
    }

    pub fn initial(&self) -> Result<State> {
        let state = match &self.config.population {
            Some(population) => population.initial(self),
            None => self.generated(),
        }?;
        OpeningStep::ALL
            .into_iter()
            .try_fold(state, |state, step| self.open(step, state))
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
        if let Some(finance) = &self.config.finance {
            state.values.extend(finance.initial_values());
            state.initial_cash = add(state.initial_cash, finance.initial_cash()?)?;
        }
        Ok(state)
    }

    fn open_production_recipes(&self, mut state: State) -> Result<State> {
        for actor in self.population_rows()..self.actors() {
            state.set_recipe(actor, self.production_recipe(actor, None)?);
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
                    household: state.actors.at(actor.owner as usize).identity,
                    units: 1_000_000,
                }],
            })
            .collect();
        for ownership in &self.config.ownership {
            let index = state
                .ownership
                .iter()
                .position(|entry| entry.firm == ownership.firm)
                .context("unknown ownership firm")?;
            for share in &ownership.shares {
                match self
                    .index_of(share.household)
                    .is_some_and(|index| state.actors.kind(index).is_household())
                {
                    true => (),
                    false => Err(anyhow!("ownership references a missing household"))?,
                }
            }
            state.ownership[index] = ownership.clone();
        }
        Ok(state)
    }

    fn open_companies(&self, mut state: State) -> Result<State> {
        state.companies = self.config.companies.clone();
        for company in &self.config.companies {
            company.initialize(&mut state)?;
        }
        company::CompanyRegistry::new(&state)?;
        Ok(state)
    }

    fn audit_railway_companies(&self, state: State) -> Result<State> {
        self.config.railway.audit(&state)?;
        Ok(state)
    }

    fn open_enterprises(&self, mut state: State) -> Result<State> {
        for actor in self.population_rows()..self.actors() {
            state.set_code(actor, enterprise::EnterpriseState::Operating);
            let owner = state.actors.at(actor).owner as usize;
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
            .config
            .distributors
            .iter()
            .map(|site| (enterprise::EnterpriseModel::Distributor, site))
            .chain(
                self.config
                    .stores
                    .iter()
                    .map(|site| (enterprise::EnterpriseModel::Store, site)),
            )
        {
            let firm = self
                .index_of(merchant.firm)
                .context("unknown merchant identity")?;
            match state.actors.kind(firm) == ActorKind::Firm(merchant.good) {
                true => (),
                false => Err(anyhow!("merchant inventory good must match its firm"))?,
            }
            state.set_code(firm, model);
            state.set(Field::StockCoverage, firm, merchant.reserve_days.into());
            state.set(Field::RetailMargin, firm, merchant.margin_per_mille.into());
            state.set(
                Field::ReplacementCost,
                firm,
                self.initial_price(merchant.good).into(),
            );
            state.set(
                Field::Demand,
                firm,
                match &self.config.population {
                    None => self.production.daily(merchant.good, Some(merchant)),
                    Some(_) => {
                        u64::from(state.actors.at(firm).capacity)
                            * u64::from(merchant.units_per_shift)
                    }
                },
            );
            if self.config.population.is_none() && self.config.separate_stores() {
                let demand = self.production.shelf_demand(&self.config, merchant);
                let fields = self.fields();
                for (good, &daily) in demand.iter() {
                    let shelf = StateColumn::Retail {
                        account: RetailAccount::Demand,
                        good,
                        fields,
                    };
                    state.set(shelf, firm, daily);
                    if model == enterprise::EnterpriseModel::Store {
                        let cost = u64::from(self.starting_prices.wholesale(good));
                        let account = StateColumn::Retail {
                            account: RetailAccount::Cost,
                            good,
                            fields,
                        };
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
        for actor in self.population_rows()..self.actors() {
            state.retain_basic_recipe(actor);
            for (field, input) in [
                (Field::FirstInputCost, Field::FirstInput),
                (Field::SecondInputCost, Field::SecondInput),
            ] {
                if let Some(good) = Good::optional(state.get(input, actor))? {
                    let price = self.initial_price(good);
                    state.set(field, actor, price.into());
                }
            }
        }
        Ok(state)
    }

    fn open_land_access(&self, mut state: State) -> Result<State> {
        if let Some(land) = &self.config.land_access {
            for index in 0..state.actors.len() {
                state.set(Field::LandPlots, index, 0);
            }
            for grant in &land.allocations {
                let index = self
                    .member_row(grant.household)
                    .filter(|&index| state.actors.kind(index).is_household())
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
        match &self.cohorts {
            Some(layout) => layout.initialize(self, &mut state)?,
            None => {
                state.people = self.config.demography.initial(&state)?;
                state.initial_population = state.people.len() as u64;
            }
        }
        Ok(state)
    }

    fn open_workplaces(&self, mut state: State) -> Result<State> {
        for actor in 0..state.actors.len() {
            state.set(Field::EquipmentCondition, actor, 1000);
            if let Some(firm) = self
                .initial_employment
                .employer(self.source(actor))
                .map(|source| self.row(source))
            {
                let employer = state.actors.at(firm);
                let term = HiringTerm::at_firm(&state, firm, state.get(Field::LandPlots, actor))?;
                state.set(Field::Job, actor, AssignedRow::from(Some(firm)).word());
                state.set(
                    Field::JobDaysRemaining,
                    actor,
                    term.opening_days(self.config.seed, employer.identity),
                );
            }
            if state.actors.kind(actor).is_household() {
                state.set(Field::Price, actor, self.config.prices[2].into());
                state.set(Field::FoodPrice, actor, self.config.prices[2].into());
            }
        }
        Ok(state)
    }

    fn open_working_conditions(&self, mut state: State) -> Result<State> {
        for setting in &self.config.working_conditions {
            let firm = self
                .index_of(setting.firm)
                .filter(|&index| state.actors.is_firm(index))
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
        state.next_identity = state
            .people
            .iter()
            .map(|person| person.identity)
            .max()
            .unwrap_or(0)
            .max(state.next_identity - 1)
            .checked_add(1)
            .context("person identity capacity exhausted")?;
        Ok(state)
    }

    fn open_property(&self, mut state: State) -> Result<State> {
        if let Some(property) = &self.config.property {
            property.initialize(&mut state)?;
        }
        Ok(state)
    }

    fn open_landlords(&self, mut state: State) -> Result<State> {
        landlords::initialize(self, &mut state)?;
        Ok(state)
    }

    fn open_farm_land(&self, mut state: State) -> Result<State> {
        if let (Some(food), None) = (self.config.food, &self.config.property) {
            let mut land = food::FarmLand::new(self.config.land_access.as_ref());
            let farms = (self.population_rows()..state.actors.len())
                .filter(|&actor| {
                    state.actors.kind(actor) == ActorKind::Firm(Good::Grain)
                        && state.get(Field::EnterpriseModel, actor) == 0
                })
                .collect::<Vec<_>>();
            for actor in farms {
                let hectares = land.allocate(
                    food.hectares(state.actors.at(actor).capacity, self.technique(actor)),
                );
                state.set(Field::FarmHectares, actor, hectares);
            }
        }
        Ok(state)
    }

    fn open_construction_stock(&self, mut state: State) -> Result<State> {
        state.retire_construction_stock(self.ring(), self.config.wage)?;
        Ok(state)
    }
}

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

impl OpeningStep {
    const ALL: [Self; 17] = [
        Self::Finance,
        Self::ProductionRecipes,
        Self::Ownership,
        Self::Companies,
        Self::RailwayCompanies,
        Self::Enterprises,
        Self::Merchants,
        Self::InputCosts,
        Self::LandAccess,
        Self::Demography,
        Self::Workplaces,
        Self::WorkingConditions,
        Self::Identities,
        Self::Property,
        Self::Landlords,
        Self::FarmLand,
        Self::ConstructionStock,
    ];
}
