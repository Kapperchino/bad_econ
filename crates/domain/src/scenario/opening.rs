use super::{Scenario, ScenarioBasis, ScenarioConfig, SourceIndex};
use crate::{
    Actor, ActorKind, Economy, Field, Good, HiringTerm, Home, LayoutColumn, NextIdentity, Position,
    RetailAccount, Row, State, StoreNetwork, Technique,
    arithmetic::{accumulate, add},
    codes::WordCode,
    company,
    crews::{self, Household, Job, Rounds},
    employment, enterprise, industry, landlords,
    position::PositionState,
    prices, railway,
    service::Service,
    storage, supply,
};
use anyhow::{Context, Result};
use std::collections::BTreeMap;

struct ExportQuote {
    firm: usize,
    price: u32,
}

fn business<'a>(
    good: Good,
    merchant: Option<&'a enterprise::MerchantSite>,
    actor: &Actor,
) -> supply::Business<'a> {
    supply::Business {
        good,
        merchant,
        establishments: actor.establishments.open,
    }
}

pub(super) struct Opening<'a> {
    scenario: &'a Scenario,
    basis: &'a ScenarioBasis,
    config: &'a ScenarioConfig,
}

impl<'a> Opening<'a> {
    pub(super) fn new(scenario: &'a Scenario) -> Self {
        Self {
            scenario,
            basis: &scenario.basis,
            config: &scenario.basis.config,
        }
    }

    pub(super) fn state(&self) -> Result<State> {
        let state = match &self.config.population {
            Some(population) => population.initial(self.scenario),
            None => self.generated(),
        }?;
        [
            Self::open_finance,
            Self::open_production_recipes,
            Self::open_ownership,
            Self::open_companies,
            Self::audit_railway_companies,
            Self::open_enterprises,
            Self::open_merchants,
            Self::open_plants,
            Self::open_input_costs,
            Self::open_service_prices,
            Self::open_foreign_prices,
            Self::open_land_access,
            Self::open_demography,
            Self::open_workplaces,
            Self::open_working_conditions,
            Self::open_identities,
            Self::open_property,
            Self::open_landlords,
            Self::open_premises,
            Self::open_farm_land,
            Self::open_millers,
            Self::retire_construction_stock,
        ]
        .into_iter()
        .try_fold(state, |state, step| step(self, state))
    }

    fn generated(&self) -> Result<State> {
        let actors = self.scenario.actors();
        let config = self.config;
        let food_reserve = supply::StartingReserves::new(config);
        let settlement = employment::InitialSettlement::new(config);
        let mut state = self.scenario.empty_opening_state()?;
        (0..actors).try_for_each(|actor| -> Result<()> {
            let entry = state.actors.at(actor);
            let kind = entry.kind;
            let merchant = self.scenario.merchant(entry.identity);
            let cash = match kind {
                ActorKind::Household => match &self.scenario.cohorts {
                    Some(layout) => layout.rows[actor].cash,
                    None => self
                        .basis
                        .initial_employment
                        .cash(config, SourceIndex(actor))?,
                },
                ActorKind::Firm(good) => self
                    .basis
                    .production
                    .working_cash(config, business(good, merchant, &entry))?,
            };
            state.set(Field::Cash, actor, cash);
            let farmers = match (kind, &self.scenario.cohorts) {
                (ActorKind::Household, Some(layout)) => Some(layout.rows[actor].farmers),
                (ActorKind::Household, None) => {
                    Some(u32::from(settlement.worker(SourceIndex(actor)).is_none()))
                }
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
                    for stock in food_reserve.household(u64::from(entry.capacity)) {
                        stock.seed(&mut state, actor)?;
                    }
                }
                ActorKind::Firm(output) => {
                    let business = business(output, merchant, &entry);
                    for stock in self
                        .basis
                        .production
                        .inventory(config, &food_reserve, business)
                    {
                        stock.seed(&mut state, actor)?;
                    }
                    state.set(
                        Field::Price,
                        actor,
                        u64::from(match merchant {
                            Some(store) => self.basis.starting_prices.retail(store, config),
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
                            Economy::Industrial => self.basis.production.daily(business),
                        },
                    );
                    let foreign = self.basis.production.foreign_trade(
                        config,
                        &self.basis.starting_prices,
                        business,
                    );
                    state.set(Field::ForeignOrders, actor, foreign.orders);
                    state.set(Field::ForeignPrice, actor, foreign.price);
                    state.set(Field::ForeignCredit, actor, foreign.credit);
                    accumulate(&mut state.initial_cash, foreign.credit)?;
                }
            }
            accumulate(&mut state.initial_cash, cash)
        })?;
        Ok(state)
    }

    fn open_finance(&self, mut state: State) -> Result<State> {
        if let Some(finance) = &self.config.finance {
            state.values.append(&finance.initial_values());
            accumulate(&mut state.initial_cash, finance.initial_cash()?)?;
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
            .map(|actor| {
                let owner = state.actors.at(actor.owner.0).identity;
                enterprise::Ownership::sole(actor.identity, owner)
            })
            .collect();
        for ownership in &self.config.ownership {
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
        for actor in self.scenario.population_rows()..self.scenario.actors() {
            state.set_code(actor, enterprise::EnterpriseState::Operating);
            let Row(owner) = state.actors.at(actor).owner;
            state.assign(Field::InvestmentFirm, owner, actor);
        }
        Ok(state)
    }

    fn open_merchants(&self, mut state: State) -> Result<State> {
        let distributors = self
            .config
            .distributors
            .iter()
            .map(|site| (enterprise::EnterpriseModel::Distributor, site));
        let stores = self
            .config
            .stores
            .iter()
            .map(|site| (enterprise::EnterpriseModel::Store, site));
        for (model, merchant) in distributors.chain(stores) {
            let Row(firm) = self
                .scenario
                .row_of(merchant.firm)
                .context("unknown merchant identity")?;
            (state.actors.kind(firm) == ActorKind::Firm(merchant.good))
                .then_some(())
                .context("merchant inventory good must match its firm")?;
            let site = business(merchant.good, Some(merchant), &state.actors.at(firm));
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
                match &self.config.population {
                    None => self.basis.production.daily(site),
                    Some(_) => {
                        u64::from(state.actors.at(firm).capacity)
                            * u64::from(merchant.units_per_shift)
                    }
                },
            );
            if self.config.population.is_none()
                && self.config.store_network() == StoreNetwork::Separate
            {
                let demand = self
                    .basis
                    .production
                    .shelf_demand(self.config, merchant)
                    .map(|daily| daily * u64::from(site.establishments));
                let layout = self.scenario.layout();
                for (good, &daily) in demand.iter() {
                    let shelf = |account| layout.column(LayoutColumn::Retail { account, good });
                    let position = match daily > 0 && good != merchant.good {
                        true => PositionState::Trading,
                        false => PositionState::Absent,
                    };
                    state.set(shelf(RetailAccount::Demand), firm, daily);
                    state.set(
                        shelf(RetailAccount::Position),
                        firm,
                        position.opening_word(),
                    );
                    if model == enterprise::EnterpriseModel::Store {
                        let cost = u64::from(self.basis.starting_prices.wholesale(good));
                        state.set(shelf(RetailAccount::Cost), firm, cost);
                        if good == merchant.good {
                            state.set(Field::ReplacementCost, firm, cost);
                        }
                    }
                }
            }
            if let Some(good) = merchant.good.by_product() {
                let layout = self.scenario.layout();
                let line = |account| layout.column(LayoutColumn::Retail { account, good });
                state.set(
                    line(RetailAccount::Demand),
                    firm,
                    self.basis
                        .production
                        .daily(supply::Business { good, ..site }),
                );
                state.set(
                    line(RetailAccount::Position),
                    firm,
                    PositionState::Trading.opening_word(),
                );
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

    fn open_plants(&self, mut state: State) -> Result<State> {
        for actor in self.scenario.population_rows()..self.scenario.actors() {
            state.set(
                Field::WorkersPerPlot,
                actor,
                self.scenario.unit_crew(actor).into(),
            );
            let method = self.scenario.opening_method(actor);
            state.set(
                Field::PlantMethod,
                actor,
                method.map_or(0, |method| method as u64),
            );
            state.set(
                Field::InstalledTools,
                actor,
                self.scenario.machine_tools(actor, method).into(),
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

    fn open_service_prices(&self, mut state: State) -> Result<State> {
        let firms = self.scenario.population_rows()..self.scenario.actors();
        let offers = prices::OpeningOffers::new(&state, self.config, firms.clone());
        let generated = self.config.population.is_none();
        let providers = firms
            .filter(|_| generated)
            .filter(|&firm| {
                enterprise::EnterpriseModel::at(&state, firm)
                    == enterprise::EnterpriseModel::Producer
            })
            .filter_map(|firm| {
                state
                    .actors
                    .kind(firm)
                    .good()
                    .and_then(Service::of)
                    .map(|service| (firm, service))
            })
            .collect::<Vec<_>>();
        for (provider, service) in providers {
            let position = state.actors.at(provider).position;
            let materials = match service {
                Service::Construction => {
                    let costs = [
                        (
                            Field::FirstInputCost,
                            Field::FirstInput,
                            Field::FirstInputTicks,
                        ),
                        (
                            Field::SecondInputCost,
                            Field::SecondInput,
                            Field::SecondInputTicks,
                        ),
                    ]
                    .into_iter()
                    .map(|(field, input, ticks)| {
                        Ok(Good::optional(state.get(input, provider))?.map(|good| {
                            let cost = offers
                                .delivered(position, good)
                                .unwrap_or(state.get(field, provider));
                            (field, cost, state.get(ticks, provider))
                        }))
                    })
                    .collect::<Result<Vec<_>>>()?;
                    costs
                        .iter()
                        .flatten()
                        .for_each(|&(field, cost, _)| state.set(field, provider, cost));
                    costs
                        .iter()
                        .flatten()
                        .map(|&(_, cost, ticks)| ticks * cost)
                        .sum::<u64>()
                }
                Service::Haulage => {
                    u64::from(railway::CART_FEED_PER_SHIFT)
                        * offers
                            .delivered(position, Good::Fodder)
                            .unwrap_or_else(|| u64::from(self.scenario.initial_price(Good::Fodder)))
                }
            };
            let labor = u64::from(self.config.wage) * state.get(Field::LaborMinutes, provider);
            state.set(
                Field::Price,
                provider,
                (labor + materials)
                    .div_ceil(state.get(Field::OutputTicks, provider).max(1))
                    .clamp(
                        u64::from(self.config.minimum_price.get()),
                        u64::from(crate::arithmetic::PRICE_LIMIT),
                    ),
            );
        }
        Ok(state)
    }

    fn open_foreign_prices(&self, mut state: State) -> Result<State> {
        let firms = self.scenario.population_rows()..state.actors.len();
        let offers = prices::OpeningOffers::producers(&state, self.config, firms.clone());
        let quotes = firms
            .filter(|&firm| state.get(Field::ForeignOrders, firm) > 0)
            .filter_map(|firm| {
                let actor = state.actors.at(firm);
                let site = self.scenario.merchant(actor.identity)?;
                let cost = u32::try_from(offers.delivered(actor.position, site.good)?)
                    .unwrap_or(crate::arithmetic::PRICE_LIMIT);
                Some(ExportQuote {
                    firm,
                    price: prices::StartingPrices::asking_price(cost, site, self.config),
                })
            })
            .collect::<Vec<_>>();
        for quote in quotes {
            state.set(Field::Price, quote.firm, quote.price.into());
            state.set(Field::ForeignPrice, quote.firm, quote.price.into());
        }
        Ok(state)
    }

    fn open_land_access(&self, mut state: State) -> Result<State> {
        if let Some(land) = &self.config.land_access {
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
                state.people = self.config.demography.initial(&state)?;
                state.initial_population = state.people.len() as u64;
            }
        }
        Ok(state)
    }

    fn open_workplaces(&self, mut state: State) -> Result<State> {
        for actor in 0..state.actors.len() {
            state.set(Field::EquipmentCondition, actor, 1000);
            if let Some(Row(firm)) = self
                .basis
                .initial_employment
                .employer(self.scenario.source(Row(actor)))
                .filter(|_| {
                    state.get(Field::EstateSettled, actor)
                        == u64::from(enterprise::EstateStatus::Open)
                })
                .map(|source| self.scenario.row(source))
            {
                let employer = state.actors.at(firm);
                let term = HiringTerm::at_firm(&state, firm, state.get(Field::LandPlots, actor))?;
                state.assign(Field::Job, actor, firm);
                state.set(
                    Field::JobDaysRemaining,
                    actor,
                    term.opening_days(self.config.seed, employer.identity),
                );
            }
            if state.actors.kind(actor).is_household() {
                let bread_price = self.config.prices[2].into();
                state.set(Field::Price, actor, bread_price);
                state.set(Field::FoodPrice, actor, bread_price);
            }
        }
        self.open_crews(state)
    }

    fn open_crews(&self, mut state: State) -> Result<State> {
        let rows = self.scenario.crews(state.actors.len());
        let staffs = self
            .scenario
            .cohorts
            .iter()
            .filter(|_| rows > 0)
            .flat_map(|layout| layout.staffs())
            .collect::<Vec<_>>();
        let households = staffs
            .iter()
            .enumerate()
            .map(|(row, staffs)| {
                let home = Home {
                    position: state.actors.position(row),
                    map_size: self.config.map_size,
                };
                let plots = state.get(Field::LandPlots, row);
                Ok(Household {
                    place: home.district(),
                    jobs: staffs
                        .iter()
                        .map(|(&source, &workers)| {
                            let Row(firm) = self.scenario.row(SourceIndex(source as usize));
                            let term = HiringTerm::at_firm(&state, firm, plots)?;
                            let employer = state.actors.at(firm).identity;
                            Ok(Job {
                                employer: firm as u32 + 1,
                                workers,
                                days: term.opening_days(self.config.seed, employer) as u32,
                                ..Job::default()
                            })
                        })
                        .collect::<Result<_>>()?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let seats = crews::seated(&households);
        crews::report(&seats, &mut state);
        state.crews = crews::words(&seats, &[], rows);
        Ok(state)
    }

    fn open_working_conditions(&self, mut state: State) -> Result<State> {
        for setting in &self.config.working_conditions {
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
        if let Some(property) = &self.config.property {
            property.initialize(&mut state)?;
        }
        Ok(state)
    }

    fn open_landlords(&self, mut state: State) -> Result<State> {
        landlords::initialize(self.scenario, &mut state)?;
        Ok(state)
    }

    fn open_premises(&self, mut state: State) -> Result<State> {
        let daily = self.config.rent.map_or(0, |rent| rent.firm_daily);
        let firms = (self.scenario.population_rows()..state.actors.len())
            .filter(|&firm| state.actors.kind(firm) != ActorKind::Firm(Good::Housing))
            .collect::<Vec<_>>();
        for firm in firms {
            let units = storage::BuildingUnits::of(
                state.actors.at(firm).capacity,
                state.get(Field::WorkersPerPlot, firm),
            );
            state.set(Field::PremisesRent, firm, units.rent(daily));
            state.set(
                Field::MaintenanceDays,
                firm,
                crate::property::first_repair_day(firm),
            );
            if let (true, ActorKind::Firm(good)) = (
                enterprise::EnterpriseModel::at(&state, firm).is_merchant(),
                state.actors.kind(firm),
            ) {
                let planned = storage::Warehouse::stocking(
                    good,
                    state.get(Field::Demand, firm)
                        * (state.get(Field::StockCoverage, firm) + self.config.ring() as u64),
                );
                let space = storage::Warehouse::holding(&state, firm)
                    .max(planned)
                    .space_per_unit(units);
                state.set(Field::StorageSpace, firm, space);
            }
        }
        Ok(state)
    }

    fn open_farm_land(&self, mut state: State) -> Result<State> {
        if let (Some(food), None) = (self.config.food, &self.config.property) {
            let mut unallocated = self
                .config
                .land_access
                .as_ref()
                .map(|land| u64::from(land.total_plots) - land.allocated());
            let farms = (self.scenario.population_rows()..state.actors.len())
                .filter(|&actor| {
                    state.actors.kind(actor) == ActorKind::Firm(Good::Grain)
                        && !enterprise::EnterpriseModel::at(&state, actor).is_merchant()
                })
                .collect::<Vec<_>>();
            for actor in farms {
                let wanted = food.hectares(
                    state.actors.at(actor).capacity,
                    self.scenario.technique(actor),
                );
                let hectares = unallocated.map_or(wanted, |plots| wanted.min(plots));
                unallocated = unallocated.map(|plots| plots - hectares);
                state.set(Field::FarmHectares, actor, hectares);
            }
        }
        Ok(state)
    }

    fn open_millers(&self, mut state: State) -> Result<State> {
        let mills = Mills::new(&state, self.scenario.population_rows());
        let mut nearest = BTreeMap::new();
        let milling = matches!(
            self.config.household_production,
            enterprise::HouseholdProduction::Available { .. }
        );
        let farms = (0..self.scenario.population_rows())
            .filter(|&household| milling && state.get(Field::LandPlots, household) > 0)
            .collect::<Vec<_>>();
        for household in farms {
            let home = BTreeMap::from([(state.actors.at(household).position, 1)]);
            let layout = self.scenario.cohorts.as_ref();
            let farms = layout.and_then(|layout| layout.farms(household));
            let rounds = Rounds::of(farms.unwrap_or(&home).iter().map(|(&position, &farmers)| {
                let mill = *nearest
                    .entry(position)
                    .or_insert_with(|| mills.nearest(position));
                (mill.map_or(0, |mill| mill as u32 + 1), farmers)
            }));
            rounds.settle(&mut state, household);
        }
        Ok(state)
    }

    fn retire_construction_stock(&self, mut state: State) -> Result<State> {
        state.retire_construction_stock(
            self.scenario.layout(),
            self.config.wage,
            crate::railway::Carting::of(self.config.shifts),
        )?;
        Ok(state)
    }
}

struct Mills(Vec<(usize, Position)>);

impl Mills {
    fn new(state: &State, first_firm: usize) -> Self {
        Self(
            (first_firm..state.actors.len())
                .filter(|&firm| {
                    state.actors.kind(firm) == ActorKind::Firm(Good::Flour)
                        && enterprise::EnterpriseModel::at(state, firm)
                            == enterprise::EnterpriseModel::Producer
                })
                .map(|firm| (firm, state.actors.at(firm).position))
                .collect(),
        )
    }

    fn nearest(&self, position: Position) -> Option<usize> {
        self.0
            .iter()
            .min_by_key(|(_, mill)| mill.distance(position))
            .map(|&(firm, _)| firm)
    }
}
