mod config;
mod generation;
mod memory;
mod opening;
mod setup;
mod version;

use crate::{
    arithmetic::{DrawKey, DrawPurpose, hex},
    domain::{
        Actor, ActorKind, ActorRows, BASE_FIELDS, Economy, Good, InitialTotals, Market, Population,
        Position, ProductionMethod, ProductionSite, State, Technique, calendar, cohorts,
        employment, enterprise, finance, food, industry, landlords, prices, railway, resources,
        supply,
    },
};
use anyhow::{Context, Result, anyhow};
pub use config::{Experiment, MillModel, ScenarioConfig, StoreNetwork};
pub(super) use generation::{generated_firm_identity, generated_good};
use sha2::{Digest, Sha256};
pub use version::{SCENARIO_VERSION, ScenarioFeature, ScenarioVersion};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DemographicRecords {
    Cohorts,
    Registry,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Scenario {
    config: ScenarioConfig,
    totals: InitialTotals,
    resources: resources::ResourceGeography,
    rail_geography: railway::RailGeography,
    production: supply::StartingProduction,
    starting_prices: prices::StartingPrices,
    merchants: std::collections::BTreeMap<u64, enterprise::MerchantSite>,
    grain_markets: setup::GrainMarkets,
    initial_actors: std::sync::Arc<ActorRows>,
    initial_employment: employment::InitialEmployment,
    cohorts: Option<std::sync::Arc<cohorts::CohortLayout>>,
}
impl Scenario {
    fn agrarian_inputs(&self) -> std::collections::BTreeSet<Good> {
        let mut inputs =
            std::collections::BTreeSet::from([Good::Bread, Good::Tools, Good::Wood, Good::Coal]);
        if let enterprise::HouseholdProduction::Available { .. } = self.config.household_production
        {
            inputs.extend([Good::Grain, Good::Flour]);
        }
        for firm in self.initial_actors.firm_indices() {
            let good = self.actor(firm).kind.good().expect("validated firm");
            inputs.extend(good.inputs().into_iter().flatten());
        }
        if let Some(research) = &self.config.research {
            for lab in &research.labs {
                let firm = self.index_of(lab.owner).expect("validated lab");
                let good = self.actor(firm).kind.good().expect("validated firm");
                let technique = self.technique(firm);
                inputs.extend(lab.methods.iter().flat_map(|method| {
                    method.recipe(good, technique).inputs.into_iter().flatten()
                }));
            }
        }
        inputs.extend(self.config.merchants().map(|store| store.good));
        if !self.config.railway.companies.is_empty() {
            inputs.extend([Good::Coal, Good::Steel, Good::Locomotives]);
        }
        if self.config.property.is_some()
            || self.config.rent.is_some()
            || matches!(
                self.config.household_production,
                enterprise::HouseholdProduction::Available { .. }
            )
        {
            inputs.insert(Good::Construction);
        }
        inputs
    }

    pub fn goods_markets(&self) -> Vec<Market> {
        let mut markets: Vec<_> = match self.config.economy {
            Economy::Industrial => Good::ALL.into_iter().map(Market::Input).collect(),
            Economy::Agrarian => self
                .agrarian_inputs()
                .into_iter()
                .map(Market::Input)
                .collect(),
        };
        markets.extend([
            Market::Household,
            Market::Consumer(Good::Coal),
            Market::Consumer(Good::Wood),
        ]);
        if self.config.economy == Economy::Industrial {
            markets.extend(
                Good::ALL
                    .into_iter()
                    .filter(|good| good.consumption_interval() > 1)
                    .map(Market::Consumer),
            );
        }
        markets
    }
    pub fn baseline(households: u32, seed: u64, experiment: Experiment) -> Result<Self> {
        Self::new(ScenarioConfig::baseline(households, seed, experiment)?)
    }
    pub(super) fn cohorts(&self) -> Option<&cohorts::CohortLayout> {
        self.cohorts.as_deref()
    }

    pub(super) fn initial_employment(&self) -> &employment::InitialEmployment {
        &self.initial_employment
    }

    pub(super) fn merchant(&self, firm: u64) -> Option<&enterprise::MerchantSite> {
        self.merchants.get(&firm)
    }

    pub fn config(&self) -> &ScenarioConfig {
        &self.config
    }
    pub fn weather(&self, day: u64) -> calendar::Weather {
        let weather = calendar::Weather::on_day(day);
        let harvest = match self.config.household_production {
            enterprise::HouseholdProduction::Available {
                harvest_start,
                harvest_days,
                ..
            } => calendar::HarvestSeason::in_window(weather.date, harvest_start, harvest_days),
            enterprise::HouseholdProduction::Unavailable => weather.harvest,
        };
        calendar::Weather { harvest, ..weather }
    }
    pub(crate) fn initial_price(&self, good: Good) -> u32 {
        self.starting_prices.good(good)
    }
    pub fn opening_totals(&self) -> &InitialTotals {
        &self.totals
    }
    pub fn has_resource(&self, good: Good, position: Position) -> bool {
        self.resources.has_resource(good, position)
    }
    pub fn production_site(&self, good: Good, position: Position) -> ProductionSite {
        self.resources.production_site(good, position)
    }
    pub fn geographic_capacity(&self, actor: &Actor) -> u32 {
        match actor.kind {
            ActorKind::Household => actor.capacity,
            ActorKind::Firm(good) => self.firm_geographic_capacity(actor, good),
        }
    }
    fn firm_geographic_capacity(&self, actor: &Actor, good: Good) -> u32 {
        match self.merchants.get(&actor.identity) {
            Some(_) => actor.capacity,
            None => match self.production_site(good, actor.position) {
                ProductionSite::ResourceMissing => 0,
                ProductionSite::UnrestrictedManufacturing | ProductionSite::ResourceAvailable => {
                    actor.capacity
                }
            },
        }
    }
    pub(super) fn operating_capacity(&self, state: &State, index: usize) -> u32 {
        let actor = state.actors.at(index);
        match enterprise::EnterpriseModel::at(state, index) {
            enterprise::EnterpriseModel::Distributor | enterprise::EnterpriseModel::Store => {
                actor.capacity
            }
            enterprise::EnterpriseModel::Producer => self.geographic_capacity(&actor),
        }
    }
    pub(crate) fn demographic_records(&self) -> DemographicRecords {
        match self.config.people {
            Some(_) => DemographicRecords::Cohorts,
            None => DemographicRecords::Registry,
        }
    }
    pub(crate) fn opening_actor(&self, row: usize) -> Option<Actor> {
        (row < self.actors()).then(|| self.actor(row))
    }
    pub fn population_rows(&self) -> usize {
        self.cohorts
            .as_ref()
            .map_or(self.config.population_size() as usize, |layout| {
                layout.rows.len()
            })
    }
    pub fn actors(&self) -> usize {
        self.population_rows() + self.config.firms as usize
    }
    pub fn ring(&self) -> usize {
        self.config
            .search_radius
            .div_ceil(self.config.shipment_speed)
            .max(1) as usize
            + 1
    }
    pub fn fields(&self) -> usize {
        BASE_FIELDS
            + super::RetailAccount::FIELDS
            + self.config.commercial_networks.fields()
            + 2 * self.ring() * Good::COUNT
            + self.rail_geography.blocks(self.actors()) * railway::RailCapacityField::COUNT
    }
    pub fn rail_geography(&self) -> &railway::RailGeography {
        &self.rail_geography
    }
    pub fn state_len(&self) -> usize {
        self.state_len_for(self.actors())
    }
    pub(super) fn state_len_for(&self, actors: usize) -> usize {
        actors * self.fields()
            + self
                .config
                .finance
                .as_ref()
                .map_or(0, finance::FinanceConfig::state_len)
    }
    pub fn fingerprint(&self) -> Result<String> {
        Ok(hex(&Sha256::digest(serde_json::to_vec(&self.config)?)))
    }
    pub fn index_of(&self, identity: u64) -> Option<usize> {
        self.member_row(identity)
            .filter(|&row| self.identity(row) == Some(identity))
    }
    pub(super) fn member_row(&self, identity: u64) -> Option<usize> {
        match &self.config.population {
            Some(population) => population
                .index_of(identity)
                .and_then(|source| self.member_source(source)),
            None => (1..=u64::from(self.config.population_size() + self.config.firms))
                .contains(&identity)
                .then(|| (identity - 1) as usize)
                .and_then(|source| self.member_source(source)),
        }
    }
    pub fn identity(&self, index: usize) -> Option<u64> {
        self.initial_actors.identities().get(index).copied()
    }
    pub fn next_identity(&self) -> u64 {
        self.config
            .population
            .as_ref()
            .map(Population::next_identity)
            .unwrap_or(u64::from(self.config.population_size() + self.config.firms) + 1)
    }
    fn source(&self, row: usize) -> usize {
        self.cohorts().map_or(row, |layout| layout.source(row))
    }
    pub(super) fn row(&self, source: usize) -> usize {
        self.member_source(source).expect("registered source")
    }
    fn member_source(&self, source: usize) -> Option<usize> {
        self.cohorts()
            .map_or(Some(source), |layout| layout.row(source))
    }
    pub fn technique(&self, index: usize) -> Technique {
        let actor = self.actor(index);
        match actor.kind {
            ActorKind::Firm(Good::Flour)
                if self.config.historical_mills() == MillModel::Historical
                    && self.merchant(actor.identity).is_none() =>
            {
                food::FlourMill::TraditionalWindmill
                    .recipe(&self.config)
                    .technique
            }
            _ => self.configured_technique(index),
        }
    }

    pub(crate) fn configured_technique(&self, index: usize) -> Technique {
        match (
            &self.config.population,
            index.checked_sub(self.population_rows()),
        ) {
            (Some(population), Some(firm))
                if population.firms[firm].good != Good::Railway
                    || population.firms[firm].technique.labor_minutes > 0 =>
            {
                population.firms[firm].technique
            }
            _ if self.actor(index).kind == ActorKind::Firm(Good::Railway) => Technique {
                labor_minutes: Technique::railway().labor_minutes.min(self.config.work_cap),
                ..Technique::railway()
            },
            _ if self.actor(index).kind == ActorKind::Firm(Good::Housing) => {
                Technique::housing(landlords::DEFAULT_HOUSING_UNITS).expect("housing recipe")
            }
            _ => food::technique(
                &self.config,
                self.actor(index).kind.good().unwrap_or(Good::Bread),
            ),
        }
    }
    pub fn production_recipe(
        &self,
        index: usize,
        method: Option<ProductionMethod>,
    ) -> Result<industry::Recipe> {
        let actor = self.actor(index);
        let good = actor
            .kind
            .good()
            .context("households have no production recipe")?;
        let technique = self.technique(index);
        match method {
            None => Ok(industry::Recipe {
                technique,
                inputs: good.inputs(),
            }),
            Some(ProductionMethod::SteamMilling)
                if self.config.historical_mills() == MillModel::Historical
                    && actor.capacity < food::FlourMill::MEDIUM_CAPACITY =>
            {
                Err(anyhow!("steam milling requires a medium or large mill"))
            }
            Some(method) => self
                .config
                .research
                .as_ref()
                .is_some_and(|research| {
                    research
                        .labs
                        .iter()
                        .any(|lab| lab.owner == actor.identity && lab.methods.contains(&method))
                })
                .then(|| food::upgraded_recipe(&self.config, method, good, technique))
                .context("production method is not configured for this firm"),
        }
    }
    pub(super) fn actor(&self, index: usize) -> Actor {
        self.initial_actors
            .get(index)
            .unwrap_or_else(|| self.generate_actor(index))
    }
    fn generate_actor(&self, row: usize) -> Actor {
        let mut actor = self.source_actor(self.source(row));
        actor.owner = self.row(actor.owner as usize) as u32;
        if let Some(cohort) = self
            .cohorts
            .as_ref()
            .and_then(|layout| layout.rows.get(row))
        {
            actor.capacity = cohort.count;
        }
        actor
    }
    pub(super) fn source_actor(&self, index: usize) -> Actor {
        match &self.config.population {
            Some(population) => population.actor(index),
            None => {
                let config = &self.config;
                let identity = index as u64 + 1;
                let kind = match index.checked_sub(config.population_size() as usize) {
                    None => ActorKind::Household,
                    Some(firm) => ActorKind::Firm(generated_good(config, firm)),
                };
                let position = match config.experiment {
                    Experiment::Concentrated => Position {
                        x: config.map_size / 2,
                        y: config.map_size / 2,
                    },
                    _ => {
                        let draw =
                            DrawKey::opening(config.seed, identity, DrawPurpose::ActorPosition)
                                .draw();
                        Position {
                            x: draw as u32 % config.map_size,
                            y: (draw >> 32) as u32 % config.map_size,
                        }
                    }
                };
                let merchant = self.merchants.get(&identity);
                let position = match (kind, merchant, self.grain_markets.sites.get(&index)) {
                    (ActorKind::Household, _, _) => match (
                        config.household_production,
                        employment::InitialSettlement::new(&config).worker(index),
                    ) {
                        (enterprise::HouseholdProduction::Available { .. }, None)
                            if !self.grain_markets.villages.is_empty() =>
                        {
                            let village = (u64::from(position.x) * u64::from(config.map_size)
                                + u64::from(position.y))
                                % self.grain_markets.villages.len() as u64;
                            self.source_actor(self.grain_markets.villages[village as usize])
                                .position
                        }
                        (enterprise::HouseholdProduction::Available { .. }, None) => self
                            .resources
                            .place(Good::Grain, identity, config, position),
                        _ => match self.initial_employment.employer(index) {
                            Some(employer) => {
                                let workplace = self.source_actor(employer).position;
                                Position {
                                    x: (workplace.x + position.x % 16).min(config.map_size - 1),
                                    y: (workplace.y + position.y % 16).min(config.map_size - 1),
                                }
                            }
                            None => position,
                        },
                    },
                    (_, _, Some(site)) => self.source_actor(*site).position,
                    (_, Some(store), _)
                        if config.version.supports(ScenarioFeature::GrainDealers)
                            && config.economy == Economy::Industrial
                            && store.good == Good::Grain =>
                    {
                        self.resources
                            .place(Good::Grain, identity, config, position)
                    }
                    (_, Some(_), _) => position,
                    (ActorKind::Firm(good), None, None) => {
                        self.resources.place(good, identity, config, position)
                    }
                };
                Actor {
                    identity,
                    position,
                    kind,
                    owner: index as u32 % config.population_size(),
                    capacity: match (kind, merchant) {
                        (ActorKind::Household, _) => 1,
                        (ActorKind::Firm(_), Some(store)) => {
                            self.production.merchant_capacity(config, store)
                        }
                        (ActorKind::Firm(good), None) => self.production.capacities[good],
                    },
                }
            }
        }
    }
}
