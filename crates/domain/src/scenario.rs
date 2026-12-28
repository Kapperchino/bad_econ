mod config;
mod generation;
mod opening;
mod setup;
mod version;

use crate::{
    Actor, ActorKind, ActorRows, Detail, Economy, Establishments, Good, Identity, InitialTotals,
    Market, NextIdentity, PerGood, Position, ProductionMethod, ProductionSite, Row, SiteArea,
    State, StateLayout, StateValues, Technique,
    arithmetic::{add, hex},
    calendar, cohorts, enterprise, finance, food, industry, landlords, railway, research,
};
use anyhow::{Context, Result, anyhow};
pub use config::{Experiment, MillModel, ScenarioConfig, StoreNetwork, UnitSizing};
use generation::IndustrialPopulation;
pub(super) use generation::{generated_firm_identity, generated_good};
use opening::Opening;
use setup::RailNetwork;
pub(crate) use setup::ScenarioBasis;
use sha2::{Digest, Sha256};
use std::{collections::BTreeSet, sync::Arc};
pub use version::{SCENARIO_VERSION, ScenarioFeature, ScenarioVersion};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DemographicRecords {
    Cohorts,
    Registry,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct SourceIndex(pub usize);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SourceActor {
    pub identity: Identity,
    pub position: Position,
    pub kind: ActorKind,
    pub owner: SourceIndex,
    pub capacity: u32,
    pub establishments: Establishments,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Scenario {
    basis: ScenarioBasis,
    totals: InitialTotals,
    rail_geography: railway::RailGeography,
    layout: StateLayout,
    initial_actors: Arc<ActorRows>,
    cohorts: Option<Arc<cohorts::CohortLayout>>,
}
impl Scenario {
    pub fn new(config: ScenarioConfig) -> Result<Self> {
        let basis = ScenarioBasis::new(config.normalized()?)?;
        let cohorts = basis
            .config
            .people
            .map(|_| cohorts::CohortLayout::new(&basis).map(Arc::new))
            .transpose()?;
        let totals = basis.opening_totals(cohorts.as_deref())?;
        let population_rows = basis.population_rows(cohorts.as_deref());
        let initial_actors = (0..population_rows + basis.firms.groups().len())
            .map(|row| basis.generated_actor(cohorts.as_deref(), Row(row)))
            .collect::<ActorRows>();
        let research = basis
            .config
            .research
            .clone()
            .map(|config| research::ResearchConfig::new(config, &initial_actors))
            .transpose()?;
        let finance = basis
            .config
            .finance
            .clone()
            .map(|config| {
                let identities = initial_actors.identities();
                finance::FinanceConfig::new(config, identities, &identities[..population_rows])
            })
            .transpose()?;
        let totals = match &finance {
            Some(finance) => InitialTotals {
                cash: add(totals.cash, finance.initial_cash()?)?,
                ..totals
            },
            None => totals,
        };
        let network =
            RailNetwork::new(basis.config.railway.clone(), &basis.config, &initial_actors)?;
        let layout = network.layout(&basis.config, initial_actors.len());
        let side = basis.config.map_size.div_ceil(basis.config.search_radius);
        (side <= 256 && layout.ring() <= 65)
            .then_some(())
            .context("scenario exceeds transit or spatial capacity")?;
        Ok(Self {
            basis: ScenarioBasis {
                config: ScenarioConfig {
                    research,
                    finance,
                    railway: network.config,
                    ..basis.config
                },
                ..basis
            },
            totals,
            rail_geography: network.geography,
            layout,
            initial_actors: Arc::new(initial_actors),
            cohorts,
        })
    }

    fn with_railway(self, railway: railway::RailwayConfig) -> Result<Self> {
        let network = RailNetwork::new(railway, &self.basis.config, &self.initial_actors)?;
        Ok(Self {
            layout: network.layout(&self.basis.config, self.initial_actors.len()),
            rail_geography: network.geography,
            basis: ScenarioBasis {
                config: ScenarioConfig {
                    railway: network.config,
                    ..self.basis.config
                },
                ..self.basis
            },
            ..self
        })
    }

    pub fn industrial(households: u32, seed: u64, experiment: Experiment) -> Result<Self> {
        IndustrialPopulation {
            households,
            seed,
            experiment,
            detail: None,
        }
        .scenario()
    }

    pub fn for_people(
        people: u32,
        detail: impl Into<Detail>,
        economy: Economy,
        seed: u64,
        experiment: Experiment,
    ) -> Result<Self> {
        let detail = detail.into();
        match economy {
            Economy::Industrial => IndustrialPopulation {
                households: people,
                seed,
                experiment,
                detail: Some(detail),
            }
            .scenario(),
            Economy::Agrarian => {
                let mut config = ScenarioConfig::baseline(people, seed, experiment)?;
                config.people = Some(people);
                config.groups = Some(detail.people);
                config.order_groups = Some(detail.orders);
                Self::new(config)
            }
        }
    }

    pub fn initial(&self) -> Result<State> {
        Opening::new(self).state()
    }

    pub(crate) fn empty_opening_state(&self) -> Result<State> {
        Ok(State {
            day: 0,
            next_identity: self
                .next_identity()
                .context("actor identity capacity exhausted")?,
            actors: self.initial_actors.as_ref().clone(),
            values: StateValues::zeroed(self.fields() * self.actors()),
            initial_cash: 0,
            initial_goods: PerGood::default(),
            research: None,
            people: Vec::new(),
            initial_population: 0,
            ownership: Vec::new(),
            companies: Vec::new(),
            commercial_history: Vec::new(),
            chapters: Vec::new(),
            purses: Vec::new(),
            crews: Vec::new(),
            news: Vec::new(),
            shop_discovery: self.basis.config.behavior.shop_discovery,
            ground: Vec::new(),
            legislation: self.basis.config.legislation,
            bill: None,
        })
    }

    fn agrarian_inputs(&self) -> BTreeSet<Good> {
        let config = &self.basis.config;
        let home_production =
            config.household_production != enterprise::HouseholdProduction::Unavailable;
        let mut inputs = BTreeSet::from([Good::Bread, Good::Tools, Good::Wood, Good::Coal]);
        if home_production {
            inputs.extend([Good::Grain, Good::Flour]);
        }
        for firm in self.initial_actors.firm_indices() {
            let good = self.actor(firm).kind.good().expect("validated firm");
            inputs.extend(good.inputs().into_iter().flatten());
        }
        if let Some(research) = &config.research {
            for lab in &research.labs {
                let Row(firm) = self.row_of(lab.owner).expect("validated lab");
                let good = self.actor(firm).kind.good().expect("validated firm");
                let technique = self.technique(firm);
                inputs.extend(lab.methods.iter().flat_map(|method| {
                    method.recipe(good, technique).inputs.into_iter().flatten()
                }));
            }
        }
        inputs.extend(config.merchants().map(|store| store.good));
        if !config.railway.companies.is_empty() {
            inputs.extend([Good::Coal, Good::Steel, Good::Locomotives]);
        }
        if config.property.is_some() || config.rent.is_some() || home_production {
            inputs.insert(Good::Construction);
        }
        inputs
    }

    pub fn goods_markets(&self) -> Vec<Market> {
        let mut markets: Vec<_> = match self.basis.config.economy {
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
        if self.basis.config.economy == Economy::Industrial {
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

    pub(super) fn merchant(&self, firm: Identity) -> Option<&enterprise::MerchantSite> {
        self.basis.merchants.get(&firm)
    }

    pub fn config(&self) -> &ScenarioConfig {
        &self.basis.config
    }
    pub fn weather(&self, day: u64) -> calendar::Weather {
        let weather = calendar::Weather::on_day(day);
        let harvest = match self.basis.config.household_production {
            enterprise::HouseholdProduction::Available {
                harvest_start,
                harvest_days,
                ..
            } => calendar::HarvestSeason::in_window(weather.date, harvest_start, harvest_days),
            enterprise::HouseholdProduction::Unavailable => weather.harvest,
        };
        calendar::Weather { harvest, ..weather }
    }
    pub fn initial_price(&self, good: Good) -> u32 {
        self.basis.starting_prices.good(good)
    }
    pub fn opening_totals(&self) -> &InitialTotals {
        &self.totals
    }
    pub fn has_resource(&self, good: Good, position: Position) -> bool {
        self.basis.resources.has_resource(good, position)
    }
    pub fn site_areas(&self, good: Good) -> Vec<SiteArea> {
        self.basis.resources.areas(good, self.basis.config.map_size)
    }
    pub fn production_site(&self, good: Good, position: Position) -> ProductionSite {
        self.basis.resources.production_site(good, position)
    }
    pub fn opening_capacity(&self, actor: &Actor) -> u32 {
        match actor.kind {
            ActorKind::Household => 0,
            ActorKind::Firm(good) => self.basis.production.capacity(
                self.config(),
                crate::supply::Business {
                    good,
                    merchant: self.merchant(actor.identity),
                    establishments: actor.establishments.open,
                },
            ),
        }
    }
    pub fn geographic_capacity(&self, actor: &Actor) -> u32 {
        let site = match (actor.kind, self.merchant(actor.identity)) {
            (ActorKind::Firm(good), None) => self.production_site(good, actor.position),
            _ => ProductionSite::UnrestrictedManufacturing,
        };
        match site {
            ProductionSite::ResourceMissing => 0,
            ProductionSite::UnrestrictedManufacturing | ProductionSite::ResourceAvailable => {
                actor.capacity
            }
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
    pub fn demographic_records(&self) -> DemographicRecords {
        match self.basis.config.people {
            Some(_) => DemographicRecords::Cohorts,
            None => DemographicRecords::Registry,
        }
    }
    pub(crate) fn opening_actor(&self, row: usize) -> Option<Actor> {
        self.initial_actors.get(row)
    }
    pub fn opening_firms(&self, row: usize) -> u32 {
        self.opening_actor(row)
            .map_or(0, |actor| actor.establishments.open)
    }
    pub fn population_rows(&self) -> usize {
        self.basis.population_rows(self.cohorts())
    }
    pub fn overflow_purses(&self, inline: usize) -> usize {
        self.cohorts().map_or(0, |layout| layout.overflow(inline))
    }
    pub fn purses(&self, actors: usize) -> usize {
        match self.population_rows() < self.config().population_size() as usize {
            true => actors,
            false => 0,
        }
    }
    pub fn crews(&self, actors: usize) -> usize {
        match self.config().staffs_by_crews() {
            true => self.purses(actors),
            false => 0,
        }
    }
    pub fn firm_rows(&self) -> usize {
        self.basis.firms.groups().len()
    }
    pub fn actors(&self) -> usize {
        self.initial_actors.len()
    }
    pub fn ring(&self) -> usize {
        self.layout.ring()
    }
    pub fn fields(&self) -> usize {
        self.layout.fields()
    }
    pub fn layout(&self) -> StateLayout {
        self.layout
    }
    pub fn rail_geography(&self) -> &railway::RailGeography {
        &self.rail_geography
    }
    pub(super) fn state_len_for(&self, actors: usize) -> usize {
        actors * self.fields()
            + self
                .basis
                .config
                .finance
                .as_ref()
                .map_or(0, finance::FinanceConfig::state_len)
    }
    pub fn fingerprint(&self) -> Result<String> {
        Ok(hex(&Sha256::digest(serde_json::to_vec(
            &self.basis.config,
        )?)))
    }
    pub fn row_of(&self, identity: Identity) -> Option<Row> {
        self.member_row(identity)
            .filter(|&row| self.identity(row) == Some(identity))
    }
    pub(super) fn member_row(&self, identity: Identity) -> Option<Row> {
        match &self.basis.config.population {
            Some(population) => population.source_of(identity),
            None => (1..=u64::from(self.basis.config.population_size())
                + self.basis.firms.len() as u64)
                .contains(&identity.0)
                .then(|| SourceIndex((identity.0 - 1) as usize)),
        }
        .and_then(|source| self.member_source(source))
    }
    pub fn identity(&self, row: Row) -> Option<Identity> {
        self.initial_actors.identities().get(row.0).copied()
    }
    fn next_identity(&self) -> Option<NextIdentity> {
        match &self.basis.config.population {
            Some(population) => population.next_identity(),
            None => NextIdentity::after(
                u64::from(self.basis.config.population_size()) + self.basis.firms.len() as u64,
            ),
        }
    }
    pub(super) fn source(&self, row: Row) -> SourceIndex {
        self.basis.source_of(self.cohorts(), row)
    }
    pub(super) fn row(&self, source: SourceIndex) -> Row {
        self.member_source(source).expect("registered source")
    }
    fn member_source(&self, source: SourceIndex) -> Option<Row> {
        self.basis.row_of(self.cohorts(), source)
    }
    pub fn technique(&self, index: usize) -> Technique {
        let actor = self.actor(index);
        match actor.kind {
            ActorKind::Firm(Good::Flour)
                if self.basis.config.mill_model() == MillModel::Historical
                    && self.merchant(actor.identity).is_none() =>
            {
                food::FlourMill::TraditionalWindmill
                    .recipe(&self.basis.config)
                    .technique
            }
            _ => self.configured_technique(index),
        }
    }

    pub fn configured_technique(&self, index: usize) -> Technique {
        match (
            &self.basis.config.population,
            index.checked_sub(self.population_rows()),
        ) {
            (Some(population), Some(firm))
                if population.firms[firm].good != Good::Railway
                    || population.firms[firm].technique.labor_minutes > 0 =>
            {
                population.firms[firm].technique
            }
            _ => match self.actor(index).kind {
                ActorKind::Firm(Good::Railway) => Technique {
                    labor_minutes: self
                        .basis
                        .config
                        .shifts
                        .railway_minutes()
                        .min(self.basis.config.work_cap),
                    ..Technique::railway()
                },
                ActorKind::Firm(Good::Housing) => {
                    Technique::housing(landlords::DEFAULT_HOUSING_UNITS).expect("housing recipe")
                }
                kind => food::technique(&self.basis.config, kind.good().unwrap_or(Good::Bread)),
            },
        }
    }
    pub fn entry_technique(&self, good: Good) -> Result<Technique> {
        food::entry_technique(&self.basis.config, good)
    }

    pub fn building_minutes(&self) -> Result<u32> {
        self.entry_technique(Good::Construction).map(|building| {
            (building.labor_minutes * building.crew).div_ceil(building.output_ticks)
        })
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
                if self.basis.config.mill_model() == MillModel::Historical
                    && !food::FlourMill::steam_capable(self.unit_crew(index)) =>
            {
                Err(anyhow!("steam milling requires a medium or large mill"))
            }
            Some(method) => self
                .basis
                .config
                .research
                .as_ref()
                .is_some_and(|research| {
                    research
                        .labs
                        .iter()
                        .any(|lab| lab.owner == actor.identity && lab.methods.contains(&method))
                })
                .then(|| food::upgraded_recipe(&self.basis.config, method, good, technique))
                .context("production method is not configured for this firm"),
        }
    }
    pub fn opening_method(&self, index: usize) -> Option<ProductionMethod> {
        let actor = self.actor(index);
        let crew = self.unit_crew(index);
        let historical = self.basis.config.mill_model() == MillModel::Historical;
        self.basis
            .config
            .research
            .iter()
            .flat_map(|research| &research.labs)
            .filter(|lab| lab.owner == actor.identity)
            .flat_map(|lab| lab.methods.iter().filter(|&&method| lab.grants(method)))
            .copied()
            .rfind(|&method| {
                method != ProductionMethod::SteamMilling
                    || !historical
                    || food::FlourMill::steam_capable(crew)
            })
    }

    pub fn machine_tools(&self, index: usize, method: Option<ProductionMethod>) -> u32 {
        let actor = self.actor(index);
        match (actor.kind, self.merchant(actor.identity)) {
            (ActorKind::Firm(Good::Housing | Good::Railway), _)
            | (ActorKind::Household, _)
            | (_, Some(_)) => 0,
            (ActorKind::Firm(_), None) => {
                let crew = self.unit_crew(index).max(1);
                actor.capacity.div_ceil(crew) * crew * industry::Plant::of(method).tools
            }
        }
    }

    pub fn unit_crew(&self, index: usize) -> u32 {
        let actor = self.actor(index);
        let config = &self.basis.config;
        match (config.unit_sizing(), actor.kind) {
            (_, ActorKind::Household) => 0,
            (UnitSizing::Crews, ActorKind::Firm(good)) => self
                .basis
                .production
                .model(self.merchant(actor.identity))
                .unit_crew(good),
            (UnitSizing::Establishments, ActorKind::Firm(_)) => actor.capacity,
        }
    }
    pub(super) fn actor(&self, index: usize) -> Actor {
        self.initial_actors.at(index)
    }
}
