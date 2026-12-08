mod config;
mod generation;
mod opening;
mod setup;
mod version;

use crate::{
    arithmetic::{add, hex},
    domain::{
        Actor, ActorKind, ActorRows, CohortSizes, Economy, Good, Identity, InitialTotals, Market,
        NextIdentity, PerGood, Position, ProductionMethod, ProductionSite, Row, State, StateLayout,
        Technique, calendar, cohorts, enterprise, finance, food, industry, landlords, railway,
        research,
    },
};
use anyhow::{Context, Result, anyhow};
pub use config::{Experiment, MillModel, ScenarioConfig, StoreNetwork};
use generation::IndustrialPopulation;
pub(super) use generation::{generated_firm_identity, generated_good};
use opening::Opening;
use setup::RailNetwork;
pub(crate) use setup::ScenarioBasis;
use sha2::{Digest, Sha256};
use std::sync::Arc;
pub use version::{SCENARIO_VERSION, ScenarioFeature, ScenarioVersion};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DemographicRecords {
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
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Scenario {
    basis: ScenarioBasis,
    totals: InitialTotals,
    rail_geography: railway::RailGeography,
    layout: StateLayout,
    initial_actors: std::sync::Arc<ActorRows>,
    cohorts: Option<std::sync::Arc<cohorts::CohortLayout>>,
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
        let population_rows = cohorts
            .as_ref()
            .map_or(basis.config.population_size() as usize, |layout| {
                layout.rows.len()
            });
        let initial_actors = (0..population_rows + basis.config.firms as usize)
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
                let identities = initial_actors
                    .iter()
                    .map(|actor| actor.identity)
                    .collect::<Vec<_>>();
                finance::FinanceConfig::new(config, &identities, &identities[..population_rows])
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
            cohorts: None,
        }
        .scenario()
    }

    pub fn for_people(
        people: u32,
        sizes: CohortSizes,
        economy: Economy,
        seed: u64,
        experiment: Experiment,
    ) -> Result<Self> {
        match economy {
            Economy::Industrial => IndustrialPopulation {
                households: people,
                seed,
                experiment,
                cohorts: Some(sizes),
            }
            .scenario(),
            Economy::Agrarian => {
                let mut config = ScenarioConfig::baseline(people, seed, experiment)?;
                config.people = Some(people);
                config.cohort_sizes = sizes;
                Self::new(config)
            }
        }
    }

    pub fn initial(&self) -> Result<State> {
        Opening::new(self).state()
    }

    pub(crate) fn empty_opening_state(&self, next_identity: NextIdentity) -> State {
        State {
            day: 0,
            next_identity,
            actors: self.initial_actors.as_ref().clone(),
            values: vec![0; self.fields() * self.actors()],
            initial_cash: 0,
            initial_goods: PerGood::default(),
            research: None,
            people: Vec::new(),
            initial_population: 0,
            ownership: Vec::new(),
            companies: Vec::new(),
            commercial_history: Vec::new(),
            shop_discovery: self.basis.config.behavior.shop_discovery,
        }
    }

    fn agrarian_inputs(&self) -> std::collections::BTreeSet<Good> {
        let mut inputs =
            std::collections::BTreeSet::from([Good::Bread, Good::Tools, Good::Wood, Good::Coal]);
        if let enterprise::HouseholdProduction::Available { .. } =
            self.basis.config.household_production
        {
            inputs.extend([Good::Grain, Good::Flour]);
        }
        for firm in self.initial_actors.firm_indices() {
            let good = self.actor(firm).kind.good().expect("validated firm");
            inputs.extend(good.inputs().into_iter().flatten());
        }
        if let Some(research) = &self.basis.config.research {
            for lab in &research.labs {
                let Row(firm) = self.row_of(lab.owner).expect("validated lab");
                let good = self.actor(firm).kind.good().expect("validated firm");
                let technique = self.technique(firm);
                inputs.extend(lab.methods.iter().flat_map(|method| {
                    method.recipe(good, technique).inputs.into_iter().flatten()
                }));
            }
        }
        inputs.extend(self.basis.config.merchants().map(|store| store.good));
        if !self.basis.config.railway.companies.is_empty() {
            inputs.extend([Good::Coal, Good::Steel, Good::Locomotives]);
        }
        if self.basis.config.property.is_some()
            || self.basis.config.rent.is_some()
            || matches!(
                self.basis.config.household_production,
                enterprise::HouseholdProduction::Available { .. }
            )
        {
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
    pub(crate) fn initial_price(&self, good: Good) -> u32 {
        self.basis.starting_prices.good(good)
    }
    pub fn opening_totals(&self) -> &InitialTotals {
        &self.totals
    }
    pub fn has_resource(&self, good: Good, position: Position) -> bool {
        self.basis.resources.has_resource(good, position)
    }
    pub fn production_site(&self, good: Good, position: Position) -> ProductionSite {
        self.basis.resources.production_site(good, position)
    }
    pub fn geographic_capacity(&self, actor: &Actor) -> u32 {
        match actor.kind {
            ActorKind::Household => actor.capacity,
            ActorKind::Firm(good) => self.firm_geographic_capacity(actor, good),
        }
    }
    fn firm_geographic_capacity(&self, actor: &Actor, good: Good) -> u32 {
        match self.merchant(actor.identity) {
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
        match self.basis.config.people {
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
            .map_or(self.basis.config.population_size() as usize, |layout| {
                layout.rows.len()
            })
    }
    pub fn actors(&self) -> usize {
        self.population_rows() + self.basis.config.firms as usize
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
    pub(crate) fn initial_actors(&self) -> &ActorRows {
        &self.initial_actors
    }
    pub fn state_len(&self) -> usize {
        self.state_len_for(self.actors())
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
            None => (1..=u64::from(self.basis.config.population_size() + self.basis.config.firms))
                .contains(&identity.0)
                .then(|| SourceIndex((identity.0 - 1) as usize)),
        }
        .and_then(|source| self.member_source(source))
    }
    pub fn identity(&self, row: Row) -> Option<Identity> {
        self.initial_actors.identities().get(row.0).copied()
    }
    pub fn next_identity(&self) -> Option<NextIdentity> {
        match &self.basis.config.population {
            Some(population) => population.next_identity(),
            None => NextIdentity::after(u64::from(
                self.basis.config.population_size() + self.basis.config.firms,
            )),
        }
    }
    pub(super) fn source(&self, row: Row) -> SourceIndex {
        setup::source_of(self.cohorts(), row)
    }
    pub(super) fn row(&self, source: SourceIndex) -> Row {
        self.member_source(source).expect("registered source")
    }
    fn member_source(&self, source: SourceIndex) -> Option<Row> {
        setup::row_of(self.cohorts(), source)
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

    pub(crate) fn configured_technique(&self, index: usize) -> Technique {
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
            _ if self.actor(index).kind == ActorKind::Firm(Good::Railway) => Technique {
                labor_minutes: Technique::railway()
                    .labor_minutes
                    .min(self.basis.config.work_cap),
                ..Technique::railway()
            },
            _ if self.actor(index).kind == ActorKind::Firm(Good::Housing) => {
                Technique::housing(landlords::DEFAULT_HOUSING_UNITS).expect("housing recipe")
            }
            _ => food::technique(
                &self.basis.config,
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
                if self.basis.config.mill_model() == MillModel::Historical
                    && actor.capacity < food::FlourMill::MEDIUM_CAPACITY =>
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
    pub(super) fn actor(&self, index: usize) -> Actor {
        self.initial_actors
            .get(index)
            .unwrap_or_else(|| self.basis.generated_actor(self.cohorts(), Row(index)))
    }
}
