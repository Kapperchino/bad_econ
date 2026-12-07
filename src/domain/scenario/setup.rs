use super::{
    Scenario, ScenarioConfig, ScenarioFeature, SourceActor, SourceIndex, generated_firm_identity,
    generated_good,
};
use crate::{
    arithmetic::{DrawKey, DrawPurpose, add},
    domain::{
        Actor, ActorKind, ActorRows, Economy, Experiment, Good, Identity, InitialTotals, PerGood,
        Position, Row, StateLayout, cohorts, employment, enterprise, finance, prices, railway,
        research, resources, supply,
    },
};
use anyhow::{Context, Result};
use std::{collections::BTreeMap, sync::Arc};

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct GrainMarkets {
    pub sites: BTreeMap<SourceIndex, SourceIndex>,
    pub villages: Vec<SourceIndex>,
}

impl GrainMarkets {
    fn new(
        config: &ScenarioConfig,
        merchants: &BTreeMap<Identity, enterprise::MerchantSite>,
    ) -> Self {
        match (
            config.version.supports(ScenarioFeature::GrainDealers),
            config.economy,
            &config.population,
        ) {
            (true, Economy::Industrial, None) => {
                let rows = |good| {
                    (0..config.firms as usize)
                        .filter(move |&firm| generated_good(config, firm) == good)
                        .map(move |firm| SourceIndex(config.population_size() as usize + firm))
                };
                let dealer = |source: &SourceIndex| merchants.get(&Identity(source.0 as u64 + 1));
                let villages = rows(Good::Grain)
                    .filter(|source| dealer(source).is_some_and(|store| store.good == Good::Grain))
                    .collect();
                let sites = rows(Good::Flour)
                    .zip(rows(Good::Grain))
                    .filter(|(mill, _)| dealer(mill).is_none())
                    .chain(rows(Good::Bread).zip(rows(Good::Grain)))
                    .collect();
                Self { sites, villages }
            }
            _ => Self::default(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ScenarioBasis {
    pub config: ScenarioConfig,
    pub resources: resources::ResourceGeography,
    pub production: supply::StartingProduction,
    pub starting_prices: prices::StartingPrices,
    pub merchants: BTreeMap<Identity, enterprise::MerchantSite>,
    pub grain_markets: GrainMarkets,
    pub initial_employment: employment::InitialEmployment,
}

impl ScenarioBasis {
    fn new(config: ScenarioConfig) -> Result<Self> {
        let merchants = config
            .merchants()
            .cloned()
            .map(|store| (store.firm, store))
            .collect::<BTreeMap<_, _>>();
        (merchants.len() == config.merchants().count())
            .then_some(())
            .context("stores and distributors must have distinct firm identities")?;
        let production = supply::StartingProduction::new(&config, &merchants);
        let initial_employment =
            employment::InitialEmployment::new(&config, &production, &merchants);
        Ok(Self {
            resources: resources::ResourceGeography::new(&config)?,
            starting_prices: prices::StartingPrices::configured(&config),
            grain_markets: GrainMarkets::new(&config, &merchants),
            config,
            production,
            merchants,
            initial_employment,
        })
    }

    fn opening_totals(&self, cohorts: Option<&cohorts::CohortLayout>) -> Result<InitialTotals> {
        let totals = match &self.config.population {
            Some(population) => population.totals()?,
            None => self.generated_totals()?,
        };
        match (cohorts, &self.config.population) {
            (Some(layout), None) => Ok(InitialTotals {
                cash: layout
                    .rows
                    .iter()
                    .try_fold(totals.cash, |total, row| add(total, row.cash))?,
                ..totals
            }),
            _ => Ok(totals),
        }
    }

    fn generated_totals(&self) -> Result<InitialTotals> {
        let config = &self.config;
        let cash_sources = match config.people {
            Some(_) => 0,
            None => config.population_size(),
        };
        let household_cash =
            (0..cash_sources as usize).try_fold(0u128, |total, household| -> Result<u128> {
                Ok(total
                    + u128::from(
                        self.initial_employment
                            .cash(config, SourceIndex(household))?,
                    ))
            })?;
        let mut cash = household_cash;
        let food_reserve = supply::StartingReserves::new(config);
        let mut goods = PerGood::default();
        for stock in food_reserve.household(u64::from(config.population_size())) {
            stock.add_to(&mut goods)?;
        }
        let farmers = employment::InitialSettlement::new(config).farmers(config.population_size());
        if let Some(farm) = supply::StartingFarm::new(config, farmers) {
            for stock in farm.inventory {
                stock.add_to(&mut goods)?;
            }
        }
        for firm in 0..config.firms as usize {
            let good = generated_good(config, firm);
            let merchant = self.merchants.get(&generated_firm_identity(config, firm));
            cash += u128::from(self.production.working_cash(config, merchant)?);
            for stock in self
                .production
                .inventory(config, &food_reserve, good, merchant)
            {
                stock.add_to(&mut goods)?;
            }
        }
        Ok(InitialTotals {
            cash: u64::try_from(cash).context("initial cash exceeds tick capacity")?,
            goods,
        })
    }

    pub fn generated_actor(&self, cohorts: Option<&cohorts::CohortLayout>, row: Row) -> Actor {
        let actor = self.source_actor(source_of(cohorts, row));
        Actor {
            identity: actor.identity,
            position: actor.position,
            kind: actor.kind,
            owner: row_of(cohorts, actor.owner).expect("registered source"),
            capacity: cohorts
                .and_then(|layout| layout.rows.get(row.0))
                .map_or(actor.capacity, |cohort| cohort.count),
        }
    }

    pub fn source_actor(&self, source: SourceIndex) -> SourceActor {
        match &self.config.population {
            Some(population) => population.actor(source),
            None => self.generated_source_actor(source),
        }
    }

    fn generated_source_actor(&self, source: SourceIndex) -> SourceActor {
        let config = &self.config;
        let index = source.0;
        let identity = Identity(index as u64 + 1);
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
                    DrawKey::opening(config.seed, identity, DrawPurpose::ActorPosition).draw();
                Position {
                    x: draw as u32 % config.map_size,
                    y: (draw >> 32) as u32 % config.map_size,
                }
            }
        };
        let merchant = self.merchants.get(&identity);
        let position = match (kind, merchant, self.grain_markets.sites.get(&source)) {
            (ActorKind::Household, _, _) => match (
                config.household_production,
                employment::InitialSettlement::new(config).worker(source),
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
                (enterprise::HouseholdProduction::Available { .. }, None) => {
                    self.resources
                        .place(Good::Grain, identity, config, position)
                }
                _ => match self.initial_employment.employer(source) {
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
            (_, _, Some(&site)) => self.source_actor(site).position,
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
        SourceActor {
            identity,
            position,
            kind,
            owner: SourceIndex(index % config.population_size() as usize),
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

pub(super) fn source_of(cohorts: Option<&cohorts::CohortLayout>, row: Row) -> SourceIndex {
    cohorts.map_or(SourceIndex(row.0), |layout| layout.source(row))
}

pub(super) fn row_of(cohorts: Option<&cohorts::CohortLayout>, source: SourceIndex) -> Option<Row> {
    cohorts.map_or(Some(Row(source.0)), |layout| layout.row(source))
}

struct RailNetwork {
    config: railway::RailwayConfig,
    geography: railway::RailGeography,
}

impl RailNetwork {
    fn new(
        railway: railway::RailwayConfig,
        config: &ScenarioConfig,
        actors: &ActorRows,
    ) -> Result<Self> {
        let railway = railway::RailwayConfig::new(railway, actors, config.map_size)?;
        Ok(Self {
            geography: railway::RailGeography::new(&railway, config.property.as_ref())?,
            config: railway,
        })
    }

    fn layout(&self, config: &ScenarioConfig, actors: usize) -> StateLayout {
        StateLayout::new(
            config.ring(),
            config.commercial_networks.fields()
                + self.geography.blocks(actors) * railway::RailCapacityField::COUNT,
        )
    }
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

    pub(super) fn with_railway(self, railway: railway::RailwayConfig) -> Result<Self> {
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
}
