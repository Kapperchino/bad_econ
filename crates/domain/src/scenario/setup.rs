use super::{
    ScenarioConfig, ScenarioFeature, SourceActor, SourceIndex, generated_firm_identity,
    generated_good,
};
use crate::{
    Actor, ActorKind, ActorRows, Economy, Establishments, Experiment, Good, Identity,
    InitialTotals, PerGood, Position, Row, StateLayout,
    arithmetic::{DrawKey, DrawPurpose, add},
    cohorts, employment, enterprise, prices, railway, resources, supply,
};
use anyhow::{Context, Result};
use std::collections::{BTreeMap, BTreeSet};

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
                    (0..config.firm_rows() as usize)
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

fn dealer_sites(config: &ScenarioConfig) -> BTreeMap<SourceIndex, SourceIndex> {
    match (config.economy, &config.population) {
        (Economy::Industrial, None) => {
            let firms = config.firm_rows() as usize;
            let source = |firm: usize| SourceIndex(config.population_size() as usize + firm);
            let identity = |firm: usize| generated_firm_identity(config, firm);
            let dealers = config
                .distributors
                .iter()
                .map(|site| site.firm)
                .collect::<BTreeSet<_>>();
            let merchants = config
                .merchants()
                .map(|site| site.firm)
                .collect::<BTreeSet<_>>();
            let stores = (0..firms)
                .filter(|&firm| {
                    merchants.contains(&identity(firm)) && !dealers.contains(&identity(firm))
                })
                .collect::<Vec<_>>();
            Good::ALL
                .into_iter()
                .filter(|good| !matches!(good, Good::Grain | Good::Bread))
                .flat_map(|good| {
                    let placed = (0..firms)
                        .filter(|&firm| {
                            generated_good(config, firm) == good
                                && dealers.contains(&identity(firm))
                        })
                        .collect::<Vec<_>>();
                    let users = (0..firms)
                        .filter(|&firm| {
                            !merchants.contains(&identity(firm))
                                && generated_good(config, firm).inputs().contains(&Some(good))
                        })
                        .collect::<Vec<_>>();
                    let buyers = match users.is_empty() {
                        true => stores.clone(),
                        false => users,
                    };
                    placed
                        .iter()
                        .enumerate()
                        .filter(|_| !buyers.is_empty())
                        .map(|(rank, &dealer)| {
                            (
                                source(dealer),
                                source(buyers[rank * buyers.len() / placed.len()]),
                            )
                        })
                        .collect::<Vec<_>>()
                })
                .collect()
        }
        _ => BTreeMap::new(),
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
    pub dealer_sites: BTreeMap<SourceIndex, SourceIndex>,
    pub initial_employment: employment::InitialEmployment,
}

impl ScenarioBasis {
    pub(super) fn new(config: ScenarioConfig) -> Result<Self> {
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
            dealer_sites: dealer_sites(&config),
            config,
            production,
            merchants,
            initial_employment,
        })
    }

    pub(super) fn population_rows(&self, cohorts: Option<&cohorts::CohortLayout>) -> usize {
        cohorts.map_or(self.config.population_size() as usize, |layout| {
            layout.rows.len()
        })
    }

    pub(super) fn opening_totals(
        &self,
        cohorts: Option<&cohorts::CohortLayout>,
    ) -> Result<InitialTotals> {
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
        let mut cash = (0..cash_sources as usize)
            .map(|household| {
                self.initial_employment
                    .cash(config, SourceIndex(household))
                    .map(u128::from)
            })
            .sum::<Result<u128>>()?;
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
        for firm in 0..config.firm_rows() as usize {
            let business = supply::Business::generated(config, &self.merchants, firm);
            cash += u128::from(self.production.working_cash(config, business)?);
            cash += u128::from(
                self.production
                    .foreign_trade(config, &self.starting_prices, business)
                    .credit,
            );
            for stock in self.production.inventory(config, &food_reserve, business) {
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
            owner: match actor.kind {
                ActorKind::Household => row,
                ActorKind::Firm(_) => row_of(cohorts, actor.owner).expect("registered source"),
            },
            capacity: cohorts
                .and_then(|layout| layout.rows.get(row.0))
                .map_or(actor.capacity, |cohort| cohort.count),
            establishments: actor.establishments,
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
        let site = self
            .grain_markets
            .sites
            .get(&source)
            .or_else(|| self.dealer_sites.get(&source));
        let position = match (kind, merchant, site) {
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
        let firm = index.checked_sub(config.population_size() as usize);
        SourceActor {
            identity,
            position,
            kind,
            owner: SourceIndex(index % config.population_size() as usize),
            capacity: firm.map_or(1, |firm| {
                let business = supply::Business::generated(config, &self.merchants, firm);
                self.production.capacity(config, business)
            }),
            establishments: firm.map_or(Establishments::NONE, |firm| {
                Establishments::opened(config.establishments(firm))
            }),
        }
    }
}

pub(super) fn source_of(cohorts: Option<&cohorts::CohortLayout>, row: Row) -> SourceIndex {
    cohorts.map_or(SourceIndex(row.0), |layout| layout.source(row))
}

pub(super) fn row_of(cohorts: Option<&cohorts::CohortLayout>, source: SourceIndex) -> Option<Row> {
    cohorts.map_or(Some(Row(source.0)), |layout| layout.row(source))
}

pub(super) struct RailNetwork {
    pub(super) config: railway::RailwayConfig,
    pub(super) geography: railway::RailGeography,
}

impl RailNetwork {
    pub(super) fn new(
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

    pub(super) fn layout(&self, config: &ScenarioConfig, actors: usize) -> StateLayout {
        StateLayout::new(
            config.ring(),
            config.commercial_networks.fields()
                + self.geography.blocks(actors) * railway::RailCapacityField::COUNT,
        )
    }
}
