use super::{ScenarioConfig, SourceActor, SourceIndex, generated_firm_identity};
use crate::{
    Actor, ActorKind, ActorRows, Establishments, Identity, InitialTotals, PerGood, Position, Row,
    StateLayout, arithmetic::add, cohorts, employment, enterprise, firms, prices, railway,
    resources, supply,
};
use anyhow::{Context, Result};
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ScenarioBasis {
    pub config: ScenarioConfig,
    pub resources: resources::ResourceGeography,
    pub production: supply::StartingProduction,
    pub starting_prices: prices::StartingPrices,
    pub merchants: BTreeMap<Identity, enterprise::MerchantSite>,
    pub firms: firms::Firms,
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
        let resources = resources::ResourceGeography::new(&config)?;
        let firms = firms::Firms::configured(&config, &resources, &merchants);
        let production = supply::StartingProduction::new(&config, &merchants, firms.groups());
        let initial_employment =
            employment::InitialEmployment::new(&config, &production, &merchants, firms.groups());
        Ok(Self {
            resources,
            starting_prices: prices::StartingPrices::configured(&config),
            firms,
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
        for group in self.firms.groups() {
            let business = supply::Business::of(config, &self.merchants, group);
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
        let actor = self.source_actor(self.source_of(cohorts, row));
        Actor {
            identity: actor.identity,
            position: actor.position,
            kind: actor.kind,
            owner: match actor.kind {
                ActorKind::Household => row,
                ActorKind::Firm(_) => self
                    .row_of(cohorts, actor.owner)
                    .expect("registered source"),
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
        let people = self.config.population_size() as usize;
        match source.0.checked_sub(people) {
            None => SourceActor {
                identity: Identity(source.0 as u64 + 1),
                position: self.home(source),
                kind: ActorKind::Household,
                owner: source,
                capacity: 1,
                establishments: Establishments::NONE,
            },
            Some(firm) => {
                let holder = self.firms.holder(firm).expect("registered firm");
                let group = self.firms.groups()[holder];
                let business = supply::Business::of(&self.config, &self.merchants, &group);
                SourceActor {
                    identity: generated_firm_identity(&self.config, firm),
                    position: self.firms.position(&self.config, &self.resources, firm),
                    kind: ActorKind::Firm(self.firms.firm(firm).good),
                    owner: SourceIndex(self.firms.owner(&self.config, firm)),
                    capacity: self.production.capacity(&self.config, business),
                    establishments: Establishments::opened(group.firms),
                }
            }
        }
    }

    fn home(&self, source: SourceIndex) -> Position {
        let config = &self.config;
        let identity = Identity(source.0 as u64 + 1);
        let position = firms::opening_position(config, identity);
        let farmer = config.household_production != enterprise::HouseholdProduction::Unavailable
            && employment::InitialSettlement::new(config)
                .worker(source)
                .is_none();
        match farmer {
            true => self
                .firms
                .village(u64::from(position.x) * u64::from(config.map_size) + u64::from(position.y))
                .map_or_else(
                    || {
                        self.resources
                            .place(crate::Good::Grain, identity, config, position)
                    },
                    |village| self.firms.position(config, &self.resources, village),
                ),
            false => self
                .initial_employment
                .employer(source)
                .map_or(position, |employer| {
                    let workplace = self.source_actor(employer).position;
                    Position {
                        x: (workplace.x + position.x % 16).min(config.map_size - 1),
                        y: (workplace.y + position.y % 16).min(config.map_size - 1),
                    }
                }),
        }
    }

    pub fn firm_actors(&self) -> impl Iterator<Item = SourceActor> + '_ {
        let people = self.config.population_size() as usize;
        self.firms
            .groups()
            .iter()
            .map(move |group| self.source_actor(SourceIndex(people + group.first)))
    }

    pub(super) fn firm_sites(&self) -> Vec<railway::FirmSite> {
        (0..self.firms.len())
            .map(|firm| {
                let holder = self.firms.holder(firm).expect("registered firm");
                let first = self.firms.groups()[holder].first;
                railway::FirmSite {
                    identity: generated_firm_identity(&self.config, firm),
                    operator: generated_firm_identity(&self.config, first),
                    good: self.firms.firm(firm).good,
                    position: self.firms.position(&self.config, &self.resources, firm),
                }
            })
            .collect()
    }

    pub(super) fn source_of(
        &self,
        cohorts: Option<&cohorts::CohortLayout>,
        row: Row,
    ) -> SourceIndex {
        match row.0.checked_sub(self.population_rows(cohorts)) {
            Some(group) => SourceIndex(
                self.config.population_size() as usize + self.firms.groups()[group].first,
            ),
            None => cohorts.map_or(SourceIndex(row.0), |layout| layout.source(row)),
        }
    }

    pub(super) fn row_of(
        &self,
        cohorts: Option<&cohorts::CohortLayout>,
        source: SourceIndex,
    ) -> Option<Row> {
        match source.0.checked_sub(self.config.population_size() as usize) {
            Some(firm) => self
                .firms
                .holder(firm)
                .map(|group| Row(self.population_rows(cohorts) + group)),
            None => cohorts.map_or(Some(Row(source.0)), |layout| layout.row(source)),
        }
    }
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
