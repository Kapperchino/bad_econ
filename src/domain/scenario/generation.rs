use super::{Experiment, Scenario, ScenarioConfig};
use crate::{
    arithmetic::add,
    domain::{
        ActorKind, CohortSizes, Economy, Field, Good, HouseholdLiquidity, Identity, PerMille,
        ProductionMethod, RentPolicy, Row, State, Technology, employment, enterprise, food, prices,
        railway, research, supply,
    },
};
use anyhow::{Context, Result, anyhow};

impl Scenario {
    pub fn industrial(households: u32, seed: u64, experiment: Experiment) -> Result<Self> {
        Self::industrial_population(households, seed, experiment, None)
    }

    pub fn for_people(
        people: u32,
        sizes: CohortSizes,
        economy: Economy,
        seed: u64,
        experiment: Experiment,
    ) -> Result<Self> {
        match economy {
            Economy::Industrial => {
                Self::industrial_population(people, seed, experiment, Some(sizes))
            }
            Economy::Agrarian => {
                let mut config = ScenarioConfig::baseline(people, seed, experiment)?;
                config.people = Some(people);
                config.cohort_sizes = sizes;
                Self::new(config)
            }
        }
    }

    fn industrial_population(
        households: u32,
        seed: u64,
        experiment: Experiment,
        cohorts: Option<CohortSizes>,
    ) -> Result<Self> {
        if cohorts.is_none() && !ScenarioConfig::HOUSEHOLDS.contains(&households) {
            Err(anyhow!("legacy household count must be in 1..=1000000"))?;
        }
        let mut config = ScenarioConfig::baseline(households, seed, experiment)?;
        config.people = cohorts.map(|_| households);
        config.cohort_sizes = cohorts.unwrap_or_default();
        config.economy = Economy::Industrial;
        config.commercial_networks = enterprise::CommercialNetworks::Enabled;
        config.rent = Some(RentPolicy::default());
        let transport_scale = config.map_size / 1000;
        config.search_radius *= transport_scale;
        config.commute_speed *= transport_scale;
        config.shipment_speed = match experiment {
            Experiment::Transport => 50,
            _ => 100,
        } * transport_scale;
        config.demography.initial_household_members = match cohorts {
            Some(_) => 1,
            None => 3,
        };
        config.household_production = enterprise::HouseholdProduction::industrial();
        config.firms = config.firms.max(3 * Good::COUNT as u32);
        config.capacity = 1000u32.max(households.div_ceil(100_000)).min(10_000);
        config.firm_cash = 1_000_000;
        config.reserve = config.firm_cash;
        config.coverage = 6;
        config.producer_buffer_days = Some(2);
        config.buffer_days = match experiment {
            Experiment::Shortage => 0,
            _ => 6,
        };
        config.packet_minutes = 20;
        config.packet_output = 20;
        config.durable_packet_output = Some(1);
        config.wage = 12;
        config.household_cash = 7
            * (u64::from(config.household_need)
                * u64::from(config.demography.initial_household_members)
                * u64::from(food::FoodPolicy::PRICES[2])
                + u64::from(config.rent.map_or(0, |rent| rent.household_daily)));
        config.food = Some(food::FoodPolicy::industrial());
        if let enterprise::HouseholdProduction::Available {
            annual_yield_per_plot,
            ..
        } = &mut config.household_production
        {
            *annual_yield_per_plot = food::FoodPolicy::default().wheat_kg_per_hectare;
        }
        config.prices = prices::StartingPrices::production(&config).food();
        config.household_liquidity = HouseholdLiquidity::PaycheckToPaycheck;
        config.behavior.price_response = PerMille::WHOLE;
        let commercial_farm_spacing = employment::InitialSettlement::new(&config).spacing();
        let mut grain_businesses = 0usize;
        (config.stores, config.distributors) = (0..config.firms)
            .map(|firm| (firm, generated_good(&config, firm as usize)))
            .filter(|&(firm, good)| match good {
                Good::Bread => firm % 3 == 0 || firm % 6 == 1,
                Good::Grain => {
                    let merchant = !grain_businesses.is_multiple_of(commercial_farm_spacing);
                    grain_businesses += 1;
                    merchant
                }
                _ => false,
            })
            .map(|(firm, good)| enterprise::MerchantSite {
                firm: Identity(u64::from(households + firm + 1)),
                good,
                handling_minutes: 5,
                units_per_shift: 24,
                reserve_days: match good {
                    Good::Grain => crate::domain::calendar::DAYS_PER_YEAR,
                    _ if firm % 3 == 0 => 3,
                    _ => config.coverage,
                },
                margin_per_mille: PerMille::literal(250),
            })
            .partition(|site| {
                site.good == Good::Bread
                    && (site.firm.0 - u64::from(households) - 1).is_multiple_of(3)
            });
        let labs = (0..config.firms.min(households))
            .filter(|&firm| {
                !matches!(
                    generated_good(&config, firm as usize),
                    Good::Housing | Good::Railway
                ) && !config
                    .merchants()
                    .any(|store| store.firm == Identity(u64::from(households + firm + 1)))
            })
            .map(|firm| research::ResearchLab {
                owner: Identity(u64::from(households + firm + 1)),
                researcher: Identity(u64::from(firm + 1)),
                discovered: 0,
                mastered: 0,
                permitted: 31,
                adopted: 0,
                consent: research::Consent::Granted,
                production_requirements: 0,
                adoption: research::AdoptionPolicy::MasterAndAdoptPermitted,
                methods: ProductionMethod::for_good(generated_good(&config, firm as usize)),
                projects: Technology::ALL
                    .into_iter()
                    .enumerate()
                    .map(|(index, technology)| research::ResearchProject {
                        identity: research::ProjectIdentity(
                            10_000_000 + u64::from(firm) * 5 + index as u64,
                        ),
                        prerequisites: technology.prerequisites().bits(),
                        outcomes: technology as u32,
                        inputs: [0; Good::COUNT],
                        labor_minutes: 30,
                        minimum_effort: 30_000,
                        pioneer_effort: 60_000,
                        capacity: 1000,
                        relatedness: 500,
                        shape: 1,
                        exposure: 0,
                        exposure_signal: 50,
                    })
                    .collect(),
            })
            .collect();
        config.research = Some(research::ResearchConfig {
            labs,
            ..Default::default()
        });
        let scenario = Self::new(config)?;
        let railway = railway::RailwayConfig::generated(
            &scenario.initial_actors,
            scenario.basis.config.map_size,
        );
        scenario.with_railway(railway)
    }

    pub(super) fn generated(&self) -> Result<State> {
        let actors = self.actors();
        let config = &self.basis.config;
        let food_reserve = supply::StartingReserves::new(config);
        let settlement = employment::InitialSettlement::new(config);
        let mut state = self.empty_opening_state(
            self.next_identity()
                .context("actor identity capacity exhausted")?,
        );
        (0..actors).try_for_each(|actor| -> Result<()> {
            let entry = state.actors.at(actor);
            let kind = entry.kind;
            let merchant = self.merchant(entry.identity);
            let cash = match kind {
                ActorKind::Household => match &self.cohorts {
                    Some(layout) => layout.rows[actor].cash,
                    None => self
                        .basis
                        .initial_employment
                        .cash(config, self.source(Row(actor)))?,
                },
                ActorKind::Firm(_) => self.basis.production.working_cash(config, merchant)?,
            };
            state.set(Field::Cash, actor, cash);
            let farmers = match (kind, &self.cohorts) {
                (ActorKind::Household, Some(layout)) => Some(layout.rows[actor].farmers),
                (ActorKind::Household, None) => Some(u32::from(
                    settlement.worker(self.source(Row(actor))).is_none(),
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
                    for stock in
                        self.basis
                            .production
                            .inventory(config, &food_reserve, output, merchant)
                    {
                        stock.seed(&mut state, actor)?;
                    }
                    state.set(
                        Field::Price,
                        actor,
                        u64::from(match merchant {
                            Some(store) => self.basis.starting_prices.retail(store, config),
                            None => self.initial_price(output),
                        }),
                    );
                    state.set(
                        Field::Demand,
                        actor,
                        match config.economy {
                            Economy::Agrarian => {
                                u64::from(entry.capacity) * u64::from(config.packet_output)
                            }
                            Economy::Industrial => self.basis.production.daily(output, merchant),
                        },
                    );
                }
            }
            state.initial_cash = add(state.initial_cash, cash)?;
            Ok(())
        })?;
        Ok(state)
    }
}

pub(crate) fn generated_firm_identity(config: &ScenarioConfig, firm: usize) -> Identity {
    Identity(u64::from(config.population_size()) + firm as u64 + 1)
}

pub(crate) fn generated_good(config: &ScenarioConfig, firm: usize) -> Good {
    match config.economy {
        Economy::Agrarian => Good::ALL[firm % 3],
        Economy::Industrial => match firm {
            index if index < Good::COUNT => Good::ALL[index],
            _ => match (firm - Good::COUNT) % 20 {
                0..=3 => Good::Grain,
                4..=7 => Good::Flour,
                8..=11 => Good::Bread,
                slot => {
                    Good::ALL[3 + ((firm - Good::COUNT) / 20 * 8 + slot - 12) % (Good::COUNT - 3)]
                }
            },
        },
    }
}
