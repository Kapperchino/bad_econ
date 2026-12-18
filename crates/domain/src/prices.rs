use super::{
    ActorKind, Economy, Field, Good, MillModel, PerGood, Position, ScenarioConfig, State,
    calendar::{self, DAYS_PER_YEAR},
    enterprise::{EnterpriseModel, HouseholdProduction, MerchantSite},
    food,
    network::Geometry,
};
use std::ops::Range;

#[derive(Clone, Copy)]
enum FoodPricing {
    Production,
    Configured,
}

struct ProductionCycle {
    work_days: u64,
    output_days: u64,
}

impl ProductionCycle {
    fn new(config: &ScenarioConfig, good: Good) -> Self {
        match config.household_production {
            HouseholdProduction::Available {
                harvest_days: harvest_days @ 1..=364,
                ..
            } if good.is_crop() => {
                let growing_days = calendar::growing_days(harvest_days);
                Self {
                    work_days: u64::from(match (good, config.food) {
                        (Good::Grain, Some(food)) => food.commercial_wheat.paid_days(growing_days),
                        _ => growing_days,
                    }),
                    output_days: u64::from(DAYS_PER_YEAR),
                }
            }
            _ => Self {
                work_days: 1,
                output_days: 1,
            },
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct StartingPrices {
    goods: PerGood<u32>,
    wholesale: PerGood<u32>,
}

impl StartingPrices {
    pub fn production(config: &ScenarioConfig) -> Self {
        Self::new(config, FoodPricing::Production)
    }

    pub fn configured(config: &ScenarioConfig) -> Self {
        Self::new(config, FoodPricing::Configured)
    }

    fn new(config: &ScenarioConfig, pricing: FoodPricing) -> Self {
        let goods = PerGood::from_fn(|good| price(config, good, pricing));
        let wholesale = goods.map(|cost| {
            config
                .distributors
                .iter()
                .map(|site| Self::asking_price(cost, site, config))
                .min()
                .unwrap_or(cost)
        });
        Self { goods, wholesale }
    }

    pub fn wholesale(&self, good: Good) -> u32 {
        self.wholesale[good]
    }

    pub fn good(&self, good: Good) -> u32 {
        self.goods[good]
    }

    pub fn food(&self) -> [u32; 3] {
        [
            self.good(Good::Grain),
            self.good(Good::Flour),
            self.good(Good::Bread),
        ]
    }

    pub fn retail(&self, site: &MerchantSite, config: &ScenarioConfig) -> u32 {
        let cost = if config.stores.iter().any(|store| store.firm == site.firm) {
            self.wholesale(site.good)
        } else {
            self.good(site.good)
        };
        Self::asking_price(cost, site, config)
    }

    pub fn asking_price(cost: u32, site: &MerchantSite, config: &ScenarioConfig) -> u32 {
        let units = u64::from(site.units_per_shift);
        let costs =
            u64::from(cost) * units + u64::from(config.wage) * u64::from(site.handling_minutes);
        (costs * u64::from(1000 + site.margin_per_mille.get()))
            .div_ceil(units * 1000)
            .clamp(
                u64::from(config.minimum_price.get()),
                u64::from(crate::arithmetic::PRICE_LIMIT),
            ) as u32
    }

    pub fn household_daily(&self, config: &ScenarioConfig) -> u64 {
        let members = config.demography.initial_household_members;
        let heat = members * calendar::Weather::default().heating_units_per_person;
        let bread = config
            .merchants()
            .filter(|site| site.good == Good::Bread)
            .map(|site| self.retail(site, config))
            .max()
            .unwrap_or(self.good(Good::Bread));
        u64::from(config.household_need) * u64::from(members) * u64::from(bread)
            + u64::from(heat.div_ceil(2)) * u64::from(self.good(Good::Coal))
            + u64::from(config.rent.map_or(0, |rent| rent.household_daily))
    }
}

struct Offer {
    position: Position,
    price: u64,
}

pub(super) struct OpeningOffers {
    geometry: Geometry,
    sellers: PerGood<Vec<Offer>>,
}

impl OpeningOffers {
    pub fn new(state: &State, config: &ScenarioConfig, firms: Range<usize>) -> Self {
        Self::listing(state, config, firms, |model| {
            model != EnterpriseModel::Store
        })
    }

    pub fn producers(state: &State, config: &ScenarioConfig, firms: Range<usize>) -> Self {
        Self::listing(state, config, firms, |model| {
            model == EnterpriseModel::Producer
        })
    }

    fn listing(
        state: &State,
        config: &ScenarioConfig,
        firms: Range<usize>,
        admitted: impl Fn(EnterpriseModel) -> bool,
    ) -> Self {
        let sellers = PerGood::from_fn(|good| {
            firms
                .clone()
                .filter(|&firm| {
                    state.actors.kind(firm) == ActorKind::Firm(good)
                        && admitted(EnterpriseModel::at(state, firm))
                })
                .map(|firm| Offer {
                    position: state.actors.at(firm).position,
                    price: state.get(Field::Price, firm),
                })
                .collect()
        });
        Self {
            geometry: Geometry {
                map_size: config.map_size,
                search_radius: config.search_radius,
                shipment_speed: config.shipment_speed,
                fare: crate::railway::Carting::of(config.shifts).nominal_fare(config.wage),
                first_firm: firms.start,
            },
            sellers,
        }
    }

    pub fn delivered(&self, buyer: Position, good: Good) -> Option<u64> {
        self.sellers[good]
            .iter()
            .map(|offer| (offer.price, buyer.distance(offer.position)))
            .filter(|&(_, distance)| distance <= self.geometry.search_radius)
            .map(|(price, distance)| price + self.geometry.freight(good, distance))
            .min()
    }
}

pub(super) fn production_price(config: &ScenarioConfig, good: Good) -> u32 {
    price(config, good, FoodPricing::Production)
}

fn price(config: &ScenarioConfig, good: Good, food_pricing: FoodPricing) -> u32 {
    match (config.economy, good, food_pricing) {
        (_, Good::Grain | Good::Flour | Good::Bread, FoodPricing::Configured) => {
            config.prices[good.index()]
        }
        (_, Good::Housing, _) => config.rent.map_or(1, |rent| rent.household_daily),
        (_, Good::Railway, _) => good.initial_price(),
        (_, Good::Fodder, _) => {
            price(config, Good::Grain, food_pricing) * food::WheatHusbandry::FODDER_PRICE_THIRDS / 3
        }
        (Economy::Agrarian, _, _) => good.initial_price(),
        (Economy::Industrial, _, _) => {
            let technique = match (good, config.mill_model()) {
                (Good::Flour, MillModel::Historical) => {
                    food::FlourMill::TraditionalWindmill
                        .recipe(config)
                        .technique
                }
                _ => food::technique(config, good),
            };
            let cycle = ProductionCycle::new(config, good);
            let labor = u64::from(config.wage)
                * u64::from(technique.labor_minutes)
                * u64::from(technique.crew);
            let inputs = good
                .inputs()
                .into_iter()
                .zip(technique.input_ticks.into_array())
                .filter_map(|(input, ticks)| {
                    input.map(|input| {
                        u64::from(price(config, input, food_pricing)) * u64::from(ticks)
                    })
                })
                .sum::<u64>();
            ((labor + inputs) * cycle.work_days * 5)
                .div_ceil(u64::from(technique.output_ticks) * cycle.output_days * 4)
                .min(u64::from(crate::arithmetic::PRICE_LIMIT)) as u32
        }
    }
    .clamp(config.minimum_price.get(), crate::arithmetic::PRICE_LIMIT)
}
