use super::{
    Economy, Field, Good, Identity, MillModel, PerGood, ScenarioConfig, ScenarioFeature, State,
    StoreNetwork, Technique, calendar,
    employment::InitialSettlement,
    enterprise::{EnterpriseModel, HouseholdProduction, MerchantSite},
    firms::FirmGroup,
    food,
    occupations::Occupation,
    property, railway,
    scenario::{generated_firm_identity, generated_good},
};
use crate::arithmetic::accumulate;
use crate::shifts::ShiftLengths;
use anyhow::Result;
use std::collections::{BTreeMap, BTreeSet};

pub(super) struct StartingReserves {
    household_stock: u64,
    coal: u64,
    wood: u64,
    economy: Economy,
    days: u32,
    buffer_days: u32,
    food: Option<food::FoodPolicy>,
}

impl StartingReserves {
    pub fn new(config: &ScenarioConfig) -> Self {
        let delivery_days = config.search_radius.div_ceil(config.shipment_speed).max(1);
        let days = match config.buffer_days {
            0 => 0,
            _ => config.buffer_days.max(config.coverage + delivery_days),
        };
        let heat = config.demography.initial_household_members
            * calendar::Weather::default().heating_units_per_person;
        Self {
            household_stock: u64::from(config.household_need)
                * u64::from(config.demography.initial_household_members)
                * u64::from(days)
                * config.food.map_or(1, |food| food.reserve_portions(config)),
            coal: u64::from(heat / 2) * u64::from(days),
            wood: u64::from(heat % 2) * u64::from(days),
            economy: config.economy,
            days,
            buffer_days: config.buffer_days,
            food: config.food,
        }
    }

    pub fn bread(&self) -> u64 {
        self.household_stock
    }

    pub fn household(&self, members: u64) -> impl Iterator<Item = StartingStock> + use<> {
        let wants = match self.economy {
            Economy::Industrial => members,
            Economy::Agrarian => 0,
        };
        [
            StartingStock {
                good: Good::Coal,
                units: self.coal * members,
            },
            StartingStock {
                good: Good::Wood,
                units: self.wood * members,
            },
            StartingStock {
                good: Good::Bread,
                units: self.household_stock * members,
            },
        ]
        .into_iter()
        .chain(
            Good::ALL
                .into_iter()
                .filter(|good| good.consumption_interval() > 1 && good.luxury_basic().is_none())
                .map(move |good| StartingStock { good, units: wants }),
        )
    }

    fn inputs(&self, output: Good, daily: u64, share: InputShare) -> u64 {
        let days = match output {
            Good::Flour | Good::Bread => self.days,
            _ => self.buffer_days,
        };
        share.required(self.food, output, daily * u64::from(days))
    }
}

#[derive(Clone, Copy)]
struct InputShare {
    good: Good,
    ticks: u32,
    output_ticks: u32,
}

impl InputShare {
    fn of(technique: Technique, output: Good) -> impl Iterator<Item = Self> {
        output
            .inputs()
            .into_iter()
            .zip(technique.input_ticks.into_array())
            .filter_map(move |(input, ticks)| {
                input.map(|good| Self {
                    good,
                    ticks,
                    output_ticks: technique.output_ticks,
                })
            })
    }

    fn required(self, food: Option<food::FoodPolicy>, output: Good, quantity: u64) -> u64 {
        match (food, output) {
            (Some(food), Good::Flour | Good::Bread) => food.inputs(output, quantity),
            _ => (quantity * u64::from(self.ticks)).div_ceil(u64::from(self.output_ticks.max(1))),
        }
    }
}

pub(super) struct ForeignTrade {
    pub orders: u64,
    pub price: u64,
    pub credit: u64,
}

impl ForeignTrade {
    const CREDIT_DAYS: u64 = 3_650;
    const CLOSED: Self = Self {
        orders: 0,
        price: 0,
        credit: 0,
    };

    fn new(orders: u64, price: u64) -> Self {
        Self {
            orders,
            price,
            credit: orders * price * Self::CREDIT_DAYS,
        }
    }
}

pub(super) struct StartingStock {
    good: Good,
    units: u64,
}

impl StartingStock {
    pub fn add_to(&self, goods: &mut PerGood<u64>) -> Result<()> {
        accumulate(&mut goods[self.good], self.units)
    }

    pub fn seed(&self, state: &mut State, actor: usize) -> Result<()> {
        state.set(Field::inventory(self.good), actor, self.units);
        self.add_to(&mut state.initial_goods)
    }
}

pub(super) struct StartingFarm {
    pub plots: u64,
    pub inventory: [StartingStock; 3],
}

impl StartingFarm {
    pub fn new(config: &ScenarioConfig, farmers: u32) -> Option<Self> {
        match config.household_production {
            HouseholdProduction::Available {
                annual_yield_per_plot,
                ..
            } => {
                let farmers = u64::from(farmers);
                let plots = InitialSettlement::new(config).plots(config, farmers);
                let grain = u64::from(annual_yield_per_plot) * plots;
                Some(Self {
                    plots,
                    inventory: [
                        StartingStock {
                            good: Good::Grain,
                            units: grain,
                        },
                        StartingStock {
                            good: Good::Fodder,
                            units: grain * u64::from(food::WheatHusbandry::FODDER_PER_WHEAT),
                        },
                        StartingStock {
                            good: Good::Tools,
                            units: farmers,
                        },
                    ],
                })
            }
            HouseholdProduction::Unavailable => None,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Business<'a> {
    pub good: Good,
    pub merchant: Option<&'a MerchantSite>,
    pub establishments: u32,
}

impl<'a> Business<'a> {
    pub fn of(
        config: &ScenarioConfig,
        merchants: &'a BTreeMap<Identity, MerchantSite>,
        group: &FirmGroup,
    ) -> Self {
        Self {
            good: generated_good(config, group.first),
            merchant: merchants.get(&generated_firm_identity(config, group.first)),
            establishments: group.firms,
        }
    }

    fn together(self, each: u64) -> u64 {
        each * u64::from(self.establishments)
    }
}

#[derive(Clone, Copy)]
struct Scale {
    numerator: u64,
    denominator: u64,
}

impl Scale {
    const UNCHANGED: Self = Self {
        numerator: 1,
        denominator: 1,
    };

    fn of(self, quantity: u64) -> u64 {
        (quantity * self.numerator).div_ceil(self.denominator)
    }
}

struct Staffing {
    scales: PerGood<Scale>,
}

impl Staffing {
    fn new(config: &ScenarioConfig, firms: &PerGood<u32>, demand: &StartingDemand) -> Self {
        let positions =
            PerGood::from_fn(|good| Self::positions(config, good, firms[good], demand.daily[good]));
        let scales = match InitialSettlement::new(config)
            .tradespeople(config, positions[Good::Grain])
        {
            Some(tradespeople) => PerGood::from_fn(|good| {
                Occupation::supplied_by(good).map_or(Scale::UNCHANGED, |occupation| Scale {
                    numerator: occupation.workers(tradespeople).max(1),
                    denominator: Good::ALL
                        .into_iter()
                        .filter(|&other| {
                            Occupation::supplied_by(other) == Some(occupation) && !other.is_crop()
                        })
                        .map(|other| positions[other])
                        .sum::<u64>()
                        .max(1),
                })
            }),
            None => PerGood::from_fn(|_| Scale::UNCHANGED),
        };
        Self { scales }
    }

    fn positions(config: &ScenarioConfig, good: Good, firms: u32, daily: u64) -> u64 {
        let firms = u64::from(firms);
        match good {
            Good::Railway => firms * u64::from(railway::DEFAULT_CREW_CAPACITY),
            _ => {
                let technique = food::technique(config, good);
                firms
                    * daily
                        .div_ceil(firms.max(1))
                        .div_ceil(u64::from(technique.output_ticks.max(1)))
                    * u64::from(technique.crew)
            }
        }
    }

    fn sized(&self, good: Good, quantity: u64) -> u64 {
        self.scales[good].of(quantity)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct StartingProduction {
    pub capacities: PerGood<u32>,
    daily: PerGood<u64>,
    distributor_daily: PerGood<u64>,
    store_ids: BTreeSet<Identity>,
    general_warehouses: u64,
    store_shelves: PerGood<u64>,
    warehouse_shelves: PerGood<u64>,
    stocks: PerGood<u64>,
    foreign: PerGood<u64>,
}

impl StartingProduction {
    pub fn new(
        config: &ScenarioConfig,
        merchants: &BTreeMap<Identity, MerchantSite>,
        firms: &[FirmGroup],
    ) -> Self {
        let mut firm_counts = PerGood::<u32>::default();
        let mut sizes = BTreeMap::<Identity, u64>::new();
        for group in firms {
            let business = Business::of(config, merchants, group);
            match business.merchant {
                Some(site) => {
                    sizes.insert(site.firm, business.establishments.into());
                }
                None => firm_counts[business.good] += business.establishments,
            }
        }
        let size = |site: &MerchantSite| sizes.get(&site.firm).copied().unwrap_or(1);
        let demand = StartingDemand::new(config);
        let staffing = Staffing::new(config, &firm_counts, &demand);
        let mut distributor_counts = PerGood::<u64>::default();
        for store in &config.distributors {
            distributor_counts[store.good] += size(store);
        }
        let grain_dealers = distributor_counts[Good::Grain];
        let household_grain = match grain_dealers {
            0 => 0,
            _ => demand.household_grain,
        };
        let daily = PerGood::from_fn(|good| {
            let required = staffing.sized(good, demand.daily[good]);
            match good {
                Good::Railway => staffing.sized(good, u64::from(railway::DEFAULT_CREW_CAPACITY)),
                Good::Grain => required
                    .saturating_sub(household_grain)
                    .div_ceil(u64::from(firm_counts[good].max(1))),
                _ => required.div_ceil(u64::from(firm_counts[good].max(1))),
            }
            .max(1)
        });
        let feed = u64::from(firm_counts[Good::Railway])
            * daily[Good::Railway]
            * u64::from(railway::CART_FEED_PER_SHIFT);
        let carried = |good: Good| {
            good.by_product_of()
                .map(|source| feed.div_ceil(distributor_counts[source].max(1)).max(1))
        };
        let distributor_daily = PerGood::from_fn(|good| {
            carried(good).unwrap_or_else(|| {
                match (
                    good,
                    household_grain,
                    config.version.supports(ScenarioFeature::DistributorDemand),
                ) {
                    (Good::Grain, 1.., _) => household_grain.div_ceil(grain_dealers),
                    (_, _, true) => staffing
                        .sized(good, demand.daily[good])
                        .div_ceil(distributor_counts[good].max(1))
                        .max(1),
                    _ => daily[good],
                }
            })
        });
        let production = PerGood::from_fn(|good| {
            match good {
                Good::Grain => demand
                    .production(good)
                    .saturating_sub((household_grain * 5).div_ceil(4)),
                _ => staffing.sized(good, demand.production(good)),
            }
            .div_ceil(u64::from(firm_counts[good].max(1)))
            .max(1)
        });
        let capacities = PerGood::from_fn(|good| match (good, config.economy) {
            (Good::Housing | Good::Fodder, _) => 0,
            (Good::Railway, _) => daily[Good::Railway] as u32,
            (_, Economy::Agrarian) => config.capacity,
            (_, Economy::Industrial) => {
                let crew = EnterpriseModel::Producer.unit_crew(good);
                let output = match (good, config.mill_model()) {
                    (Good::Flour, MillModel::Historical) => {
                        food::FlourMill::TowerWindmill.daily_flour_kg()
                    }
                    _ => {
                        let technique = food::technique(config, good);
                        crew * technique.output_ticks / technique.crew
                    }
                };
                whole_units(
                    production[good].div_ceil(u64::from(output)),
                    crew,
                    config.firm_capacity(),
                )
            }
        });
        let stocks = PerGood::from_fn(|good| match (good, config.economy) {
            (Good::Railway, _) => 0,
            (good, _) if good.is_crop() => {
                production[good]
                    * match config.buffer_days {
                        0 => 0,
                        _ => u64::from(calendar::DAYS_PER_YEAR),
                    }
            }
            (_, Economy::Agrarian) => {
                u64::from(config.capacity)
                    * u64::from(config.packet_output)
                    * u64::from(config.buffer_days)
            }
            (_, Economy::Industrial) => {
                daily[good]
                    * u64::from(
                        config
                            .producer_buffer_days
                            .unwrap_or(config.buffer_days)
                            .min(config.coverage.saturating_sub(1)),
                    )
            }
        });
        let general_warehouses = config
            .distributors
            .iter()
            .filter(|site| site.good != Good::Grain)
            .map(size)
            .sum::<u64>();
        let shelves = |count: u64| {
            demand.household.map(|units| match count {
                0 => 0,
                _ => units.div_ceil(count),
            })
        };
        Self {
            store_ids: config.stores.iter().map(|site| site.firm).collect(),
            store_shelves: shelves(config.stores.iter().map(size).sum()),
            general_warehouses,
            warehouse_shelves: shelves(match general_warehouses {
                0 => config.distributors.iter().map(size).sum(),
                count => count,
            }),
            capacities,
            daily,
            distributor_daily,
            stocks,
            foreign: PerGood::from_fn(|good| match distributor_counts[good] {
                0 => 0,
                count => staffing.sized(good, demand.foreign[good]).div_ceil(count),
            }),
        }
    }

    pub fn foreign_trade(
        &self,
        config: &ScenarioConfig,
        prices: &super::prices::StartingPrices,
        business: Business<'_>,
    ) -> ForeignTrade {
        let Business { good, merchant, .. } = business;
        match (merchant, self.model(merchant)) {
            (Some(site), EnterpriseModel::Distributor) => ForeignTrade::new(
                business.together(self.foreign[good]),
                u64::from(prices.retail(site, config)),
            ),
            _ => ForeignTrade::CLOSED,
        }
    }

    pub fn opening_workers(&self, config: &ScenarioConfig, business: Business<'_>) -> u64 {
        let Business { good, merchant, .. } = business;
        business.together(match (merchant, good) {
            (Some(store), _) => self
                .typical_daily(good, merchant)
                .div_ceil(u64::from(store.units_per_shift))
                .clamp(1, u64::from(config.firm_capacity())),
            (None, Good::Railway) => self.daily[good],
            (None, _) => {
                let technique = food::technique(config, good);
                (self.daily[good]
                    .div_ceil(u64::from(technique.output_ticks))
                    .max(1)
                    * u64::from(technique.crew))
                .min(u64::from(self.capacities[good]))
            }
        })
    }

    pub fn daily(&self, business: Business<'_>) -> u64 {
        business.together(self.typical_daily(business.good, business.merchant))
    }

    fn typical_daily(&self, good: Good, merchant: Option<&MerchantSite>) -> u64 {
        match merchant {
            Some(site) if self.store_ids.contains(&site.firm) => self.store_shelves[good].max(1),
            Some(_) => self.distributor_daily[good],
            None => self.daily[good],
        }
    }

    pub fn shelf_demand(&self, config: &ScenarioConfig, site: &MerchantSite) -> PerGood<u64> {
        match (config.store_network(), self.store_ids.contains(&site.firm)) {
            (StoreNetwork::Separate, true) => self.store_shelves,
            (StoreNetwork::Separate, false)
                if site.good != Good::Grain || self.general_warehouses == 0 =>
            {
                self.warehouse_shelves
            }
            _ => PerGood::default(),
        }
    }

    pub fn capacity(&self, config: &ScenarioConfig, business: Business<'_>) -> u32 {
        business.establishments * self.typical_capacity(config, business)
    }

    fn typical_capacity(&self, config: &ScenarioConfig, business: Business<'_>) -> u32 {
        business.merchant.map_or_else(
            || self.capacities[business.good],
            |store| self.merchant_capacity(config, store),
        )
    }

    fn merchant_capacity(&self, config: &ScenarioConfig, store: &MerchantSite) -> u32 {
        let days = match (store.good, config.household_production) {
            (Good::Grain, HouseholdProduction::Available { harvest_days, .. })
                if config.version.supports(ScenarioFeature::GrainDealers) =>
            {
                store.reserve_days.div_ceil(harvest_days)
            }
            _ => 1,
        };
        let workers = (self.typical_daily(store.good, Some(store)) * u64::from(days))
            .div_ceil(u64::from(store.units_per_shift));
        match config.economy {
            Economy::Agrarian => workers.clamp(1, u64::from(config.capacity)) as u32,
            Economy::Industrial => {
                let crew = self.model(Some(store)).unit_crew(store.good);
                whole_units(
                    workers.div_ceil(u64::from(crew)),
                    crew,
                    config.firm_capacity(),
                )
            }
        }
    }

    pub fn model(&self, merchant: Option<&MerchantSite>) -> EnterpriseModel {
        match merchant.map(|site| self.store_ids.contains(&site.firm)) {
            None => EnterpriseModel::Producer,
            Some(true) => EnterpriseModel::Store,
            Some(false) => EnterpriseModel::Distributor,
        }
    }

    pub fn working_cash(&self, config: &ScenarioConfig, business: Business<'_>) -> Result<u64> {
        let Business { good, merchant, .. } = business;
        let founding = config.firm_cash;
        let typical = match (merchant, config.shifts) {
            (Some(store), _)
                if store.good == Good::Grain
                    && config.version.supports(ScenarioFeature::GrainDealers) =>
            {
                let stock = u128::from(self.distributor_daily[Good::Grain])
                    * u128::from(store.reserve_days);
                Ok(founding.max(u64::try_from(stock * u128::from(config.prices[0]))?))
            }
            (Some(store), ShiftLengths::Historical) => Ok(founding.max(payroll(
                config,
                self.merchant_capacity(config, store),
                store.handling_minutes,
            ))),
            (None, ShiftLengths::Historical) => Ok(founding.max(payroll(
                config,
                self.capacities[good],
                food::technique(config, good).labor_minutes,
            ))),
            _ => Ok(founding),
        };
        typical.map(|cash| business.together(cash))
    }

    pub fn inventory<'a>(
        &self,
        config: &ScenarioConfig,
        reserves: &'a StartingReserves,
        business: Business<'_>,
    ) -> impl Iterator<Item = StartingStock> + use<'a> {
        let Business {
            good: output,
            merchant,
            establishments,
        } = business;
        let daily = self.typical_daily(output, merchant);
        let economy = config.economy;
        let construction_stock = !config.version.supports(ScenarioFeature::ConstructionSupply);
        let units = match merchant {
            Some(store) => daily * u64::from(opening_days(config, store)),
            None => self.stocks[output],
        };
        let produces = merchant.is_none();
        let shelves = merchant
            .map(|site| {
                let days = config.buffer_days.min(site.reserve_days);
                self.shelf_demand(config, site)
                    .map(|daily| daily * u64::from(days))
            })
            .unwrap_or_default();
        std::iter::once(StartingStock {
            good: output,
            units,
        })
        .chain(
            InputShare::of(food::technique(config, output), output)
                .filter(move |_| produces)
                .map(move |share| StartingStock {
                    good: share.good,
                    units: match economy {
                        Economy::Agrarian => units,
                        Economy::Industrial => reserves.inputs(output, daily, share),
                    },
                }),
        )
        .chain(output.by_product().map(|good| StartingStock {
            good,
            units: match merchant {
                Some(store) => {
                    self.distributor_daily[good] * u64::from(opening_days(config, store))
                }
                None => units * u64::from(food::WheatHusbandry::FODDER_PER_WHEAT),
            },
        }))
        .chain((output == Good::Railway).then(|| StartingStock {
            good: Good::Fodder,
            units: railway::opening_feed(daily, config.buffer_days),
        }))
        .chain(
            Good::ALL
                .into_iter()
                .zip(shelves.into_array())
                .filter_map(move |(good, units)| {
                    (good != output && units > 0).then_some(StartingStock { good, units })
                }),
        )
        .filter(move |stock| construction_stock || stock.good != Good::Construction)
        .map(move |stock| StartingStock {
            units: stock.units * u64::from(establishments),
            ..stock
        })
    }
}

fn opening_days(config: &ScenarioConfig, store: &MerchantSite) -> u32 {
    match (store.good, config.household_production, config.buffer_days) {
        (
            Good::Grain,
            HouseholdProduction::Available {
                harvest_start,
                harvest_days,
                ..
            },
            1..,
        ) if config.version.supports(ScenarioFeature::GrainDealers) => {
            let ring = config.ring() as u32;
            let calendar = calendar::dealer_harvest_calendar(harvest_start, harvest_days, ring);
            store.reserve_days.min(calendar[0]) + ring
        }
        _ => config.buffer_days.min(store.reserve_days),
    }
}

fn whole_units(units: u64, crew: u32, limit: u32) -> u32 {
    units.clamp(1, u64::from((limit / crew).max(1))) as u32 * crew
}

pub(super) struct StartingDemand {
    household: PerGood<u64>,
    pub daily: PerGood<u64>,
    foreign: PerGood<u64>,
    food: u64,
    household_grain: u64,
    calibration: Option<food::FoodPolicy>,
    techniques: PerGood<Technique>,
}

impl StartingDemand {
    pub fn new(config: &ScenarioConfig) -> Self {
        let households = u64::from(config.population_size());
        let members = config.demography.initial_household_members;
        let adults = members.min(2);
        let dependents = members - adults;
        let requirements = match (
            &config.people,
            &config.population,
            config.demography.people.as_slice(),
        ) {
            (Some(_), None, []) => config.demography.starting_food_per_mille(),
            _ => {
                u64::from(adults)
                    * u64::from(
                        config.demography.food_requirement_per_mille[2]
                            + config.demography.work_food_per_mille.get(),
                    )
                    + u64::from(dependents)
                        * u64::from(config.demography.food_requirement_per_mille[1])
            }
        };
        let diet = InitialSettlement::new(config).opening_portions();
        let portions = |households: u64| {
            (households * u64::from(config.household_need) * requirements * diet).div_ceil(1000)
        };
        let food = portions(households);
        let harvest = match config.household_production {
            HouseholdProduction::Unavailable => 0,
            HouseholdProduction::Available {
                annual_yield_per_plot,
                ..
            } => {
                let (plots, farming_households) = match &config.land_access {
                    Some(land) => (
                        land.allocated(),
                        land.allocations
                            .iter()
                            .filter(|grant| grant.plots > 0)
                            .count() as u64,
                    ),
                    None => {
                        let settlement = InitialSettlement::new(config);
                        let farmers = u64::from(settlement.farmers(config.population_size()));
                        (settlement.plots(config, farmers), farmers)
                    }
                };
                let crop = plots * u64::from(annual_yield_per_plot);
                let surplus = if config.version.supports(ScenarioFeature::HouseholdMilling) {
                    crop - crop.div_ceil(u64::from(food::WheatHusbandry::GROSS_PARTS))
                } else {
                    crop
                };
                let bread = config.food.map_or(surplus, |food| food.bread(surplus));
                (bread / 365).min(portions(farming_households))
            }
        };
        let baking_flour = if config.version.supports(ScenarioFeature::HouseholdMilling) {
            config
                .food
                .map_or(harvest, |policy| policy.inputs(Good::Bread, harvest))
        } else {
            0
        };
        let household_grain = config.food.map_or(baking_flour, |policy| {
            policy.inputs(Good::Flour, baking_flour)
        });
        let mut demand = Self {
            household: PerGood::default(),
            daily: PerGood::default(),
            foreign: PerGood::default(),
            food,
            household_grain,
            calibration: config.food,
            techniques: PerGood::from_fn(|good| food::technique(config, good)),
        };
        demand.household_order(Good::Bread, food.saturating_sub(harvest));
        demand.household_order(Good::Flour, baking_flour);
        let population = households * u64::from(members);
        demand.household_order(Good::Wood, population);
        demand.household_order(Good::Coal, population);
        if config.rent.is_some() {
            demand.daily[Good::Housing] = households;
            demand.include(
                Good::Construction,
                (households * property::BUILDERS_PER_MILLION_PEOPLE).div_ceil(1_000_000),
            );
        }
        for good in Good::ALL {
            if good.consumption_interval() > 1 {
                let customers = match good.luxury_basic() {
                    Some(_) => households.div_ceil(10),
                    None => households,
                };
                demand.household_order(
                    good,
                    customers.div_ceil(u64::from(good.consumption_interval())),
                );
            }
        }
        let foreign = PerGood::from_fn(|good| match config.economy {
            Economy::Industrial => {
                let share = u64::from(good.exported_per_mille());
                (demand.daily[good] * share).div_ceil(1000 - share)
            }
            Economy::Agrarian => 0,
        });
        Good::ALL
            .into_iter()
            .for_each(|good| demand.include(good, foreign[good]));
        demand.foreign = foreign;
        demand
    }

    pub fn production(&self, good: Good) -> u64 {
        let bread = (self.food * 5).div_ceil(4);
        match (self.calibration, good) {
            (Some(food), Good::Grain) => food.inputs(Good::Flour, food.inputs(Good::Bread, bread)),
            (Some(food), Good::Flour) => food.inputs(Good::Bread, bread),
            (_, Good::Grain | Good::Flour | Good::Bread) => bread,
            _ => self.daily[good],
        }
    }

    fn household_order(&mut self, good: Good, units: u64) {
        self.household[good] += units;
        self.include(good, units);
    }

    fn include(&mut self, good: Good, quantity: u64) {
        self.daily[good] += quantity;
        let calibration = self.calibration;
        let requirements = InputShare::of(self.techniques[good], good)
            .map(|share| (share.good, share.required(calibration, good, quantity)))
            .collect::<Vec<_>>();
        requirements
            .into_iter()
            .for_each(|(input, required)| self.include(input, required));
    }
}

fn payroll(config: &ScenarioConfig, workers: u32, minutes: u32) -> u64 {
    u64::from(workers) * u64::from(minutes) * u64::from(config.wage) * u64::from(config.coverage)
}
