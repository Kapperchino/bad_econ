use super::policy::DISCOVERY_CANDIDATES;
use crate::commerce::{bids, directory::BrokerDirectory};
use crate::fatigue::FatigueConfig;
use crate::legislation::Statutes;
use crate::service::Service;
use crate::transport::rail::Network;
use crate::{
    bargaining::BargainingConfig,
    labor::LaborOrganization,
    spatial::SpatialGrid,
    tables::{
        BidTray, Carter, CarterMirror, GoodPrice, GoodPriceMirror, GoodPrices, GrainFarm,
        GrainFarmMirror, Landlord, LandlordMirror, LaterActor, MarketTerm, MarketTermMirror,
        MarketTerms, PricePoint, PricePointMirror, PricePoints, Region, RegionMirror, RingMark,
        RingMarks, Tenant, TenantMirror,
    },
    towns::{TownIndex, TownMap},
};
use bad_econ_compute::capabilities::{Backend, PlaneProfile};
use bad_econ_compute::{
    Device,
    storage::layout::WORD_BITS,
    system::{Res, Resource},
};
use bad_econ_core::table::Reading;
use bad_econ_core::{
    bundle, parameters,
    parameters::Parameters,
    table::{Ref, Table, Unique},
    world::TableStore,
};
use bad_econ_domain::{
    ActorKind, ActorRows, Economy, Good, Legislation, MillModel, Scenario, State, StoreNetwork,
    UnitSizing, Vehicle,
    arithmetic::PRICE_TABLE,
    calendar::{self, DAYS_PER_YEAR, Weather},
    enterprise::{CommercialNetworks, HouseholdProduction},
    food::{FoodIncome, FoodPolicy, WheatHusbandry},
    landlords::{RentalChanges, RentalPlan, RentalRegistry},
    railway,
};
use cubecl::prelude::*;
use std::{
    ops::{Deref, DerefMut},
    sync::Arc,
};

const RING_OCCUPANCY_MIN_ACTORS: u32 = 65_536;
const TOOLS_QUOTE_ROW: u32 = Good::COUNT as u32;
pub const HARVEST_CALENDAR_START: usize = Good::COUNT;
pub const STORAGE_TABLE_START: usize =
    HARVEST_CALENDAR_START + bad_econ_domain::calendar::DAYS_PER_YEAR as usize;
pub const SERVICE_QUOTES_START: usize = STORAGE_TABLE_START + Good::COUNT;
pub const CART_FREIGHT_TABLE_START: usize = SERVICE_QUOTES_START + Service::ALL.len();
pub const WAGON_FREIGHT_TABLE_START: usize = CART_FREIGHT_TABLE_START + Good::COUNT;
pub const FREIGHT_TABLE_END: usize = WAGON_FREIGHT_TABLE_START + Good::COUNT;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum HouseholdMembers {
    Single,
    Multiple,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum HomeProduction {
    Unavailable,
    Available,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum PropertyModel {
    Implicit,
    Regional,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum PayrollTax {
    Untaxed,
    Withheld,
}

#[parameters]
#[derive(Default)]
pub struct TaxBracket {
    low: u32,
    high: u32,
    rate: u32,
}
#[parameters]
#[derive(Default)]
pub struct HomeProductionTerms {
    baking_minutes: u32,
    cultivation_minutes: u32,
    harvest_start: u32,
    harvest_days: u32,
    annual_yield_per_plot: u32,
    grain_price: u32,
}
impl HomeProductionTerms {
    fn new(value: HouseholdProduction, grain_price: u32) -> Self {
        match value {
            HouseholdProduction::Unavailable => Self {
                harvest_start: calendar::HARVEST_START,
                harvest_days: calendar::HARVEST_DAYS,
                ..Self::default()
            },
            HouseholdProduction::Available {
                baking_minutes,
                cultivation_minutes,
                harvest_start,
                harvest_days,
                annual_yield_per_plot,
                ..
            } => Self {
                baking_minutes,
                cultivation_minutes,
                harvest_start,
                harvest_days,
                annual_yield_per_plot,
                grain_price,
            },
        }
    }
}
#[cube]
impl HomeProductionTerms {
    pub fn seasonal(&self) -> bool {
        self.harvest_days < DAYS_PER_YEAR
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum FoodRationing {
    Subsistence,
    Tiered,
}

#[parameters]
pub struct FoodConfig {
    #[cube(comptime)]
    rationing: FoodRationing,
    #[cube(comptime)]
    income: FoodIncome,
    medium_salary: u32,
    rich_salary: u32,
    wheat_kg_per_hectare: u32,
    #[cube(comptime)]
    commercial_wheat: WheatHusbandry,
}

impl FoodConfig {
    fn new(food: Option<FoodPolicy>) -> Self {
        match food {
            Some(food) => Self {
                rationing: FoodRationing::Tiered,
                income: food.income,
                medium_salary: food.medium_daily_salary,
                rich_salary: food.rich_daily_salary,
                wheat_kg_per_hectare: food.wheat_kg_per_hectare,
                commercial_wheat: food.commercial_wheat,
            },
            None => Self {
                rationing: FoodRationing::Subsistence,
                income: FoodIncome::Nominal,
                medium_salary: 0,
                rich_salary: 0,
                wheat_kg_per_hectare: 0,
                commercial_wheat: WheatHusbandry::default(),
            },
        }
    }
}

#[cube]
impl FoodConfig {
    pub fn rationed(&self, tiered: u32, subsistence: u32) -> u32 {
        match comptime!(self.rationing) {
            FoodRationing::Tiered => tiered,
            FoodRationing::Subsistence => subsistence,
        }
    }
}

#[bundle]
pub struct MarketTables {
    points: PricePoints,
    prices: GoodPrices,
}

#[bundle]
pub struct RingGoods {
    marks: ComptimeOption<RingMarks>,
}

impl Resource for EconomyTerms {
    const NAME: &'static str = "economy_terms";
    const BINDINGS: usize = 0;
}

#[bundle]
pub struct EconomyConfig {
    pub market: MarketTerms<Reading>,
    terms: Res<EconomyTerms>,
}

impl Deref for EconomyConfig {
    type Target = EconomyTerms;

    fn deref(&self) -> &EconomyTerms {
        &self.terms
    }
}

impl Deref for EconomyConfigExpand {
    type Target = EconomyTermsExpand;

    fn deref(&self) -> &EconomyTermsExpand {
        &self.terms
    }
}

#[parameters]
pub struct CommonTerms {
    heating_per_person: u32,
    actors: u32,
    ring: u32,
    first_firm: u32,
    retail_rotation: u32,
    #[cube(comptime)]
    store_network: StoreNetwork,
    #[cube(comptime)]
    mills: MillModel,
    #[cube(comptime)]
    units: UnitSizing,
    search_radius: u32,
    map_size: u32,
    checkout_seed: u32,
    commute_speed: u32,
    shipment_speed: u32,
    household_need: u32,
    #[cube(comptime)]
    economy: Economy,
    #[cube(comptime)]
    household_members: HouseholdMembers,
    #[cube(comptime)]
    commercial_networks: CommercialNetworks,
    work_cap: u32,
    reserved_minutes: u32,
    forecast_weight: u32,
    coverage: u32,
    distribution_rate: u32,
    minimum_price: u32,
    delivery_penalty: u32,
    reserve_low: u32,
    reserve_high: u32,
    wage_increment: u32,
    starting_wage: u32,
    cart_minutes: u32,
    building_minutes: u32,
    price_response: u32,
    shop_discovery: u32,
    #[cube(comptime)]
    payroll: PayrollTax,
    tax_base_rate: u32,
    employee_charge: u32,
    household_rent: u32,
    firm_rent: u32,
    #[cube(comptime)]
    home_production: HomeProduction,
    #[cube(comptime)]
    labor: LaborOrganization,
    #[cube(comptime)]
    property: PropertyModel,
    rental_businesses: u32,
    small_business_expansion: u32,
    industrial_expansion: u32,
}

#[derive(CubeType, CubeLaunch)]
pub struct EconomyTerms {
    common: CommonTerms,
    pub brokers: u32,
    pub food: FoodConfig,
    pub home: HomeProductionTerms,
    pub spatial_side: u32,
    pub fatigue: FatigueConfig,
    pub statutes: Statutes,
    pub bargaining: BargainingConfig,
    pub tax_brackets: Sequence<TaxBracket>,
}

impl Deref for EconomyTerms {
    type Target = CommonTerms;

    fn deref(&self) -> &CommonTerms {
        &self.common
    }
}

impl Deref for EconomyTermsExpand {
    type Target = CommonTermsExpand;

    fn deref(&self) -> &CommonTermsExpand {
        &self.common
    }
}

struct CartageAccounts {
    carters: TableStore,
    firms: u32,
}

impl CartageAccounts {
    fn new(device: &Device, state: &State) -> Self {
        let mut carriers = state
            .actors
            .firm_indices()
            .filter(|&row| state.actors.kind(row) == ActorKind::Firm(Good::Railway))
            .collect::<Vec<_>>();
        let firms = carriers.len() as u32;
        carriers
            .extend((0..state.actors.len()).filter(|&row| state.actors.kind(row).is_household()));
        Self {
            carters: TableStore::written::<Carter, CarterMirror>(
                device,
                carriers.len(),
                |carters| carters.fill_actor(carriers.into_iter().map(|row| row as u32)),
            ),
            firms,
        }
    }
}

pub struct RentalTables {
    pub landlords: TableStore,
    pub tenants: TableStore,
}

impl RentalTables {
    fn new(device: &Device, rentals: &RentalRegistry) -> Self {
        Self {
            landlords: TableStore::written::<Landlord, LandlordMirror>(
                device,
                rentals.accounts.len(),
                |landlords| {
                    landlords.fill_firm(
                        rentals
                            .accounts
                            .iter()
                            .map(|account| account.landlord as u32),
                    )
                },
            ),
            tenants: TableStore::written::<Tenant, TenantMirror>(
                device,
                rentals.tenancies().count(),
                |tenants| {
                    let tenancies = || rentals.tenancies();
                    tenants.fill_actor(tenancies().map(|tenancy| tenancy.tenant as u32));
                    tenants.fill_landlord(tenancies().map(|tenancy| tenancy.landlord as u32));
                },
            ),
        }
    }
}

impl IntoIterator for RentalTables {
    type Item = TableStore;
    type IntoIter = std::array::IntoIter<TableStore, 2>;

    fn into_iter(self) -> Self::IntoIter {
        [self.landlords, self.tenants].into_iter()
    }
}

struct ConfigurationTables {
    rentals: RentalRegistry,
    railway: Option<Network>,
    carting_firms: u32,
    broker_directory: BrokerDirectory,
    towns: TownIndex,
}

pub struct Configured {
    pub config: Configuration,
    pub rolls: Vec<TableStore>,
}

impl Configured {
    pub fn new(device: &Device, scenario: &Scenario, state: &State) -> Self {
        let directory = BrokerDirectory::new(
            state,
            scenario.config().map_size,
            scenario.config().commercial_networks,
        );
        let cartage = CartageAccounts::new(device, state);
        let brokers = directory.table(device);
        let configured = Configuration::from_tables(
            device,
            scenario,
            state,
            ConfigurationTables {
                rentals: RentalRegistry::new(scenario, state),
                railway: Network::new(device, scenario, state),
                carting_firms: cartage.firms,
                broker_directory: directory,
                towns: TownIndex::new(device, TownMap::of(scenario.config().map_size, state)),
            },
        );
        configured.with([cartage.carters, brokers])
    }

    fn with(self, rolls: impl IntoIterator<Item = TableStore>) -> Self {
        Self {
            rolls: self.rolls.into_iter().chain(rolls).collect(),
            ..self
        }
    }
}

#[cube]
impl MarketTables {
    pub fn multiplier(&self, index: u32) -> u32 {
        self.points.at(Ref::<PricePoint>::new(index)).value()
    }

    pub fn opening_price(&self, good: u32) -> u32 {
        self.prices.at(Ref::<GoodPrice>::new(good)).price()
    }

    pub fn tools_quote(&self) -> u32 {
        self.opening_price(comptime!(TOOLS_QUOTE_ROW))
    }
}

#[cube]
pub fn post_tools_quote(prices: &GoodPrices, price: u32) {
    let row = Ref::<GoodPrice>::new(comptime!(TOOLS_QUOTE_ROW));
    let mut quote = prices.claim(Unique::<GoodPrice>::assume(row));
    quote.set_price(price);
}

#[cube]
impl RingGoods {
    pub fn holds(&self, actor: u32, good: u32) -> bool {
        self.of(actor) & (1u32 << good) != 0
    }

    pub fn of(&self, actor: u32) -> u32 {
        let mut goods = u32::new(comptime!((1i64 << Good::COUNT) - 1));
        #[comptime]
        match &self.marks {
            ComptimeOption::Some(marks) => goods = marks.at(Ref::<RingMark>::new(actor)).goods(),
            ComptimeOption::None => (),
        }
        goods
    }

    pub fn mark(&self, actor: u32, goods: u32) {
        #[comptime]
        match &self.marks {
            ComptimeOption::Some(marks) => {
                let mut mark = marks.claim(Unique::<RingMark>::assume(Ref::<RingMark>::new(actor)));
                let held = mark.goods();
                if held & goods != goods {
                    mark.set_goods(held | goods);
                }
            }
            ComptimeOption::None => (),
        }
    }
}

fn opening_prices(device: &Device, scenario: &Scenario) -> TableStore {
    let prices = Good::ALL
        .map(|good| scenario.initial_price(good))
        .into_iter()
        .chain([u32::MAX])
        .collect::<Vec<_>>();
    TableStore::filled::<GoodPrice, GoodPriceMirror, _>(device, prices, |prices, row, price| {
        prices.set_price(row, price);
    })
}

fn market_terms(
    device: &Device,
    scenario: &Scenario,
    harvests: impl IntoIterator<Item = u32>,
) -> TableStore {
    let config = scenario.config();
    let mut terms = Good::ALL.map(Good::consumption_interval).to_vec();
    terms.extend(harvests);
    terms.resize(STORAGE_TABLE_START, 0);
    terms.extend(Good::ALL.map(Good::storage_decilitres));
    terms.extend(Service::ALL.map(|service| match service {
        Service::Construction => scenario.initial_price(Good::Construction),
        Service::Haulage => railway::Carting::of(config.shifts).nominal_fare(config.wage),
    }));
    terms.extend(Good::ALL.map(|good| Vehicle::Cart.freight_grams(good)));
    terms.extend(Good::ALL.map(|good| Vehicle::Wagon.freight_grams(good)));
    TableStore::filled::<MarketTerm, MarketTermMirror, _>(device, terms, |terms, row, term| {
        terms.set_value(row, term);
    })
}

fn price_points(device: &Device) -> TableStore {
    TableStore::filled::<PricePoint, PricePointMirror, _>(
        device,
        PRICE_TABLE,
        |points, row, point| points.set_value(row, point),
    )
}

fn property_regions(device: &Device, scenario: &Scenario, actors: &ActorRows) -> TableStore {
    let regions = scenario
        .config()
        .property
        .iter()
        .flat_map(|property| &property.regions)
        .collect::<Vec<_>>();
    TableStore::filled::<Region, RegionMirror, _>(device, regions, |regions, row, region| {
        let landowner = actors
            .row_of(region.landowner)
            .expect("validated landowner");
        regions.set_lower_x(row, region.lower.x);
        regions.set_lower_y(row, region.lower.y);
        regions.set_upper_x(row, region.upper.x);
        regions.set_upper_y(row, region.upper.y);
        regions.set_plots(row, region.plots);
        regions.set_landowner(row, landowner.word());
    })
}

#[derive(Clone)]
pub struct Configuration {
    common: CommonTerms,
    rentals: Arc<RentalRegistry>,
    pub entrepreneurship: u32,
    pub railway: Option<Network>,
    pub food: FoodConfig,
    pub home: HomeProductionTerms,
    pub trading: SpatialGrid,
    pub shops: u32,
    pub fatigue: FatigueConfig,
    pub legislation: Legislation,
    pub bargaining: BargainingConfig,
    pub broker_directory: BrokerDirectory,
    pub tax_brackets: Vec<TaxBracket>,
    pub towns: TownIndex,
    carting_firms: u32,
}

impl Deref for Configuration {
    type Target = CommonTerms;

    fn deref(&self) -> &CommonTerms {
        &self.common
    }
}

impl DerefMut for Configuration {
    fn deref_mut(&mut self) -> &mut CommonTerms {
        &mut self.common
    }
}

impl Configuration {
    pub fn trading_firms(&self) -> usize {
        match self.commercial_networks {
            CommercialNetworks::Disabled => 0,
            CommercialNetworks::Relationships
            | CommercialNetworks::Information
            | CommercialNetworks::Enabled => (self.actors - self.first_firm) as usize,
        }
    }

    pub fn price_table_words() -> usize {
        PricePoint::schema().capacity(PRICE_TABLE.len())
    }

    pub fn market_table_words() -> usize {
        MarketTerm::schema().capacity(FREIGHT_TABLE_END)
    }

    pub fn quotes(&self, device: &Device, scenario: &Scenario) -> [TableStore; 2] {
        let harvest_calendar = calendar::dealer_harvest_calendar(
            self.home.harvest_start,
            self.home.harvest_days,
            self.ring,
        );
        [
            opening_prices(device, scenario),
            market_terms(device, scenario, harvest_calendar),
        ]
    }

    pub fn constants(device: &Device) -> [TableStore; 2] {
        [price_points(device), crate::service::providers(device)]
    }

    pub fn ring_marks(&self, device: &Device, capacity: usize) -> Option<TableStore> {
        match (
            cfg!(all(target_os = "macos", target_arch = "aarch64")),
            device.capabilities.backend,
            self.actors,
            device.capabilities.plane_profile(capacity as u32),
            Good::COUNT,
        ) {
            (true, Backend::Metal, RING_OCCUPANCY_MIN_ACTORS.., PlaneProfile::Wide, 1..=32) => {
                Some(TableStore::cleared::<RingMark>(device, capacity))
            }
            _ => None,
        }
    }

    #[cfg(any(test, feature = "testing"))]
    pub fn updated(
        &self,
        device: &Device,
        scenario: &Scenario,
        previous: &ActorRows,
        state: &State,
    ) -> Configured {
        self.updated_using(
            device,
            scenario,
            previous,
            state,
            RentalChanges::Compared,
            BrokerDirectory::new(
                state,
                scenario.config().map_size,
                scenario.config().commercial_networks,
            ),
        )
    }

    pub fn updated_for_registry(
        &self,
        device: &Device,
        scenario: &Scenario,
        previous: &ActorRows,
        state: &State,
        changes: &[usize],
        brokers: &[u32],
    ) -> Configured {
        self.updated_using(
            device,
            scenario,
            previous,
            state,
            RentalChanges::Selected(changes),
            self.broker_directory
                .updated(&state.actors, scenario.config().map_size, brokers),
        )
    }

    fn updated_using(
        &self,
        device: &Device,
        scenario: &Scenario,
        previous: &ActorRows,
        state: &State,
        changes: RentalChanges<'_>,
        directory: BrokerDirectory,
    ) -> Configured {
        let cartage = || match changes {
            RentalChanges::Selected(_)
                if state.actors.iter_from(previous.len()).all(|actor| {
                    actor.kind.is_firm() && actor.kind != ActorKind::Firm(Good::Railway)
                }) =>
            {
                None
            }
            _ => Some(CartageAccounts::new(device, state)),
        };
        let brokers = (directory != self.broker_directory).then(|| directory.table(device));
        let (cartage, rentals) = std::thread::scope(|scope| {
            let cartage = scope.spawn(cartage);
            let rentals = self.rentals.updated(scenario, previous, state, changes);
            let cartage = cartage
                .join()
                .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
            (cartage, rentals)
        });
        let Configured { config, rolls } = Self::from_tables(
            device,
            scenario,
            state,
            ConfigurationTables {
                rentals,
                railway: self
                    .railway
                    .as_ref()
                    .map(|railway| railway.updated(device, scenario, state)),
                carting_firms: cartage
                    .as_ref()
                    .map_or(self.carting_firms, |cartage| cartage.firms),
                broker_directory: directory,
                towns: self.towns.clone(),
            },
        );
        Configured {
            config: Self {
                legislation: self.legislation,
                ..config
            },
            rolls,
        }
        .with(
            cartage
                .map(|cartage| cartage.carters)
                .into_iter()
                .chain(brokers),
        )
    }

    pub fn carting_firms(&self) -> u32 {
        self.carting_firms
    }

    pub fn brokers(&self) -> u32 {
        self.broker_directory.actors.len() as u32
    }

    pub fn relocate_brokers(&mut self, device: &Device, state: &State) -> Option<TableStore> {
        let directory = self
            .broker_directory
            .updated(&state.actors, self.map_size, &[]);
        match directory == self.broker_directory {
            true => None,
            false => {
                self.broker_directory = directory;
                Some(self.broker_directory.table(device))
            }
        }
    }

    pub fn plan_rentals(
        &self,
        scenario: &Scenario,
        actors: &ActorRows,
        changes: impl IntoIterator<Item = usize>,
    ) -> Option<RentalRegistry> {
        match self.rentals.plan(scenario, actors, changes) {
            RentalPlan::Current => None,
            plan => {
                let mut rentals = RentalRegistry::clone(&self.rentals);
                rentals.apply(plan);
                Some(rentals)
            }
        }
    }

    pub fn let_by(&mut self, rentals: RentalRegistry) {
        self.rental_businesses = rentals.accounts.len() as u32;
        self.rentals = Arc::new(rentals);
    }

    pub fn rental_tables(&self, device: &Device) -> RentalTables {
        RentalTables::new(device, &self.rentals)
    }

    fn from_tables(
        device: &Device,
        scenario: &Scenario,
        state: &State,
        ConfigurationTables {
            rentals,
            railway,
            carting_firms,
            broker_directory,
            towns,
        }: ConfigurationTables,
    ) -> Configured {
        let config = scenario.config();
        let home = HomeProductionTerms::new(config.household_production, config.prices[0]);
        let rolls = RentalTables::new(device, &rentals)
            .into_iter()
            .chain([
                bids::dealers(
                    device,
                    &state.actors,
                    config.commercial_networks,
                    &broker_directory,
                ),
                TableStore::filled::<GrainFarm, GrainFarmMirror, _>(
                    device,
                    state
                        .actors
                        .firm_indices()
                        .filter(|&index| state.actors.kind(index) == ActorKind::Firm(Good::Grain))
                        .collect::<Vec<_>>(),
                    |farms, row, actor| farms.set_actor(row, actor as u32),
                ),
                property_regions(device, scenario, &state.actors),
                TableStore::cleared::<BidTray>(device, state.actors.len()),
                TableStore::numbered::<LaterActor>(
                    device,
                    state.actors.len() - scenario.population_rows(),
                )
                .from_row(scenario.population_rows()),
            ])
            .collect();
        let common = CommonTerms {
            heating_per_person: Weather::on_day(state.day).heating_units_per_person,
            small_business_expansion: config.expansion.small_business_per_mille.get(),
            industrial_expansion: config.expansion.industrial_per_mille.get(),
            rental_businesses: rentals.accounts.len() as u32,
            actors: state.actors.len() as u32,
            ring: scenario.ring() as u32,
            first_firm: scenario.population_rows() as u32,
            store_network: config.store_network(),
            retail_rotation: (config.merchants().count() as u32)
                .div_ceil(
                    DISCOVERY_CANDIDATES.saturating_mul(
                        config
                            .map_size
                            .div_ceil(config.search_radius)
                            .saturating_pow(2),
                    ),
                )
                .clamp(1, Good::COUNT as u32),
            mills: config.mill_model(),
            units: config.unit_sizing(),
            search_radius: config.search_radius,
            map_size: config.map_size,
            checkout_seed: (config.seed ^ (config.seed >> 32)) as u32,
            commute_speed: config.commute_speed,
            shipment_speed: config.shipment_speed,
            household_need: config.household_need,
            economy: config.economy,
            household_members: match config.people {
                None => HouseholdMembers::Single,
                Some(_) => HouseholdMembers::Multiple,
            },
            property: match config.property {
                None => PropertyModel::Implicit,
                Some(_) => PropertyModel::Regional,
            },
            home_production: match config.household_production {
                HouseholdProduction::Unavailable => HomeProduction::Unavailable,
                HouseholdProduction::Available { .. } => HomeProduction::Available,
            },
            labor: match config.labor {
                None => LaborOrganization::Individual,
                Some(_) => LaborOrganization::Unions,
            },
            commercial_networks: config.commercial_networks,
            work_cap: config.work_cap,
            reserved_minutes: config.reserved_minutes,
            forecast_weight: config.forecast_weight.get(),
            coverage: config.coverage,
            distribution_rate: config.distribution_rate.get(),
            minimum_price: config.minimum_price.get(),
            delivery_penalty: config.delivery_penalty,
            reserve_low: config.reserve as u32,
            reserve_high: (config.reserve >> WORD_BITS) as u32,
            wage_increment: config.behavior.wage_increment,
            starting_wage: config.wage,
            cart_minutes: railway::Carting::of(config.shifts).minutes(),
            building_minutes: scenario.building_minutes().expect("building recipe"),
            price_response: config.behavior.price_response.get(),
            shop_discovery: state.shop_discovery.per_mille(),
            payroll: match config.payroll {
                None => PayrollTax::Untaxed,
                Some(_) => PayrollTax::Withheld,
            },
            tax_base_rate: config.payroll.as_ref().map_or(0, |policy| policy.base_rate),
            household_rent: config.rent.map_or(0, |policy| policy.household_daily),
            firm_rent: config.rent.map_or(0, |policy| policy.firm_daily),
            employee_charge: config
                .payroll
                .as_ref()
                .map_or(0, |policy| policy.employee_charge),
        };
        let configuration = Self {
            common,
            carting_firms,
            rentals: Arc::new(rentals),
            entrepreneurship: config.entrepreneurship.interested_per_mille.get(),
            railway,
            food: FoodConfig::new(config.food),
            home,
            towns,
            broker_directory,
            trading: SpatialGrid::market(config),
            shops: state.actors.firms() as u32,
            fatigue: FatigueConfig::new(config),
            bargaining: BargainingConfig::new(config.bargaining.as_ref()),
            legislation: state.legislation,
            tax_brackets: config
                .payroll
                .as_ref()
                .map(|policy| {
                    policy
                        .brackets
                        .iter()
                        .map(|bracket| TaxBracket {
                            low: bracket.threshold as u32,
                            high: (bracket.threshold >> WORD_BITS) as u32,
                            rate: bracket.marginal_rate,
                        })
                        .collect()
                })
                .unwrap_or_default(),
        };
        Configured {
            config: configuration,
            rolls,
        }
    }
    pub fn launch(&self) -> EconomyTermsLaunch {
        EconomyTermsLaunch {
            common: self.common.launch(),
            spatial_side: self.trading.side,
            brokers: self.brokers(),
            home: self.home.launch(),
            food: self.food.launch(),
            fatigue: self.fatigue.launch(),
            bargaining: self.bargaining.launch(),
            statutes: Statutes::launch(&self.legislation),
            tax_brackets: self
                .tax_brackets
                .iter()
                .map(|bracket| bracket.launch())
                .collect(),
        }
    }
}
