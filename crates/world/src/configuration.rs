use super::policy::DISCOVERY_CANDIDATES;
use crate::commerce::{bids, directory::BrokerDirectory};
use crate::fatigue::FatigueConfig;
use crate::legislation::Statutes;
use crate::service::Service;
use crate::shape::{FIRM_ALIGNMENT, LedgerShape, StoredShape};
use crate::transport::{Transport, TransportNetworks, rail::Network};
use crate::{
    bargaining::BargainingConfig,
    labor::LaborOrganization,
    spatial::SpatialGrid,
    tables::{
        BidTray, Carter, CarterMirror, GoodPrice, GoodPriceMirror, GoodPrices, GrainFarm,
        GrainFarmMirror, Landlord, LandlordMirror, MarketTerm, MarketTermMirror, PricePoint,
        PricePointMirror, PricePoints, Region, RegionMirror, RingMark, RingMarks, Tenant,
        TenantMirror,
    },
    towns::{TownIndex, TownMap},
};
use bad_econ_compute::capabilities::{Backend, PlaneProfile};
use bad_econ_compute::{
    Device,
    storage::{layout::WORD_BITS, tiles::Words},
    system::Resource,
};
use bad_econ_core::{
    bundle,
    operator::resize_rows,
    parameters,
    parameters::Parameters,
    table::{Ref, Table, Unique},
    world::TableStore,
};
use bad_econ_domain::{
    ActorKind, ActorRows, Economy, Good, Legislation, MillModel, RetailAccount, Scenario, State,
    StoreNetwork, UnitSizing, Vehicle,
    arithmetic::PRICE_TABLE,
    calendar::{self, DAYS_PER_YEAR, Weather},
    enterprise::{CommercialNetworks, HouseholdProduction},
    food::{FoodIncome, FoodPolicy, WheatHusbandry},
    landlords::{RentalChanges, RentalPlan, RentalRegistry},
    railway,
};
use cubecl::prelude::*;
use std::{ops::Deref, sync::Arc};

const RING_OCCUPANCY_MIN_ACTORS: u32 = 65_536;
const TOOLS_QUOTE_ROW: u32 = Good::COUNT as u32;
pub const HARVEST_CALENDAR_START: usize = Good::COUNT;
pub const STORAGE_TABLE_START: usize =
    HARVEST_CALENDAR_START + bad_econ_domain::calendar::DAYS_PER_YEAR as usize;
pub const SERVICE_QUOTES_START: usize = STORAGE_TABLE_START + Good::COUNT;
pub const SERVICE_QUOTES_END: usize = SERVICE_QUOTES_START + Service::ALL.len();
pub const CART_FREIGHT_TABLE_START: usize = SERVICE_QUOTES_END;
pub const WAGON_FREIGHT_TABLE_START: usize = CART_FREIGHT_TABLE_START + Good::COUNT;
pub const FREIGHT_TABLE_END: usize = WAGON_FREIGHT_TABLE_START + Good::COUNT;

macro_rules! launch_copy {
    ($source:expr => $launch:ident { $($field:ident),* $(,)? }; $($custom:ident: $value:expr),* $(,)?) => {
        $launch { $($field: $source.$field,)* $($custom: $value,)* }
    };
}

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

#[derive(CubeType)]
pub struct EconomyConfig {
    pub market_table: Words,
    terms: EconomyTerms,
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

#[derive(CubeType, CubeLaunch)]
pub struct EconomyTerms {
    pub heating_per_person: u32,
    pub actors: u32,
    pub state_stride: u32,
    pub fields: u32,
    pub firm_tail: u32,
    pub final_sales: u32,
    pub ring: u32,
    pub first_firm: u32,
    pub brokers: u32,
    pub retail_rotation: u32,
    #[cube(comptime)]
    pub store_network: StoreNetwork,
    #[cube(comptime)]
    pub mills: MillModel,
    #[cube(comptime)]
    pub units: UnitSizing,
    pub search_radius: u32,
    pub map_size: u32,
    pub checkout_seed: u32,
    pub commute_speed: u32,
    pub shipment_speed: u32,
    pub household_need: u32,
    pub food: FoodConfig,
    #[cube(comptime)]
    pub economy: Economy,
    #[cube(comptime)]
    pub household_members: HouseholdMembers,
    pub home: HomeProductionTerms,
    #[cube(comptime)]
    pub commercial_networks: CommercialNetworks,
    pub work_cap: u32,
    pub reserved_minutes: u32,
    pub forecast_weight: u32,
    pub coverage: u32,
    pub distribution_rate: u32,
    pub minimum_price: u32,
    pub delivery_penalty: u32,
    pub reserve_low: u32,
    pub reserve_high: u32,
    pub spatial_side: u32,
    pub fatigue: FatigueConfig,
    pub wage_increment: u32,
    pub starting_wage: u32,
    pub cart_minutes: u32,
    pub price_response: u32,
    pub shop_discovery: u32,
    #[cube(comptime)]
    pub payroll: PayrollTax,
    pub tax_base_rate: u32,
    pub employee_charge: u32,
    pub household_rent: u32,
    pub firm_rent: u32,
    pub statutes: Statutes,
    pub bargaining: BargainingConfig,
    #[cube(comptime)]
    pub home_production: HomeProduction,
    #[cube(comptime)]
    pub labor: LaborOrganization,
    pub tax_brackets: Sequence<TaxBracket>,
    #[cube(comptime)]
    pub property: PropertyModel,
    pub rental_businesses: u32,
    pub small_business_expansion: u32,
    pub industrial_expansion: u32,
}

#[derive(Clone)]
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
        carriers.extend(
            state
                .actors
                .iter()
                .enumerate()
                .filter(|(_, actor)| actor.kind.is_household())
                .map(|(row, _)| row),
        );
        Self {
            carters: TableStore::filled::<Carter, CarterMirror, _>(
                device,
                carriers,
                |carters, row, actor| carters.set_actor(row, actor as u32),
            ),
            firms,
        }
    }
}

#[derive(Clone)]
pub struct RentalTables {
    pub landlords: TableStore,
    pub tenants: TableStore,
}

impl RentalTables {
    fn new(device: &Device, rentals: &RentalRegistry) -> Self {
        Self {
            landlords: TableStore::filled::<Landlord, LandlordMirror, _>(
                device,
                &rentals.accounts,
                |landlords, row, account| landlords.set_firm(row, account.landlord as u32),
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

struct ConfigurationTables {
    rentals: RentalRegistry,
    transport: TransportNetworks,
    modes: &'static dyn Transport,
    cartage: CartageAccounts,
    prices: TableStore,
    ring_marks: RingRoll,
    price_table: TableStore,
    brokers: TableStore,
    broker_directory: BrokerDirectory,
    towns: TownIndex,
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

#[cube]
impl EconomyConfig {
    pub fn new(market_table: &Words, terms: EconomyTerms) -> EconomyConfig {
        EconomyConfig {
            market_table: market_table.clone(),
            terms,
        }
    }

    pub fn shape(&self) -> StoredShape {
        StoredShape {
            stride: self.state_stride,
            first_firm: self.first_firm / comptime!(FIRM_ALIGNMENT as u32)
                * comptime!(FIRM_ALIGNMENT as u32),
            firm_tail: self.firm_tail,
            final_sales: self.final_sales,
        }
    }

    pub fn brokerages(&self) -> u32 {
        self.fields - self.firm_tail - comptime!(RetailAccount::FIELDS as u32)
    }
}

#[derive(Clone)]
enum RingRoll {
    Untracked,
    Tracked(TableStore),
}

impl RingRoll {
    fn table(&self) -> Option<&TableStore> {
        match self {
            Self::Untracked => None,
            Self::Tracked(marks) => Some(marks),
        }
    }

    fn grown(&self, device: &Device, rows: usize) -> Self {
        match self {
            Self::Tracked(marks) if marks.rows < rows => {
                Self::Tracked(resize_rows(device, marks, rows))
            }
            _ => self.clone(),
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
    pub heating_per_person: u32,
    rentals: Arc<RentalRegistry>,
    pub actors: u32,
    pub state_stride: u32,
    pub fields: u32,
    pub firm_tail: u32,
    pub final_sales: u32,
    pub ring: u32,
    pub first_firm: u32,
    pub retail_rotation: u32,
    pub store_network: StoreNetwork,
    pub mills: MillModel,
    pub units: UnitSizing,
    pub search_radius: u32,
    pub map_size: u32,
    pub checkout_seed: u32,
    pub entrepreneurship: u32,
    pub commute_speed: u32,
    pub shipment_speed: u32,
    pub transport: TransportNetworks,
    modes: &'static dyn Transport,
    pub household_need: u32,
    pub food: FoodConfig,
    pub economy: Economy,
    pub household_members: HouseholdMembers,
    pub home: HomeProductionTerms,
    prices: TableStore,
    ring_marks: RingRoll,
    trays: TableStore,
    pub market_terms: TableStore,
    pub commercial_networks: CommercialNetworks,
    pub work_cap: u32,
    pub reserved_minutes: u32,
    pub forecast_weight: u32,
    pub coverage: u32,
    pub distribution_rate: u32,
    pub minimum_price: u32,
    pub delivery_penalty: u32,
    pub reserve_low: u32,
    pub reserve_high: u32,
    pub trading: SpatialGrid,
    pub land: SpatialGrid,
    pub shops: u32,
    pub fatigue: FatigueConfig,
    pub wage_increment: u32,
    pub starting_wage: u32,
    pub cart_minutes: u32,
    pub price_response: u32,
    pub shop_discovery: u32,
    pub payroll: PayrollTax,
    pub tax_base_rate: u32,
    pub employee_charge: u32,
    pub household_rent: u32,
    pub firm_rent: u32,
    pub legislation: Legislation,
    pub bargaining: BargainingConfig,
    pub price_table: TableStore,
    pub brokers: TableStore,
    pub broker_directory: BrokerDirectory,
    pub home_production: HomeProduction,
    pub labor: LaborOrganization,
    pub tax_brackets: Vec<TaxBracket>,
    pub property: PropertyModel,
    regions: TableStore,
    pub grain_farms: TableStore,
    pub dealers: TableStore,
    providers: TableStore,
    pub towns: TownIndex,
    cartage: CartageAccounts,
    pub rental_tables: RentalTables,
    pub rental_businesses: u32,
    pub small_business_expansion: u32,
    pub industrial_expansion: u32,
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

    pub fn new(
        device: &Device,
        scenario: &Scenario,
        state: &State,
        modes: &'static dyn Transport,
    ) -> Self {
        let rentals = RentalRegistry::new(scenario, state);
        let networks = modes.networks(device, scenario, state);
        let directory = BrokerDirectory::new(
            state,
            scenario.config().map_size,
            scenario.config().commercial_networks,
        );
        Self::from_tables(
            device,
            scenario,
            state,
            ConfigurationTables {
                rentals,
                transport: networks,
                modes,
                cartage: CartageAccounts::new(device, state),
                prices: opening_prices(device, scenario),
                ring_marks: RingRoll::Untracked,
                price_table: price_points(device),
                brokers: directory.table(device),
                broker_directory: directory,
                towns: TownIndex::new(device, TownMap::of(scenario.config().map_size, state)),
            },
        )
    }

    pub fn initialize_ring_occupancy(&mut self, device: &Device) {
        if let (true, Backend::Metal, RING_OCCUPANCY_MIN_ACTORS.., PlaneProfile::Wide, 1..=32) = (
            cfg!(all(target_os = "macos", target_arch = "aarch64")),
            device.capabilities.backend,
            self.actors,
            device.capabilities.plane_profile(self.state_stride),
            Good::COUNT,
        ) {
            self.enable_ring_occupancy(device);
        }
    }

    pub fn enable_ring_occupancy(&mut self, device: &Device) {
        let rows = self.state_stride as usize;
        self.ring_marks = RingRoll::Tracked(TableStore::cleared::<RingMark>(device, rows));
    }

    pub fn shape(&self) -> LedgerShape {
        LedgerShape {
            stride: self.state_stride as usize,
            first_firm: self.first_firm as usize / FIRM_ALIGNMENT * FIRM_ALIGNMENT,
            ring: self.ring as usize,
            fields: self.fields as usize,
            firm_tail: self.firm_tail as usize,
            final_sales: self.final_sales as usize,
        }
    }

    pub fn set_state_stride(&mut self, device: &Device, stride: u32) {
        self.ring_marks = self.ring_marks.grown(device, stride as usize);
        self.state_stride = stride;
    }

    #[cfg(any(test, feature = "testing"))]
    pub fn updated(
        &self,
        device: &Device,
        scenario: &Scenario,
        previous: &ActorRows,
        state: &State,
    ) -> Self {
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

    pub fn modes(&self) -> &'static dyn Transport {
        self.modes
    }

    pub fn updated_for_registry(
        &self,
        device: &Device,
        scenario: &Scenario,
        previous: &ActorRows,
        state: &State,
        changes: &[usize],
        brokers: &[u32],
    ) -> Self {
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
    ) -> Self {
        let cartage = match changes {
            RentalChanges::Selected(_)
                if state.actors.iter_from(previous.len()).all(|actor| {
                    actor.kind.is_firm() && actor.kind != ActorKind::Firm(Good::Railway)
                }) =>
            {
                self.cartage.clone()
            }
            _ => CartageAccounts::new(device, state),
        };
        let rentals = self.rentals.updated(scenario, previous, state, changes);
        let networks = self.modes.updated(&self.transport, device, scenario, state);
        let updated = Self::from_tables(
            device,
            scenario,
            state,
            ConfigurationTables {
                rentals,
                transport: networks,
                modes: self.modes,
                cartage,
                prices: self.prices.clone(),
                ring_marks: self.ring_marks.clone(),
                price_table: self.price_table.clone(),
                brokers: match directory == self.broker_directory {
                    true => self.brokers.clone(),
                    false => directory.table(device),
                },
                broker_directory: directory,
                towns: self.towns.clone(),
            },
        );
        Self {
            legislation: self.legislation,
            ..updated
        }
    }

    pub fn carting_firms(&self) -> u32 {
        self.cartage.firms
    }

    pub fn rolls(&self) -> impl Iterator<Item = TableStore> {
        [
            &self.cartage.carters,
            &self.rental_tables.landlords,
            &self.rental_tables.tenants,
            &self.grain_farms,
            &self.dealers,
            &self.providers,
            &self.brokers,
            &self.regions,
            &self.trays,
            &self.price_table,
            &self.towns.grounds,
        ]
        .into_iter()
        .chain(self.ring_marks.table())
        .chain(self.transport.rail.iter().flat_map(Network::geography))
        .cloned()
    }

    pub fn quotes(&self) -> [TableStore; 2] {
        [self.prices.clone(), self.market_terms.clone()]
    }

    pub fn relocate_brokers(&mut self, device: &Device, state: &State) {
        let directory = self
            .broker_directory
            .updated(&state.actors, self.map_size, &[]);
        if directory != self.broker_directory {
            self.brokers = directory.table(device);
            self.broker_directory = directory;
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

    pub fn let_by(&mut self, device: &Device, rentals: RentalRegistry) {
        self.rental_tables = RentalTables::new(device, &rentals);
        self.rental_businesses = rentals.accounts.len() as u32;
        self.rentals = Arc::new(rentals);
    }

    fn from_tables(
        device: &Device,
        scenario: &Scenario,
        state: &State,
        ConfigurationTables {
            rentals,
            transport,
            modes,
            cartage,
            prices,
            ring_marks,
            price_table,
            brokers,
            broker_directory,
            towns,
        }: ConfigurationTables,
    ) -> Self {
        let config = scenario.config();
        let home = HomeProductionTerms::new(config.household_production, config.prices[0]);
        let harvest_calendar = calendar::dealer_harvest_calendar(
            home.harvest_start,
            home.harvest_days,
            scenario.ring() as u32,
        );
        Self {
            heating_per_person: Weather::on_day(state.day).heating_units_per_person,
            small_business_expansion: config.expansion.small_business_per_mille.get(),
            industrial_expansion: config.expansion.industrial_per_mille.get(),
            cartage,
            rental_tables: RentalTables::new(device, &rentals),
            rental_businesses: rentals.accounts.len() as u32,
            rentals: Arc::new(rentals),
            actors: state.actors.len() as u32,
            state_stride: state.actors.len() as u32,
            fields: scenario.fields() as u32,
            firm_tail: crate::tables::firm_tail(scenario.layout()) as u32,
            final_sales: crate::tables::final_sales(scenario.layout()) as u32,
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
            entrepreneurship: config.entrepreneurship.interested_per_mille.get(),
            commute_speed: config.commute_speed,
            shipment_speed: config.shipment_speed,
            transport,
            modes,
            household_need: config.household_need,
            food: FoodConfig::new(config.food),
            economy: config.economy,
            household_members: match config.people {
                None => HouseholdMembers::Single,
                Some(_) => HouseholdMembers::Multiple,
            },
            home,
            property: match config.property {
                None => PropertyModel::Implicit,
                Some(_) => PropertyModel::Regional,
            },
            dealers: bids::dealers(
                device,
                &state.actors,
                config.commercial_networks,
                &broker_directory,
            ),
            providers: crate::service::providers(device),
            towns,
            grain_farms: TableStore::filled::<GrainFarm, GrainFarmMirror, _>(
                device,
                state
                    .actors
                    .firm_indices()
                    .filter(|&index| state.actors.kind(index) == ActorKind::Firm(Good::Grain))
                    .collect::<Vec<_>>(),
                |farms, row, actor| farms.set_actor(row, actor as u32),
            ),
            regions: property_regions(device, scenario, &state.actors),
            home_production: match config.household_production {
                HouseholdProduction::Unavailable => HomeProduction::Unavailable,
                HouseholdProduction::Available { .. } => HomeProduction::Available,
            },
            labor: match config.labor {
                None => LaborOrganization::Individual,
                Some(_) => LaborOrganization::Unions,
            },
            prices,
            ring_marks,
            trays: TableStore::cleared::<BidTray>(device, state.actors.len()),
            commercial_networks: config.commercial_networks,
            broker_directory,
            market_terms: market_terms(device, scenario, harvest_calendar),
            work_cap: config.work_cap,
            reserved_minutes: config.reserved_minutes,
            forecast_weight: config.forecast_weight.get(),
            coverage: config.coverage,
            distribution_rate: config.distribution_rate.get(),
            minimum_price: config.minimum_price.get(),
            delivery_penalty: config.delivery_penalty,
            reserve_low: config.reserve as u32,
            reserve_high: (config.reserve >> WORD_BITS) as u32,
            trading: SpatialGrid::market(config),
            land: SpatialGrid::query(config),
            shops: state.actors.firms() as u32,
            fatigue: FatigueConfig::new(config),
            wage_increment: config.behavior.wage_increment,
            starting_wage: config.wage,
            cart_minutes: railway::Carting::of(config.shifts).minutes(),
            price_response: config.behavior.price_response.get(),
            shop_discovery: state.shop_discovery.per_mille(),
            bargaining: BargainingConfig::new(config.bargaining.as_ref()),
            payroll: match config.payroll {
                None => PayrollTax::Untaxed,
                Some(_) => PayrollTax::Withheld,
            },
            tax_base_rate: config.payroll.as_ref().map_or(0, |policy| policy.base_rate),
            household_rent: config.rent.map_or(0, |policy| policy.household_daily),
            firm_rent: config.rent.map_or(0, |policy| policy.firm_daily),
            legislation: state.legislation,
            employee_charge: config
                .payroll
                .as_ref()
                .map_or(0, |policy| policy.employee_charge),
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
            price_table,
            brokers,
        }
    }
    pub fn launch(&self) -> EconomyTermsLaunch {
        launch_copy!(self => EconomyTermsLaunch {
            heating_per_person,
            small_business_expansion,
            industrial_expansion,
            rental_businesses,
            property,
            actors,
            state_stride,
            fields,
            firm_tail,
            final_sales,
            ring,
            first_firm,
            retail_rotation,
            store_network,
            mills,
            units,
            search_radius,
            map_size,
            checkout_seed,
            commute_speed,
            shipment_speed,
            household_need,
            economy,
            household_members,
            commercial_networks,
            work_cap,
            reserved_minutes,
            forecast_weight,
            coverage,
            distribution_rate,
            minimum_price,
            delivery_penalty,
            reserve_low,
            reserve_high,
            wage_increment,
            starting_wage,
            cart_minutes,
            price_response,
            shop_discovery,
            payroll,
            tax_base_rate,
            employee_charge,
            household_rent,
            firm_rent,
            home_production,
            labor,
        };
            spatial_side: self.trading.side,
            brokers: self.brokers.rows as u32,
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
        )
    }
}
