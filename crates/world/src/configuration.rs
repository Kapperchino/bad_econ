use super::parameters::MarketClockLayout;
use super::policy::DISCOVERY_CANDIDATES;
use crate::commerce::{
    self as exchange,
    bids::{MAILBOX_START, ProducerBids},
    directory::BrokerDirectory,
};
use crate::fatigue::FatigueConfig;
use crate::field::LedgerField;
use crate::regions;
use crate::shape::{FIRM_ALIGNMENT, LedgerShape, StoredShape};
use crate::transport::{Transport, TransportNetworks, TransportTables};
use crate::{
    bargaining::BargainingConfig,
    recovery::CopyDirection,
    spatial::SpatialSegments,
    towns::{TownIndex, TownMap},
};
use bad_econ_compute::capabilities::{Backend, PlaneProfile};
use bad_econ_compute::storage::rows::word_layout;
use bad_econ_compute::{
    Device,
    gpu::tensor,
    storage::{layout::WORD_BITS, tiles::Words},
    system::AsBufferArg,
};
use bad_econ_domain::{
    ActorKind, ActorRows, Economy, Good, MillModel, RetailAccount, Scenario, State, StoreNetwork,
    calendar::{self, DAYS_PER_YEAR, Weather},
    commerce::{HOUSEHOLD_FLOW_WORDS, PORTFOLIO_WORDS},
    enterprise::{CommercialNetworks, HouseholdProduction},
    food::{FoodIncome, FoodPolicy, WheatHusbandry},
    landlords::{RentalChanges, RentalRefresh, RentalRegistry},
};
use burn_wgpu::CubeTensor;
use bytemuck::Zeroable;
use cubecl::prelude::*;

const RING_OCCUPANCY_MIN_ACTORS: u32 = 65_536;
const CONSTRUCTION_QUOTE_WORD: usize = Good::COUNT;
const OPENING_PRICE_WORDS: usize = (CONSTRUCTION_QUOTE_WORD + 1).next_multiple_of(4);
pub const CHECKOUT_BATCH_ROUNDS: usize = 4;
pub const CHECKOUT_CLOCK_START: usize = MarketClockLayout::END;
pub const HARVEST_CALENDAR_START: usize = CHECKOUT_CLOCK_START + 1 + CHECKOUT_BATCH_ROUNDS;

#[macro_export]
macro_rules! scalar_launch {
    (
        $(#[$meta:meta])*
        $vis:vis struct $record:ident => $launch:ident {
            $($(#[$field_meta:meta])* $field_vis:vis $field:ident: $ty:ty),+ $(,)?
        }
    ) => {
        $(#[$meta])*
        $vis struct $record {
            $($(#[$field_meta])* $field_vis $field: $ty),+
        }
        impl $record {
            pub fn launch(self) -> $launch {
                $launch { $($field: self.$field),+ }
            }
        }
    };
}
pub use crate::scalar_launch;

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

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum RingOccupancy {
    Untracked,
    Tracked,
}

#[derive(Clone, Copy)]
struct PortfolioLayout {
    firms: usize,
}
impl PortfolioLayout {
    fn firm_words(self) -> usize {
        self.firms * PORTFOLIO_WORDS
    }

    fn household_start(self) -> usize {
        exchange::portfolio_firms(self.firms) * PORTFOLIO_WORDS
    }

    fn words(self, households: usize) -> usize {
        self.household_start() + households * HOUSEHOLD_FLOW_WORDS
    }
}

struct PortfolioCopy {
    start: usize,
    dest: usize,
    count: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct PortfolioSpan {
    size: usize,
    homes: usize,
}

impl PortfolioSpan {
    fn new(size: usize, households: usize) -> Self {
        Self {
            size,
            homes: households * HOUSEHOLD_FLOW_WORDS,
        }
    }

    pub fn firms(self) -> usize {
        self.size - self.homes
    }
}
scalar_launch! {
    #[derive(CubeType, CubeLaunch, Clone, Copy, Default)]
    pub struct TaxBracket => TaxBracketLaunch {
        pub low: u32,
        pub high: u32,
        pub rate: u32,
    }
}
scalar_launch! {
    #[derive(CubeType, CubeLaunch, Clone, Copy, Default)]
    pub struct HomeProductionTerms => HomeProductionTermsLaunch {
        pub baking_minutes: u32,
        pub cultivation_minutes: u32,
        pub harvest_start: u32,
        pub harvest_days: u32,
        pub annual_yield_per_plot: u32,
        pub grain_price: u32,
    }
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

scalar_launch! {
    #[derive(CubeType, CubeLaunch, Clone, Copy)]
    pub struct FoodConfig => FoodConfigLaunch {
        #[cube(comptime)]
        pub rationing: FoodRationing,
        #[cube(comptime)]
        pub income: FoodIncome,
        pub medium_salary: u32,
        pub rich_salary: u32,
        pub wheat_kg_per_hectare: u32,
        #[cube(comptime)]
        pub commercial_wheat: WheatHusbandry,
    }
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

#[derive(CubeType, CubeLaunch, Clone)]
#[expand(derive(Clone))]
pub struct CommercialTables {
    pub portfolios: Box<[u32]>,
    pub brokers: Box<[u32]>,
}

#[derive(CubeType, CubeLaunch, Clone)]
#[expand(derive(Clone))]
pub struct MarketTables {
    pub price_table: Box<[u32]>,
    opening: Box<[u32]>,
    #[cube(comptime)]
    pub ring_occupancy: RingOccupancy,
    commercial: ComptimeOption<CommercialTables>,
}

#[derive(CubeType, CubeLaunch)]
pub struct PlanningTables {
    pub market: MarketTables,
}

impl<'a> From<&'a mut MarketTablesExpand> for &'a MarketTablesExpand {
    fn from(tables: &'a mut MarketTablesExpand) -> Self {
        tables
    }
}

#[derive(CubeType, CubeLaunch)]
pub struct EconomyConfig {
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
    pub search_radius: u32,
    pub map_size: u32,
    pub checkout_seed: u32,
    pub commute_speed: u32,
    pub shipment_speed: u32,
    pub transport: TransportTables,
    pub household_need: u32,
    pub food: FoodConfig,
    #[cube(comptime)]
    pub economy: Economy,
    #[cube(comptime)]
    pub household_members: HouseholdMembers,
    pub home: HomeProductionTerms,
    pub market_table: Words,
    #[cube(comptime)]
    pub commercial_networks: CommercialNetworks,
    pub work_cap: u32,
    pub reserved_minutes: u32,
    pub forecast_weight: u32,
    pub coverage: u32,
    pub distribution_rate: u32,
    pub minimum_price: u32,
    pub maximum_price: u32,
    pub delivery_penalty: u32,
    pub reserve_low: u32,
    pub reserve_high: u32,
    pub spatial_side: u32,
    pub fatigue: FatigueConfig,
    pub wage_increment: u32,
    pub starting_wage: u32,
    pub price_response: u32,
    pub shop_discovery: u32,
    #[cube(comptime)]
    pub payroll: PayrollTax,
    pub tax_base_rate: u32,
    pub employee_charge: u32,
    pub household_rent: u32,
    pub firm_rent: u32,
    pub bargaining: BargainingConfig,
    #[cube(comptime)]
    pub home_production: HomeProduction,
    pub tax_brackets: Sequence<TaxBracket>,
    #[cube(comptime)]
    pub property: PropertyModel,
    pub property_regions: Words,
    pub grain_farms: Words,
    pub rental_accounts: Words,
    pub rental_businesses: u32,
    pub small_business_expansion: u32,
    pub industrial_expansion: u32,
}

struct CartageAccounts {
    accounts: CubeTensor,
    firms: u32,
}

impl CartageAccounts {
    fn new(device: &Device, state: &State) -> Self {
        let mut carriers = state
            .actors
            .firm_indices()
            .filter(|&row| state.actors.kind(row) == ActorKind::Firm(Good::Railway))
            .map(|row| row as u32)
            .collect::<Vec<_>>();
        let cartage_firms = carriers.len() as u32;
        carriers.extend(
            state
                .actors
                .iter()
                .enumerate()
                .filter(|(_, actor)| actor.kind.is_household())
                .map(|(row, _)| row as u32),
        );
        Self {
            accounts: device.tensor(&carriers),
            firms: cartage_firms,
        }
    }
}

struct ConfigurationTables {
    rentals: RentalRegistry,
    transport: TransportNetworks,
    modes: &'static dyn Transport,
    cartage: CartageAccounts,
    market_opening: MarketOpening,
    price_table: CubeTensor,
    portfolios: CubeTensor,
    broker_table: CubeTensor,
    broker_directory: BrokerDirectory,
    towns: TownIndex,
}

#[cube]
impl MarketTables {
    pub fn commercial(&self) -> &CommercialTables {
        self.commercial.as_ref().unwrap()
    }

    pub fn commercial_mut(&mut self) -> &mut CommercialTables {
        self.commercial.as_mut().unwrap()
    }

    pub fn opening_price(&self, good: u32) -> u32 {
        self.opening[good as usize]
    }

    pub fn construction_quote(&self) -> u32 {
        self.opening[comptime!(CONSTRUCTION_QUOTE_WORD)]
    }

    pub fn set_construction_quote(&mut self, price: u32) {
        self.opening[comptime!(CONSTRUCTION_QUOTE_WORD)] = price;
    }

    pub fn ring_occupied(&self, actor: u32, good: u32) -> bool {
        self.ring_goods(actor) & (1u32 << good) != 0
    }

    pub fn ring_goods(&self, actor: u32) -> u32 {
        match comptime!(self.ring_occupancy) {
            RingOccupancy::Tracked => self.opening[comptime!(OPENING_PRICE_WORDS) + actor as usize],
            RingOccupancy::Untracked => u32::new(comptime!((1i64 << Good::COUNT) - 1)),
        }
    }

    pub fn mark_ring_occupancy(&mut self, actor: u32, good: u32) {
        self.mark_ring_goods(actor, 1u32 << good);
    }

    pub fn mark_ring_goods(&mut self, actor: u32, goods: u32) {
        if comptime!(self.ring_occupancy == RingOccupancy::Tracked) {
            let at = comptime!(OPENING_PRICE_WORDS) + actor as usize;
            let held = self.opening[at];
            if held & goods != goods {
                self.opening[at] = held | goods;
            }
        }
    }
}

#[cube]
impl EconomyConfig {
    pub fn query_members(&self) -> u32 {
        SpatialSegments::new(self.spatial_side * self.spatial_side, self.actors).query_members()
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

    pub fn delivery_column(&self, good_index: u32, slot: u32) -> LedgerField {
        LedgerField::shipment(self, good_index, slot)
    }

    pub fn waiting_column(&self, good_index: u32, slot: u32) -> LedgerField {
        LedgerField::awaiting(self, good_index, slot)
    }
}

#[derive(Clone)]
enum MarketOpening {
    Prices(CubeTensor),
    TrackedRings(CubeTensor),
}

impl MarketOpening {
    fn new(device: &Device, scenario: &Scenario) -> Self {
        let mut prices = [0; OPENING_PRICE_WORDS];
        for (price, good) in prices.iter_mut().zip(Good::ALL) {
            *price = scenario.initial_price(good);
        }
        prices[CONSTRUCTION_QUOTE_WORD] = u32::MAX;
        Self::Prices(device.tensor(&prices))
    }

    fn buffer(&self) -> &CubeTensor {
        match self {
            Self::Prices(buffer) | Self::TrackedRings(buffer) => buffer,
        }
    }

    fn occupancy(&self) -> RingOccupancy {
        match self {
            Self::Prices(_) => RingOccupancy::Untracked,
            Self::TrackedRings(_) => RingOccupancy::Tracked,
        }
    }

    fn track_rings(&mut self, device: &Device, stride: u32) {
        let grown = device.empty(OPENING_PRICE_WORDS + (stride as usize).next_multiple_of(4));
        device.clear(&grown);
        tensor::copy_contiguous(device, self.buffer(), &grown);
        *self = Self::TrackedRings(grown);
    }

    fn grow(&mut self, device: &Device, stride: u32) {
        match self {
            Self::TrackedRings(buffer)
                if buffer.meta.num_elements() < OPENING_PRICE_WORDS + stride as usize =>
            {
                self.track_rings(device, stride);
            }
            _ => (),
        }
    }
}

pub struct Configuration {
    pub heating_per_person: u32,
    rentals: RentalRegistry,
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
    market_opening: MarketOpening,
    pub market_table: CubeTensor,
    pub commercial_networks: CommercialNetworks,
    pub work_cap: u32,
    pub reserved_minutes: u32,
    pub forecast_weight: u32,
    pub coverage: u32,
    pub distribution_rate: u32,
    pub minimum_price: u32,
    pub maximum_price: u32,
    pub delivery_penalty: u32,
    pub reserve_low: u32,
    pub reserve_high: u32,
    pub spatial_side: u32,
    pub fatigue: FatigueConfig,
    pub wage_increment: u32,
    pub starting_wage: u32,
    pub price_response: u32,
    pub shop_discovery: u32,
    pub payroll: PayrollTax,
    pub tax_base_rate: u32,
    pub employee_charge: u32,
    pub household_rent: u32,
    pub firm_rent: u32,
    pub bargaining: BargainingConfig,
    pub price_table: CubeTensor,
    pub portfolios: CubeTensor,
    pub broker_table: CubeTensor,
    pub broker_directory: BrokerDirectory,
    pub home_production: HomeProduction,
    pub tax_brackets: Vec<TaxBracket>,
    pub property: PropertyModel,
    pub property_regions: CubeTensor,
    pub grain_farms: CubeTensor,
    pub producer_bids: ProducerBids,
    pub towns: TownIndex,
    pub cartage_accounts: CubeTensor,
    pub cartage_firms: u32,
    pub rental_accounts: CubeTensor,
    pub rental_businesses: u32,
    pub small_business_expansion: u32,
    pub industrial_expansion: u32,
}
impl Configuration {
    fn portfolio_size(networks: CommercialNetworks, firms: usize, households: usize) -> usize {
        match networks {
            CommercialNetworks::Disabled => 0,
            CommercialNetworks::Relationships
            | CommercialNetworks::Information
            | CommercialNetworks::Enabled => PortfolioLayout { firms }.words(households),
        }
    }

    #[cfg(any(test, feature = "testing"))]
    pub fn portfolio_buffer(&self, direction: CopyDirection) -> Option<CubeTensor> {
        let layout = PortfolioLayout {
            firms: (self.actors - self.first_firm) as usize,
        };
        self.commercial_buffer(direction)
            .map(|buffer| tensor::word_slice(&buffer, 0, layout.firm_words()))
    }

    pub fn commercial_buffer(&self, direction: CopyDirection) -> Option<CubeTensor> {
        let size = self.portfolios.meta.num_elements() / 2;
        (size > 0).then(|| {
            tensor::word_slice(
                &self.portfolios,
                match direction {
                    CopyDirection::Save => 0,
                    CopyDirection::Restore => size,
                },
                size,
            )
        })
    }

    pub fn commercial_history(
        &self,
        device: &Device,
        direction: CopyDirection,
    ) -> anyhow::Result<Vec<u32>> {
        let layout = PortfolioLayout {
            firms: (self.actors - self.first_firm) as usize,
        };
        let mut words = self
            .commercial_buffer(direction)
            .map(|buffer| device.read(&buffer))
            .transpose()?
            .unwrap_or_default();
        if !words.is_empty() {
            let tail = layout.household_start();
            match words[tail..].iter().all(|&word| word == 0) {
                true => words.truncate(layout.firm_words()),
                false => {
                    words.drain(layout.firm_words()..tail);
                }
            }
        }
        Ok(words)
    }

    fn create_portfolios(device: &Device, size: usize, state: &State, firms: usize) -> CubeTensor {
        let layout = PortfolioLayout { firms };
        let mut words = vec![0; (2 * size).max(1)];
        if size > 0 {
            let count = state.commercial_history.len().min(layout.firm_words());
            let tail = layout.household_start();
            let homes = &state.commercial_history[count..];
            for offset in [0, size] {
                words[offset..offset + count].copy_from_slice(&state.commercial_history[..count]);
                words[offset + tail..offset + tail + homes.len()].copy_from_slice(homes);
            }
        }
        device.tensor(&words)
    }

    fn grown_portfolios(&self, device: &Device, size: usize, households: usize) -> CubeTensor {
        let old = PortfolioSpan::new(
            self.portfolios.meta.num_elements() / 2,
            self.first_firm as usize,
        );
        let new = PortfolioSpan::new(size, households);
        match old == new {
            true => self.portfolios.clone(),
            false => {
                let grown = device.empty((2 * size).max(1));
                device.clear(&grown);
                let copies = (new.size > 0 && old.size > 0).then(|| {
                    [
                        PortfolioCopy {
                            start: 0,
                            dest: 0,
                            count: old.firms().min(new.firms()),
                        },
                        PortfolioCopy {
                            start: old.firms(),
                            dest: new.firms(),
                            count: old.homes.min(new.homes),
                        },
                    ]
                });
                (0..2)
                    .flat_map(|version| copies.iter().flatten().map(move |copy| (version, copy)))
                    .filter(|(_, copy)| copy.count > 0)
                    .for_each(|(version, copy)| {
                        tensor::copy_contiguous(
                            device,
                            &tensor::word_slice(
                                &self.portfolios,
                                version * old.size + copy.start,
                                copy.count,
                            ),
                            &tensor::word_slice(&grown, version * new.size + copy.dest, copy.count),
                        )
                    });
                grown
            }
        }
    }

    pub fn price_table_words(scenario: &Scenario, firms: usize) -> usize {
        let config = scenario.config();
        regions::TRIP_FARES
            + regions::fare_words(config.search_radius)
            + regions::quote_words(firms)
            + exchange::words(
                config.commercial_networks,
                firms,
                scenario.population_rows(),
            )
    }

    pub fn market_table_words(actors: usize, firms: usize) -> usize {
        MAILBOX_START + 2 * actors + regions::words(firms)
    }

    fn price_buffer(device: &Device, scenario: &Scenario, firms: usize) -> CubeTensor {
        let config = scenario.config();
        let prices = regions::price_table(config);
        let exchange = exchange::words(
            config.commercial_networks,
            firms,
            scenario.population_rows(),
        );
        let start = prices.len() + regions::quote_words(firms);
        let table = device.empty(Self::price_table_words(scenario, firms));
        device.write(&table, &prices);
        if exchange > 0 {
            device.fill(&tensor::word_slice(&table, start, exchange), u32::MAX);
        }
        table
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
        let firms = state.actors.len() - scenario.population_rows();
        Self::from_tables(
            device,
            scenario,
            state,
            ConfigurationTables {
                rentals,
                transport: networks,
                modes,
                cartage: CartageAccounts::new(device, state),
                market_opening: MarketOpening::new(device, scenario),
                price_table: Self::price_buffer(device, scenario, firms),
                portfolios: Self::create_portfolios(
                    device,
                    Self::portfolio_size(
                        scenario.config().commercial_networks,
                        firms,
                        scenario.population_rows(),
                    ),
                    state,
                    firms,
                ),
                broker_table: directory.buffer(device, scenario.population_rows(), firms),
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
        self.market_opening.track_rings(device, self.state_stride);
    }

    pub fn ring_occupancy(&self) -> RingOccupancy {
        self.market_opening.occupancy()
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
        self.market_opening.grow(device, stride);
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
                CartageAccounts {
                    accounts: self.cartage_accounts.clone(),
                    firms: self.cartage_firms,
                }
            }
            _ => CartageAccounts::new(device, state),
        };
        let rentals = self.rentals.updated(scenario, previous, state, changes);
        let networks = self.modes.updated(&self.transport, device, scenario, state);
        let firms = state.actors.len() - scenario.population_rows();
        let old_firms = (self.actors - self.first_firm) as usize;
        let config = scenario.config();
        let same_firm_blocks = exchange::padded_firms(firms) == exchange::padded_firms(old_firms);
        let same_households = self.first_firm as usize == scenario.population_rows();
        let same_prices = self.map_size == config.map_size
            && self.search_radius == config.search_radius
            && self.shipment_speed == config.shipment_speed
            && self.starting_wage == config.wage
            && self.commercial_networks == config.commercial_networks;
        Self::from_tables(
            device,
            scenario,
            state,
            ConfigurationTables {
                rentals,
                transport: networks,
                modes: self.modes,
                cartage,
                market_opening: self.market_opening.clone(),
                price_table: match same_prices && same_firm_blocks && same_households {
                    true => self.price_table.clone(),
                    false => Self::price_buffer(device, scenario, firms),
                },
                portfolios: self.grown_portfolios(
                    device,
                    Self::portfolio_size(
                        config.commercial_networks,
                        firms,
                        scenario.population_rows(),
                    ),
                    scenario.population_rows(),
                ),
                broker_table: match same_firm_blocks && directory == self.broker_directory {
                    true => self.broker_table.clone(),
                    false => directory.buffer(device, scenario.population_rows(), firms),
                },
                broker_directory: directory,
                towns: self.towns.clone(),
            },
        )
    }

    pub fn relocate_brokers(&mut self, device: &Device, scenario: &Scenario, state: &State) {
        let directory = self
            .broker_directory
            .updated(&state.actors, self.map_size, &[]);
        if directory != self.broker_directory {
            directory.write_members(
                device,
                &self.broker_table,
                scenario.population_rows(),
                state.actors.len() - scenario.population_rows(),
            );
            self.broker_directory = directory;
        }
    }

    pub fn update_rentals(
        &mut self,
        device: &Device,
        scenario: &Scenario,
        state: &State,
        changes: impl IntoIterator<Item = usize>,
    ) {
        match self.rentals.refresh(scenario, state, changes) {
            RentalRefresh::Current => (),
            RentalRefresh::Changed => {
                let words = self.rentals.words();
                let businesses = self.rentals.accounts.len() as u32;
                match (
                    self.rental_accounts.meta.num_elements(),
                    self.rental_businesses,
                ) == (words.len(), businesses)
                {
                    true => device.write(&self.rental_accounts, &words),
                    false => self.rental_accounts = device.tensor(&words),
                }
                self.rental_businesses = businesses;
            }
        }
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
            market_opening,
            price_table,
            portfolios,
            broker_table,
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
            cartage_accounts: cartage.accounts,
            cartage_firms: cartage.firms,
            rental_accounts: device.tensor(&rentals.words()),
            rental_businesses: rentals.accounts.len() as u32,
            rentals,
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
            producer_bids: ProducerBids::new(
                device,
                &state.actors,
                config.commercial_networks,
                &broker_directory,
                scenario.ring() as u32,
            ),
            towns,
            grain_farms: device.tensor(
                &state
                    .actors
                    .firm_indices()
                    .filter(|&index| state.actors.kind(index) == ActorKind::Firm(Good::Grain))
                    .map(|index| index as u32)
                    .chain([u32::MAX])
                    .collect::<Vec<_>>(),
            ),
            property_regions: device.tensor(bytemuck::cast_slice(
                &config.property.as_ref().map_or_else(
                    || vec![PropertyRegionRecord::zeroed()],
                    |property| {
                        property
                            .regions
                            .iter()
                            .map(|region| PropertyRegionRecord {
                                lower_x: region.lower.x,
                                lower_y: region.lower.y,
                                upper_x: region.upper.x,
                                upper_y: region.upper.y,
                                plots: region.plots,
                                landowner: state
                                    .actors
                                    .row_of(region.landowner)
                                    .expect("validated landowner")
                                    .word(),
                            })
                            .collect()
                    },
                ),
            )),
            home_production: match config.household_production {
                HouseholdProduction::Unavailable => HomeProduction::Unavailable,
                HouseholdProduction::Available { .. } => HomeProduction::Available,
            },
            market_opening,
            commercial_networks: config.commercial_networks,
            broker_directory,
            market_table: {
                let mut prefix = Good::ALL.map(Good::consumption_interval).to_vec();
                prefix.resize(HARVEST_CALENDAR_START, 0);
                prefix.extend(harvest_calendar);
                let base = prefix.len() + 2 * state.actors.len();
                let firms = state.actors.len() - scenario.population_rows();
                let table = device.empty(Self::market_table_words(state.actors.len(), firms));
                prefix.resize(base + regions::REGIONAL_ASKS, 0);
                device.write(&table, &prefix);
                table
            },
            work_cap: config.work_cap,
            reserved_minutes: config.reserved_minutes,
            forecast_weight: config.forecast_weight.get(),
            coverage: config.coverage,
            distribution_rate: config.distribution_rate.get(),
            minimum_price: config.minimum_price.get(),
            maximum_price: config.maximum_price,
            delivery_penalty: config.delivery_penalty,
            reserve_low: config.reserve as u32,
            reserve_high: (config.reserve >> WORD_BITS) as u32,
            spatial_side: config.map_size.div_ceil(config.search_radius),
            fatigue: FatigueConfig::new(config),
            wage_increment: config.behavior.wage_increment,
            starting_wage: config.wage,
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
            portfolios,
            broker_table,
        }
    }
    pub fn tables(&self) -> MarketTablesLaunch {
        MarketTablesLaunch {
            price_table: self.price_table.buffer_arg(),
            opening: self.market_opening.buffer().buffer_arg(),
            ring_occupancy: self.market_opening.occupancy(),
            commercial: None.into(),
        }
    }

    pub fn commercial_tables(&self) -> MarketTablesLaunch {
        MarketTablesLaunch {
            commercial: Some(CommercialTablesLaunch {
                portfolios: self.portfolios.buffer_arg(),
                brokers: self.broker_table.buffer_arg(),
            })
            .into(),
            ..self.tables()
        }
    }

    pub fn planning_tables(&self) -> PlanningTablesLaunch {
        PlanningTablesLaunch {
            market: match self.commercial_networks {
                CommercialNetworks::Enabled => self.commercial_tables(),
                CommercialNetworks::Disabled
                | CommercialNetworks::Relationships
                | CommercialNetworks::Information => self.tables(),
            },
        }
    }

    pub fn launch(&self) -> EconomyConfigLaunch {
        launch_copy!(self => EconomyConfigLaunch {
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
            maximum_price,
            delivery_penalty,
            reserve_low,
            reserve_high,
            spatial_side,
            wage_increment,
            starting_wage,
            price_response,
            shop_discovery,
            payroll,
            tax_base_rate,
            employee_charge,
            household_rent,
            firm_rent,
            home_production,
        };
            rental_accounts: self.rental_accounts.buffer_arg(),
            property_regions: self.property_regions.buffer_arg(),
            grain_farms: self.grain_farms.buffer_arg(),
            brokers: self.broker_directory.len() as u32,
            transport: self.transport.launch(),
            home: self.home.launch(),
            food: self.food.launch(),
            fatigue: self.fatigue.launch(),
            market_table: self.market_table.buffer_arg(),
            bargaining: self.bargaining.launch(),
            tax_brackets: self
                .tax_brackets
                .iter()
                .map(|bracket| bracket.launch())
                .collect(),
        )
    }
}

word_layout!(
    pub struct PropertyRegionRecord {
        lower_x: u32 => LOWER_X,
        lower_y: u32 => LOWER_Y,
        upper_x: u32 => UPPER_X,
        upper_y: u32 => UPPER_Y,
        plots: u32 => PLOTS,
        landowner: u32 => LANDOWNER,
    }
);
