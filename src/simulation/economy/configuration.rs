use super::households::FatigueConfig;
use super::market::{
    producer_bids::{MAILBOX_START, ProducerBids},
    search::{
        exchange::{self, BrokerDirectory},
        regions,
    },
};
use super::parameters::MarketClockLayout;
use super::policy::{DISCOVERY_CANDIDATES, MATCHING_ROUNDS, MAX_GRAIN_COLLECTION_ROUNDS};
use super::{
    LaneSlot, property::PropertyRegionRecord, rebase_lane_buffer, rebase_lane_words,
    transport::railway,
};
use crate::domain::{
    ActorKind, ActorRows, BASE_FIELDS, Economy, Good, MillModel, Scenario, State, StoreNetwork,
    calendar::{self, DAYS_PER_YEAR, Weather},
    commerce::{HOUSEHOLD_FLOW_WORDS, PORTFOLIO_WORDS},
    enterprise::{CommercialNetworks, HouseholdProduction},
    food::{FoodIncome, FoodPolicy, WheatHusbandry},
    landlords::{RentalChanges, RentalRefresh, RentalRegistry},
};
use crate::simulation::capabilities::{Backend, PlaneProfile};
use crate::simulation::{
    Device,
    economy::{bargaining::BargainingConfig, market::lanes::LaneMode, spatial::SpatialSegments},
    gpu::tensor,
    runtime::checkpoint::CopyDirection,
    storage::{layout::WORD_BITS, tiles::Words},
    system::{AsBufferArg, Tiling},
};
use burn_wgpu::CubeTensor;
use bytemuck::Zeroable;
use cubecl::prelude::*;

const RING_OCCUPANCY_MIN_ACTORS: u32 = 65_536;
const CONSTRUCTION_QUOTE_WORD: usize = Good::COUNT;
const OPENING_PRICE_WORDS: usize = (CONSTRUCTION_QUOTE_WORD + 1).next_multiple_of(4);
pub(crate) const CHECKOUT_BATCH_ROUNDS: usize = 8;
pub(crate) const CHECKOUT_CLOCK_START: usize = MarketClockLayout::END;
pub(super) const HARVEST_CALENDAR_START: usize = CHECKOUT_CLOCK_START + 1 + CHECKOUT_BATCH_ROUNDS;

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
pub(crate) use scalar_launch;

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
        exchange::padded_firms(self.firms) * PORTFOLIO_WORDS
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

    fn firms(self) -> usize {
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

#[derive(Clone)]
pub(crate) struct LaneTable {
    pub(crate) mode: LaneMode,
    pub(crate) table: CubeTensor,
    pub(crate) count: u32,
}

impl LaneTable {
    pub(crate) fn single(device: &Device) -> Self {
        Self {
            mode: LaneMode::Single,
            table: device.tensor(&[0; 2 * LaneSlot::COUNT + 1]),
            count: 1,
        }
    }

    pub(crate) fn batched(table: CubeTensor, count: u32) -> Self {
        Self {
            mode: LaneMode::Batched,
            table,
            count,
        }
    }

    pub(crate) fn spread(&self, tiling: Tiling) -> Tiling {
        match self.mode {
            LaneMode::Batched => tiling.spread(self.count),
            LaneMode::Single => tiling,
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub struct CommercialTables {
    pub portfolios: Box<[u32]>,
    pub brokers: Box<[u32]>,
}

#[derive(CubeType, CubeLaunch)]
pub struct MarketTables {
    pub price_table: Box<[u32]>,
    opening: Box<[u32]>,
    #[cube(comptime)]
    pub(crate) ring_occupancy: RingOccupancy,
    commercial: ComptimeOption<CommercialTables>,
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
    pub ring: u32,
    pub grain_rounds: u32,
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
    pub railway: railway::RailNetwork,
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
    lanes: ComptimeOption<Words>,
    #[cube(comptime)]
    pub lane_mode: LaneMode,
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
    railway: railway::Network,
    cartage: CartageAccounts,
    market_opening: MarketOpening,
    price_table: CubeTensor,
    portfolios: CubeTensor,
    broker_table: CubeTensor,
    broker_directory: BrokerDirectory,
}

#[cube]
impl EconomyConfig {
    pub fn lane_table(&self) -> &Words {
        self.lanes.as_ref().unwrap()
    }

    pub fn rebase_market_table(&mut self, lane: u32) {
        let lanes = self.lane_table().clone();
        rebase_lane_words(&mut self.market_table, &lanes, lane, LaneSlot::Markets);
    }
}

#[cube]
impl MarketTables {
    pub fn commercial(&self) -> &CommercialTables {
        self.commercial.as_ref().unwrap()
    }

    pub fn commercial_mut(&mut self) -> &mut CommercialTables {
        self.commercial.as_mut().unwrap()
    }

    pub fn rebase(&mut self, lanes: &Words, lane: u32) {
        rebase_lane_buffer(&mut self.price_table, lanes, lane, LaneSlot::Prices);
        rebase_lane_buffer(
            &mut self.commercial.as_mut().unwrap().brokers,
            lanes,
            lane,
            LaneSlot::Brokers,
        );
    }

    pub(crate) fn opening_price(&self, good: u32) -> u32 {
        self.opening[good as usize]
    }

    pub(crate) fn construction_quote(&self) -> u32 {
        self.opening[comptime!(CONSTRUCTION_QUOTE_WORD)]
    }

    pub(crate) fn set_construction_quote(&mut self, price: u32) {
        self.opening[comptime!(CONSTRUCTION_QUOTE_WORD)] = price;
    }

    pub(crate) fn ring_occupied(&self, actor: u32, good: u32) -> bool {
        self.ring_goods(actor) & (1u32 << good) != 0
    }

    pub(crate) fn ring_goods(&self, actor: u32) -> u32 {
        match comptime!(self.ring_occupancy) {
            RingOccupancy::Tracked => self.opening[comptime!(OPENING_PRICE_WORDS) + actor as usize],
            RingOccupancy::Untracked => u32::new(comptime!((1i64 << Good::COUNT) - 1)),
        }
    }

    pub(crate) fn mark_ring_occupancy(&mut self, actor: u32, good: u32) {
        self.mark_ring_goods(actor, 1u32 << good);
    }

    pub(crate) fn mark_ring_goods(&mut self, actor: u32, goods: u32) {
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

    pub fn coordinate(&self, field: u32, actor: u32) -> u32 {
        field * self.state_stride + actor
    }

    pub fn delivery_column(&self, good_index: u32, slot: u32) -> u32 {
        BASE_FIELDS as u32 + good_index * self.ring + slot
    }

    pub fn waiting_column(&self, delivery_column: u32) -> u32 {
        delivery_column + Good::COUNT as u32 * self.ring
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
    pub(crate) lanes: LaneTable,
    pub heating_per_person: u32,
    rentals: RentalRegistry,
    pub actors: u32,
    pub state_stride: u32,
    pub fields: u32,
    pub ring: u32,
    pub grain_rounds: u32,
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
    pub railway: railway::Network,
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
    pub(crate) broker_directory: BrokerDirectory,
    pub home_production: HomeProduction,
    pub tax_brackets: Vec<TaxBracket>,
    pub property: PropertyModel,
    pub property_regions: CubeTensor,
    pub grain_farms: CubeTensor,
    pub producer_bids: ProducerBids,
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

    #[cfg(test)]
    pub(crate) fn portfolio_buffer(&self, direction: CopyDirection) -> Option<CubeTensor> {
        let layout = PortfolioLayout {
            firms: (self.actors - self.first_firm) as usize,
        };
        self.commercial_buffer(direction)
            .map(|buffer| tensor::word_slice(&buffer, 0, layout.firm_words()))
    }

    pub(crate) fn commercial_buffer(&self, direction: CopyDirection) -> Option<CubeTensor> {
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

    pub(crate) fn commercial_history(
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

    pub(crate) fn price_table_words(scenario: &Scenario, firms: usize) -> usize {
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

    pub(crate) fn market_table_words(actors: usize, firms: usize) -> usize {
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
            device.write(
                &tensor::word_slice(&table, start, exchange),
                &vec![u32::MAX; exchange],
            );
        }
        table
    }

    pub fn new(device: &Device, scenario: &Scenario, state: &State) -> Self {
        let rentals = RentalRegistry::new(scenario, state);
        let railway = railway::Network::new(device, scenario, state);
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
                railway,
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
            },
        )
    }

    pub(crate) fn initialize_ring_occupancy(&mut self, device: &Device) {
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

    fn enable_ring_occupancy(&mut self, device: &Device) {
        self.market_opening.track_rings(device, self.state_stride);
    }

    pub(crate) fn ring_occupancy(&self) -> RingOccupancy {
        self.market_opening.occupancy()
    }

    pub(crate) fn set_state_stride(&mut self, device: &Device, stride: u32) {
        self.market_opening.grow(device, stride);
        self.state_stride = stride;
    }

    #[cfg(test)]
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
        let railway = self.railway.updated(device, scenario, state);
        let firms = state.actors.len() - scenario.population_rows();
        let old_firms = (self.actors - self.first_firm) as usize;
        let config = scenario.config();
        let same_firm_blocks = exchange::padded_firms(firms) == exchange::padded_firms(old_firms);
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
                railway,
                cartage,
                market_opening: self.market_opening.clone(),
                price_table: match same_prices && same_firm_blocks {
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
            },
        )
    }

    pub(crate) fn relocate_brokers(&mut self, device: &Device, scenario: &Scenario, state: &State) {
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
            railway,
            cartage,
            market_opening,
            price_table,
            portfolios,
            broker_table,
            broker_directory,
        }: ConfigurationTables,
    ) -> Self {
        let config = scenario.config();
        let collection_days = config
            .distributors
            .iter()
            .filter(|store| store.good == Good::Grain)
            .map(|store| store.reserve_days.min(config.coverage.max(1)) as usize)
            .sum::<usize>();
        let grain_rounds = match (config.economy, collection_days) {
            (Economy::Industrial, 1..) => scenario
                .population_rows()
                .div_ceil(collection_days)
                .clamp(MATCHING_ROUNDS, MAX_GRAIN_COLLECTION_ROUNDS),
            _ => MATCHING_ROUNDS,
        };
        let home = HomeProductionTerms::new(config.household_production, config.prices[0]);
        let harvest_calendar = calendar::dealer_harvest_calendar(
            home.harvest_start,
            home.harvest_days,
            scenario.ring() as u32,
        );
        Self {
            lanes: LaneTable::single(device),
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
            ring: scenario.ring() as u32,
            grain_rounds: grain_rounds as u32,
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
            railway,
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
                config.map_size,
                config.commercial_networks,
                &broker_directory,
            ),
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
                                    .index_of(region.landowner)
                                    .expect("validated landowner")
                                    as u32,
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
            ring,
            grain_rounds,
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
            railway: self.railway.launch(),
            home: self.home.launch(),
            food: self.food.launch(),
            fatigue: self.fatigue.launch(),
            market_table: self.market_table.buffer_arg(),
            bargaining: self.bargaining.launch(),
            lanes: match self.lanes.mode {
                LaneMode::Single => None,
                LaneMode::Batched => Some(self.lanes.table.buffer_arg()),
            }
            .into(),
            lane_mode: self.lanes.mode,
            tax_brackets: self
                .tax_brackets
                .iter()
                .map(|bracket| bracket.launch())
                .collect(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::{Actor, Experiment, Position};
    use anyhow::Result;

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn empty_ring_tracking_preserves_new_bookings_and_dense_audits_on_gpu() -> Result<()> {
        use crate::domain::{FirmSeed, HouseholdSeed, PerGood, Population, Technique};
        use crate::simulation::{Simulation, economy::accounting::audit::RingValidation};

        let device = crate::tests::support::device(64)?;
        let mut config = Scenario::baseline(29, 42, Experiment::Transport)?
            .config()
            .clone();
        config.population = Some(Population {
            households: (1..=29)
                .map(|identity| HouseholdSeed {
                    identity,
                    position: Position { x: 0, y: 0 },
                    cash: 100_000,
                    inventories: PerGood::default(),
                    fatigue: 0,
                })
                .collect(),
            firms: [Good::Grain, Good::Flour, Good::Bread]
                .into_iter()
                .map(|good| {
                    let mut inventories = PerGood::default();
                    inventories[good] = 1_000;
                    Ok(FirmSeed {
                        identity: 29 + good as u64,
                        position: Position { x: 100, y: 0 },
                        owner: 1,
                        good,
                        cash: 1_000,
                        inventories,
                        capacity: 1,
                        technique: Technique::new(60, u32::from(good != Good::Grain), 3)?,
                        wage: 1,
                        price: 10,
                    })
                })
                .collect::<Result<_>>()?,
        });
        let scenario = Scenario::new(config)?;
        let mut simulation = Simulation::new(scenario, device.clone())?;
        assert_eq!(simulation.economy.config.state_stride % 32, 0);
        assert_eq!(simulation.snapshot.transit, PerGood::default());
        simulation.economy.config.enable_ring_occupancy(&device);
        simulation.advance()?;
        let tracked = simulation.observe_rings(RingValidation::Occupied)?;
        let tracked_mask = device.read(
            simulation
                .recovery
                .snapshot_copy
                .ring_mask()
                .expect("ring mask"),
        )?;
        assert!(tracked.transit[Good::Flour] > 0);
        assert_eq!(tracked.transit[Good::Bread], 0);
        assert_eq!(simulation.observe()?, tracked);
        assert_eq!(
            device.read(
                simulation
                    .recovery
                    .snapshot_copy
                    .ring_mask()
                    .expect("ring mask")
            )?,
            tracked_mask
        );
        Ok(())
    }

    #[test]
    fn grown_portfolios_keep_household_rows_when_population_rows_change_on_gpu() -> Result<()> {
        use crate::domain::commerce::{HOUSEHOLD_FLOW_WORDS, PORTFOLIO_WORDS};
        let device = crate::tests::support::device(64)?;
        let mut config = Scenario::baseline(4, 42, Experiment::Baseline)?
            .config()
            .clone();
        config.commercial_networks = CommercialNetworks::Relationships;
        let before = Scenario::new(config.clone())?;
        config.households += 2;
        let after = Scenario::new(config)?;
        let mut state = before.initial()?;
        let firm_words = (state.actors.len() - before.population_rows()) * PORTFOLIO_WORDS;
        let flows = (1..=before.population_rows() * HOUSEHOLD_FLOW_WORDS)
            .map(|word| word as u32)
            .collect::<Vec<_>>();
        state.commercial_history = std::iter::repeat_n(7, firm_words)
            .chain(flows.iter().copied())
            .collect();
        let cached = Configuration::new(&device, &before, &state);
        let grown = after.initial()?;
        assert_eq!(
            grown.actors.len() - after.population_rows(),
            state.actors.len() - before.population_rows()
        );
        let updated = cached.updated(&device, &after, &state.actors, &grown);
        let expected = std::iter::repeat_n(7, firm_words)
            .chain(flows)
            .chain(std::iter::repeat_n(0, 2 * HOUSEHOLD_FLOW_WORDS))
            .collect::<Vec<_>>();
        assert_eq!(
            updated.commercial_history(&device, CopyDirection::Save)?,
            expected
        );
        Ok(())
    }

    enum RentalChange {
        Migration,
        Ownership,
        Entry,
        Housing,
        BuildingMigration,
        Capacity,
    }

    #[test]
    fn cached_rental_configuration_matches_rebuilt_assignments_on_gpu() -> Result<()> {
        let scenario = Scenario::industrial(128, 42, Experiment::Baseline)?;
        let device = crate::tests::support::device(64)?;
        let mut state = scenario.initial()?;
        let mut cached = Configuration::new(&device, &scenario, &state);
        for change in [
            RentalChange::Migration,
            RentalChange::Ownership,
            RentalChange::Entry,
            RentalChange::Housing,
            RentalChange::BuildingMigration,
            RentalChange::Capacity,
        ] {
            let previous = state.actors.clone();
            let previous_accounts = cached.rental_accounts.clone();
            let previous_businesses = cached.rental_businesses;
            let housing = state
                .actors
                .iter()
                .position(|actor| actor.kind == ActorKind::Firm(Good::Housing))
                .unwrap();
            let changed = match change {
                RentalChange::Migration => {
                    let mut actor = state.actors.at(2);
                    actor.position = Position { x: 1, y: 1 };
                    state.actors.set(2, actor);
                    2
                }
                RentalChange::Ownership => {
                    let firm = state
                        .actors
                        .iter()
                        .position(|actor| actor.kind == ActorKind::Firm(Good::Bread))
                        .unwrap();
                    let mut actor = state.actors.at(firm);
                    actor.owner = 2;
                    state.actors.set(firm, actor);
                    firm
                }
                RentalChange::Entry | RentalChange::Housing => {
                    let kind = match change {
                        RentalChange::Entry => Good::Bread,
                        _ => Good::Housing,
                    };
                    state.actors.extend([Actor {
                        identity: state.next_identity,
                        position: Position { x: 2, y: 2 },
                        kind: ActorKind::Firm(kind),
                        owner: 3,
                        capacity: 1,
                    }]);
                    state.next_identity += 1;
                    state.actors.len() - 1
                }
                RentalChange::BuildingMigration => {
                    let mut actor = state.actors.at(housing);
                    actor.position = Position { x: 1, y: 2 };
                    state.actors.set(housing, actor);
                    housing
                }
                RentalChange::Capacity => {
                    let mut actor = state.actors.at(housing);
                    actor.capacity += 1;
                    state.actors.set(housing, actor);
                    housing
                }
            };
            match previous.len() == state.actors.len() {
                true => cached.update_rentals(&device, &scenario, &state, [changed]),
                false => cached = cached.updated(&device, &scenario, &previous, &state),
            }
            let rebuilt = Configuration::new(&device, &scenario, &state);
            if (
                previous.len(),
                previous_accounts.meta.num_elements(),
                previous_businesses,
            ) == (
                state.actors.len(),
                rebuilt.rental_accounts.meta.num_elements(),
                rebuilt.rental_businesses,
            ) {
                assert!(crate::simulation::gpu::tensor::same_buffer(
                    &previous_accounts,
                    &cached.rental_accounts,
                ));
            }
            assert_eq!(cached.rental_businesses, rebuilt.rental_businesses);
            assert_eq!(
                device.read(&cached.rental_accounts)?,
                device.read(&rebuilt.rental_accounts)?
            );
        }
        Ok(())
    }
}
