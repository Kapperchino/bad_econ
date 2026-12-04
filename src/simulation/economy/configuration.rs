use super::{market::search::exchange::BrokerDirectory, transport::railway};
use crate::domain::{Good, Scenario, State};
use crate::simulation::{
    Device, gpu::tensor, negotiation::BargainingConfig, parallel::ScanMode,
    storage::layout::WORD_BITS, system::AsBufferArg,
};
use cubecl::prelude::*;

const RING_OCCUPANCY_MIN_ACTORS: u32 = 65_536;
const CONSTRUCTION_QUOTE_WORD: usize = Good::COUNT;
const OPENING_PRICE_WORDS: usize = (CONSTRUCTION_QUOTE_WORD + 1).next_multiple_of(4);
pub(in crate::simulation) const CHECKOUT_BATCH_ROUNDS: usize = 8;
pub(in crate::simulation) const CHECKOUT_CLOCK_START: usize = Good::COUNT + 5;
pub(super) const HARVEST_CALENDAR_START: usize = CHECKOUT_CLOCK_START + 1 + CHECKOUT_BATCH_ROUNDS;

#[derive(Clone, Copy, Debug, Default, Hash, PartialEq, Eq)]
pub enum Feature {
    #[default]
    Disabled,
    Enabled,
}
impl<T> From<Option<&T>> for Feature {
    fn from(value: Option<&T>) -> Self {
        match value {
            None => Self::Disabled,
            Some(_) => Self::Enabled,
        }
    }
}

#[derive(CubeType, CubeLaunch, Clone, Copy, Default)]
pub struct TaxBracket {
    pub low: u32,
    pub high: u32,
    pub rate: u32,
}
impl TaxBracket {
    pub fn launch(self) -> TaxBracketLaunch {
        TaxBracketLaunch {
            low: self.low,
            high: self.high,
            rate: self.rate,
        }
    }
}
#[derive(CubeType, CubeLaunch, Clone, Copy, Default)]
pub struct HomeProduction {
    pub baking_minutes: u32,
    pub cultivation_minutes: u32,
    pub harvest_start: u32,
    pub harvest_days: u32,
    pub annual_yield_per_plot: u32,
    pub grain_price: u32,
}
impl HomeProduction {
    fn new(value: crate::domain::enterprise::HouseholdProduction, grain_price: u32) -> Self {
        match value {
            crate::domain::enterprise::HouseholdProduction::Unavailable => Self {
                harvest_start: crate::domain::calendar::HARVEST_START,
                harvest_days: crate::domain::calendar::HARVEST_DAYS,
                ..Self::default()
            },
            crate::domain::enterprise::HouseholdProduction::Available {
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
    pub fn launch(self) -> HomeProductionLaunch {
        HomeProductionLaunch {
            baking_minutes: self.baking_minutes,
            cultivation_minutes: self.cultivation_minutes,
            harvest_start: self.harvest_start,
            harvest_days: self.harvest_days,
            annual_yield_per_plot: self.annual_yield_per_plot,
            grain_price: self.grain_price,
        }
    }
}
#[derive(Clone)]
pub(in crate::simulation) struct LaneTable {
    pub(in crate::simulation) mode: crate::simulation::gpu::lanes::LaneMode,
    pub(in crate::simulation) table: burn_wgpu::CubeTensor,
    pub(in crate::simulation) count: u32,
}

impl LaneTable {
    pub(in crate::simulation) fn single(device: &Device) -> Self {
        Self {
            mode: crate::simulation::gpu::lanes::LaneMode::Single,
            table: device.tensor(&[0; 2 * crate::simulation::gpu::lanes::LaneSlot::COUNT + 1]),
            count: 1,
        }
    }

    pub(in crate::simulation) fn batched(table: burn_wgpu::CubeTensor, count: u32) -> Self {
        Self {
            mode: crate::simulation::gpu::lanes::LaneMode::Batched,
            table,
            count,
        }
    }

    pub(in crate::simulation) fn spread(
        &self,
        dispatch: crate::simulation::system::Dispatch,
    ) -> crate::simulation::system::Dispatch {
        use crate::simulation::system::Dispatch;
        match (self.mode, dispatch) {
            (
                crate::simulation::gpu::lanes::LaneMode::Batched,
                Dispatch::Grid(cubecl::CubeCount::Static(x, y, _)),
            ) => Dispatch::Grid(cubecl::CubeCount::Static(x, y, self.count)),
            (_, dispatch) => dispatch,
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub struct LaneTableArgument {
    pub table: Box<[u32]>,
}

#[derive(CubeType, CubeLaunch)]
pub struct CommercialTables {
    pub portfolios: Box<[Atomic<u32>]>,
    pub brokers: Box<[Atomic<u32>]>,
}

#[derive(CubeType, CubeLaunch)]
pub struct EconomyConfig {
    pub heating_per_person: u32,
    pub actors: u32,
    pub state_stride: u32,
    pub fields: u32,
    pub ring: u32,
    #[cube(comptime)]
    pub(in crate::simulation) ring_occupancy_mode: Feature,
    pub grain_rounds: u32,
    pub first_firm: u32,
    pub brokers: u32,
    pub retail_rotation: u32,
    #[cube(comptime)]
    pub separate_stores: Feature,
    #[cube(comptime)]
    pub historical_mills: Feature,
    pub search_radius: u32,
    pub map_size: u32,
    pub checkout_seed: u32,
    pub commute_speed: u32,
    pub shipment_speed: u32,
    pub railway: railway::RailNetwork,
    pub household_need: u32,
    pub food_medium_salary: u32,
    pub food_rich_salary: u32,
    #[cube(comptime)]
    pub food_income: crate::domain::food::FoodIncome,
    pub wheat_kg_per_hectare: u32,
    #[cube(comptime)]
    pub commercial_wheat: crate::domain::food::WheatHusbandry,
    #[cube(comptime)]
    pub economy: crate::domain::Economy,
    #[cube(comptime)]
    pub cohorts: Feature,
    pub home: HomeProduction,
    prices_and_rings: Box<[Atomic<u32>]>,
    pub market_table: Box<[u32]>,
    #[cube(comptime)]
    pub commercial_networks: crate::domain::enterprise::CommercialNetworks,
    #[cube(comptime)]
    pub wholesale_layout: crate::domain::wholesale::WarehouseLayout,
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
    pub work_fatigue: u32,
    pub rest_recovery: u32,
    pub wage_increment: u32,
    pub starting_wage: u32,
    pub price_response: u32,
    pub shop_discovery: u32,
    #[cube(comptime)]
    pub payroll: Feature,
    pub tax_base_rate: u32,
    pub employee_charge: u32,
    pub household_rent: u32,
    pub firm_rent: u32,
    #[cube(comptime)]
    pub household_policy: Feature,
    pub fatigue_response: u32,
    pub rest_minutes: u32,
    pub bargaining: BargainingConfig,
    pub price_table: Box<[Atomic<u32>]>,
    commercial: ComptimeOption<CommercialTables>,
    lanes: ComptimeOption<LaneTableArgument>,
    #[cube(comptime)]
    pub lane_mode: crate::simulation::gpu::lanes::LaneMode,
    #[cube(comptime)]
    pub home_mode: Feature,
    pub tax_brackets: Sequence<TaxBracket>,
    #[cube(comptime)]
    pub property_mode: Feature,
    pub property_regions: Box<[u32]>,
    pub grain_farms: Box<[u32]>,
    pub rental_accounts: Box<[u32]>,
    pub rental_businesses: u32,
    pub small_business_expansion: u32,
    pub industrial_expansion: u32,
}
struct CartageAccounts {
    accounts: burn_wgpu::CubeTensor,
    firms: u32,
}

impl CartageAccounts {
    fn new(device: &Device, state: &State) -> Self {
        let mut carriers = state
            .actors
            .firm_indices()
            .filter(|&row| state.actors.at(row).kind == Good::Railway as u32)
            .map(|row| row as u32)
            .collect::<Vec<_>>();
        let cartage_firms = carriers.len() as u32;
        carriers.extend(
            state
                .actors
                .iter()
                .enumerate()
                .filter(|(_, actor)| actor.kind == 0)
                .map(|(row, _)| row as u32),
        );
        Self {
            accounts: device.tensor(&carriers),
            firms: cartage_firms,
        }
    }
}

#[cube]
impl EconomyConfig {
    pub fn commercial(&self) -> &CommercialTables {
        self.commercial.as_ref().unwrap()
    }

    pub fn lane_table(&self) -> &[u32] {
        &self.lanes.as_ref().unwrap().table
    }

    pub fn rebase_brokers(&mut self) {
        let brokers = crate::simulation::gpu::lanes::lane_window(
            &self.commercial.as_ref().unwrap().brokers,
            self.lane_table(),
            comptime!(crate::simulation::gpu::lanes::LaneSlot::Brokers as u32),
        );
        self.commercial.as_mut().unwrap().brokers = brokers;
    }
}

#[cube]
impl EconomyConfig {
    pub fn query_members(&self) -> u32 {
        let cells = self.spatial_side * self.spatial_side;
        3 * (cells + 1 + self.actors)
            + crate::simulation::storage::words::ceildiv(
                self.actors,
                crate::simulation::storage::layout::DISCOVERY_BLOCK,
            )
            + 1
    }

    pub fn coordinate(&self, field: u32, actor: u32) -> u32 {
        field * self.state_stride + actor
    }

    pub(in crate::simulation::economy) fn opening_price(&self, good: u32) -> u32 {
        self.prices_and_rings[good as usize].load()
    }

    pub(in crate::simulation::economy) fn construction_quote(&self) -> u32 {
        self.prices_and_rings[comptime!(CONSTRUCTION_QUOTE_WORD)].load()
    }

    pub(in crate::simulation::economy) fn clear_construction_quote(&self) {
        self.prices_and_rings[comptime!(CONSTRUCTION_QUOTE_WORD)].store(u32::MAX);
    }

    pub(in crate::simulation::economy) fn post_construction_quote(&self, price: u32) {
        self.prices_and_rings[comptime!(CONSTRUCTION_QUOTE_WORD)].fetch_min(price);
    }

    pub(in crate::simulation::economy) fn ring_occupied(&self, actor: u32, good: u32) -> bool {
        self.ring_goods(actor) & (1u32 << good) != 0
    }

    pub(in crate::simulation::economy) fn ring_goods(&self, actor: u32) -> u32 {
        match comptime!(self.ring_occupancy_mode) {
            Feature::Enabled => {
                self.prices_and_rings[comptime!(OPENING_PRICE_WORDS) + actor as usize].load()
            }
            Feature::Disabled => u32::new(comptime!((1i64 << Good::COUNT) - 1)),
        }
    }

    pub(in crate::simulation::economy) fn mark_ring_occupancy(&self, actor: u32, good: u32) {
        if comptime!(self.ring_occupancy_mode == Feature::Enabled) {
            let bit = 1u32 << good;
            let mask = &self.prices_and_rings[comptime!(OPENING_PRICE_WORDS) + actor as usize];
            if mask.load() & bit == 0 {
                mask.fetch_or(bit);
            }
        }
    }
}

#[derive(Clone)]
enum MarketOpening {
    Prices(burn_wgpu::CubeTensor),
    TrackedRings(burn_wgpu::CubeTensor),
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

    fn buffer(&self) -> &burn_wgpu::CubeTensor {
        match self {
            Self::Prices(buffer) | Self::TrackedRings(buffer) => buffer,
        }
    }

    fn mode(&self) -> Feature {
        match self {
            Self::Prices(_) => Feature::Disabled,
            Self::TrackedRings(_) => Feature::Enabled,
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
    pub(in crate::simulation) lanes: LaneTable,
    pub heating_per_person: u32,
    rentals: crate::domain::landlords::RentalRegistry,
    pub actors: u32,
    pub state_stride: u32,
    pub fields: u32,
    pub ring: u32,
    pub grain_rounds: u32,
    pub first_firm: u32,
    pub retail_rotation: u32,
    pub separate_stores: Feature,
    pub historical_mills: Feature,
    pub search_radius: u32,
    pub map_size: u32,
    pub checkout_seed: u32,
    pub entrepreneurship: u32,
    pub commute_speed: u32,
    pub shipment_speed: u32,
    pub railway: railway::Network,
    pub household_need: u32,
    pub food_medium_salary: u32,
    pub food_rich_salary: u32,
    pub food_income: crate::domain::food::FoodIncome,
    pub wheat_kg_per_hectare: u32,
    pub commercial_wheat: crate::domain::food::WheatHusbandry,
    pub economy: crate::domain::Economy,
    pub cohorts: Feature,
    pub home: HomeProduction,
    market_opening: MarketOpening,
    pub market_table: burn_wgpu::CubeTensor,
    pub commercial_networks: crate::domain::enterprise::CommercialNetworks,
    pub wholesale_layout: crate::domain::wholesale::WarehouseLayout,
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
    pub work_fatigue: u32,
    pub rest_recovery: u32,
    pub wage_increment: u32,
    pub starting_wage: u32,
    pub price_response: u32,
    pub shop_discovery: u32,
    pub payroll: Feature,
    pub tax_base_rate: u32,
    pub employee_charge: u32,
    pub household_rent: u32,
    pub firm_rent: u32,
    pub household_policy: Feature,
    pub fatigue_response: u32,
    pub rest_minutes: u32,
    pub bargaining: BargainingConfig,
    pub price_table: burn_wgpu::CubeTensor,
    pub portfolios: burn_wgpu::CubeTensor,
    pub broker_table: burn_wgpu::CubeTensor,
    pub(in crate::simulation) broker_directory: BrokerDirectory,
    pub commercial_orders: super::market::search::exchange::BrokerOrders,
    pub home_mode: Feature,
    pub tax_brackets: Vec<TaxBracket>,
    pub property_mode: Feature,
    pub property_regions: burn_wgpu::CubeTensor,
    pub grain_farms: burn_wgpu::CubeTensor,
    pub producer_orders: super::market::farm_offers::CommercialOrders,
    pub cartage_accounts: burn_wgpu::CubeTensor,
    pub cartage_firms: u32,
    pub rental_accounts: burn_wgpu::CubeTensor,
    pub rental_businesses: u32,
    pub small_business_expansion: u32,
    pub industrial_expansion: u32,
}
impl Configuration {
    fn portfolio_size(
        networks: crate::domain::enterprise::CommercialNetworks,
        firms: usize,
        households: usize,
    ) -> usize {
        use crate::domain::commerce::{HOUSEHOLD_FLOW_WORDS, PORTFOLIO_WORDS};
        match networks.is_disabled() {
            true => 0,
            false => {
                firms.next_multiple_of(256) * PORTFOLIO_WORDS + households * HOUSEHOLD_FLOW_WORDS
            }
        }
    }

    #[cfg(test)]
    pub(in crate::simulation) fn portfolio_buffer(
        &self,
        direction: crate::simulation::CopyDirection,
    ) -> Option<burn_wgpu::CubeTensor> {
        let firms = (self.actors - self.first_firm) as usize;
        self.commercial_buffer(direction).map(|buffer| {
            tensor::word_slice(&buffer, 0, firms * crate::domain::commerce::PORTFOLIO_WORDS)
        })
    }

    pub(in crate::simulation) fn commercial_buffer(
        &self,
        direction: crate::simulation::CopyDirection,
    ) -> Option<burn_wgpu::CubeTensor> {
        let size = self.portfolios.meta.num_elements() / 2;
        (size > 0).then(|| {
            tensor::word_slice(
                &self.portfolios,
                match direction {
                    crate::simulation::CopyDirection::Save => 0,
                    crate::simulation::CopyDirection::Restore => size,
                },
                size,
            )
        })
    }

    pub(in crate::simulation) fn commercial_history(
        &self,
        device: &Device,
        direction: crate::simulation::CopyDirection,
    ) -> anyhow::Result<Vec<u32>> {
        use crate::domain::commerce::PORTFOLIO_WORDS;
        let firms = (self.actors - self.first_firm) as usize;
        let mut words = self
            .commercial_buffer(direction)
            .map(|buffer| device.read(&buffer))
            .transpose()?
            .unwrap_or_default();
        if !words.is_empty() {
            let tail = firms.next_multiple_of(256) * PORTFOLIO_WORDS;
            if words[tail..].iter().all(|&word| word == 0) {
                words.truncate(firms * PORTFOLIO_WORDS);
            } else {
                words.drain(firms * PORTFOLIO_WORDS..tail);
            }
        }
        Ok(words)
    }

    fn create_portfolios(
        device: &Device,
        size: usize,
        state: &State,
        firms: usize,
    ) -> burn_wgpu::CubeTensor {
        use crate::domain::commerce::PORTFOLIO_WORDS;
        let mut words = vec![0; (2 * size).max(1)];
        if size > 0 {
            let count = state.commercial_history.len().min(firms * PORTFOLIO_WORDS);
            let tail = firms.next_multiple_of(256) * PORTFOLIO_WORDS;
            let homes = &state.commercial_history[count..];
            for offset in [0, size] {
                words[offset..offset + count].copy_from_slice(&state.commercial_history[..count]);
                words[offset + tail..offset + tail + homes.len()].copy_from_slice(homes);
            }
        }
        device.tensor(&words)
    }

    fn grown_portfolios(&self, device: &Device, size: usize) -> burn_wgpu::CubeTensor {
        use crate::domain::commerce::HOUSEHOLD_FLOW_WORDS;
        let old = self.portfolios.meta.num_elements() / 2;
        match size == old {
            true => self.portfolios.clone(),
            false => {
                let grown = device.empty((2 * size).max(1));
                device.clear(&grown);
                if size > 0 && old > 0 {
                    let homes = self.first_firm as usize * HOUSEHOLD_FLOW_WORDS;
                    for version in 0..2 {
                        for (start, dest, count) in [
                            (0, 0, old.min(size) - homes),
                            (old - homes, size - homes, homes),
                        ] {
                            if count > 0 {
                                tensor::copy_contiguous(
                                    device,
                                    &tensor::word_slice(
                                        &self.portfolios,
                                        version * old + start,
                                        count,
                                    ),
                                    &tensor::word_slice(&grown, version * size + dest, count),
                                );
                            }
                        }
                    }
                }
                grown
            }
        }
    }

    fn price_buffer(device: &Device, scenario: &Scenario, firms: usize) -> burn_wgpu::CubeTensor {
        let config = scenario.config();
        let prices = crate::domain::wholesale::price_table(config);
        let exchange = super::market::search::exchange::words(
            config.commercial_networks,
            firms,
            scenario.population_rows(),
        );
        let start = prices.len() + crate::domain::wholesale::quote_words(firms);
        let table = device.empty(start + exchange);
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
        let rentals = crate::domain::landlords::RentalRegistry::new(scenario, state);
        let railway = railway::Network::new(device, scenario, state);
        let directory = BrokerDirectory::new(
            state,
            scenario.config().map_size,
            scenario.config().commercial_networks,
        );
        let firms = state.actors.len() - scenario.population_rows();
        Self::with_rentals(
            device,
            scenario,
            state,
            rentals,
            railway,
            CartageAccounts::new(device, state),
            MarketOpening::new(device, scenario),
            Self::price_buffer(device, scenario, firms),
            Self::create_portfolios(
                device,
                Self::portfolio_size(
                    scenario.config().commercial_networks,
                    firms,
                    scenario.population_rows(),
                ),
                state,
                firms,
            ),
            directory.buffer(device, scenario.population_rows(), firms),
            directory,
        )
    }

    pub(in crate::simulation) fn initialize_ring_occupancy(&mut self, device: &Device) {
        let hardware = &device.client.properties().hardware;
        match (
            cfg!(all(target_os = "macos", target_arch = "aarch64")),
            &device.cube,
            self.actors,
            self.state_stride % 32,
            ScanMode::new(device),
            hardware.plane_size_min,
            hardware.plane_size_max,
            Good::COUNT,
        ) {
            (
                true,
                cubecl::Device::Metal(_),
                RING_OCCUPANCY_MIN_ACTORS..,
                0,
                ScanMode::Plane,
                32,
                32,
                1..=32,
            ) => self.enable_ring_occupancy(device),
            _ => (),
        }
    }

    fn enable_ring_occupancy(&mut self, device: &Device) {
        self.market_opening.track_rings(device, self.state_stride);
    }

    pub(in crate::simulation) fn ring_occupancy_mode(&self) -> Feature {
        self.market_opening.mode()
    }

    pub(in crate::simulation) fn set_state_stride(&mut self, device: &Device, stride: u32) {
        self.market_opening.grow(device, stride);
        self.state_stride = stride;
    }

    #[cfg(test)]
    pub fn updated(
        &self,
        device: &Device,
        scenario: &Scenario,
        previous: &crate::domain::ActorRows,
        state: &State,
    ) -> Self {
        self.updated_using(
            device,
            scenario,
            previous,
            state,
            crate::domain::landlords::RentalChanges::Compared,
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
        previous: &crate::domain::ActorRows,
        state: &State,
        changes: &[usize],
        brokers: &[u32],
    ) -> Self {
        self.updated_using(
            device,
            scenario,
            previous,
            state,
            crate::domain::landlords::RentalChanges::Selected(changes),
            self.broker_directory
                .updated(&state.actors, scenario.config().map_size, brokers),
        )
    }

    fn updated_using(
        &self,
        device: &Device,
        scenario: &Scenario,
        previous: &crate::domain::ActorRows,
        state: &State,
        changes: crate::domain::landlords::RentalChanges<'_>,
        directory: BrokerDirectory,
    ) -> Self {
        let profile = std::env::var_os("BAD_ECON_PROFILE_STAGES").is_some();
        let started = std::time::Instant::now();
        let cartage = match changes {
            crate::domain::landlords::RentalChanges::Selected(_)
                if state
                    .actors
                    .iter_from(previous.len())
                    .all(|actor| actor.kind > 0 && actor.kind != Good::Railway as u32) =>
            {
                CartageAccounts {
                    accounts: self.cartage_accounts.clone(),
                    firms: self.cartage_firms,
                }
            }
            _ => CartageAccounts::new(device, state),
        };
        let rentals = self.rentals.updated(scenario, previous, state, changes);
        if profile {
            eprintln!(
                "CONFIG_PART Rentals {:.3}",
                started.elapsed().as_secs_f64() * 1000.0
            );
        }
        let started = std::time::Instant::now();
        let railway = self.railway.updated(device, scenario, state);
        if profile {
            eprintln!(
                "CONFIG_PART Railway {:.3}",
                started.elapsed().as_secs_f64() * 1000.0
            );
        }
        let started = std::time::Instant::now();
        let firms = state.actors.len() - scenario.population_rows();
        let old_firms = (self.actors - self.first_firm) as usize;
        let config = scenario.config();
        let same_broker_map = super::market::search::exchange::broker_map_words(firms)
            == super::market::search::exchange::broker_map_words(old_firms);
        let same_prices = self.map_size == config.map_size
            && self.search_radius == config.search_radius
            && self.shipment_speed == config.shipment_speed
            && self.starting_wage == config.wage
            && self.commercial_networks == config.commercial_networks;
        let updated = Self::with_rentals(
            device,
            scenario,
            state,
            rentals,
            railway,
            cartage,
            self.market_opening.clone(),
            match same_prices && firms.next_multiple_of(256) == old_firms.next_multiple_of(256) {
                true => self.price_table.clone(),
                false => Self::price_buffer(device, scenario, firms),
            },
            self.grown_portfolios(
                device,
                Self::portfolio_size(
                    config.commercial_networks,
                    firms,
                    scenario.population_rows(),
                ),
            ),
            match same_broker_map && directory == self.broker_directory {
                true => self.broker_table.clone(),
                false => directory.buffer(device, scenario.population_rows(), firms),
            },
            directory,
        );
        if profile {
            eprintln!(
                "CONFIG_PART Buffers {:.3}",
                started.elapsed().as_secs_f64() * 1000.0
            );
        }
        updated
    }

    pub(in crate::simulation) fn relocate_brokers(
        &mut self,
        device: &Device,
        scenario: &Scenario,
        state: &State,
    ) {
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
            crate::domain::landlords::RentalRefresh::Current => (),
            crate::domain::landlords::RentalRefresh::Changed => {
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

    fn with_rentals(
        device: &Device,
        scenario: &Scenario,
        state: &State,
        rentals: crate::domain::landlords::RentalRegistry,
        railway: railway::Network,
        cartage: CartageAccounts,
        market_opening: MarketOpening,
        price_table: burn_wgpu::CubeTensor,
        portfolios: burn_wgpu::CubeTensor,
        broker_table: burn_wgpu::CubeTensor,
        broker_directory: BrokerDirectory,
    ) -> Self {
        let config = scenario.config();
        let collection_days = config
            .distributors
            .iter()
            .filter(|store| store.good == Good::Grain)
            .map(|store| store.reserve_days.min(config.coverage.max(1)) as usize)
            .sum::<usize>();
        let grain_rounds = match (config.economy, collection_days) {
            (crate::domain::Economy::Industrial, 1..) => {
                scenario.population_rows().div_ceil(collection_days).clamp(
                    super::policy::MATCHING_ROUNDS,
                    super::policy::MAX_GRAIN_COLLECTION_ROUNDS,
                )
            }
            _ => super::policy::MATCHING_ROUNDS,
        };
        let home = HomeProduction::new(config.household_production, config.prices[0]);
        let harvest_calendar = crate::domain::calendar::dealer_harvest_calendar(
            home.harvest_start,
            home.harvest_days,
            scenario.ring() as u32,
        );
        Self {
            lanes: LaneTable::single(device),
            heating_per_person: crate::domain::calendar::Weather::on_day(state.day)
                .heating_units_per_person,
            small_business_expansion: config.expansion.small_business_per_mille,
            industrial_expansion: config.expansion.industrial_per_mille,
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
            separate_stores: if config.separate_stores() {
                Feature::Enabled
            } else {
                Feature::Disabled
            },
            retail_rotation: (config.merchants().count() as u32)
                .div_ceil(
                    super::policy::DISCOVERY_CANDIDATES.saturating_mul(
                        config
                            .map_size
                            .div_ceil(config.search_radius)
                            .saturating_pow(2),
                    ),
                )
                .clamp(1, Good::COUNT as u32),
            historical_mills: if config.historical_mills() {
                Feature::Enabled
            } else {
                Feature::Disabled
            },
            search_radius: config.search_radius,
            map_size: config.map_size,
            checkout_seed: (config.seed ^ (config.seed >> 32)) as u32,
            entrepreneurship: config.entrepreneurship.interested_per_mille,
            commute_speed: config.commute_speed,
            shipment_speed: config.shipment_speed,
            railway,
            household_need: config.household_need,
            food_medium_salary: config.food.map_or(0, |food| food.medium_daily_salary),
            food_rich_salary: config.food.map_or(0, |food| food.rich_daily_salary),
            food_income: config
                .food
                .map_or(crate::domain::food::FoodIncome::Nominal, |food| food.income),
            wheat_kg_per_hectare: config.food.map_or(0, |food| food.wheat_kg_per_hectare),
            commercial_wheat: config
                .food
                .map(|food| food.commercial_wheat)
                .unwrap_or_default(),
            economy: config.economy,
            cohorts: Feature::from(config.people.as_ref()),
            home,
            property_mode: Feature::from(config.property.as_ref()),
            producer_orders: super::market::farm_offers::CommercialOrders::new(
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
                    .filter(|&index| state.actors.at(index).kind == Good::Grain as u32)
                    .map(|index| index as u32)
                    .chain([u32::MAX])
                    .collect::<Vec<_>>(),
            ),
            property_regions: device.tensor(&config.property.as_ref().map_or_else(
                || vec![0; 6],
                |property| {
                    property
                        .regions
                        .iter()
                        .flat_map(|region| {
                            [
                                region.lower.x,
                                region.lower.y,
                                region.upper.x,
                                region.upper.y,
                                region.plots,
                                state
                                    .actors
                                    .index_of(region.landowner)
                                    .expect("validated landowner")
                                    as u32,
                            ]
                        })
                        .collect()
                },
            )),
            home_mode: match config.household_production {
                crate::domain::enterprise::HouseholdProduction::Unavailable => Feature::Disabled,
                crate::domain::enterprise::HouseholdProduction::Available { .. } => {
                    Feature::Enabled
                }
            },
            market_opening,
            commercial_networks: config.commercial_networks,
            broker_directory,
            commercial_orders: super::market::search::exchange::BrokerOrders::new(
                device,
                config.commercial_networks,
                state.actors.len() - scenario.population_rows(),
            ),
            wholesale_layout: match std::env::var("BAD_ECON_WAREHOUSE_LAYOUT").as_deref() {
                Ok("contiguous") => crate::domain::wholesale::WarehouseLayout::Contiguous,
                _ => crate::domain::wholesale::WarehouseLayout::Linked,
            },
            market_table: {
                let mut prefix = Good::ALL.map(Good::consumption_interval).to_vec();
                prefix.resize(HARVEST_CALENDAR_START, 0);
                prefix.extend(harvest_calendar);
                let base = prefix.len() + 2 * state.actors.len();
                let firms = state.actors.len() - scenario.population_rows();
                let table = device.empty(base + crate::domain::wholesale::words(firms));
                prefix.resize(base + crate::domain::wholesale::REGIONAL_ASKS, 0);
                device.write(&table, &prefix);
                table
            },
            work_cap: config.work_cap,
            reserved_minutes: config.reserved_minutes,
            forecast_weight: config.forecast_weight,
            coverage: config.coverage,
            distribution_rate: config.distribution_rate,
            minimum_price: config.minimum_price,
            maximum_price: config.maximum_price,
            delivery_penalty: config.delivery_penalty,
            reserve_low: config.reserve as u32,
            reserve_high: (config.reserve >> WORD_BITS) as u32,
            spatial_side: config.map_size.div_ceil(config.search_radius),
            work_fatigue: config.behavior.work_fatigue,
            rest_recovery: config.behavior.rest_recovery,
            wage_increment: config.behavior.wage_increment,
            starting_wage: config.wage,
            price_response: config.behavior.price_response,
            shop_discovery: state.shop_discovery.per_mille(),
            household_policy: Feature::from(config.household_policy.as_ref()),
            fatigue_response: config
                .household_policy
                .as_ref()
                .map_or(0, |policy| policy.fatigue_response),
            rest_minutes: config
                .household_policy
                .as_ref()
                .map_or(0, |policy| policy.rest_minutes),
            bargaining: BargainingConfig::new(config.bargaining.as_ref()),
            payroll: Feature::from(config.payroll.as_ref()),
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
    pub fn commercial_launch(&self) -> EconomyConfigLaunch {
        EconomyConfigLaunch {
            commercial: Some(CommercialTablesLaunch {
                portfolios: self.portfolios.buffer_arg(),
                brokers: self.broker_table.buffer_arg(),
            })
            .into(),
            ..self.launch()
        }
    }

    pub fn launch(&self) -> EconomyConfigLaunch {
        EconomyConfigLaunch {
            heating_per_person: self.heating_per_person,
            small_business_expansion: self.small_business_expansion,
            industrial_expansion: self.industrial_expansion,
            rental_accounts: self.rental_accounts.buffer_arg(),
            rental_businesses: self.rental_businesses,
            property_mode: self.property_mode,
            property_regions: self.property_regions.buffer_arg(),
            grain_farms: self.grain_farms.buffer_arg(),
            actors: self.actors,
            state_stride: self.state_stride,
            fields: self.fields,
            ring: self.ring,
            ring_occupancy_mode: self.market_opening.mode(),
            grain_rounds: self.grain_rounds,
            first_firm: self.first_firm,
            brokers: self.broker_directory.actors.len() as u32,
            retail_rotation: self.retail_rotation,
            separate_stores: self.separate_stores,
            historical_mills: self.historical_mills,
            search_radius: self.search_radius,
            map_size: self.map_size,
            checkout_seed: self.checkout_seed,
            commute_speed: self.commute_speed,
            shipment_speed: self.shipment_speed,
            railway: self.railway.launch(),
            household_need: self.household_need,
            food_medium_salary: self.food_medium_salary,
            food_rich_salary: self.food_rich_salary,
            food_income: self.food_income,
            wheat_kg_per_hectare: self.wheat_kg_per_hectare,
            commercial_wheat: self.commercial_wheat,
            economy: self.economy,
            cohorts: self.cohorts,
            home: self.home.launch(),
            prices_and_rings: self.market_opening.buffer().buffer_arg(),
            market_table: self.market_table.buffer_arg(),
            commercial_networks: self.commercial_networks,
            wholesale_layout: self.wholesale_layout,
            work_cap: self.work_cap,
            reserved_minutes: self.reserved_minutes,
            forecast_weight: self.forecast_weight,
            coverage: self.coverage,
            distribution_rate: self.distribution_rate,
            minimum_price: self.minimum_price,
            maximum_price: self.maximum_price,
            delivery_penalty: self.delivery_penalty,
            reserve_low: self.reserve_low,
            reserve_high: self.reserve_high,
            spatial_side: self.spatial_side,
            work_fatigue: self.work_fatigue,
            rest_recovery: self.rest_recovery,
            wage_increment: self.wage_increment,
            starting_wage: self.starting_wage,
            price_response: self.price_response,
            shop_discovery: self.shop_discovery,
            payroll: self.payroll,
            tax_base_rate: self.tax_base_rate,
            employee_charge: self.employee_charge,
            household_rent: self.household_rent,
            firm_rent: self.firm_rent,
            household_policy: self.household_policy,
            fatigue_response: self.fatigue_response,
            rest_minutes: self.rest_minutes,
            bargaining: self.bargaining.launch(),
            price_table: self.price_table.buffer_arg(),
            commercial: None.into(),
            lanes: match self.lanes.mode {
                crate::simulation::gpu::lanes::LaneMode::Single => None,
                crate::simulation::gpu::lanes::LaneMode::Batched => Some(LaneTableArgumentLaunch {
                    table: self.lanes.table.buffer_arg(),
                }),
            }
            .into(),
            lane_mode: self.lanes.mode,
            home_mode: self.home_mode,
            tax_brackets: self
                .tax_brackets
                .iter()
                .map(|bracket| bracket.launch())
                .collect(),
        }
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
        use crate::domain::{FirmSeed, HouseholdSeed, Population, Technique};
        use crate::simulation::{
            MarketExecution, Simulation, economy::accounting::audit::RingValidation,
        };

        let device = crate::simulation::tests::device(64)?;
        let mut config = Scenario::baseline(29, 42, Experiment::Transport)?
            .config()
            .clone();
        config.population = Some(Population {
            households: (1..=29)
                .map(|identity| HouseholdSeed {
                    identity,
                    position: Position { x: 0, y: 0 },
                    cash: 100_000,
                    inventories: [0; Good::COUNT],
                    fatigue: 0,
                })
                .collect(),
            firms: [Good::Grain, Good::Flour, Good::Bread]
                .into_iter()
                .map(|good| {
                    let mut inventories = [0; Good::COUNT];
                    inventories[good as usize - 1] = 1_000;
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
        for execution in [MarketExecution::Grouped, MarketExecution::Reference] {
            let mut simulation = Simulation::new(scenario.clone(), device.clone())?;
            assert_eq!(simulation.config.state_stride % 32, 0);
            assert_eq!(simulation.snapshot.transit, [0; Good::COUNT]);
            simulation.config.enable_ring_occupancy(&device);
            simulation.market_execution = execution;
            simulation.advance()?;
            let tracked = simulation.observe_rings(RingValidation::Occupied)?;
            let tracked_mask =
                device.read(simulation.snapshot_copy.ring_mask().expect("ring mask"))?;
            assert!(tracked.transit[Good::Flour as usize - 1] > 0);
            assert_eq!(tracked.transit[Good::Bread as usize - 1], 0);
            assert_eq!(simulation.observe()?, tracked);
            assert_eq!(
                device.read(simulation.snapshot_copy.ring_mask().expect("ring mask"))?,
                tracked_mask
            );
        }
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
        let device = crate::simulation::tests::device(64)?;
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
                .position(|actor| actor.kind == Good::Housing as u32)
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
                        .position(|actor| actor.kind == Good::Bread as u32)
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
                        kind: kind as u32,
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
