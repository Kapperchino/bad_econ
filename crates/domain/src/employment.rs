use super::{
    Economy, Good, Identity, ScenarioConfig, State,
    calendar::{CalendarDate, DAYS_PER_YEAR, HarvestSeason, growing_days},
    enterprise::{EnterpriseModel, HouseholdProduction, MerchantSite},
    prices::StartingPrices,
    scenario::{SourceIndex, generated_firm_identity, generated_good},
    supply::StartingProduction,
};
use crate::arithmetic::{DrawKey, DrawPurpose, add};
use anyhow::{Context, Result};

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HiringTerm {
    Day = 1,
    Fortnight = 14,
    Month = 30,
    Year = DAYS_PER_YEAR,
}

impl HiringTerm {
    pub(super) fn at_firm(state: &State, firm: usize, worker_plots: u64) -> Result<Self> {
        let good = state
            .actors
            .kind(firm)
            .good()
            .context("a household cannot hire workers")?;
        Ok(
            match (EnterpriseModel::at(state, firm), good, worker_plots) {
                (EnterpriseModel::Producer, good, 0) if good.is_crop() => Self::Year,
                (EnterpriseModel::Producer, good, _) if good.is_crop() => Self::Day,
                (EnterpriseModel::Producer, Good::Coal, _) => Self::Month,
                _ => Self::Fortnight,
            },
        )
    }

    pub(super) fn opening_days(self, seed: u64, employer: Identity) -> u64 {
        1 + DrawKey::opening(seed, employer, DrawPurpose::HiringTerm).draw() % self as u64
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum InitialSettlement {
    #[default]
    Mixed,
    Rural,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SettlementBlock {
    households: u32,
    farmers: u32,
}

impl SettlementBlock {
    fn workers(self) -> u32 {
        self.households - self.farmers
    }

    pub fn farmers_before(self, households: u32) -> u32 {
        households / self.households * self.farmers
            + (households % self.households).min(self.farmers)
    }

    pub fn workers_before(self, households: u32) -> u32 {
        households - self.farmers_before(households)
    }

    pub fn worker(self, household: usize) -> Option<usize> {
        let size = self.households as usize;
        let farmers = self.farmers as usize;
        let position = household % size;
        (position >= farmers)
            .then(|| household / size * self.workers() as usize + position - farmers)
    }

    pub fn farmer_source(self, ordinal: u32) -> u32 {
        ordinal / self.farmers * self.households + ordinal % self.farmers
    }

    pub fn worker_source(self, ordinal: u32) -> u32 {
        ordinal / self.workers() * self.households + self.farmers + ordinal % self.workers()
    }
}

impl InitialSettlement {
    pub fn new(config: &ScenarioConfig) -> Self {
        match (
            config.economy,
            config.household_production,
            &config.population,
            &config.land_access,
            config.food.map(|food| food.income),
        ) {
            (
                Economy::Industrial,
                HouseholdProduction::Available { .. },
                None,
                None,
                Some(super::food::FoodIncome::PurchasingPower),
            ) => Self::Rural,
            _ => Self::Mixed,
        }
    }

    pub(super) fn block(self) -> SettlementBlock {
        match self {
            Self::Mixed => SettlementBlock {
                households: 2,
                farmers: 1,
            },
            Self::Rural => SettlementBlock {
                households: 5,
                farmers: 2,
            },
        }
    }

    pub(super) fn commercial_farm_spacing(self) -> usize {
        match self {
            Self::Mixed => 2,
            Self::Rural => 10,
        }
    }

    pub fn worker(self, household: SourceIndex) -> Option<usize> {
        self.block().worker(household.0)
    }

    pub fn farmers(self, households: u32) -> u32 {
        self.block().farmers_before(households)
    }

    pub fn workers(self, households: u32) -> u32 {
        self.block().workers_before(households)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct InitialEmployment {
    employers: Vec<EmployerSlots>,
    workers: usize,
    slots: usize,
    seasonal_days: u32,
    household_daily: u64,
    settlement: InitialSettlement,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct EmployerSlots {
    actor: SourceIndex,
    end: usize,
}

impl InitialEmployment {
    pub fn new(
        config: &ScenarioConfig,
        production: &StartingProduction,
        merchants: &std::collections::BTreeMap<Identity, MerchantSite>,
    ) -> Self {
        match (
            config.economy,
            config.household_production,
            &config.population,
            &config.land_access,
        ) {
            (
                Economy::Industrial,
                HouseholdProduction::Available {
                    harvest_start,
                    harvest_days,
                    ..
                },
                None,
                None,
            ) => {
                let season =
                    HarvestSeason::in_window(CalendarDate::default(), harvest_start, harvest_days);
                let seasonal_days = match (season, harvest_days) {
                    (HarvestSeason::Growing, _) | (_, 365) => 0,
                    _ => {
                        (harvest_start + DAYS_PER_YEAR - growing_days(harvest_days)) % DAYS_PER_YEAR
                    }
                };
                let mut slots = 0;
                let employers = (0..config.firms as usize)
                    .map(|firm| {
                        let good = generated_good(config, firm);
                        let actor = config.population_size() as usize + firm;
                        let merchant = merchants.get(&generated_firm_identity(config, firm));
                        let (output, capacity) = match (merchant, good) {
                            (Some(store), _) => (store.units_per_shift, config.capacity),
                            (None, Good::Railway) => (1, 0),
                            (None, _) => (
                                super::food::technique(config, good).output_ticks,
                                production.capacities[good],
                            ),
                        };
                        slots += production
                            .daily(good, merchant)
                            .div_ceil(u64::from(output))
                            .max(1)
                            .min(u64::from(capacity)) as usize;
                        EmployerSlots {
                            actor: SourceIndex(actor),
                            end: slots,
                        }
                    })
                    .collect();
                let settlement = InitialSettlement::new(config);
                Self {
                    employers,
                    workers: (settlement.workers(config.population_size()) as usize).min(slots),
                    slots,
                    seasonal_days,
                    household_daily: StartingPrices::configured(config).household_daily(config),
                    settlement,
                }
            }
            _ => Self::default(),
        }
    }

    pub fn employer(&self, household: SourceIndex) -> Option<SourceIndex> {
        match self.settlement.worker(household) {
            Some(worker) if worker < self.workers => {
                let slot = worker * self.slots / self.workers;
                self.employers
                    .get(
                        self.employers
                            .partition_point(|employer| employer.end <= slot),
                    )
                    .map(|employer| employer.actor)
            }
            _ => None,
        }
    }

    pub fn cash(&self, config: &ScenarioConfig, household: SourceIndex) -> Result<u64> {
        let cash = config.household_liquidity.cash(
            config.household_cash,
            config.seed,
            Identity(household.0 as u64 + 1),
        )?;
        let days = match self
            .employer(household)
            .map(|firm| generated_good(config, firm.0 - config.population_size() as usize))
        {
            Some(good) if good.is_crop() => self.seasonal_days,
            _ => 0,
        };
        add(cash, self.household_daily * u64::from(days))
    }
}
