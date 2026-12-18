use super::{
    Economy, Good, Identity, PerMille, ScenarioConfig, State,
    calendar::{CalendarDate, DAYS_PER_YEAR, HarvestSeason, growing_days},
    enterprise::{EnterpriseModel, HouseholdProduction, MerchantSite},
    occupations::Occupation,
    prices::StartingPrices,
    scenario::{SourceIndex, generated_firm_identity, generated_good},
    shifts::Trade,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum InitialSettlement {
    Mixed(SettlementMix),
    Rural(SettlementMix),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SettlementMix {
    landless: PerMille,
}

impl SettlementMix {
    const SCALE: u64 = PerMille::SCALE as u64;

    fn farm(self) -> u64 {
        Self::SCALE - u64::from(self.landless)
    }

    fn farmers_within(self, households: u64) -> u64 {
        (households * self.farm()).div_ceil(Self::SCALE)
    }

    pub fn farmers_before(self, households: u32) -> u32 {
        self.farmers_within(u64::from(households)) as u32
    }

    pub fn workers_before(self, households: u32) -> u32 {
        households - self.farmers_before(households)
    }

    pub fn worker(self, household: usize) -> Option<usize> {
        let index = household as u64;
        let farmers = self.farmers_within(index);
        (self.farmers_within(index + 1) == farmers).then(|| (index - farmers) as usize)
    }

    pub fn farmer_source(self, ordinal: u32) -> u32 {
        (u64::from(ordinal) * Self::SCALE / self.farm()) as u32
    }

    pub fn worker_source(self, ordinal: u32) -> u32 {
        ((u64::from(ordinal) + 1) * Self::SCALE).div_ceil(u64::from(self.landless)) as u32 - 1
    }
}

impl Default for InitialSettlement {
    fn default() -> Self {
        Self::Mixed(SettlementMix {
            landless: Self::MIXED_LANDLESS,
        })
    }
}

impl InitialSettlement {
    const MIXED_LANDLESS: PerMille = PerMille::literal(500);
    const RURAL_LANDLESS: PerMille =
        PerMille::literal(PerMille::SCALE - Occupation::FARMERS_PER_MILLE);

    pub fn new(config: &ScenarioConfig) -> Self {
        let mix = |landless: PerMille| SettlementMix {
            landless: config.landless_share.unwrap_or(landless),
        };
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
            ) => Self::Rural(mix(Self::RURAL_LANDLESS)),
            _ => Self::Mixed(mix(Self::MIXED_LANDLESS)),
        }
    }

    pub(super) fn mix(self) -> SettlementMix {
        match self {
            Self::Mixed(mix) | Self::Rural(mix) => mix,
        }
    }

    pub(super) fn commercial_farm_spacing(self) -> usize {
        match self {
            Self::Mixed(_) => 2,
            Self::Rural(_) => 10,
        }
    }

    pub fn worker(self, household: SourceIndex) -> Option<usize> {
        self.mix().worker(household.0)
    }

    pub fn farmers(self, households: u32) -> u32 {
        self.mix().farmers_before(households)
    }

    pub fn workers(self, households: u32) -> u32 {
        self.mix().workers_before(households)
    }

    pub fn tradespeople(self, config: &ScenarioConfig, farmhands: u64) -> Option<u64> {
        match self {
            Self::Rural(_) => Some(Occupation::tradespeople(
                WorkingShare::new(config).workers(u64::from(config.population_size())),
                farmhands,
            )),
            Self::Mixed(_) => None,
        }
    }

    pub fn opening_portions(self) -> u64 {
        match self {
            Self::Rural(_) => u64::from(super::food::FoodPolicy::MAXIMUM_PORTIONS),
            Self::Mixed(_) => 1,
        }
    }

    pub fn plots(self, config: &ScenarioConfig, farmers: u64) -> u64 {
        farmers
            * match (self, config.food, config.household_production) {
                (
                    Self::Rural(_),
                    Some(food),
                    HouseholdProduction::Available {
                        cultivation_minutes,
                        ..
                    },
                ) => (food.land(
                    WorkingShare::new(config).workers(1000)
                        * u64::from(Trade::Farm.minutes() / cultivation_minutes.max(1)),
                ) + 500)
                    .div_euclid(1000)
                    .max(1),
                _ => u64::from(config.demography.initial_household_members.div_ceil(2)),
            }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct WorkingShare {
    per_mille: u64,
}

impl WorkingShare {
    pub fn new(config: &ScenarioConfig) -> Self {
        Self {
            per_mille: match config.people {
                Some(_) => config.demography.starting_workers_per_mille(),
                None => 1000 * u64::from(config.demography.initial_household_members.min(2)),
            }
            .max(1),
        }
    }

    pub fn workers(self, sources: u64) -> u64 {
        sources * self.per_mille / 1000
    }

    pub fn sources(self, workers: u64) -> u64 {
        (workers * 1000).div_ceil(self.per_mille)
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
                let share = WorkingShare::new(config);
                let employers = (0..config.firms as usize)
                    .map(|firm| {
                        let good = generated_good(config, firm);
                        let actor = config.population_size() as usize + firm;
                        let merchant = merchants.get(&generated_firm_identity(config, firm));
                        slots += share.sources(production.opening_workers(config, good, merchant))
                            as usize;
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

#[cfg(test)]
mod tests {
    use super::*;

    const SOURCES: u32 = 2000;

    fn mix(landless: u32) -> SettlementMix {
        SettlementMix {
            landless: PerMille::literal(landless),
        }
    }

    #[test]
    fn settlement_mix_numbers_farmers_and_workers_in_source_order() {
        for landless in [0, 100, 400, 500, 511, 600, 999, 1000] {
            let mix = mix(landless);
            let roles = (0..SOURCES as usize)
                .map(|source| mix.worker(source))
                .collect::<Vec<_>>();
            let farmers = roles
                .iter()
                .enumerate()
                .filter(|(_, role)| role.is_none())
                .map(|(source, _)| source as u32)
                .collect::<Vec<_>>();
            let workers = roles
                .iter()
                .enumerate()
                .filter_map(|(source, role)| role.map(|ordinal| (source as u32, ordinal)))
                .collect::<Vec<_>>();
            assert_eq!(mix.workers_before(1000), landless);
            assert_eq!(mix.farmers_before(SOURCES) as usize, farmers.len());
            assert_eq!(mix.workers_before(SOURCES) as usize, workers.len());
            for (ordinal, &source) in farmers.iter().enumerate() {
                assert_eq!(mix.farmer_source(ordinal as u32), source);
            }
            for (ordinal, &(source, recorded)) in workers.iter().enumerate() {
                assert_eq!(recorded, ordinal);
                assert_eq!(mix.worker_source(ordinal as u32), source);
            }
        }
    }

    #[test]
    fn an_even_mix_alternates_from_a_farmer() {
        let mix = mix(500);
        assert_eq!(
            (0..6).map(|source| mix.worker(source)).collect::<Vec<_>>(),
            [None, Some(0), None, Some(1), None, Some(2)]
        );
    }
}
