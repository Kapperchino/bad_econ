use anyhow::Result;
use bad_econ::{
    domain::{
        BehaviorPolicy, Checkpoint, Experiment, FirmSeed, Good, HouseholdSeed, PerMille,
        Population, Position, ResourceMap, ResourceRegion, Scenario, ScenarioConfig, State,
        Technique, enterprise,
    },
    simulation::{
        Device, Simulation,
        analytics::{Coefficient, DeviceMatrix, SparseMatrix},
    },
};

pub(crate) fn resume_state(scenario: &Scenario, state: &State) -> Result<Simulation> {
    Simulation::from_checkpoint(
        Checkpoint::new(scenario, state)?,
        super::support::device(64)?,
    )
}

pub(crate) struct ScenarioFixture {
    config: ScenarioConfig,
}

impl ScenarioFixture {
    pub(crate) fn of(scenario: &Scenario) -> Self {
        Self {
            config: scenario.config().clone(),
        }
    }

    pub(crate) fn baseline(households: u32, seed: u64, experiment: Experiment) -> Result<Self> {
        Ok(Self::of(&Scenario::baseline(households, seed, experiment)?))
    }

    pub(crate) fn industrial(households: u32, seed: u64, experiment: Experiment) -> Result<Self> {
        Ok(Self::of(&Scenario::industrial(
            households, seed, experiment,
        )?))
    }

    pub(crate) fn without_births(mut self) -> Self {
        self.config
            .demography
            .annual_births_per_million_fertile_women = 0;
        self
    }

    pub(crate) fn without_background_deaths(mut self) -> Self {
        self.config.demography.mortality.background_annual_ppm = [0; 5];
        self
    }

    pub(crate) fn stable_population(self) -> Self {
        let mut fixture = self.without_births().without_background_deaths();
        fixture.config.demography.mortality.occupational_annual_ppm = [0; Good::COUNT];
        fixture
    }

    pub(crate) fn without_famine(mut self) -> Self {
        self.config
            .demography
            .mortality
            .famine_daily_ppm_at_thirty_days = 0;
        self
    }

    pub(crate) fn without_cold(mut self) -> Self {
        self.config
            .demography
            .mortality
            .cold_daily_ppm_at_seven_days = 0;
        self
    }

    pub(crate) fn retained_profits(mut self) -> Self {
        self.config.distribution_rate = PerMille::ZERO;
        self
    }

    pub(crate) fn fixed_forecasts(mut self) -> Self {
        self.config.forecast_weight = PerMille::ZERO;
        self
    }

    pub(crate) fn without_entrepreneurs(mut self) -> Self {
        self.config.entrepreneurship.interested_per_mille = PerMille::ZERO;
        self
    }

    pub(crate) fn fixed_prices(mut self) -> Self {
        self.config.behavior.price_response = PerMille::ZERO;
        self
    }

    pub(crate) fn fixed_wages(mut self) -> Self {
        self.config.behavior.wage_increment = 0;
        self
    }

    pub(crate) fn inert_behavior(mut self) -> Self {
        self.config.behavior = BehaviorPolicy {
            work_fatigue: PerMille::ZERO,
            rest_recovery: PerMille::ZERO,
            wage_increment: 0,
            price_response: PerMille::ZERO,
            ..BehaviorPolicy::default()
        };
        self
    }

    pub(crate) fn config(self) -> ScenarioConfig {
        self.config
    }
}

pub(crate) struct Households {
    pub position: Position,
    pub cash: u64,
    pub inventories: [u64; Good::COUNT],
}

impl Households {
    pub(crate) fn seeds(self, identities: impl IntoIterator<Item = u64>) -> Vec<HouseholdSeed> {
        identities
            .into_iter()
            .map(|identity| HouseholdSeed {
                identity,
                position: self.position,
                cash: self.cash,
                inventories: self.inventories,
                fatigue: 0,
            })
            .collect()
    }
}

pub(super) fn merchant_site(firm: u64, good: Good) -> enterprise::MerchantSite {
    enterprise::MerchantSite {
        firm,
        good,
        handling_minutes: 1,
        units_per_shift: 24,
        reserve_days: 3,
        margin_per_mille: PerMille::literal(100),
    }
}

pub(super) struct WoodFirms {
    pub seed: u64,
    pub firm_cash: u64,
    pub labor_minutes: u32,
}

impl WoodFirms {
    pub(super) fn configuration(self) -> Result<ScenarioConfig> {
        let mut config = ScenarioFixture::baseline(3, self.seed, Experiment::Concentrated)?
            .retained_profits()
            .fixed_forecasts()
            .fixed_wages()
            .config();
        let position = Position { x: 0, y: 0 };
        config.coverage = 30;
        config.behavior.work_fatigue = PerMille::ZERO;
        config.resources = ResourceMap::Explicit {
            regions: vec![ResourceRegion::new(
                Good::Wood,
                position,
                Position {
                    x: config.map_size,
                    y: config.map_size,
                },
                config.map_size,
            )?],
        };
        config.population = Some(Population {
            households: Households {
                position,
                cash: 0,
                inventories: Good::food([0; 3]),
            }
            .seeds(1..=3),
            firms: (4..=6)
                .map(|identity| FirmSeed {
                    identity,
                    position,
                    owner: 1,
                    good: Good::Wood,
                    cash: self.firm_cash,
                    inventories: Good::food([0; 3]),
                    capacity: 1,
                    technique: Technique {
                        labor_minutes: self.labor_minutes,
                        input_ticks: 0,
                        output_ticks: 1,
                    },
                    wage: 1,
                    price: 1,
                })
                .collect(),
        });
        Ok(config)
    }
}

pub(super) fn dense_matrix(
    rows: usize,
    columns: usize,
    numerators: &[u32],
    denominators: &[u32],
) -> Result<SparseMatrix> {
    SparseMatrix::new(
        rows,
        columns,
        numerators
            .iter()
            .zip(denominators)
            .enumerate()
            .map(|(index, (&numerator, &denominator))| Coefficient {
                row: index / columns,
                column: index % columns,
                numerator,
                denominator,
            })
            .collect(),
    )
}

pub(super) fn uniform_matrix(
    rows: usize,
    columns: usize,
    numerators: &[u32],
    denominator: u32,
) -> Result<SparseMatrix> {
    dense_matrix(
        rows,
        columns,
        numerators,
        &vec![denominator; numerators.len()],
    )
}

pub(super) fn device_matrix(
    device: &Device,
    rows: usize,
    columns: usize,
    numerators: &[u32],
    denominator: u32,
    scale: u32,
) -> Result<DeviceMatrix> {
    DeviceMatrix::new(
        device,
        &uniform_matrix(rows, columns, numerators, denominator)?,
        scale,
    )
}

pub(crate) fn add_bread_shops(
    config: &mut ScenarioConfig,
    shops: std::ops::Range<u64>,
    position: Position,
    cash: u64,
) -> Result<()> {
    let population = config.population.as_mut().unwrap();
    for identity in shops {
        population.firms.push(FirmSeed {
            identity,
            owner: 1,
            position,
            good: Good::Bread,
            cash,
            inventories: [0; Good::COUNT],
            capacity: 1,
            technique: Technique::new(1, 1, 1)?,
            wage: 1,
            price: 10,
        });
        config.distributors.push(enterprise::Distributor {
            firm: identity,
            good: Good::Bread,
            handling_minutes: 1,
            units_per_shift: 1,
            reserve_days: 1,
            margin_per_mille: PerMille::literal(250),
        });
    }
    config.firms = population.firms.len() as u32;
    Ok(())
}
