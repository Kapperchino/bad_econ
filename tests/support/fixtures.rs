use anyhow::Result;
use bad_econ_analytics::{Coefficient, SparseMatrix};
use bad_econ_compute::testing::device;
use bad_econ_domain::{
    enterprise::{ExpansionPolicy, HouseholdProduction, LandAccess, LandGrant, MerchantSite},
    finance::{
        BankIdentity, BankSeed, LoanContract, LoanIdentity, SupportPolicy, SupportRecipient,
    },
    research::{AdoptionPolicy, Consent, Equipment, ProjectIdentity, ResearchLab, ResearchProject},
    *,
};
use bad_econ_simulation::{Simulation, Trace, runtime::RuntimeState};
use std::iter::successors;

pub(crate) const NO_EXPANSION: ExpansionPolicy = ExpansionPolicy {
    small_business_per_mille: PerMille::ZERO,
    industrial_per_mille: PerMille::ZERO,
};

pub(crate) fn simulate(scenario: &Scenario) -> Result<Simulation> {
    Simulation::new(scenario.clone(), device(64)?)
}

pub(crate) fn resume(checkpoint: Checkpoint) -> Result<Simulation> {
    Simulation::from_checkpoint(checkpoint, device(64)?)
}

pub(crate) fn resume_state(scenario: &Scenario, state: &State) -> Result<Simulation> {
    resume(Checkpoint::new(scenario, state)?)
}

pub(crate) fn replica(simulation: &mut Simulation) -> Result<Simulation> {
    resume(simulation.checkpoint()?)
}

pub(crate) fn run_days(simulation: &mut Simulation, days: u32) -> Result<State> {
    (0..days).try_for_each(|_| simulation.advance())?;
    simulation.download()
}

pub(crate) fn next_day(simulation: &mut Simulation) -> Result<State> {
    run_days(simulation, 1)
}

pub(crate) fn audited_day(simulation: &mut Simulation) -> Result<State> {
    let state = next_day(simulation)?;
    assert_audited(simulation, &state)?;
    Ok(state)
}

pub(crate) fn run_until(simulation: &mut Simulation, until: Phase, trace: Trace) -> Result<()> {
    let first = match simulation.status {
        RuntimeState::Advancing(completed) => completed.next(),
        _ => Phase::Opening,
    };
    successors(Some(first), |phase| Some(phase.next()))
        .take_while(|&phase| phase != until)
        .try_for_each(|phase| simulation.phase(phase, trace).map(drop))
}

pub(crate) fn assert_audited(simulation: &Simulation, state: &State) -> Result<()> {
    assert_eq!(
        simulation.snapshot,
        ObservationSnapshot::from_state(simulation.scenario(), state)?
    );
    Ok(())
}

pub(crate) fn assert_same_day(
    simulation: &mut Simulation,
    replica: &mut Simulation,
) -> Result<State> {
    let state = next_day(simulation)?;
    assert_eq!(next_day(replica)?, state);
    Ok(state)
}

pub(crate) fn employ(state: &mut State, household: usize, firm: usize, days: u64) {
    state.set(Field::Job, household, firm as u64 + 1);
    state.set(Field::JobDaysRemaining, household, days);
}

pub(crate) fn total(state: &State, field: Field) -> u64 {
    (0..state.actors.len())
        .map(|row| state.get(field, row))
        .sum()
}

pub(crate) fn retail(scenario: &Scenario, account: RetailAccount, good: Good) -> ColumnIndex {
    scenario
        .layout()
        .column(LayoutColumn::Retail { account, good })
}

pub(crate) fn industrial_town(people: u32, seed: u64) -> Result<Scenario> {
    Scenario::for_people(
        people,
        GroupTarget::usual(people),
        Economy::Industrial,
        seed,
        Experiment::Baseline,
    )
}

pub(crate) fn deposits_everywhere(
    config: &ScenarioConfig,
    goods: impl IntoIterator<Item = Good>,
) -> Result<ResourceMap> {
    let size = config.map_size;
    let lower = Position { x: 0, y: 0 };
    let upper = Position { x: size, y: size };
    Ok(ResourceMap::Explicit {
        regions: goods
            .into_iter()
            .map(|good| ResourceRegion::new(good, lower, upper, size))
            .collect::<Result<_>>()?,
    })
}

pub(crate) fn farmland(
    total_plots: u32,
    farmers: impl IntoIterator<Item = u64>,
) -> Option<LandAccess> {
    Some(LandAccess {
        total_plots,
        allocations: farmers
            .into_iter()
            .map(|household| LandGrant {
                household: Identity(household),
                plots: 1,
            })
            .collect(),
    })
}

pub(crate) fn home_harvest(
    harvest_start: u32,
    harvest_days: u32,
    annual_yield_per_plot: u32,
) -> HouseholdProduction {
    HouseholdProduction::Available {
        milling_minutes: 30,
        baking_minutes: 30,
        cultivation_minutes: 10,
        harvest_start,
        harvest_days,
        annual_yield_per_plot,
    }
}

pub(crate) fn research_lab(owner: Identity, technology: Technology) -> ResearchLab {
    ResearchLab {
        owner,
        researcher: Identity(1),
        discovered: 0,
        mastered: 0,
        permitted: technology as u32,
        adopted: 0,
        consent: Consent::Granted,
        production_requirements: 0,
        adoption: AdoptionPolicy::MasterAndAdoptPermitted,
        methods: Vec::new(),
        projects: vec![ResearchProject {
            identity: ProjectIdentity(900),
            prerequisites: 0,
            outcomes: technology as u32,
            inputs: [0; Good::COUNT],
            labor_minutes: 30,
            minimum_effort: 1,
            pioneer_effort: 1,
            capacity: 1000,
            relatedness: 1000,
            shape: 1,
            exposure: 0,
            exposure_signal: 1000,
        }],
    }
}

pub(crate) fn adopted_lab(
    owner: Identity,
    researcher: Identity,
    method: ProductionMethod,
) -> ResearchLab {
    let technology = method.technology();
    ResearchLab {
        researcher,
        discovered: technology as u32,
        mastered: technology as u32,
        adopted: technology as u32,
        adoption: AdoptionPolicy::Manual,
        methods: vec![method],
        projects: Vec::new(),
        ..research_lab(owner, technology)
    }
}

pub(crate) fn equipment(firm: Identity) -> Equipment {
    Equipment {
        firm,
        remaining_service: 10,
        condition: 1000,
        nameplate: 2,
        downtime: 0,
        wear_per_packet: 0,
        maintenance_good: Good::Tools,
        maintenance_ticks: 0,
        restoration_per_tick: 0,
    }
}

pub(crate) fn bank() -> BankSeed {
    BankSeed {
        identity: BankIdentity(10),
        reserves: 100,
        minimum_capital: 100,
        risk_weight: 1000,
    }
}

pub(crate) fn loan(borrower: Identity) -> LoanContract {
    LoanContract {
        identity: LoanIdentity(1),
        bank: BankIdentity(10),
        borrower,
        requested: 40,
        target_cash: 60,
        first_day: 0,
        term: 2,
        daily_rate: 100,
        surplus: 100,
        debt_service: 0,
        service_fraction: 1000,
        advance: 1000,
        collateral: 1000,
        secured: 0,
        consent: finance::Consent::Granted,
    }
}

pub(crate) fn household_support(
    treasury: u64,
    targets: impl IntoIterator<Item = u64>,
) -> SupportPolicy {
    SupportPolicy {
        treasury,
        recipients: (1..)
            .zip(targets)
            .map(|(household, target_cash)| SupportRecipient {
                household: Identity(household),
                target_cash,
                consent: finance::Consent::Granted,
            })
            .collect(),
    }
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

    pub(crate) fn without_home_production(mut self) -> Self {
        self.config.household_production = HouseholdProduction::Unavailable;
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
    pub inventories: PerGood<u64>,
}

impl Households {
    pub(crate) fn seeds(self, identities: impl IntoIterator<Item = u64>) -> Vec<HouseholdSeed> {
        identities
            .into_iter()
            .map(|identity| HouseholdSeed {
                identity: Identity(identity),
                position: self.position,
                cash: self.cash,
                inventories: self.inventories,
                fatigue: 0,
            })
            .collect()
    }
}

pub(crate) fn merchant_site(firm: Identity, good: Good) -> MerchantSite {
    MerchantSite {
        firm,
        good,
        handling_minutes: 1,
        units_per_shift: 24,
        reserve_days: 3,
        margin_per_mille: PerMille::literal(100),
    }
}

pub(crate) struct WoodFirms {
    pub seed: u64,
    pub firm_cash: u64,
    pub labor_minutes: u32,
}

impl WoodFirms {
    pub(crate) fn configuration(self) -> Result<ScenarioConfig> {
        let mut config = ScenarioFixture::baseline(3, self.seed, Experiment::Concentrated)?
            .retained_profits()
            .fixed_forecasts()
            .fixed_wages()
            .config();
        let position = Position { x: 0, y: 0 };
        let technique = Technique::new(self.labor_minutes, 0, 1)?;
        config.coverage = 30;
        config.behavior.work_fatigue = PerMille::ZERO;
        config.resources = deposits_everywhere(&config, [Good::Wood])?;
        config.population = Some(Population {
            households: Households {
                position,
                cash: 0,
                inventories: Good::food([0; 3]),
            }
            .seeds(1..=3),
            firms: (4..=6)
                .map(|identity| FirmSeed {
                    identity: Identity(identity),
                    position,
                    owner: Identity(1),
                    good: Good::Wood,
                    cash: self.firm_cash,
                    inventories: Good::food([0; 3]),
                    capacity: 1,
                    technique,
                    wage: 1,
                    price: 1,
                })
                .collect(),
        });
        Ok(config)
    }
}

pub(crate) fn dense_matrix(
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

pub(crate) fn add_bread_shops(
    config: &mut ScenarioConfig,
    shops: std::ops::Range<u64>,
    position: Position,
    cash: u64,
) -> Result<()> {
    let population = config.population.as_mut().unwrap();
    for identity in shops {
        population.firms.push(FirmSeed {
            identity: Identity(identity),
            owner: Identity(1),
            position,
            good: Good::Bread,
            cash,
            inventories: PerGood::default(),
            capacity: 1,
            technique: Technique::new(1, 1, 1)?,
            wage: 1,
            price: 10,
        });
        config.distributors.push(MerchantSite {
            units_per_shift: 1,
            reserve_days: 1,
            margin_per_mille: PerMille::literal(250),
            ..merchant_site(Identity(identity), Good::Bread)
        });
    }
    config.firms = population.firms.len() as u32;
    Ok(())
}
