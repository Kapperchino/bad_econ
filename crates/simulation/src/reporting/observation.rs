use crate::{Simulation, runtime::Audit};
use anyhow::Result;
use bad_econ_compute::{gpu::device::WordRange, storage::flags::CONTROL_WORDS};
use bad_econ_demography::tables::Resident;
use bad_econ_domain::{arithmetic::add, ledger::TickLayout, *};
use bad_econ_economy::{
    accounting::audit::{self, RingValidation},
    layout::{HistogramLayout, SummaryLayout},
};
use burn_wgpu::CubeTensor;

struct QuoteTotals {
    count: TickLayout,
    minimum: TickLayout,
    maximum: TickLayout,
    total: TickLayout,
    squares: TickLayout,
}

impl QuoteTotals {
    fn distribution(self) -> QuoteDistribution {
        match u64::from(self.count) {
            0 => QuoteDistribution::default(),
            count => QuoteDistribution {
                count,
                minimum: self.minimum.into(),
                maximum: self.maximum.into(),
                total: self.total.into(),
                squares: self.squares.into(),
            },
        }
    }
}

pub(crate) fn observe_rings(
    simulation: &Simulation,
    rings: RingValidation<'_>,
) -> Result<ObservationSnapshot> {
    simulation.world.clear_faults();
    observe_with_control(simulation, rings)
}

pub(crate) fn observe_with_control(
    simulation: &Simulation,
    rings: RingValidation<'_>,
) -> Result<ObservationSnapshot> {
    collect(simulation, launch(simulation, rings))
}

pub(crate) fn launch(simulation: &Simulation, rings: RingValidation<'_>) -> CubeTensor {
    let Simulation {
        world, demography, ..
    } = simulation;
    audit::summarize(world, &rings);
    demography.observation_totals(world)
}

pub(crate) enum DayAudit {
    Balances(CubeTensor),
    Report(CubeTensor),
}

impl DayAudit {
    pub(crate) fn start(simulation: &Simulation, rings: RingValidation<'_>) -> Self {
        match simulation.audit {
            Audit::Daily => Self::Report(launch(simulation, rings)),
            Audit::Full => Self::Report(launch(simulation, RingValidation::All)),
            Audit::Incremental => {
                audit::balances(&simulation.world, &rings);
                Self::Balances(simulation.demography.observation_totals(&simulation.world))
            }
        }
    }

    pub(crate) fn finish(self, simulation: &Simulation) -> Result<Option<ObservationSnapshot>> {
        match self {
            Self::Report(population) => collect(simulation, population).map(Some),
            Self::Balances(population) => {
                let world = &simulation.world;
                let summary = audit::summary(world);
                let [totals, faults, people] = world.device.read_ranges([
                    WordRange::prefix(&summary, SummaryLayout::WORDS),
                    WordRange::prefix(&world.faults, CONTROL_WORDS),
                    WordRange::prefix(&population, population.meta.num_elements()),
                ])?;
                world.check_words(&faults)?;
                balances(simulation, SummaryLayout::new(&totals)?, &people)?;
                Ok(None)
            }
        }
    }
}

fn balances(
    simulation: &Simulation,
    totals: &SummaryLayout,
    population: &[u32],
) -> Result<ObservationSnapshot> {
    let Simulation {
        world, demography, ..
    } = simulation;
    let config = world.scenario.config();
    let financial = config
        .finance
        .as_ref()
        .map(|_| bad_econ_finance::observe(world))
        .transpose()?
        .unwrap_or_default();
    let research = config
        .research
        .as_ref()
        .map(|_| bad_econ_research::observe(world))
        .transpose()?
        .unwrap_or_default();
    let financial_cash = financial.cash()?;
    let snapshot = ObservationSnapshot {
        day: world.clock.day,
        weather: world.scenario.weather(world.clock.day),
        cash: add(totals.cash.into(), financial_cash)?,
        public_funds: totals.public_funds.into(),
        public_revenue: totals.public_revenue.into(),
        public_benefits: totals.public_benefits.into(),
        public_wages: totals.public_wages.into(),
        financial_cash,
        loan_principal: financial.principal,
        loan_interest: financial.interest_due,
        active_loans: financial.active_loans,
        overdue_loans: financial.overdue_loans,
        research,
        population: demography.observation(world.rows::<Resident>(), population)?,
        inventories: totals.inventories.map(u64::from).into(),
        transit: totals.transit.map(u64::from).into(),
        produced: totals.produced.map(u64::from).into(),
        used: totals.used.map(u64::from).into(),
        consumption: totals.consumption.map(u64::from).into(),
        ..ObservationSnapshot::default()
    };
    snapshot.audit(world.metadata.initial_cash, world.metadata.initial_goods)?;
    Ok(snapshot)
}

pub(crate) fn collect(
    simulation: &Simulation,
    population: CubeTensor,
) -> Result<ObservationSnapshot> {
    let world = &simulation.world;
    let actors = &world.metadata.actors;
    let [summary, histograms] = [audit::summary(world), audit::histograms(world)];
    let ranges = [
        WordRange::prefix(&summary, SummaryLayout::WORDS),
        WordRange::prefix(&histograms, HistogramLayout::WORDS),
        WordRange::prefix(&world.faults, CONTROL_WORDS),
        WordRange::prefix(&population, population.meta.num_elements()),
    ];
    let [totals, histograms, control, population] = world.device.read_ranges(ranges)?;
    let totals = SummaryLayout::new(&totals)?;
    let histograms = HistogramLayout::new(&histograms)?;
    world.check_words(&control)?;
    let balances = balances(simulation, totals, &population)?;
    let config = world.scenario.config();
    let establishments = actors.establishments();
    Ok(ObservationSnapshot {
        economy: diagnostics::EconomyObservation {
            workforce: totals.workforce.into(),
            subsistence: totals.subsistence.into(),
            inactive: totals.inactive.into(),
            rural_employed: totals.rural_employed.into(),
            transport_workers: totals.transport_workers.into(),
            medical_officers: totals.medical_officers.into(),
            cartage_minutes: totals.cartage_minutes.into(),
            cartage_receipts: totals.cartage_receipts.into(),
            awaiting_pickup: totals.awaiting_pickup.into(),
            household_cash: totals.household_cash.into(),
            active_by_good: totals.active_by_good.map(u64::from).into(),
            business_types: totals.business_types.map(u64::from).into(),
            business_states: totals.business_states.map(u64::from).into(),
            firm_cash: totals.firm_cash.map(u64::from).into(),
            accounts: std::array::from_fn(|good| diagnostics::BusinessAccount {
                opening_cash: totals.business_opening[good].into(),
                closing_cash: totals.business_closing[good].into(),
                revenue: totals.business_revenue[good].into(),
            })
            .into(),
            labor: diagnostics::LaborObservation {
                union_members: totals.union_members.into(),
                strikers: totals.strikers.into(),
                strikebreakers: totals.strikebreakers.into(),
                blacklisted: totals.blacklisted.into(),
                strike_funds: totals.strike_funds.into(),
                disputes: totals.disputes.map(u64::from).into(),
            },
        },
        payroll_reserves: totals.payroll_reserves.into(),
        income_tax: totals.income_tax.into(),
        employee_charges: totals.employee_charges.into(),
        rent_collected: totals.rent_collected.into(),
        rent_arrears: totals.rent_arrears.into(),
        employed: totals.employed.into(),
        homeless: totals.homeless.into(),
        households: (actors.len() - actors.firms()) as u64,
        shortages: totals.shortages.into(),
        firms: establishments.founded().into(),
        firm_groups: actors.firms() as u64,
        firm_entries: establishments.founded().saturating_sub(config.firms).into(),
        firm_closures: u64::from(totals.closures) + u64::from(establishments.closed),
        distributors: totals.distributors.into(),
        household_production: totals.household_production.map(u64::from).into(),
        consumed: totals.consumed.into(),
        minimum_wage: totals.minimum_wage.into(),
        maximum_wage: totals.maximum_wage.into(),
        minimum_price: totals.minimum_price.into(),
        maximum_price: totals.maximum_price.into(),
        markets: std::array::from_fn(|good| MarketObservation {
            wages: QuoteTotals {
                count: totals.firms_by_good[good],
                minimum: totals.wage_minima[good],
                maximum: totals.wage_maxima[good],
                total: totals.wage_totals[good],
                squares: totals.wage_squares[good],
            }
            .distribution(),
            prices: QuoteTotals {
                count: totals.price_counts[good],
                minimum: totals.price_minima[good],
                maximum: totals.price_maxima[good],
                total: totals.price_totals[good],
                squares: totals.price_squares[good],
            }
            .distribution(),
        })
        .into(),
        wealth_bins: histograms.wealth.map(u64::from).to_vec(),
        income_bins: histograms.income.map(u64::from).to_vec(),
        food_by_savings: histograms.meals.map(u64::from).to_vec(),
        firms_by_revenue: histograms.businesses.map(u64::from).to_vec(),
        revenue_by_size: histograms.revenue.map(u64::from).to_vec(),
        arrivals_due: histograms.arrivals.into(),
        regions: histograms.regions.map(u64::from).to_vec(),
        ..balances
    })
}
