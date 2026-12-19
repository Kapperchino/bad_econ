use crate::Simulation;
use anyhow::Result;
use bad_econ_compute::{gpu::device::WordRange, storage::flags::FaultFlags};
use bad_econ_domain::{arithmetic::add, ledger::TickLayout, *};
use bad_econ_economy::{
    accounting::audit::{AuditInput, ObservationBuffers, RingValidation},
    layout::{ObservationControlLayout, SummaryLayout},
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

pub(crate) struct LaunchedObservation {
    population: CubeTensor,
}

pub(crate) struct Observer<'a> {
    simulation: &'a Simulation,
}

impl<'a> Observer<'a> {
    pub(crate) fn new(simulation: &'a Simulation) -> Self {
        Self { simulation }
    }

    pub(crate) fn observe(&self) -> Result<ObservationSnapshot> {
        self.observe_rings(RingValidation::All)
    }

    pub(crate) fn observe_rings(&self, rings: RingValidation<'_>) -> Result<ObservationSnapshot> {
        self.simulation.world.faults().clear();
        self.observe_with_control(rings)
    }

    pub(crate) fn observe_with_control(
        &self,
        rings: RingValidation<'_>,
    ) -> Result<ObservationSnapshot> {
        self.collect(self.launch(rings)?)
    }

    pub(crate) fn launch(&self, rings: RingValidation<'_>) -> Result<LaunchedObservation> {
        let Simulation {
            world, subsystems, ..
        } = self.simulation;
        let ObservationBuffers { summary, audit } = &subsystems.economy.observation;
        let host = world.hosted()?;
        audit.summarize(AuditInput {
            host: &host,
            spatial: &world.economy.spatial,
            partials: &subsystems.economy.market.work.events,
            summary,
            ring_mask: world.recovery.snapshot_copy.ring_mask(),
            rings,
        })?;
        let population = subsystems.demography.observation_totals(&host)?;
        Ok(LaunchedObservation { population })
    }

    pub(crate) fn collect(&self, launched: LaunchedObservation) -> Result<ObservationSnapshot> {
        let Simulation {
            world, subsystems, ..
        } = self.simulation;
        let actors = &world.metadata.actors;
        let population = launched.population;
        let ranges = [
            WordRange::prefix(
                &subsystems.economy.observation.summary,
                SummaryLayout::WORDS,
            ),
            WordRange::prefix(&world.economy.control, SummaryLayout::CONTROL_WORDS),
            WordRange::prefix(&population, population.meta.num_elements()),
        ];
        let [totals, control, population] = world.device.read_ranges(ranges)?;
        let totals = SummaryLayout::new(&totals)?;
        let control = ObservationControlLayout::new(&control)?;
        FaultFlags::gather(&control.scheduler.faults)?.into_result()?;
        let financial = subsystems
            .finance
            .as_ref()
            .map(|finance| finance.observe(self.simulation.world.hosted()?))
            .transpose()?
            .unwrap_or_default();
        let research = subsystems
            .research
            .as_ref()
            .map(|research| research.observe(world.hosted()?))
            .transpose()?
            .unwrap_or_default();
        let snapshot = ObservationSnapshot {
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
            day: world.clock.day,
            weather: world.scenario.weather(world.clock.day),
            cash: add(totals.cash.into(), financial.cash()?)?,
            payroll_reserves: totals.payroll_reserves.into(),
            income_tax: totals.income_tax.into(),
            employee_charges: totals.employee_charges.into(),
            public_funds: totals.public_funds.into(),
            public_revenue: totals.public_revenue.into(),
            public_benefits: totals.public_benefits.into(),
            public_wages: totals.public_wages.into(),
            rent_collected: totals.rent_collected.into(),
            rent_arrears: totals.rent_arrears.into(),
            financial_cash: financial.cash()?,
            loan_principal: financial.principal,
            loan_interest: financial.interest_due,
            active_loans: financial.active_loans,
            overdue_loans: financial.overdue_loans,
            research,
            employed: totals.employed.into(),
            homeless_households: totals.homeless_households.into(),
            households: (actors.len() - actors.firms()) as u64,
            shortages: totals.shortages.into(),
            firms: actors.firms() as u64,
            firm_entries: actors
                .iter_from(world.scenario.actors())
                .filter(|actor| actor.kind.is_firm())
                .count() as u64,
            firm_closures: totals.closures.into(),
            distributors: totals.distributors.into(),
            household_production: totals.household_production.map(u64::from).into(),
            population: subsystems.demography.observation_from_words(&population)?,
            inventories: totals.inventories.map(u64::from).into(),
            transit: totals.transit.map(u64::from).into(),
            produced: totals.produced.map(u64::from).into(),
            used: totals.used.map(u64::from).into(),
            consumed: totals.consumed.into(),
            consumption: totals.consumption.map(u64::from).into(),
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
            wealth_bins: control.wealth_bins.iter().map(|&n| u64::from(n)).collect(),
            regions: control.regions.iter().map(|&n| u64::from(n)).collect(),
        };
        snapshot.audit(world.metadata.initial_cash, world.metadata.initial_goods)?;
        Ok(snapshot)
    }
}
