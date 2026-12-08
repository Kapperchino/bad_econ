use crate::Simulation;
use anyhow::Result;
use bad_econ_compute::{gpu::device::WordRange, storage::flags::FaultFlags};
use bad_econ_domain::{arithmetic::add, ledger::TickLayout, *};
use bad_econ_economy::layout::{ObservationControlLayout, SummaryLayout};
use bad_econ_research as research;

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

pub(crate) struct Observer<'a> {
    simulation: &'a Simulation,
}

impl<'a> Observer<'a> {
    pub(crate) fn new(simulation: &'a Simulation) -> Self {
        Self { simulation }
    }

    pub(crate) fn observe(&self) -> Result<ObservationSnapshot> {
        self.observe_rings(bad_econ_economy::accounting::audit::RingValidation::All)
    }

    pub(crate) fn observe_rings(
        &self,
        rings: bad_econ_economy::accounting::audit::RingValidation<'_>,
    ) -> Result<ObservationSnapshot> {
        self.simulation.world.faults().clear();
        self.observe_with_control(rings)
    }

    pub(crate) fn observe_with_control(
        &self,
        rings: bad_econ_economy::accounting::audit::RingValidation<'_>,
    ) -> Result<ObservationSnapshot> {
        let input = bad_econ_economy::accounting::audit::AuditInput {
            economy: self.simulation.world.gpu(),
            spatial: &self.simulation.world.economy.spatial,
            partials: &self.simulation.subsystems.economy.market.work.events,
            summary: &self.simulation.subsystems.economy.observation.summary,
            control: &self.simulation.world.economy.control,
            ring_mask: self.simulation.world.recovery.snapshot_copy.ring_mask(),
            rings,
        };
        self.simulation
            .subsystems
            .economy
            .observation
            .audit
            .summarize(input)?;
        let population_buffer = self.simulation.subsystems.demography.observation_totals(
            &self.simulation.world.device,
            &self.simulation.world.economy.state,
            &self.simulation.world.economy.config,
        )?;
        let population =
            WordRange::prefix(&population_buffer, population_buffer.meta.num_elements());
        let totals = WordRange::prefix(
            &self.simulation.subsystems.economy.observation.summary,
            SummaryLayout::WORDS,
        );
        let control = WordRange::prefix(
            &self.simulation.world.economy.control,
            SummaryLayout::CONTROL_WORDS,
        );
        let (totals, control, population, research_summary) =
            match &self.simulation.subsystems.research {
                Some(research) => {
                    let buffer = research.observation_buffer(
                        &self.simulation.world.device,
                        &self.simulation.world.economy.control,
                    )?;
                    let [totals, control, population, summary] =
                        self.simulation.world.device.read_ranges([
                            totals,
                            control,
                            population,
                            WordRange::prefix(buffer, buffer.meta.num_elements()),
                        ])?;
                    (
                        totals,
                        control,
                        population,
                        research::ResearchRuntime::decode_summary(&summary),
                    )
                }
                None => {
                    let [totals, control, population] = self
                        .simulation
                        .world
                        .device
                        .read_ranges([totals, control, population])?;
                    (totals, control, population, Default::default())
                }
            };
        let totals = SummaryLayout::new(&totals)?;
        let control = ObservationControlLayout::new(&control)?;
        FaultFlags::gather(&control.scheduler.faults)?.into_result()?;
        let financial = self
            .simulation
            .subsystems
            .finance
            .as_ref()
            .map(|finance| {
                finance.observe(
                    &self.simulation.world.device,
                    &self.simulation.world.economy.state,
                    self.simulation.world.clock.kernel_day()?,
                )
            })
            .transpose()?
            .unwrap_or_default();
        let snapshot = ObservationSnapshot {
            economy: diagnostics::EconomyObservation {
                workforce: totals.workforce.into(),
                subsistence: totals.subsistence.into(),
                inactive: totals.inactive.into(),
                rural_employed: totals.rural_employed.into(),
                transport_workers: totals.transport_workers.into(),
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
            },
            day: self.simulation.world.clock.day,
            weather: self
                .simulation
                .world
                .scenario
                .weather(self.simulation.world.clock.day),
            cash: add(totals.cash.into(), financial.cash()?)?,
            payroll_reserves: totals.payroll_reserves.into(),
            income_tax: totals.income_tax.into(),
            employee_charges: totals.employee_charges.into(),
            rent_collected: totals.rent_collected.into(),
            rent_arrears: totals.rent_arrears.into(),
            financial_cash: financial.cash()?,
            loan_principal: financial.principal,
            loan_interest: financial.interest_due,
            active_loans: financial.active_loans,
            overdue_loans: financial.overdue_loans,
            research: research_summary,
            employed: totals.employed.into(),
            homeless_households: totals.homeless_households.into(),
            households: (self.simulation.world.metadata.actors.len()
                - self.simulation.world.metadata.actors.firms()) as u64,
            shortages: totals.shortages.into(),
            firms: self.simulation.world.metadata.actors.firms() as u64,
            firm_entries: self
                .simulation
                .world
                .metadata
                .actors
                .iter_from(self.simulation.world.scenario.actors())
                .filter(|actor| actor.kind.is_firm())
                .count() as u64,
            firm_closures: totals.closures.into(),
            distributors: totals.distributors.into(),
            household_production: totals.household_production.map(u64::from).into(),
            population: self
                .simulation
                .subsystems
                .demography
                .observation_from_words(&population)?,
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
        snapshot.audit(
            self.simulation.world.metadata.initial_cash,
            self.simulation.world.metadata.initial_goods,
        )?;
        Ok(snapshot)
    }
}
