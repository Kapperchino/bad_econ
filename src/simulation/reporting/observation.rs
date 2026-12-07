use crate::simulation::{
    Simulation, economy,
    economy::layout::{ObservationControlLayout, SummaryLayout},
    gpu::device::WordRange,
    research,
    storage::flags::FaultFlags,
};
use crate::{arithmetic::add, domain::*, ledger::TickLayout};
use anyhow::Result;
use burn_wgpu::CubeTensor;

pub(in crate::simulation) struct ObservationBuffers {
    pub(in crate::simulation) summary: CubeTensor,
    pub(in crate::simulation) audit: economy::accounting::audit::AuditBuffers,
}

struct QuoteTotals {
    count: TickLayout,
    minimum: TickLayout,
    maximum: TickLayout,
    total: TickLayout,
    squares: TickLayout,
}

impl From<QuoteTotals> for QuoteDistribution {
    fn from(totals: QuoteTotals) -> Self {
        match u64::from(totals.count) {
            0 => Self::default(),
            count => Self {
                count,
                minimum: totals.minimum.into(),
                maximum: totals.maximum.into(),
                total: totals.total.into(),
                squares: totals.squares.into(),
            },
        }
    }
}

impl Simulation {
    pub fn observe(&mut self) -> Result<ObservationSnapshot> {
        self.observe_rings(economy::accounting::audit::RingValidation::All)
    }
    pub(in crate::simulation) fn observe_rings(
        &mut self,
        rings: economy::accounting::audit::RingValidation<'_>,
    ) -> Result<ObservationSnapshot> {
        self.clear_control();
        self.observe_with_control(rings)
    }

    pub(in crate::simulation) fn observe_with_control(
        &mut self,
        rings: economy::accounting::audit::RingValidation<'_>,
    ) -> Result<ObservationSnapshot> {
        let input = economy::accounting::audit::AuditInput {
            economy: self.gpu(),
            spatial: &self.economy.spatial,
            partials: &self.market.work.events,
            summary: &self.observation.summary,
            control: &self.economy.control,
            ring_mask: self.recovery.snapshot_copy.ring_mask(),
            rings,
        };
        self.observation.audit.summarize(input)?;
        let population_buffer = self.runtimes.demography.observation_totals(
            &self.device,
            &self.economy.state,
            &self.economy.config,
        )?;
        let population =
            WordRange::prefix(&population_buffer, population_buffer.meta.num_elements());
        let totals = WordRange::prefix(&self.observation.summary, SummaryLayout::WORDS);
        let control = WordRange::prefix(&self.economy.control, SummaryLayout::CONTROL_WORDS);
        let (totals, control, population, research_summary) = match &self.runtimes.research {
            Some(research) => {
                let buffer = research.observation_buffer(&self.device, &self.economy.control)?;
                let [totals, control, population, summary] = self.device.read_ranges([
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
                let [totals, control, population] =
                    self.device.read_ranges([totals, control, population])?;
                (totals, control, population, Default::default())
            }
        };
        let totals = SummaryLayout::new(&totals)?;
        let control = ObservationControlLayout::new(&control)?;
        FaultFlags::gather(&control.scheduler.faults)?.into_result()?;
        let financial = self
            .runtimes
            .finance
            .as_ref()
            .map(|finance| {
                finance.observe(&self.device, &self.economy.state, self.clock.day as u32)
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
            day: self.clock.day,
            weather: self.scenario.weather(self.clock.day),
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
            households: (self.metadata.actors.len() - self.metadata.actors.firms()) as u64,
            shortages: totals.shortages.into(),
            firms: self.metadata.actors.firms() as u64,
            firm_entries: self
                .metadata
                .actors
                .iter_from(self.scenario.actors())
                .filter(|actor| actor.kind.is_firm())
                .count() as u64,
            firm_closures: totals.closures.into(),
            distributors: totals.distributors.into(),
            household_production: totals.household_production.map(u64::from).into(),
            population: self
                .runtimes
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
                .into(),
                prices: QuoteTotals {
                    count: totals.price_counts[good],
                    minimum: totals.price_minima[good],
                    maximum: totals.price_maxima[good],
                    total: totals.price_totals[good],
                    squares: totals.price_squares[good],
                }
                .into(),
            })
            .into(),
            wealth_bins: control.wealth_bins.iter().map(|&n| u64::from(n)).collect(),
            regions: control.regions.iter().map(|&n| u64::from(n)).collect(),
        };
        snapshot.audit(self.metadata.initial_cash, self.metadata.initial_goods)?;
        Ok(snapshot)
    }
}
