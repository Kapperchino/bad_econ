use crate::simulation::{
    Simulation, economy, research,
    storage::{flags::FaultFlags, layout::*},
};
#[cfg(test)]
use crate::simulation::{
    gpu::tensor,
    reduction,
    system::{AsBufferArg, ITEMS, System, Tiling},
};
use crate::{arithmetic::add, domain::*, ledger::TickLayout};
use anyhow::Result;
use burn_wgpu::CubeTensor;

pub(in crate::simulation) struct ObservationBuffers {
    pub(in crate::simulation) summary: CubeTensor,
    pub(in crate::simulation) audit: economy::accounting::audit::AuditBuffers,
}

fn quote_distribution(
    count: TickLayout,
    minimum: TickLayout,
    maximum: TickLayout,
    total: TickLayout,
    squares: TickLayout,
) -> QuoteDistribution {
    match u64::from(count) {
        0 => QuoteDistribution::default(),
        count => QuoteDistribution {
            count,
            minimum: minimum.into(),
            maximum: maximum.into(),
            total: total.into(),
            squares: squares.into(),
        },
    }
}

#[cfg(test)]
#[derive(Clone, Copy)]
pub(in crate::simulation) enum AuditExecution {
    Tiled,
    Original,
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
        #[cfg(test)]
        match self.modes.audit_execution {
            AuditExecution::Original => {
                if let Some(mask) = self.recovery.snapshot_copy.ring_mask() {
                    tensor::reset_ring_mask(&self.device, mask, tensor::RingMaskState::Unknown);
                }
                let groups = self
                    .metadata
                    .actors
                    .len()
                    .div_ceil(SummaryLayout::ACTORS_PER_GROUP as usize);
                let economy = self.gpu();
                economy::accounting::observation::SummaryReference::launch_tiled(
                    economy.device,
                    Tiling::whole(ITEMS, groups, economy.device.workgroup),
                    |_| economy::accounting::observation::SummaryReferenceInputLaunch {
                        state: economy.state.buffer_arg(),
                        actors: economy.actors.buffer_arg(),
                        config: economy.config.launch(),
                        bundles: self.market.work.events.buffer_arg(),
                        control: self.economy.control.buffer_arg(),
                    },
                );
                economy::accounting::observation::HistogramReference::launch_tiled(
                    economy.device,
                    Tiling::whole(
                        ITEMS,
                        economy::accounting::observation::HISTOGRAM_BINS,
                        economy.device.workgroup,
                    ),
                    |_| economy::accounting::observation::SummaryReferenceInputLaunch {
                        state: economy.state.buffer_arg(),
                        actors: economy.actors.buffer_arg(),
                        config: economy.config.launch(),
                        bundles: self.market.work.events.buffer_arg(),
                        control: self.economy.control.buffer_arg(),
                    },
                );
                let groups = self
                    .device
                    .tensor(&vec![groups as u32; SummaryLayout::METRICS]);
                reduction::summary(
                    &self.device,
                    &self.market.work.events,
                    &self.observation.summary,
                    &self.economy.control,
                    &groups,
                )
            }
            AuditExecution::Tiled => self.observation.audit.summarize(input),
        }?;
        #[cfg(not(test))]
        self.observation.audit.summarize(input)?;
        let population_buffer = self.runtimes.demography.observation_totals(
            &self.device,
            &self.economy.state,
            &self.economy.config,
        )?;
        let population = (&population_buffer, population_buffer.meta.num_elements());
        let totals = (&self.observation.summary, SummaryLayout::WORDS);
        let control = (&self.economy.control, SummaryLayout::CONTROL_WORDS);
        let (totals, control, population, research_summary) = match &self.runtimes.research {
            Some(research) => {
                let buffer = research.observation_buffer(&self.device, &self.economy.control)?;
                let [totals, control, population, summary] = self.device.read_prefixes([
                    totals,
                    control,
                    population,
                    (buffer, buffer.meta.num_elements()),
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
                    self.device.read_prefixes([totals, control, population])?;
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
                active_by_good: totals.active_by_good.map(u64::from),
                business_types: totals.business_types.map(u64::from),
                business_states: totals.business_states.map(u64::from),
                firm_cash: totals.firm_cash.map(u64::from),
                accounts: std::array::from_fn(|good| diagnostics::BusinessAccount {
                    opening_cash: totals.business_opening[good].into(),
                    closing_cash: totals.business_closing[good].into(),
                    revenue: totals.business_revenue[good].into(),
                }),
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
            household_production: totals.household_production.map(u64::from),
            population: self
                .runtimes
                .demography
                .observation_from_words(&population)?,
            inventories: totals.inventories.map(u64::from),
            transit: totals.transit.map(u64::from),
            produced: totals.produced.map(u64::from),
            used: totals.used.map(u64::from),
            consumed: totals.consumed.into(),
            consumption: totals.consumption.map(u64::from),
            minimum_wage: totals.minimum_wage.into(),
            maximum_wage: totals.maximum_wage.into(),
            minimum_price: totals.minimum_price.into(),
            maximum_price: totals.maximum_price.into(),
            markets: std::array::from_fn(|good| MarketObservation {
                wages: quote_distribution(
                    totals.firms_by_good[good],
                    totals.wage_minima[good],
                    totals.wage_maxima[good],
                    totals.wage_totals[good],
                    totals.wage_squares[good],
                ),
                prices: quote_distribution(
                    totals.price_counts[good],
                    totals.price_minima[good],
                    totals.price_maxima[good],
                    totals.price_totals[good],
                    totals.price_squares[good],
                ),
            }),
            wealth_bins: control.wealth_bins.iter().map(|&n| u64::from(n)).collect(),
            regions: control.regions.iter().map(|&n| u64::from(n)).collect(),
        };
        snapshot.audit(self.metadata.initial_cash, self.metadata.initial_goods)?;
        Ok(snapshot)
    }
}
