use super::{InputOrders, MarketFreight, MarketRound, MatchingState};
use super::{Markets, MarketsRef};
use crate::{
    subsystem::Trace,
    transport::railway::{
        RouteAvailability,
        freight::{
            self, ClaimPreparation, ClaimStorage, ClaimWork, DispatchFusion, Execution,
            ResourceSelection, Stage, Wave,
        },
    },
};
use anyhow::Result;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FreightActivity {
    Active,
    Dormant,
}

impl FreightActivity {
    pub(super) fn measure(markets: MarketsRef<'_>) -> Result<Self> {
        Ok(
            match markets.world.scenario.config().railway.companies.len() {
                0 => Self::Dormant,
                _ => Self::observed(crate::transport::railway::operating_counts(
                    &markets.world.economy.config.transport.rail,
                    &markets.world.device,
                )?),
            },
        )
    }

    fn observed(counts: Vec<u32>) -> Self {
        counts
            .into_iter()
            .find(|&count| count != 0)
            .map_or(Self::Dormant, |_| Self::Active)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum FreightExecution {
    Synchronous,
    Buffered,
}

impl FreightExecution {
    fn initial(self, trace: Trace) -> Execution {
        match (trace, self) {
            (Trace::Discard, Self::Buffered) => Execution::Buffered(Wave::Initial),
            _ => Execution::Immediate(Wave::Initial),
        }
    }
}
#[derive(Clone, Copy)]
pub(super) struct FreightBooking {
    pub(super) round: MarketRound,
}

impl FreightBooking {
    pub(super) fn freight_settlement(
        &self,
        markets: MarketsRef<'_>,
        observed: Option<&InputOrders>,
    ) -> Option<Execution> {
        match (
            self.round.freight,
            observed.map(|orders| orders.routing),
            markets.runtime.modes.freight_activity,
            markets.runtime.modes.freight_execution,
            self.round.trace,
        ) {
            (MarketFreight::Unrailed, _, _, _, _)
            | (_, Some(RouteAvailability::Dormant), _, _, _)
            | (_, _, FreightActivity::Dormant, FreightExecution::Buffered, Trace::Discard) => None,
            (_, _, _, execution, trace) => Some(execution.initial(trace)),
        }
    }

    pub(super) fn launch_freight(
        &self,
        markets: MarketsRef<'_>,
        stage: Stage,
        execution: Execution,
    ) {
        freight::launch_buffered(
            markets.world.gpu(),
            freight::FreightLaunch {
                spatial: &markets.world.economy.spatial,
                proposals: &markets.runtime.market.work.proposals,
                scratch: &markets.runtime.market.work.scratch,
                control: &markets.world.economy.control,
                parameters: &self.round.parameters,
            },
            stage,
            execution,
            match execution {
                Execution::Buffered(_) => self.round.resources,
                Execution::Immediate(_) => ResourceSelection::AllFirms,
            },
        );
    }

    pub(super) fn book_freight(
        &self,
        markets: &mut Markets<'_>,
        execution: Execution,
    ) -> Result<()> {
        let fusion =
            DispatchFusion::of(execution, ClaimStorage::new(&markets.world.economy.config));
        for &stage in ClaimStorage::booking_stages(fusion) {
            self.launch_freight(markets.shared(), stage, execution);
        }
        if let Execution::Buffered(_) = execution {
            self.finish_freight(markets)?;
        }
        Ok(())
    }

    pub(super) fn finish_freight(&self, markets: &mut Markets<'_>) -> Result<MatchingState> {
        let matching = match (
            self.round.trace,
            markets.runtime.modes.freight_activity,
            markets.runtime.modes.freight_execution,
        ) {
            (Trace::Discard, FreightActivity::Dormant, _) => {
                self.commit_freight(markets.shared(), Execution::Immediate(Wave::Initial));
                MatchingState::Searching
            }
            (Trace::Discard, _, FreightExecution::Buffered) => {
                self.finish_buffered_freight(markets)?;
                MatchingState::Searching
            }
            _ => self.finish_immediate_freight(markets)?,
        };
        self.launch_freight(
            markets.shared(),
            Stage::Accounts,
            markets
                .runtime
                .modes
                .freight_execution
                .initial(self.round.trace),
        );
        Ok(matching)
    }

    fn finish_buffered_freight(&self, markets: &mut Markets<'_>) -> Result<()> {
        let counted = ClaimStorage::new(&markets.world.economy.config);
        if let ClaimStorage::Unallocated = counted {
            freight::reserve_market_claims(
                &markets.world.device,
                &mut markets.world.economy.config,
                &markets.world.economy.control,
            )?;
        }
        let storage = ClaimStorage::new(&markets.world.economy.config);
        for &execution in storage.executions() {
            self.prepare_freight_retry(markets.shared(), execution);
            let fusion = match execution.wave() {
                Wave::Initial => DispatchFusion::of(execution, counted),
                Wave::Retry => DispatchFusion::of(execution, storage),
            };
            for &stage in storage.stages(fusion) {
                self.launch_freight(markets.shared(), stage, execution);
            }
            self.commit_freight(markets.shared(), execution);
        }
        Ok(())
    }

    fn finish_immediate_freight(&self, markets: &mut Markets<'_>) -> Result<MatchingState> {
        let mut next_wave = Some(Wave::Initial);
        let mut matching = MatchingState::Searching;
        while let Some(wave) = next_wave {
            let execution = Execution::Immediate(wave);
            self.prepare_freight_retry(markets.shared(), execution);
            let ClaimPreparation { claims, searches } = freight::prepare_market_claims(
                &markets.world.device,
                &mut markets.world.economy.config,
                &markets.world.economy.control,
            )?;
            matching = match searches {
                0 => MatchingState::Exhausted,
                _ => MatchingState::Searching,
            };
            if let ClaimWork::Ready = claims {
                for stage in [Stage::EmitClaims, Stage::SortClaims, Stage::Resolve] {
                    self.launch_freight(markets.shared(), stage, execution);
                }
            }
            self.commit_freight(markets.shared(), execution);
            next_wave = wave.next(claims);
        }
        Ok(matching)
    }

    fn prepare_freight_retry(&self, markets: MarketsRef<'_>, execution: Execution) {
        if let Wave::Retry = execution.wave() {
            let fusion =
                DispatchFusion::of(execution, ClaimStorage::new(&markets.world.economy.config));
            for &stage in ClaimStorage::retry_stages(fusion) {
                self.launch_freight(markets, stage, execution);
            }
        }
    }

    fn commit_freight(&self, markets: MarketsRef<'_>, execution: Execution) {
        self.launch_freight(markets, Stage::Commit, execution);
        self.launch_freight(markets, Stage::Release, execution);
    }
}
