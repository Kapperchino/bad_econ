use super::{InputOrders, MarketRound, MatchingState};
use crate::simulation::{
    Simulation, Trace,
    economy::transport::railway::{
        RouteAvailability,
        settlement::{
            self, ClaimPreparation, ClaimStorage, ClaimWork, DispatchFusion, Execution,
            ResourceSelection, Stage, Wave,
        },
    },
};
use anyhow::Result;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::simulation) enum FreightActivity {
    Active,
    Dormant,
    #[cfg(test)]
    Unconditional,
}

impl FreightActivity {
    pub(super) fn observed(counts: Vec<u32>) -> Self {
        counts
            .into_iter()
            .find(|&count| count != 0)
            .map_or(Self::Dormant, |_| Self::Active)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::simulation) enum FreightExecution {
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
impl MarketRound<'_> {
    pub(super) fn has_unallocated_freight(&self, simulation: &Simulation) -> bool {
        match (
            simulation.market_has_freight(self.market),
            simulation.modes.freight_activity,
            simulation.modes.freight_execution,
            ClaimStorage::new(&simulation.economy.config),
        ) {
            (true, FreightActivity::Dormant, _, _) => false,
            (true, _, FreightExecution::Buffered, ClaimStorage::Unallocated) => true,
            _ => false,
        }
    }

    pub(super) fn freight_settlement(
        &self,
        simulation: &Simulation,
        observed: Option<&InputOrders>,
    ) -> Option<Execution> {
        match (
            simulation.market_has_freight(self.market),
            observed.map(|orders| orders.routing),
            simulation.modes.freight_activity,
            simulation.modes.freight_execution,
            self.trace,
        ) {
            (false, _, _, _, _)
            | (_, Some(RouteAvailability::Dormant), _, _, _)
            | (_, _, FreightActivity::Dormant, FreightExecution::Buffered, Trace::Discard) => None,
            (_, _, _, execution, trace) => Some(execution.initial(trace)),
        }
    }

    pub(super) fn launch_freight(
        &self,
        simulation: &Simulation,
        stage: Stage,
        execution: Execution,
    ) {
        self.profile
            .freight(&simulation.device, stage, execution.wave(), || {
                settlement::launch_buffered(
                    simulation.gpu(),
                    settlement::FreightLaunch {
                        spatial: &simulation.economy.spatial,
                        proposals: &simulation.market.work.proposals,
                        scratch: &simulation.market.work.scratch,
                        control: &simulation.economy.control,
                        parameters: &self.parameters,
                    },
                    stage,
                    execution,
                    match execution {
                        Execution::Buffered(_) => self.resources,
                        Execution::Immediate(_) => ResourceSelection::AllFirms,
                    },
                )
            });
    }

    pub(super) fn book_freight(
        &self,
        simulation: &mut Simulation,
        execution: Execution,
    ) -> Result<()> {
        let fusion = DispatchFusion::of(execution, ClaimStorage::new(&simulation.economy.config));
        for &stage in ClaimStorage::booking_stages(fusion) {
            self.launch_freight(simulation, stage, execution);
        }
        if let Execution::Buffered(_) = execution {
            self.finish_freight(simulation)?;
        }
        Ok(())
    }

    pub(super) fn finish_freight(&self, simulation: &mut Simulation) -> Result<MatchingState> {
        let matching = match (
            self.trace,
            simulation.modes.freight_activity,
            simulation.modes.freight_execution,
        ) {
            (Trace::Discard, FreightActivity::Dormant, _) => {
                self.commit_freight(simulation, Execution::Immediate(Wave::Initial));
                MatchingState::Searching
            }
            (Trace::Discard, _, FreightExecution::Buffered) => {
                self.finish_buffered_freight(simulation)?;
                MatchingState::Searching
            }
            _ => self.finish_immediate_freight(simulation)?,
        };
        self.launch_freight(
            simulation,
            Stage::Accounts,
            simulation.modes.freight_execution.initial(self.trace),
        );
        Ok(matching)
    }

    fn finish_buffered_freight(&self, simulation: &mut Simulation) -> Result<()> {
        let counted = ClaimStorage::new(&simulation.economy.config);
        if let ClaimStorage::Unallocated = counted {
            settlement::reserve_market_claims(
                &simulation.device,
                &mut simulation.economy.config,
                &simulation.economy.control,
            )?;
        }
        let storage = ClaimStorage::new(&simulation.economy.config);
        for &execution in storage.executions() {
            self.prepare_freight_retry(simulation, execution);
            let fusion = match execution.wave() {
                Wave::Initial => DispatchFusion::of(execution, counted),
                Wave::Retry => DispatchFusion::of(execution, storage),
            };
            for &stage in storage.stages(fusion) {
                self.launch_freight(simulation, stage, execution);
            }
            self.commit_freight(simulation, execution);
        }
        Ok(())
    }

    fn finish_immediate_freight(&self, simulation: &mut Simulation) -> Result<MatchingState> {
        let mut next_wave = Some(Wave::Initial);
        let mut matching = MatchingState::Searching;
        while let Some(wave) = next_wave {
            let execution = Execution::Immediate(wave);
            self.prepare_freight_retry(simulation, execution);
            let ClaimPreparation { claims, searches } = settlement::prepare_market_claims(
                &simulation.device,
                &mut simulation.economy.config,
                &simulation.economy.control,
            )?;
            matching = match searches {
                0 => MatchingState::Exhausted,
                _ => MatchingState::Searching,
            };
            if let ClaimWork::Ready = claims {
                for stage in [Stage::EmitClaims, Stage::SortClaims, Stage::Resolve] {
                    self.launch_freight(simulation, stage, execution);
                }
            }
            self.commit_freight(simulation, execution);
            next_wave = wave.next(claims);
        }
        Ok(matching)
    }

    fn prepare_freight_retry(&self, simulation: &Simulation, execution: Execution) {
        if let Wave::Retry = execution.wave() {
            let fusion =
                DispatchFusion::of(execution, ClaimStorage::new(&simulation.economy.config));
            for &stage in ClaimStorage::retry_stages(fusion) {
                self.launch_freight(simulation, stage, execution);
            }
        }
    }

    fn commit_freight(&self, simulation: &Simulation, execution: Execution) {
        self.launch_freight(simulation, Stage::Commit, execution);
        self.launch_freight(simulation, Stage::Release, execution);
    }
}
