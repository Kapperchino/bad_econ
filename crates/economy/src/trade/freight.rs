use super::{InputOrders, MarketFreight, MarketRound, MatchingState};
use crate::{
    subsystem::Trace,
    transport::railway::{
        RouteAvailability,
        freight::{
            self, ClaimPreparation, ClaimStorage, ClaimWork, DispatchFusion, Execution,
            ResourceSelection, Stage, Wave,
        },
    },
    world::World,
};
use anyhow::Result;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FreightActivity {
    Active,
    Dormant,
}

impl FreightActivity {
    pub(super) fn measure(world: &World) -> Result<Self> {
        Ok(match world.scenario.config().railway.companies.len() {
            0 => Self::Dormant,
            _ => Self::observed(
                world
                    .economy
                    .config
                    .railway
                    .operating_counts(&world.device)?,
            ),
        })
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
        world: &World,
        observed: Option<&InputOrders>,
    ) -> Option<Execution> {
        match (
            self.round.freight,
            observed.map(|orders| orders.routing),
            world.modes.freight_activity,
            world.modes.freight_execution,
            self.round.trace,
        ) {
            (MarketFreight::Unrailed, _, _, _, _)
            | (_, Some(RouteAvailability::Dormant), _, _, _)
            | (_, _, FreightActivity::Dormant, FreightExecution::Buffered, Trace::Discard) => None,
            (_, _, _, execution, trace) => Some(execution.initial(trace)),
        }
    }

    pub(super) fn launch_freight(&self, world: &World, stage: Stage, execution: Execution) {
        freight::launch_buffered(
            world.gpu(),
            freight::FreightLaunch {
                spatial: &world.economy.spatial,
                proposals: &world.market.work.proposals,
                scratch: &world.market.work.scratch,
                control: &world.economy.control,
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

    pub(super) fn book_freight(&self, world: &mut World, execution: Execution) -> Result<()> {
        let fusion = DispatchFusion::of(execution, ClaimStorage::new(&world.economy.config));
        for &stage in ClaimStorage::booking_stages(fusion) {
            self.launch_freight(world, stage, execution);
        }
        if let Execution::Buffered(_) = execution {
            self.finish_freight(world)?;
        }
        Ok(())
    }

    pub(super) fn finish_freight(&self, world: &mut World) -> Result<MatchingState> {
        let matching = match (
            self.round.trace,
            world.modes.freight_activity,
            world.modes.freight_execution,
        ) {
            (Trace::Discard, FreightActivity::Dormant, _) => {
                self.commit_freight(world, Execution::Immediate(Wave::Initial));
                MatchingState::Searching
            }
            (Trace::Discard, _, FreightExecution::Buffered) => {
                self.finish_buffered_freight(world)?;
                MatchingState::Searching
            }
            _ => self.finish_immediate_freight(world)?,
        };
        self.launch_freight(
            world,
            Stage::Accounts,
            world.modes.freight_execution.initial(self.round.trace),
        );
        Ok(matching)
    }

    fn finish_buffered_freight(&self, world: &mut World) -> Result<()> {
        let counted = ClaimStorage::new(&world.economy.config);
        if let ClaimStorage::Unallocated = counted {
            freight::reserve_market_claims(
                &world.device,
                &mut world.economy.config,
                &world.economy.control,
            )?;
        }
        let storage = ClaimStorage::new(&world.economy.config);
        for &execution in storage.executions() {
            self.prepare_freight_retry(world, execution);
            let fusion = match execution.wave() {
                Wave::Initial => DispatchFusion::of(execution, counted),
                Wave::Retry => DispatchFusion::of(execution, storage),
            };
            for &stage in storage.stages(fusion) {
                self.launch_freight(world, stage, execution);
            }
            self.commit_freight(world, execution);
        }
        Ok(())
    }

    fn finish_immediate_freight(&self, world: &mut World) -> Result<MatchingState> {
        let mut next_wave = Some(Wave::Initial);
        let mut matching = MatchingState::Searching;
        while let Some(wave) = next_wave {
            let execution = Execution::Immediate(wave);
            self.prepare_freight_retry(world, execution);
            let ClaimPreparation { claims, searches } = freight::prepare_market_claims(
                &world.device,
                &mut world.economy.config,
                &world.economy.control,
            )?;
            matching = match searches {
                0 => MatchingState::Exhausted,
                _ => MatchingState::Searching,
            };
            if let ClaimWork::Ready = claims {
                for stage in [Stage::EmitClaims, Stage::SortClaims, Stage::Resolve] {
                    self.launch_freight(world, stage, execution);
                }
            }
            self.commit_freight(world, execution);
            next_wave = wave.next(claims);
        }
        Ok(matching)
    }

    fn prepare_freight_retry(&self, world: &World, execution: Execution) {
        if let Wave::Retry = execution.wave() {
            let fusion = DispatchFusion::of(execution, ClaimStorage::new(&world.economy.config));
            for &stage in ClaimStorage::retry_stages(fusion) {
                self.launch_freight(world, stage, execution);
            }
        }
    }

    fn commit_freight(&self, world: &World, execution: Execution) {
        self.launch_freight(world, Stage::Commit, execution);
        self.launch_freight(world, Stage::Release, execution);
    }
}
