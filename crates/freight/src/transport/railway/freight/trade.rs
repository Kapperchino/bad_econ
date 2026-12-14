use super::*;
use crate::subsystem::Trace;
use crate::transport::{
    BookingExecution, BookingPlan, NetworkActivity, RouteAvailability, TradeBooking,
    TransportRuntime,
};
use anyhow::Result;

#[derive(Clone, Copy)]
pub struct FreightTrade<'a> {
    trade: &'a TradeBooking<'a>,
}

impl<'a> FreightTrade<'a> {
    pub fn new(trade: &'a TradeBooking<'a>) -> Self {
        Self { trade }
    }

    fn activity(world: &World) -> NetworkActivity {
        match world.economy.config.transport.rail.availability {
            RouteAvailability::Available => NetworkActivity::Active,
            RouteAvailability::Dormant => NetworkActivity::Dormant,
        }
    }

    fn initial(&self) -> Execution {
        match (self.trade.session.trace, self.trade.session.execution) {
            (Trace::Discard, BookingExecution::Buffered) => Execution::Buffered(Wave::Initial),
            _ => Execution::Immediate(Wave::Initial),
        }
    }

    pub fn execution(&self, world: &World) -> Option<Execution> {
        match (
            Railways::booking(&world.scenario),
            Self::activity(world),
            self.trade.session.execution,
            self.trade.session.trace,
        ) {
            (BookingPlan::Skipped, _, _, _)
            | (_, NetworkActivity::Dormant, BookingExecution::Buffered, Trace::Discard) => None,
            _ => Some(self.initial()),
        }
    }

    fn launch(&self, world: &World, stage: Stage, execution: Execution) -> Result<()> {
        launch_buffered(
            &world.hosted()?,
            FreightLaunch {
                spatial: &world.economy.spatial,
                proposals: self.trade.proposals,
                indexing: match self.trade.consignments {
                    Some(_) => OrderIndexing::Consignments,
                    None => OrderIndexing::Buyers,
                },
                scratch: self.trade.scratch,
                parameters: &self.trade.parameters,
            },
            stage,
            execution,
        );
        Ok(())
    }

    pub fn snapshot(&self, world: &World) -> Result<()> {
        self.execution(world).map_or(Ok(()), |execution| {
            self.launch(world, Stage::Snapshot, execution)
        })
    }

    pub fn book(&self, world: &mut World) -> Result<()> {
        self.execution(world)
            .map_or(Ok(()), |execution| self.book_with(world, execution))
    }

    fn book_with(&self, world: &mut World, execution: Execution) -> Result<()> {
        let fusion = DispatchFusion::of(execution, ClaimStorage::new(&world.economy.config));
        for &stage in ClaimStorage::booking_stages(fusion) {
            self.launch(world, stage, execution)?;
        }
        if let Execution::Buffered(_) = execution {
            self.finish(world)?;
        }
        Ok(())
    }

    pub fn consign(&self, world: &mut World) -> Result<()> {
        self.trade.consignments.map_or(Ok(()), |consignments| {
            consigning::lots(world, consignments).try_for_each(|lot| {
                consigning::list(&world.hosted()?, self.trade, consignments, lot);
                self.consign_lot(world)
            })
        })
    }

    fn consign_lot(&self, world: &mut World) -> Result<()> {
        self.snapshot(world)?;
        self.book(world)?;
        match self.initial() {
            Execution::Immediate(_) => self.finish(world),
            Execution::Buffered(_) => Ok(()),
        }?;
        self.launch(world, Stage::Deliver, self.initial())
    }

    pub fn finish(&self, world: &mut World) -> Result<()> {
        match (
            self.trade.session.trace,
            Self::activity(world),
            self.trade.session.execution,
        ) {
            (Trace::Discard, NetworkActivity::Dormant, _) => {
                self.commit(world, Execution::Immediate(Wave::Initial))
            }
            (Trace::Discard, _, BookingExecution::Buffered) => self.finish_buffered(world),
            _ => self.finish_immediate(world),
        }?;
        self.launch(world, Stage::Accounts, self.initial())
    }

    fn finish_buffered(&self, world: &mut World) -> Result<()> {
        let counted = ClaimStorage::new(&world.economy.config);
        if let ClaimStorage::Unallocated = counted {
            reserve_market_claims(
                &world.device,
                &mut world.economy.config,
                &world.economy.control,
            )?;
        }
        let storage = ClaimStorage::new(&world.economy.config);
        for &execution in storage.executions() {
            self.prepare_retry(world, execution)?;
            let fusion = match execution.wave() {
                Wave::Initial => DispatchFusion::of(execution, counted),
                Wave::Retry => DispatchFusion::of(execution, storage),
            };
            for &stage in storage.stages(fusion) {
                self.launch(world, stage, execution)?;
            }
            self.commit(world, execution)?;
        }
        Ok(())
    }

    fn finish_immediate(&self, world: &mut World) -> Result<()> {
        let mut next_wave = Some(Wave::Initial);
        while let Some(wave) = next_wave {
            let execution = Execution::Immediate(wave);
            self.prepare_retry(world, execution)?;
            let claims = prepare_market_claims(
                &world.device,
                &mut world.economy.config,
                &world.economy.control,
            )?;
            if let ClaimWork::Ready = claims {
                for stage in [Stage::EmitClaims, Stage::SortClaims, Stage::Resolve] {
                    self.launch(world, stage, execution)?;
                }
            }
            self.commit(world, execution)?;
            next_wave = wave.next(claims);
        }
        Ok(())
    }

    fn prepare_retry(&self, world: &World, execution: Execution) -> Result<()> {
        match execution.wave() {
            Wave::Initial => Ok(()),
            Wave::Retry => {
                let fusion =
                    DispatchFusion::of(execution, ClaimStorage::new(&world.economy.config));
                ClaimStorage::retry_stages(fusion)
                    .iter()
                    .try_for_each(|&stage| self.launch(world, stage, execution))
            }
        }
    }

    fn commit(&self, world: &World, execution: Execution) -> Result<()> {
        self.launch(world, Stage::Commit, execution)?;
        self.launch(world, Stage::Release, execution)
    }
}
