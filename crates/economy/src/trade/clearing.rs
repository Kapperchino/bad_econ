use super::Markets;
use super::{MarketRound, MarketTurn};
use crate::{
    flags::EventStatus, routing::Modes, scratch::ScratchRegion, subsystem::Trace,
    transport::TransportRuntime,
};
use anyhow::Result;
use bad_econ_compute::{
    gpu::control::ControlWords,
    storage::flags::{ControlLayout, FaultFlags},
};
use bad_econ_core::stream::StreamStore;
use bad_econ_domain::PhaseEvidence;

pub struct MarketClearing<'a> {
    markets: Markets<'a>,
}

impl<'a> MarketClearing<'a> {
    pub(crate) fn new(markets: Markets<'a>) -> Self {
        Self { markets }
    }

    pub(crate) fn market_result(&mut self, evidence: &mut PhaseEvidence) -> Result<()> {
        let counters = self.read_market_control()?;
        self.record_market_result(counters, evidence)
    }

    pub(super) fn record_market_result(
        &mut self,
        counters: ControlLayout,
        evidence: &mut PhaseEvidence,
    ) -> Result<()> {
        self.markets
            .world
            .faults()
            .result(FaultFlags::gather(&counters.faults)?)?;
        evidence.frontier_depth = evidence.frontier_depth.max(counters.progress as usize);
        evidence.events += counters.completed as usize;
        Ok(())
    }

    pub(crate) fn clear_employment(
        &mut self,
        turn: MarketTurn,
        evidence: &mut PhaseEvidence,
    ) -> Result<()> {
        let round = MarketRound::open(self.markets.shared(), turn)?;
        round.preparation().propose_orders(self.markets.shared())?;
        self.settle(round, evidence)
    }

    pub(super) fn consign_trades(
        &mut self,
        turn: MarketTurn,
        manifest: &StreamStore,
    ) -> Result<()> {
        let round = MarketRound::open(self.markets.shared(), turn)?;
        Modes::consign(
            self.markets.world,
            &round.trade(self.markets.runtime, manifest),
        )
    }

    fn settle(&mut self, round: MarketRound, evidence: &mut PhaseEvidence) -> Result<()> {
        round.settlement().settle_orders(self.markets.shared());
        if let Trace::Record = round.trace {
            self.markets.world.faults().check()?;
            self.record_market_decisions(round.count, evidence)?;
        }
        Ok(())
    }

    fn read_market_control(&mut self) -> Result<ControlLayout> {
        ControlWords::record(
            &self.markets.world.device,
            &self.markets.world.economy.control,
        )?
        .layout()
    }

    fn record_market_decisions(
        &mut self,
        count: usize,
        evidence: &mut PhaseEvidence,
    ) -> Result<()> {
        let statuses = self.markets.world.device.read_range(
            &self.markets.runtime.market.work.scratch,
            ScratchRegion::Statuses.start(count),
            count,
        )?;
        evidence.decisions.extend(
            statuses
                .into_iter()
                .map(|code| EventStatus::try_from(code)?.decision())
                .collect::<Result<Vec<_>>>()?
                .into_iter()
                .flatten(),
        );
        Ok(())
    }
}
