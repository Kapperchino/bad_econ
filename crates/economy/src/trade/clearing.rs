use super::Markets;
use super::feedback::FeedbackTiming;
use super::submission::MarketBuyers;
use super::{MarketRound, MarketTurn, MatchingState};
use crate::{flags::EventStatus, scratch::ScratchRegion, subsystem::Trace};
use anyhow::Result;
use bad_econ_compute::{
    gpu::control::ControlWords,
    storage::flags::{ControlLayout, FaultFlags},
};
use bad_econ_domain::{Good, Market, PhaseEvidence};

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

    pub fn run_market(
        &mut self,
        turn: MarketTurn,
        evidence: &mut PhaseEvidence,
    ) -> Result<MatchingState> {
        if let Market::Input(Good::Grain) = turn.market {
            self.markets.context().collect_producer_bids(turn)?;
        }
        self.device_market(turn, evidence)
    }

    pub fn device_market(
        &mut self,
        turn: MarketTurn,
        evidence: &mut PhaseEvidence,
    ) -> Result<MatchingState> {
        self.clear_device_market(turn, evidence, MarketBuyers::All)
    }

    pub(super) fn clear_device_market(
        &mut self,
        turn: MarketTurn,
        evidence: &mut PhaseEvidence,
        buyers: MarketBuyers,
    ) -> Result<MatchingState> {
        let mut round = MarketRound::open(self.markets.shared(), turn)?;
        let submission = round.submission().submit(&mut self.markets, buyers)?;
        round.parameters.sort_source = submission.sort_source;
        let matching = round.complete_matching(&mut self.markets, submission.activity)?;
        round.finish_commercial(self.markets.shared());
        let feedback = match (turn.market, &matching) {
            (Market::Household, MatchingState::Exhausted) => FeedbackTiming::Terminal,
            (Market::Household, _) => FeedbackTiming::During,
            _ => FeedbackTiming::Terminal,
        };
        round.record_feedback(&mut self.markets, feedback)?;
        if let Trace::Record = turn.trace {
            self.markets.world.faults().check()?;
            self.record_market_decisions(round.count, evidence)?;
        }
        Ok(matching)
    }

    pub fn continue_input(&mut self, turn: MarketTurn, capacity: usize) -> Result<MatchingState> {
        let mut round = MarketRound::reopen_input(self.markets.shared(), turn)?;
        round.parameters.sort_source = round
            .submission()
            .submit_input_continuation(&mut self.markets, capacity)?;
        round.finish_commercial(self.markets.shared());
        round.record_feedback(&mut self.markets, FeedbackTiming::Terminal)?;
        Ok(MatchingState::DeviceInput { capacity })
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
