use super::feedback::FeedbackTiming;
use super::submission::MarketBuyers;
use super::{BidRequest, MarketRound, MarketTurn, MatchingState};
use crate::{flags::EventStatus, scratch::ScratchRegion, subsystem::Trace, world::World};
use anyhow::Result;
use bad_econ_compute::{
    gpu::control::ControlWords,
    storage::flags::{ControlLayout, FaultFlags},
};
use bad_econ_domain::{Market, PhaseEvidence};

pub struct MarketClearing<'a> {
    world: &'a mut World,
}

impl<'a> MarketClearing<'a> {
    pub(crate) fn new(world: &'a mut World) -> Self {
        Self { world }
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
        self.world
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
        self.world
            .markets()
            .collect_producer_bids(turn.market, BidRequest::Open(turn))?;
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
        let mut round = MarketRound::open(self.world, turn)?;
        let submission = round.submission().submit(self.world, buyers)?;
        round.parameters.sort_source = submission.sort_source;
        let matching = round.complete_matching(self.world, submission.activity)?;
        round.finish_commercial(self.world);
        let feedback = match (turn.market, &matching) {
            (Market::Household, MatchingState::Exhausted) => FeedbackTiming::Terminal,
            (Market::Household, _) => FeedbackTiming::During,
            _ => FeedbackTiming::Terminal,
        };
        round.record_feedback(self.world, feedback)?;
        if let Trace::Record = turn.trace {
            self.world.faults().check()?;
            self.record_market_decisions(round.count, evidence)?;
        }
        Ok(matching)
    }

    pub fn continue_input(&mut self, turn: MarketTurn, capacity: usize) -> Result<MatchingState> {
        let mut round = MarketRound::reopen_input(self.world, turn)?;
        round.parameters.sort_source = round
            .submission()
            .submit_input_continuation(self.world, capacity)?;
        round.finish_commercial(self.world);
        round.record_feedback(self.world, FeedbackTiming::Terminal)?;
        Ok(MatchingState::DeviceInput { capacity })
    }

    fn read_market_control(&mut self) -> Result<ControlLayout> {
        ControlWords::record(&self.world.device, &self.world.economy.control)?.layout()
    }

    fn record_market_decisions(
        &mut self,
        count: usize,
        evidence: &mut PhaseEvidence,
    ) -> Result<()> {
        let statuses = self.world.device.read_range(
            &self.world.market.work.scratch,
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
