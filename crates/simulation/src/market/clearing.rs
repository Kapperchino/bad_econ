use super::feedback::FeedbackTiming;
use super::submission::MarketBuyers;
use super::{BidRequest, MarketRound, MarketTurn, MatchingState};
use crate::{
    Simulation, Trace,
    economy::{flags::EventStatus, scratch::ScratchRegion},
};
use anyhow::Result;
use bad_econ_compute::{
    gpu::control::ControlWords,
    storage::flags::{ControlLayout, FaultFlags},
};
use bad_econ_domain::{Market, PhaseEvidence};

pub(crate) struct MarketClearing<'a> {
    simulation: &'a mut Simulation,
}

impl<'a> MarketClearing<'a> {
    pub(crate) fn new(simulation: &'a mut Simulation) -> Self {
        Self { simulation }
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
        self.simulation
            .faults()
            .result(FaultFlags::gather(&counters.faults)?)?;
        evidence.frontier_depth = evidence.frontier_depth.max(counters.progress as usize);
        evidence.events += counters.completed as usize;
        Ok(())
    }

    pub(crate) fn run_market(
        &mut self,
        turn: MarketTurn,
        evidence: &mut PhaseEvidence,
    ) -> Result<MatchingState> {
        self.simulation
            .markets()
            .collect_producer_bids(turn.market, BidRequest::Open(turn))?;
        self.device_market(turn, evidence)
    }

    pub(crate) fn device_market(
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
        let mut round = MarketRound::open(self.simulation, turn)?;
        let submission = round.submission().submit(self.simulation, buyers)?;
        round.parameters.sort_source = submission.sort_source;
        let matching = round.complete_matching(self.simulation, submission.activity)?;
        round.finish_commercial(self.simulation);
        let feedback = match (turn.market, &matching) {
            (Market::Household, MatchingState::Exhausted) => FeedbackTiming::Terminal,
            (Market::Household, _) => FeedbackTiming::During,
            _ => FeedbackTiming::Terminal,
        };
        round.record_feedback(self.simulation, feedback)?;
        if let Trace::Record = turn.trace {
            self.simulation.faults().check()?;
            self.record_market_decisions(round.count, evidence)?;
        }
        Ok(matching)
    }

    pub(super) fn continue_input(
        &mut self,
        turn: MarketTurn,
        capacity: usize,
    ) -> Result<MatchingState> {
        let mut round = MarketRound::reopen_input(self.simulation, turn)?;
        round.parameters.sort_source = round
            .submission()
            .submit_input_continuation(self.simulation, capacity)?;
        round.finish_commercial(self.simulation);
        round.record_feedback(self.simulation, FeedbackTiming::Terminal)?;
        Ok(MatchingState::DeviceInput { capacity })
    }

    fn read_market_control(&mut self) -> Result<ControlLayout> {
        ControlWords::record(&self.simulation.device, &self.simulation.economy.control)?.layout()
    }

    fn record_market_decisions(
        &mut self,
        count: usize,
        evidence: &mut PhaseEvidence,
    ) -> Result<()> {
        let statuses = self.simulation.device.read_range(
            &self.simulation.market.work.scratch,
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
