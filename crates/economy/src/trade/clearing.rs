use super::Markets;
use super::{MarketRound, MarketTurn};
use crate::{
    flags::EventStatus,
    market::{
        assignment::{Assignment, Buyers},
        feedback::{FeedbackSource, StapleRequests},
    },
    scratch::ScratchRegion,
    subsystem::Trace,
};
use anyhow::Result;
use bad_econ_compute::{
    gpu::control::ControlWords,
    storage::flags::{ControlLayout, FaultFlags},
};
use bad_econ_core::operator::TradeBook;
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
        self.settle(round, evidence).map(|_| ())
    }

    pub(super) fn assign(&mut self, turn: MarketTurn) -> Result<Vec<Assignment>> {
        let markets = self.markets.shared();
        let round = MarketRound::open(markets, turn)?;
        round.preparation().prepare_buyers(markets);
        Buyers::of(turn.market)
            .iter()
            .map(|&side| {
                Assignment::new(
                    &round.host(markets),
                    &markets.runtime.market,
                    &round.parameters,
                    round.preparation().sellers(markets),
                    side,
                )
            })
            .collect()
    }

    pub(super) fn settle_trades(
        &mut self,
        turn: MarketTurn,
        evidence: &mut PhaseEvidence,
        assignment: &Assignment,
    ) -> Result<()> {
        let (strangers, settlement) = {
            let markets = self.markets.shared();
            let round = MarketRound::open(markets, turn)?;
            let host = round.host(markets);
            (
                assignment.strangers(&host, &round.parameters),
                assignment.settlement(
                    &host,
                    &round.parameters,
                    turn.market,
                    markets.runtime.modes.network_activity,
                )?,
            )
        };
        if let Some(book) = &settlement.posted {
            self.post_trades(turn, assignment, book)?;
        }
        if let Some(book) = &settlement.waved {
            (0..book.waves(&self.markets.world.device)?)
                .try_for_each(|wave| self.settle_wave(turn, evidence, assignment, book, wave))?;
        }
        strangers.map_or(Ok(()), |strangers| {
            let markets = self.markets.shared();
            let round = MarketRound::open(markets, turn)?;
            assignment.introduce(&round.host(markets), &round.parameters, &strangers)
        })
    }

    fn post_trades(
        &self,
        turn: MarketTurn,
        assignment: &Assignment,
        book: &TradeBook,
    ) -> Result<()> {
        let markets = self.markets.shared();
        let round = MarketRound::open(markets, turn)?;
        assignment.post(&round.host(markets), &round.parameters, book);
        Ok(())
    }

    fn settle_wave(
        &mut self,
        turn: MarketTurn,
        evidence: &mut PhaseEvidence,
        assignment: &Assignment,
        book: &TradeBook,
        wave: usize,
    ) -> Result<()> {
        let markets = self.markets.shared();
        let round = MarketRound::open(markets, turn)?;
        round.preparation().open_exchange(markets);
        assignment.load(
            &round.host(markets),
            &markets.runtime.market,
            &round.parameters,
            book,
            wave,
        );
        let round = self.settle_orders(round, evidence)?;
        match self.markets.feedback().staple_requests(turn.market) {
            StapleRequests::Observed => {
                round.record_feedback(&mut self.markets, FeedbackSource::ObserveStaples)
            }
            StapleRequests::Unobserved => Ok(()),
        }
    }

    pub(super) fn settle_shortfalls(
        &mut self,
        turn: MarketTurn,
        evidence: &mut PhaseEvidence,
        assignments: &[Assignment],
    ) -> Result<()> {
        let markets = self.markets.shared();
        let round = MarketRound::open(markets, turn)?;
        round.preparation().prepare_buyers(markets);
        round.preparation().open_exchange(markets);
        assignments.iter().try_for_each(|assignment| {
            assignment.name_shortfalls(
                &round.host(markets),
                &markets.runtime.market,
                &round.parameters,
            )
        })?;
        self.settle_orders(round, evidence)?
            .record_feedback(&mut self.markets, FeedbackSource::Constructed)
    }

    fn settle_orders(
        &mut self,
        round: MarketRound,
        evidence: &mut PhaseEvidence,
    ) -> Result<MarketRound> {
        round.preparation().submit_orders(self.markets.shared());
        self.settle(round, evidence)
    }

    fn settle(
        &mut self,
        mut round: MarketRound,
        evidence: &mut PhaseEvidence,
    ) -> Result<MarketRound> {
        round.parameters.sort_source = round.settlement().settle_orders(&mut self.markets)?;
        round.finish_booking(&mut self.markets)?;
        round.finish_commercial(self.markets.shared());
        if let Trace::Record = round.trace {
            self.markets.world.faults().check()?;
            self.record_market_decisions(round.count, evidence)?;
        }
        Ok(round)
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
