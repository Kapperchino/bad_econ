use super::{MarketTurn, Markets, MatchingRound};
use crate::{
    policy::{MATCHING_ROUNDS, RETAINED_LABOR_ROUND},
    routing::Modes,
    settlement::{
        evidence::Decisions,
        labor::{self, Recruitment},
        payroll,
    },
    subsystem::Trace,
    transport::{TradeBooking, TransportRuntime},
};
use anyhow::Result;
use bad_econ_compute::{
    gpu::control::ControlWords,
    storage::flags::{ControlLayout, FaultFlags},
};
use bad_econ_core::stream::StreamStore;
use bad_econ_domain::{Market, Phase, PhaseEvidence};

const LABOR_ROUNDS: [usize; 4] = [RETAINED_LABOR_ROUND, 0, 1, MATCHING_ROUNDS - 1];

pub struct MarketClearing<'a> {
    markets: Markets<'a>,
}

impl<'a> MarketClearing<'a> {
    pub(crate) fn new(markets: Markets<'a>) -> Self {
        Self { markets }
    }

    pub(crate) fn market_result(&mut self, evidence: &mut PhaseEvidence) -> Result<()> {
        let world = &self.markets.world;
        let counters = ControlWords::record(&world.device, &world.economy.control)?.layout()?;
        self.record_market_result(counters, evidence)
    }

    pub(super) fn record_market_result(
        &mut self,
        counters: ControlLayout,
        evidence: &mut PhaseEvidence,
    ) -> Result<()> {
        FaultFlags::gather(&counters.faults)?.into_result()?;
        evidence.frontier_depth = evidence.frontier_depth.max(counters.progress as usize);
        evidence.events += counters.completed as usize;
        Ok(())
    }

    pub(crate) fn hire(&mut self, trace: Trace, evidence: &mut PhaseEvidence) -> Result<()> {
        LABOR_ROUNDS
            .into_iter()
            .try_fold(Decisions::new(), |standing, round| {
                let decisions = self.hiring_round(MatchingRound::new(round), trace)?;
                let standing = standing.into_iter().chain(decisions).collect::<Decisions>();
                evidence.decisions.extend(standing.values());
                anyhow::Ok(standing)
            })?;
        Ok(())
    }

    fn hiring_round(&self, round: MatchingRound, trace: Trace) -> Result<Decisions> {
        let recruitment = match round.index() {
            RETAINED_LABOR_ROUND => Recruitment::Retained,
            _ => Recruitment::Open,
        };
        let turn = MarketTurn::standard(Market::Labor, Phase::Commitment, round);
        labor::hire(
            &self.markets.world.hosted()?,
            recruitment,
            self.markets.context().turn_parameters(turn)?,
            trace,
        )
    }

    pub(crate) fn pay_wages(&mut self, trace: Trace, evidence: &mut PhaseEvidence) -> Result<()> {
        let turn = MarketTurn::standard(Market::Payroll, Phase::WorkPayment, MatchingRound::LAST);
        let parameters = self.markets.context().turn_parameters(turn)?;
        let decisions = payroll::pay_wages(
            &self.markets.world.hosted()?,
            parameters.settlement_rotation,
            trace,
        )?;
        evidence.decisions.extend(decisions.into_values());
        Ok(())
    }

    pub(super) fn consign_trades(
        &mut self,
        turn: MarketTurn,
        consignments: &StreamStore,
    ) -> Result<()> {
        let rotation = self
            .markets
            .context()
            .turn_parameters(turn)?
            .settlement_rotation;
        Modes::consign(
            self.markets.world,
            &TradeBooking {
                rotation,
                consignments,
            },
        )
    }
}
