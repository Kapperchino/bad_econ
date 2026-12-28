use super::{MarketTurn, MatchingRound};
use crate::{
    market::hiring::Jobseekers,
    parameters::EconomyParameters,
    policy::{MATCHING_ROUNDS, RETAINED_LABOR_ROUND},
    routing::railway,
    runtime::EconomyRuntime,
    settlement::{
        evidence::Decisions,
        labor::{self, Recruitment},
        payroll,
    },
    subsystem::Trace,
    world::World,
};
use anyhow::{Context, Result};
use bad_econ_compute::{
    gpu::ledger::Scope,
    storage::flags::{COMPLETED_WORD, PROGRESS_WORD},
};
use bad_econ_core::stream::StreamStore;
use bad_econ_domain::{
    Good, Market, Phase, PhaseEvidence,
    arithmetic::{DrawKey, DrawPurpose, DrawSubject},
};

const LABOR_ROUNDS: [usize; 4] = [RETAINED_LABOR_ROUND, 0, 1, MATCHING_ROUNDS - 1];

pub struct Markets<'a> {
    pub world: &'a mut World,
    pub runtime: &'a mut EconomyRuntime,
}

impl<'a> Markets<'a> {
    pub fn new(world: &'a mut World, runtime: &'a mut EconomyRuntime) -> Self {
        Self { world, runtime }
    }

    pub(super) fn parameters(&self, turn: MarketTurn) -> Result<EconomyParameters> {
        let day = self.world.moment.day;
        let _ = day
            .checked_add(self.world.scenario.ring() as u32 + 1)
            .context("delivery date capacity exhausted")?;
        let rotation = DrawKey {
            seed: self.world.scenario.config().seed,
            day: self.world.clock.day,
            phase: turn.phase as u32,
            subject: DrawSubject::Market,
            purpose: DrawPurpose::SettlementRotation,
            index: u64::from(turn.market.code()) * MATCHING_ROUNDS as u64
                + turn.round.index() as u64,
        }
        .draw();
        let config = self.world.scenario.config();
        let participants = u64::from(config.population_size()) + u64::from(config.firms);
        Ok(EconomyParameters {
            market_lot: (rotation % participants.max(1)) as u32,
            day,
            matching_round: turn.round.parameter(turn.provisioning),
            settlement_rotation: (rotation % self.world.metadata.actors.len().max(1) as u64) as u32,
            good: match turn.market {
                Market::Input(good) | Market::Consumer(good) => good as u32,
                Market::Household => Good::Bread as u32,
                _ => 0,
            },
            ..EconomyParameters::new(turn.market.into())
        })
    }

    #[cfg(any(test, feature = "testing"))]
    pub fn first_round_parameters(
        &self,
        phase: Phase,
        market: Market,
    ) -> Result<EconomyParameters> {
        self.parameters(MarketTurn::standard(market, phase, MatchingRound::FIRST))
    }

    pub(crate) fn market_result(&self, evidence: &mut PhaseEvidence) -> Result<()> {
        let control = self.world.device.read(&self.world.faults)?;
        self.world.check_words(&control)?;
        evidence.frontier_depth = evidence.frontier_depth.max(control[PROGRESS_WORD] as usize);
        evidence.events += control[COMPLETED_WORD] as usize;
        Ok(())
    }

    pub(crate) fn hire(&self, trace: Trace, evidence: &mut PhaseEvidence) -> Result<()> {
        let rounds = || {
            let seekers = Jobseekers::gather(self.world);
            LABOR_ROUNDS
                .into_iter()
                .try_fold(Decisions::new(), |mut standing, round| {
                    standing.extend(self.hiring_round(round, &seekers, trace)?);
                    evidence.decisions.extend(standing.values());
                    anyhow::Ok(standing)
                })
        };
        let device = &self.world.device;
        device.within(Scope::Market, || "labor".to_string(), rounds)?;
        Ok(())
    }

    fn hiring_round(&self, round: usize, seekers: &Jobseekers, trace: Trace) -> Result<Decisions> {
        let recruitment = match round {
            RETAINED_LABOR_ROUND => Recruitment::Retained,
            _ => Recruitment::Open(seekers),
        };
        let turn = MarketTurn::standard(Market::Labor, Phase::Commitment, MatchingRound(round));
        let parameters = self.parameters(turn)?;
        self.world.device.within(
            Scope::Round,
            || match recruitment {
                Recruitment::Retained => "hiring round for standing jobs".to_string(),
                Recruitment::Open(_) => format!("hiring round {round}"),
            },
            || labor::hire(self.world, recruitment, parameters, trace),
        )
    }

    pub(crate) fn pay_wages(&self, trace: Trace, evidence: &mut PhaseEvidence) -> Result<()> {
        let turn = MarketTurn::standard(Market::Payroll, Phase::WorkPayment, MatchingRound::LAST);
        let rotation = self.parameters(turn)?.settlement_rotation;
        let decisions = self.world.device.within(
            Scope::Market,
            || "payroll".to_string(),
            || payroll::pay_wages(self.world, rotation, trace),
        )?;
        evidence.decisions.extend(decisions.into_values());
        Ok(())
    }

    pub(super) fn consign_trades(
        &mut self,
        turn: MarketTurn,
        consignments: &StreamStore,
    ) -> Result<()> {
        let rotation = self.parameters(turn)?.settlement_rotation;
        railway::consign(self.world, consignments, rotation)
    }
}
