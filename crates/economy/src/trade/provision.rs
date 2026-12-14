use super::Markets;
use super::{MarketReplay, MarketTurn, MatchingRound, Provisioning};
use crate::trade::ConsumerReserves;
use crate::trade::FoodIncome;
use crate::{
    EconomyStage,
    faults::StapleCapacityDemand,
    market::{assignment::Assignment, feedback::StapleRequests, search::exchange},
    routing::Modes,
    subsystem::Trace,
    transport::{TradeSession, TransportRuntime, TransportStage},
};
use anyhow::Result;
use bad_econ_compute::{
    gpu::control::ControlWords,
    storage::flags::{CONTROL_WORDS, FAULT_KINDS, FAULT_WORD, FaultFlags},
};
use bad_econ_domain::Scenario;
use bad_econ_domain::{Good, Market, Phase, PhaseEvidence};

pub struct ProvisionMarket {
    pub market: Market,
    pub provisioning: Provisioning,
}

impl ProvisionMarket {
    pub(crate) fn provision(
        markets: &mut Markets<'_>,
        trace: Trace,
        evidence: &mut PhaseEvidence,
    ) -> Result<()> {
        exchange::begin_day(&markets.world.hosted()?);
        Modes::run(markets.world, TransportStage::Quotes)?;
        crate::market::search::wholesale::publish(&markets.world.hosted()?);
        let session = TradeSession {
            execution: markets.runtime.modes.booking_execution,
            trace,
        };
        markets.runtime.modes.network_activity = Modes::open_trade(markets.world, session)?;
        let heating = markets.world.economy.config.heating_per_person;
        let result = Self::sequence(&markets.world.scenario)
            .into_iter()
            .filter(|request| match (request.market, request.provisioning) {
                (Market::Consumer(Good::Coal | Good::Wood), Provisioning::Minimum) => heating > 2,
                (Market::Consumer(Good::Coal | Good::Wood), _) => heating > 0,
                _ => true,
            })
            .try_for_each(|request| request.clear(markets, trace, evidence));
        let closed = Modes::close_trade(markets.world, session);
        result.and(closed)?;
        let parameters =
            markets
                .context()
                .phase_parameters(Phase::ProvisionPurchase, Market::Household, 0)?;
        markets.feedback().feedback_operation(
            EconomyStage::ApplyFeedback,
            markets.world.metadata.actors.len(),
            &parameters,
        );
        Modes::haul(markets.world)?;
        let [feedback, hauled] = markets.world.device.read_ranges([
            bad_econ_compute::gpu::device::WordRange::prefix(
                &markets.runtime.market.work.feedback,
                FAULT_WORD + FAULT_KINDS,
            ),
            bad_econ_compute::gpu::device::WordRange::prefix(
                &markets.world.economy.control,
                CONTROL_WORDS,
            ),
        ])?;
        markets
            .clearing()
            .record_market_result(ControlWords::from(hauled).layout()?, evidence)?;
        let mut faults = FaultFlags::read(&feedback)?;
        let capacity = faults.contains(FaultFlags::STAPLE_OBSERVATION_CAPACITY);
        faults.remove(FaultFlags::STAPLE_OBSERVATION_CAPACITY);
        faults.into_result()?;
        (!capacity).then_some(()).ok_or(StapleCapacityDemand)?;
        markets.runtime.modes.market_replay = MarketReplay::Reusable;
        Ok(())
    }

    fn sequence(scenario: &Scenario) -> Vec<Self> {
        let markets = scenario.goods_markets();
        let standard = |market| Self {
            market,
            provisioning: Provisioning::Standard,
        };
        match scenario.config().food.map(|food| food.income) {
            Some(FoodIncome::PurchasingPower) => {
                let inputs = markets
                    .iter()
                    .copied()
                    .filter(|market| matches!(market, Market::Input(_)))
                    .map(standard);
                let necessities = [Provisioning::Minimum, Provisioning::Choice]
                    .into_iter()
                    .flat_map(|provisioning| {
                        [
                            Market::Household,
                            Market::Consumer(Good::Coal),
                            Market::Consumer(Good::Wood),
                        ]
                        .into_iter()
                        .map(move |market| Self {
                            market,
                            provisioning,
                        })
                    });
                let consumers = markets.iter().copied()
                    .filter(|market| matches!(market, Market::Consumer(good) if !matches!(good, Good::Coal | Good::Wood)))
                    .enumerate()
                    .map(|(index, market)| Self {
                        market,
                        provisioning: Provisioning::Nonfuel {
                            reserves: match index {
                                0 => ConsumerReserves::Capture,
                                _ => ConsumerReserves::Cached,
                            },
                        },
                    });
                inputs.chain(necessities).chain(consumers).collect()
            }
            _ => markets.into_iter().map(standard).collect(),
        }
    }

    pub fn clear(
        self,
        markets: &mut Markets<'_>,
        trace: Trace,
        evidence: &mut PhaseEvidence,
    ) -> Result<()> {
        let market = self.market;
        let observes = markets.feedback().staple_requests(market);
        if let (
            StapleRequests::Observed,
            Provisioning::Standard | Provisioning::Minimum | Provisioning::Nonfuel { .. },
        ) = (observes, self.provisioning)
        {
            markets.feedback().clear_staple_observations();
        }
        let last = match market {
            Market::Input(Good::Grain) => {
                self.restock_dealers(markets, trace, MatchingRound::FIRST)?;
                self.clear_by_ladder(markets, trace, evidence)?
            }
            Market::Input(_) => {
                let last = self.clear_by_ladder(markets, trace, evidence)?;
                self.restock_dealers(markets, trace, last)?;
                last
            }
            _ => self.clear_by_ladder(markets, trace, evidence)?,
        };
        if let (
            StapleRequests::Observed,
            Provisioning::Standard | Provisioning::Choice | Provisioning::Nonfuel { .. },
        ) = (observes, self.provisioning)
        {
            markets.feedback().publish_staple_observations()?;
        }
        markets
            .feedback()
            .retail_feedback(market, last, self.provisioning)?;
        if let (Market::Household, Some(_), Provisioning::Standard | Provisioning::Choice) = (
            market,
            markets.world.scenario.config().rent,
            self.provisioning,
        ) {
            markets
                .world
                .hosted()?
                .run(crate::phases::actors::collect_household_rent);
        }
        Ok(())
    }

    fn restock_dealers(
        &self,
        markets: &Markets<'_>,
        trace: Trace,
        round: MatchingRound,
    ) -> Result<()> {
        markets
            .context()
            .collect_producer_bids(MarketTurn::provision(
                self.market,
                trace,
                round,
                self.provisioning,
            ))
    }

    fn clear_by_ladder(
        &self,
        markets: &mut Markets<'_>,
        trace: Trace,
        evidence: &mut PhaseEvidence,
    ) -> Result<MatchingRound> {
        let market = self.market;
        let turn = |round| MarketTurn::provision(market, trace, round, self.provisioning);
        let assigned = self.provisioning.passes(market).iter().try_fold(
            None,
            |_, &pass| -> Result<Option<Vec<Assignment>>> {
                let assignments = markets.clearing().assign(turn(pass))?;
                assignments.iter().try_for_each(|assignment| {
                    markets.clearing().settle_trades(
                        turn(MatchingRound::LAST),
                        evidence,
                        assignment,
                    )
                })?;
                Ok(Some(assignments))
            },
        )?;
        match (self.provisioning, &assigned) {
            (Provisioning::Minimum, _) | (_, None) => (),
            (_, Some(assignments)) => markets.clearing().settle_shortfalls(
                turn(MatchingRound::LAST),
                evidence,
                assignments,
            )?,
        }
        Ok(MatchingRound::LAST)
    }
}
