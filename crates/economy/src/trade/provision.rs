use super::Markets;
use super::joint::{self, JointProvision};
use super::{MarketReplay, MarketTurn, MatchingRound, Provisioning};
use crate::trade::FoodIncome;
use crate::{
    EconomyStage,
    faults::StapleCapacityDemand,
    market::{assignment::Assignment, exchange, feedback::StapleRequests},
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

enum Course {
    GrainCollection,
    Alone(ProvisionMarket),
    Together(JointProvision),
}

impl Course {
    fn serves(&self, heating: u32) -> bool {
        match self {
            Self::Alone(ProvisionMarket {
                market: Market::Consumer(Good::Coal | Good::Wood),
                provisioning,
            }) => match provisioning {
                Provisioning::Minimum => heating > 2,
                _ => heating > 0,
            },
            _ => true,
        }
    }

    fn clear(
        self,
        markets: &mut Markets<'_>,
        trace: Trace,
        evidence: &mut PhaseEvidence,
    ) -> Result<()> {
        match self {
            Self::GrainCollection => joint::collect_grain(markets.shared(), trace),
            Self::Alone(market) => market.clear(markets, trace, evidence),
            Self::Together(joint) => joint.clear(markets, trace),
        }
    }
}

impl ProvisionMarket {
    pub(crate) fn provision(
        markets: &mut Markets<'_>,
        trace: Trace,
        evidence: &mut PhaseEvidence,
    ) -> Result<()> {
        exchange::open_desks(&markets.world.hosted()?);
        Modes::run(markets.world, TransportStage::Quotes)?;
        let session = TradeSession {
            execution: markets.runtime.modes.booking_execution,
            trace,
        };
        markets.runtime.modes.network_activity = Modes::open_trade(markets.world, session)?;
        let heating = markets.world.economy.config.heating_per_person;
        let result = Self::sequence(&markets.world.scenario)
            .into_iter()
            .filter(|course| course.serves(heating))
            .try_for_each(|course| course.clear(markets, trace, evidence));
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

    fn sequence(scenario: &Scenario) -> Vec<Course> {
        let markets = scenario.goods_markets();
        let visits: &[Provisioning] = match scenario.config().food.map(|food| food.income) {
            Some(FoodIncome::PurchasingPower) => &[Provisioning::Minimum, Provisioning::Choice],
            _ => &[Provisioning::Standard],
        };
        let building = markets
            .iter()
            .copied()
            .filter(|market| matches!(market, Market::Input(Good::Construction)))
            .map(|market| Self {
                market,
                provisioning: Provisioning::Standard,
            });
        let necessities = visits.iter().flat_map(|&provisioning| {
            [
                Market::Household,
                Market::Consumer(Good::Coal),
                Market::Consumer(Good::Wood),
            ]
            .map(|market| Self {
                market,
                provisioning,
            })
        });
        [
            Course::GrainCollection,
            Course::Together(JointProvision::pantry(&markets)),
            Course::Together(JointProvision::inputs(&markets)),
        ]
        .into_iter()
        .chain(building.chain(necessities).map(Course::Alone))
        .chain([Course::Together(JointProvision::consumers(&markets))])
        .collect()
    }

    pub fn clear(
        self,
        markets: &mut Markets<'_>,
        trace: Trace,
        evidence: &mut PhaseEvidence,
    ) -> Result<()> {
        let market = self.market;
        let observes = markets.feedback().staple_requests(market);
        if let (StapleRequests::Observed, Provisioning::Standard | Provisioning::Minimum) =
            (observes, self.provisioning)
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
        if let (StapleRequests::Observed, Provisioning::Standard | Provisioning::Choice) =
            (observes, self.provisioning)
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
