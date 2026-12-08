use super::Markets;
use super::submission::MarketBuyers;
use super::{
    CheckoutQueue, FreightActivity, FreightExecution, MarketReplay, MarketRound, MarketTurn,
    MatchingRound, MatchingState, Provisioning,
};
use crate::trade::ConsumerReserves;
use crate::trade::FoodIncome;
use crate::{
    EconomyStage,
    configuration::CHECKOUT_BATCH_ROUNDS,
    faults::StapleCapacityDemand,
    flags,
    market::{
        feedback::StapleRequests,
        search::exchange::{self, SellerRecovery},
    },
    subsystem::Trace,
    transport::railway::{self, RailStage, freight},
};
use anyhow::Result;
use bad_econ_compute::{
    gpu::{control::ControlWords, tensor::word_slice},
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
        exchange::begin_day(&*markets.world);
        crate::transport::railway::refresh_quotes(markets.world);
        crate::market::search::wholesale::publish(markets.world.gpu());
        markets.runtime.modes.freight_activity = FreightActivity::measure(markets.shared())?;
        if let (FreightActivity::Active, FreightExecution::Buffered, Trace::Discard) = (
            markets.runtime.modes.freight_activity,
            markets.runtime.modes.freight_execution,
            trace,
        ) {
            freight::reserve_active_market(
                &markets.world.device,
                &mut markets.world.economy.config,
            )?;
        }
        let heating = markets.world.economy.config.heating_per_person;
        let availability = match markets.runtime.modes.freight_activity {
            FreightActivity::Dormant => railway::RouteAvailability::Dormant,
            _ => railway::RouteAvailability::Available,
        };
        let routing = markets
            .world
            .economy
            .config
            .transport
            .rail
            .replace_route_availability(availability);
        let result = Self::sequence(&markets.world.scenario)
            .into_iter()
            .filter(|request| match (request.market, request.provisioning) {
                (Market::Consumer(Good::Coal | Good::Wood), Provisioning::Minimum) => heating > 2,
                (Market::Consumer(Good::Coal | Good::Wood), _) => heating > 0,
                _ => true,
            })
            .try_for_each(|request| request.clear(markets, trace, evidence));
        if let (FreightExecution::Buffered, Trace::Discard) =
            (markets.runtime.modes.freight_execution, trace)
        {
            crate::transport::railway::run(markets.world, RailStage::DormantDemand);
        }
        markets
            .world
            .economy
            .config
            .transport
            .rail
            .replace_route_availability(routing);
        result?;
        let parameters =
            markets
                .context()
                .phase_parameters(Phase::ProvisionPurchase, Market::Household, 0)?;
        markets.feedback().feedback_operation(
            EconomyStage::ApplyFeedback,
            markets.world.metadata.actors.len(),
            &parameters,
        );
        crate::transport::cartage::dispatch(
            markets.world.gpu(),
            &markets.world.economy.control,
            markets.world.clock.kernel_day()?,
            markets.world.scenario.config().seed,
            &markets.runtime.market.searches.requests,
            &markets.runtime.market.work.proposals,
        );
        let [feedback, cartage] = markets.world.device.read_ranges([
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
            .record_market_result(ControlWords::from(cartage).layout()?, evidence)?;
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
            Market::Household => self.clear_bread_orders(markets, trace, evidence)?,
            _ => self.clear_rounds(markets, trace, evidence)?,
        };
        if let (
            StapleRequests::Observed,
            Provisioning::Standard | Provisioning::Choice | Provisioning::Nonfuel { .. },
        ) = (observes, self.provisioning)
        {
            markets.feedback().publish_staple_observations();
        }
        markets
            .feedback()
            .retail_feedback(market, last, self.provisioning)?;
        if let (Market::Household, Some(_), Provisioning::Standard | Provisioning::Choice) = (
            market,
            markets.world.scenario.config().rent,
            self.provisioning,
        ) {
            let parameters = markets.context().parameters(
                Phase::ProvisionPurchase,
                market,
                markets.world.metadata.actors.len(),
                MatchingRound::LAST,
                self.provisioning,
            )?;
            markets.context().run_stage(
                EconomyStage::HouseholdRent,
                markets.world.metadata.actors.len(),
                &parameters,
                &markets.runtime.market.work.proposals,
            );
        }
        Ok(())
    }

    fn clear_rounds(
        &self,
        markets: &mut Markets<'_>,
        trace: Trace,
        evidence: &mut PhaseEvidence,
    ) -> Result<MatchingRound> {
        let market = self.market;
        let rounds = self
            .provisioning
            .rounds(markets.context().matching_rounds(market));
        let turn = |round| MarketTurn::provision(market, trace, round, self.provisioning);
        let (_, last) = (0..rounds).map(MatchingRound::new).try_fold(
            (MatchingState::Searching, MatchingRound::FIRST),
            |(state, last), round| match (
                state,
                self.provisioning,
                market,
                round.next().index() == rounds,
            ) {
                (MatchingState::Searching, _, _, _)
                | (
                    MatchingState::Exhausted,
                    Provisioning::Standard,
                    Market::Consumer(Good::Coal | Good::Wood),
                    true,
                ) => Ok((markets.clearing().run_market(turn(round), evidence)?, round)),
                (MatchingState::DeviceInput { capacity }, _, _, _) => Ok((
                    markets.clearing().continue_input(turn(round), capacity)?,
                    round,
                )),
                _ => Ok::<_, anyhow::Error>((MatchingState::Exhausted, last)),
            },
        )?;
        let recovery = match self.provisioning {
            Provisioning::Standard => SellerRecovery::for_market(
                markets.world.economy.config.commercial_networks,
                market,
                rounds,
            )
            .prepare(&*markets.world, &markets.runtime.market)?,
            _ => 0,
        };
        match recovery {
            0 => Ok(last),
            buyers => {
                let round = MatchingRound::new(rounds);
                markets.clearing().clear_device_market(
                    turn(round),
                    evidence,
                    MarketBuyers::SellerRetries(buyers),
                )?;
                Ok(round)
            }
        }
    }

    fn clear_bread_orders(
        &self,
        markets: &mut Markets<'_>,
        trace: Trace,
        evidence: &mut PhaseEvidence,
    ) -> Result<MatchingRound> {
        let mut round = MatchingRound::FIRST;
        let mut matching = MatchingState::Searching;
        while !matches!(matching, MatchingState::Exhausted) {
            let turn = MarketTurn::provision(Market::Household, trace, round, self.provisioning);
            (matching, round) = match matching {
                MatchingState::BreadOrders { capacity, queue } => (
                    Self::continue_checkout(markets, turn, capacity, queue)?,
                    round.after(CHECKOUT_BATCH_ROUNDS),
                ),
                _ => (
                    markets.clearing().device_market(turn, evidence)?,
                    round.next(),
                ),
            };
        }
        Ok(round)
    }

    fn continue_checkout(
        markets: &mut Markets<'_>,
        turn: MarketTurn,
        capacity: usize,
        queue: CheckoutQueue,
    ) -> Result<MatchingState> {
        use crate::{
            configuration::CHECKOUT_CLOCK_START, market::CheckoutClock, parameters::MarketClock,
        };
        let mut round = MarketRound::new(
            markets.shared(),
            MarketTurn {
                trace: Trace::Discard,
                ..turn
            },
        )?;
        round.parameters.sort_count = capacity as u32;
        round.parameters.clock = MarketClock::Device;
        let mut clock = CheckoutClock {
            cursor: 0,
            rotations: Default::default(),
        };
        for (offset, rotation) in clock.rotations.iter_mut().enumerate() {
            *rotation = markets
                .context()
                .parameters(
                    Phase::ProvisionPurchase,
                    Market::Household,
                    round.count,
                    turn.round.after(offset),
                    turn.provisioning,
                )?
                .settlement_rotation;
        }
        let table = word_slice(
            &markets.world.economy.config.market_table,
            CHECKOUT_CLOCK_START,
            CheckoutClock::WORDS,
        );
        markets
            .world
            .device
            .write(&table, bytemuck::cast_slice(&[clock]));
        round
            .submission()
            .submit_checkout_continuation(markets, queue)?;
        Ok(
            match ControlWords::single(
                &markets.world.device,
                &markets.world.economy.control,
                flags::BREAD_FILLED_WORD,
            )? {
                0 => MatchingState::Exhausted,
                _ => MatchingState::BreadOrders { capacity, queue },
            },
        )
    }
}
