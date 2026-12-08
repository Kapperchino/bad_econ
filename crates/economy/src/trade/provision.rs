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
    world::World,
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
        world: &mut World,
        trace: Trace,
        evidence: &mut PhaseEvidence,
    ) -> Result<()> {
        exchange::begin_day(world);
        world.refresh_freight_quotes();
        crate::market::search::wholesale::publish(world.gpu());
        world.modes.freight_activity = FreightActivity::measure(world)?;
        if let (FreightActivity::Active, FreightExecution::Buffered, Trace::Discard) = (
            world.modes.freight_activity,
            world.modes.freight_execution,
            trace,
        ) {
            freight::reserve_active_market(&world.device, &mut world.economy.config)?;
        }
        let heating = world.economy.config.heating_per_person;
        let availability = match world.modes.freight_activity {
            FreightActivity::Dormant => railway::RouteAvailability::Dormant,
            _ => railway::RouteAvailability::Available,
        };
        let routing = world
            .economy
            .config
            .railway
            .replace_route_availability(availability);
        let result = Self::sequence(&world.scenario)
            .into_iter()
            .filter(|request| match (request.market, request.provisioning) {
                (Market::Consumer(Good::Coal | Good::Wood), Provisioning::Minimum) => heating > 2,
                (Market::Consumer(Good::Coal | Good::Wood), _) => heating > 0,
                _ => true,
            })
            .try_for_each(|request| request.clear(world, trace, evidence));
        if let (FreightExecution::Buffered, Trace::Discard) = (world.modes.freight_execution, trace)
        {
            world.railways(RailStage::DormantDemand);
        }
        world
            .economy
            .config
            .railway
            .replace_route_availability(routing);
        result?;
        let parameters =
            world
                .markets()
                .phase_parameters(Phase::ProvisionPurchase, Market::Household, 0)?;
        world.feedback().feedback_operation(
            EconomyStage::ApplyFeedback,
            world.metadata.actors.len(),
            &parameters,
        );
        crate::transport::cartage::dispatch(
            world.gpu(),
            &world.economy.control,
            world.clock.kernel_day()?,
            world.scenario.config().seed,
            &world.market.searches.requests,
            &world.market.work.proposals,
        );
        let [feedback, cartage] = world.device.read_ranges([
            bad_econ_compute::gpu::device::WordRange::prefix(
                &world.market.work.feedback,
                FAULT_WORD + FAULT_KINDS,
            ),
            bad_econ_compute::gpu::device::WordRange::prefix(&world.economy.control, CONTROL_WORDS),
        ])?;
        world
            .clearing()
            .record_market_result(ControlWords::from(cartage).layout()?, evidence)?;
        let mut faults = FaultFlags::read(&feedback)?;
        let capacity = faults.contains(FaultFlags::STAPLE_OBSERVATION_CAPACITY);
        faults.remove(FaultFlags::STAPLE_OBSERVATION_CAPACITY);
        faults.into_result()?;
        (!capacity).then_some(()).ok_or(StapleCapacityDemand)?;
        world.modes.market_replay = MarketReplay::Reusable;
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
        world: &mut World,
        trace: Trace,
        evidence: &mut PhaseEvidence,
    ) -> Result<()> {
        let market = self.market;
        let observes = world.feedback().staple_requests(market);
        if let (
            StapleRequests::Observed,
            Provisioning::Standard | Provisioning::Minimum | Provisioning::Nonfuel { .. },
        ) = (observes, self.provisioning)
        {
            world.feedback().clear_staple_observations();
        }
        let last = match market {
            Market::Household => self.clear_bread_orders(world, trace, evidence)?,
            _ => self.clear_rounds(world, trace, evidence)?,
        };
        if let (
            StapleRequests::Observed,
            Provisioning::Standard | Provisioning::Choice | Provisioning::Nonfuel { .. },
        ) = (observes, self.provisioning)
        {
            world.feedback().publish_staple_observations();
        }
        world
            .feedback()
            .retail_feedback(market, last, self.provisioning)?;
        if let (Market::Household, Some(_), Provisioning::Standard | Provisioning::Choice) =
            (market, world.scenario.config().rent, self.provisioning)
        {
            let parameters = world.markets().parameters(
                Phase::ProvisionPurchase,
                market,
                world.metadata.actors.len(),
                MatchingRound::LAST,
                self.provisioning,
            )?;
            world.markets().run_stage(
                EconomyStage::HouseholdRent,
                world.metadata.actors.len(),
                &parameters,
                &world.market.work.proposals,
            );
        }
        Ok(())
    }

    fn clear_rounds(
        &self,
        world: &mut World,
        trace: Trace,
        evidence: &mut PhaseEvidence,
    ) -> Result<MatchingRound> {
        let market = self.market;
        let rounds = self
            .provisioning
            .rounds(world.markets().matching_rounds(market));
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
                ) => Ok((world.clearing().run_market(turn(round), evidence)?, round)),
                (MatchingState::DeviceInput { capacity }, _, _, _) => Ok((
                    world.clearing().continue_input(turn(round), capacity)?,
                    round,
                )),
                _ => Ok::<_, anyhow::Error>((MatchingState::Exhausted, last)),
            },
        )?;
        let recovery = match self.provisioning {
            Provisioning::Standard => {
                SellerRecovery::for_market(world.economy.config.commercial_networks, market, rounds)
                    .prepare(world)?
            }
            _ => 0,
        };
        match recovery {
            0 => Ok(last),
            buyers => {
                let round = MatchingRound::new(rounds);
                world.clearing().clear_device_market(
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
        world: &mut World,
        trace: Trace,
        evidence: &mut PhaseEvidence,
    ) -> Result<MatchingRound> {
        let mut round = MatchingRound::FIRST;
        let mut matching = MatchingState::Searching;
        while !matches!(matching, MatchingState::Exhausted) {
            let turn = MarketTurn::provision(Market::Household, trace, round, self.provisioning);
            (matching, round) = match matching {
                MatchingState::BreadOrders { capacity, queue } => (
                    Self::continue_checkout(world, turn, capacity, queue)?,
                    round.after(CHECKOUT_BATCH_ROUNDS),
                ),
                _ => (
                    world.clearing().device_market(turn, evidence)?,
                    round.next(),
                ),
            };
        }
        Ok(round)
    }

    fn continue_checkout(
        world: &mut World,
        turn: MarketTurn,
        capacity: usize,
        queue: CheckoutQueue,
    ) -> Result<MatchingState> {
        use crate::{
            configuration::CHECKOUT_CLOCK_START, market::CheckoutClock, parameters::MarketClock,
        };
        let mut round = MarketRound::new(
            world,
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
            *rotation = world
                .markets()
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
            &world.economy.config.market_table,
            CHECKOUT_CLOCK_START,
            CheckoutClock::WORDS,
        );
        world.device.write(&table, bytemuck::cast_slice(&[clock]));
        round
            .submission()
            .submit_checkout_continuation(world, queue)?;
        Ok(
            match ControlWords::single(
                &world.device,
                &world.economy.control,
                flags::BREAD_FILLED_WORD,
            )? {
                0 => MatchingState::Exhausted,
                _ => MatchingState::BreadOrders { capacity, queue },
            },
        )
    }
}
