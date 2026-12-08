use super::submission::MarketBuyers;
use super::{
    CheckoutQueue, FreightActivity, FreightExecution, MarketReplay, MarketRound, MarketTurn,
    MatchingRound, MatchingState, Provisioning,
};
use crate::domain::Scenario;
use crate::domain::{Good, Market, Phase, PhaseEvidence};
use crate::simulation::market::ConsumerReserves;
use crate::simulation::market::FoodIncome;
use crate::simulation::{
    Simulation, Trace,
    economy::{
        self, EconomyStage,
        configuration::CHECKOUT_BATCH_ROUNDS,
        flags,
        market::{
            feedback::StapleRequests,
            search::exchange::{self, SellerRecovery},
        },
        transport::railway::{self, RailStage, freight},
    },
    gpu::{control::ControlWords, tensor::word_slice},
    runtime::lifecycle::StapleCapacityDemand,
    storage::flags::{CONTROL_WORDS, FAULT_KINDS, FAULT_WORD, FaultFlags},
};
use anyhow::Result;

pub(crate) struct ProvisionMarket {
    market: Market,
    provisioning: Provisioning,
}

impl ProvisionMarket {
    pub(crate) fn provision(
        simulation: &mut Simulation,
        trace: Trace,
        evidence: &mut PhaseEvidence,
    ) -> Result<()> {
        exchange::begin_day(simulation);
        simulation.refresh_freight_quotes();
        economy::market::search::wholesale::publish(simulation.gpu());
        simulation.modes.freight_activity = FreightActivity::measure(simulation)?;
        if let (FreightActivity::Active, FreightExecution::Buffered, Trace::Discard) = (
            simulation.modes.freight_activity,
            simulation.modes.freight_execution,
            trace,
        ) {
            freight::reserve_active_market(&simulation.device, &mut simulation.economy.config)?;
        }
        let heating = simulation.economy.config.heating_per_person;
        let availability = match simulation.modes.freight_activity {
            FreightActivity::Dormant => railway::RouteAvailability::Dormant,
            _ => railway::RouteAvailability::Available,
        };
        let routing = simulation
            .economy
            .config
            .railway
            .replace_route_availability(availability);
        let result = Self::sequence(&simulation.scenario)
            .into_iter()
            .filter(|request| match (request.market, request.provisioning) {
                (Market::Consumer(Good::Coal | Good::Wood), Provisioning::Minimum) => heating > 2,
                (Market::Consumer(Good::Coal | Good::Wood), _) => heating > 0,
                _ => true,
            })
            .try_for_each(|request| request.clear(simulation, trace, evidence));
        if let (FreightExecution::Buffered, Trace::Discard) =
            (simulation.modes.freight_execution, trace)
        {
            simulation.railways(RailStage::DormantDemand);
        }
        simulation
            .economy
            .config
            .railway
            .replace_route_availability(routing);
        result?;
        let parameters = simulation.markets().phase_parameters(
            Phase::ProvisionPurchase,
            Market::Household,
            0,
        )?;
        simulation.feedback().feedback_operation(
            EconomyStage::ApplyFeedback,
            simulation.metadata.actors.len(),
            &parameters,
        );
        economy::transport::cartage::dispatch(
            simulation.gpu(),
            &simulation.economy.control,
            simulation.clock.kernel_day()?,
            simulation.scenario.config().seed,
            &simulation.market.searches.requests,
            &simulation.market.work.proposals,
        );
        let [feedback, cartage] = simulation.device.read_ranges([
            crate::simulation::gpu::device::WordRange::prefix(
                &simulation.market.work.feedback,
                FAULT_WORD + FAULT_KINDS,
            ),
            crate::simulation::gpu::device::WordRange::prefix(
                &simulation.economy.control,
                CONTROL_WORDS,
            ),
        ])?;
        simulation
            .clearing()
            .record_market_result(ControlWords::from(cartage).layout()?, evidence)?;
        let mut faults = FaultFlags::read(&feedback)?;
        let capacity = faults.contains(FaultFlags::STAPLE_OBSERVATION_CAPACITY);
        faults.remove(FaultFlags::STAPLE_OBSERVATION_CAPACITY);
        faults.into_result()?;
        (!capacity).then_some(()).ok_or(StapleCapacityDemand)?;
        simulation.modes.market_replay = MarketReplay::Reusable;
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

    fn clear(
        self,
        simulation: &mut Simulation,
        trace: Trace,
        evidence: &mut PhaseEvidence,
    ) -> Result<()> {
        let market = self.market;
        let observes = simulation.feedback().staple_requests(market);
        if let (
            StapleRequests::Observed,
            Provisioning::Standard | Provisioning::Minimum | Provisioning::Nonfuel { .. },
        ) = (observes, self.provisioning)
        {
            simulation.feedback().clear_staple_observations();
        }
        let last = match market {
            Market::Household => self.clear_bread_orders(simulation, trace, evidence)?,
            _ => self.clear_rounds(simulation, trace, evidence)?,
        };
        if let (
            StapleRequests::Observed,
            Provisioning::Standard | Provisioning::Choice | Provisioning::Nonfuel { .. },
        ) = (observes, self.provisioning)
        {
            simulation.feedback().publish_staple_observations();
        }
        simulation
            .feedback()
            .retail_feedback(market, last, self.provisioning)?;
        if let (Market::Household, Some(_), Provisioning::Standard | Provisioning::Choice) =
            (market, simulation.scenario.config().rent, self.provisioning)
        {
            let parameters = simulation.markets().parameters(
                Phase::ProvisionPurchase,
                market,
                simulation.metadata.actors.len(),
                MatchingRound::LAST,
                self.provisioning,
            )?;
            simulation.markets().run_stage(
                EconomyStage::HouseholdRent,
                simulation.metadata.actors.len(),
                &parameters,
                &simulation.market.work.proposals,
            );
        }
        Ok(())
    }

    fn clear_rounds(
        &self,
        simulation: &mut Simulation,
        trace: Trace,
        evidence: &mut PhaseEvidence,
    ) -> Result<MatchingRound> {
        let market = self.market;
        let rounds = self
            .provisioning
            .rounds(simulation.markets().matching_rounds(market));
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
                ) => Ok((
                    simulation.clearing().run_market(turn(round), evidence)?,
                    round,
                )),
                (MatchingState::DeviceInput { capacity }, _, _, _) => Ok((
                    simulation
                        .clearing()
                        .continue_input(turn(round), capacity)?,
                    round,
                )),
                _ => Ok::<_, anyhow::Error>((MatchingState::Exhausted, last)),
            },
        )?;
        let recovery = match self.provisioning {
            Provisioning::Standard => SellerRecovery::for_market(
                simulation.economy.config.commercial_networks,
                market,
                rounds,
            )
            .prepare(simulation)?,
            _ => 0,
        };
        match recovery {
            0 => Ok(last),
            buyers => {
                let round = MatchingRound::new(rounds);
                simulation.clearing().clear_device_market(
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
        simulation: &mut Simulation,
        trace: Trace,
        evidence: &mut PhaseEvidence,
    ) -> Result<MatchingRound> {
        let mut round = MatchingRound::FIRST;
        let mut matching = MatchingState::Searching;
        while !matches!(matching, MatchingState::Exhausted) {
            let turn = MarketTurn::provision(Market::Household, trace, round, self.provisioning);
            (matching, round) = match matching {
                MatchingState::BreadOrders { capacity, queue } => (
                    Self::continue_checkout(simulation, turn, capacity, queue)?,
                    round.after(CHECKOUT_BATCH_ROUNDS),
                ),
                _ => (
                    simulation.clearing().device_market(turn, evidence)?,
                    round.next(),
                ),
            };
        }
        Ok(round)
    }

    fn continue_checkout(
        simulation: &mut Simulation,
        turn: MarketTurn,
        capacity: usize,
        queue: CheckoutQueue,
    ) -> Result<MatchingState> {
        use crate::simulation::economy::{
            configuration::CHECKOUT_CLOCK_START, market::CheckoutClock, parameters::MarketClock,
        };
        let mut round = MarketRound::new(
            simulation,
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
            *rotation = simulation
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
            &simulation.economy.config.market_table,
            CHECKOUT_CLOCK_START,
            CheckoutClock::WORDS,
        );
        simulation
            .device
            .write(&table, bytemuck::cast_slice(&[clock]));
        round
            .submission()
            .submit_checkout_continuation(simulation, queue)?;
        Ok(
            match ControlWords::single(
                &simulation.device,
                &simulation.economy.control,
                flags::BREAD_FILLED_WORD,
            )? {
                0 => MatchingState::Exhausted,
                _ => MatchingState::BreadOrders { capacity, queue },
            },
        )
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::{
        Experiment, Field, FirmSeed, HouseholdSeed, PerGood, PerMille, Population, Position,
        RetailAccount, Scenario, ScenarioConfig, State, Technique,
        commerce::*,
        enterprise::{CommercialNetworks, EnterpriseModel, EnterpriseState, MerchantSite},
    };
    use crate::domain::{Identity, Row};
    use crate::simulation::{
        gpu::tensor::state_values,
        runtime::checkpoint::CopyDirection,
        storage::layout::{TICK_WORDS, encode},
    };

    const SITE: Position = Position { x: 500, y: 500 };

    pub(super) fn upload(simulation: &Simulation, state: &State) {
        let words = encode(&state_values(
            &state.values,
            state.actors.len(),
            simulation.economy.config.state_stride as usize,
        ));
        simulation
            .device
            .write(&simulation.economy.state, bytemuck::cast_slice(&words));
    }

    fn brokered_config(
        goods: &[Good],
        at: impl Fn(usize) -> Position,
        distributors: &[u64],
    ) -> Result<ScenarioConfig> {
        let mut config = Scenario::baseline(1, 42, Experiment::Baseline)?
            .config()
            .clone();
        config.commercial_networks = CommercialNetworks::Enabled;
        config.population = Some(Population {
            households: vec![HouseholdSeed {
                identity: Identity(1),
                position: SITE,
                cash: 1000,
                inventories: PerGood::default(),
                fatigue: 0,
            }],
            firms: goods
                .iter()
                .enumerate()
                .map(|(slot, &good)| FirmSeed {
                    identity: Identity(slot as u64 + 2),
                    good,
                    owner: Identity(1),
                    position: at(slot),
                    cash: 10000,
                    inventories: PerGood::default(),
                    capacity: 1,
                    technique: Technique::new(60, 1, 10).expect("valid recipe"),
                    wage: 1,
                    price: 80,
                })
                .collect(),
        });
        config.distributors = distributors
            .iter()
            .map(|&firm| MerchantSite {
                firm: Identity(firm),
                good: Good::Tools,
                handling_minutes: 60,
                units_per_shift: 1,
                reserve_days: 3,
                margin_per_mille: PerMille::literal(100),
            })
            .collect();
        Ok(config)
    }

    fn relate(history: &mut [u32], row: usize, good: u32, counterparty: usize) {
        let at = row + PORTFOLIO_HEADER;
        history[at..at + RELATIONSHIP_WORDS].copy_from_slice(&[
            good,
            counterparty as u32,
            0,
            100,
            0,
            0,
            0,
        ]);
    }

    fn trade(scenario: &Scenario, initial: &State, day: u64) -> Result<State> {
        let mut simulation = Simulation::new(scenario.clone(), crate::tests::support::device(64)?)?;
        simulation.device.write(
            &simulation
                .economy
                .config
                .portfolio_buffer(CopyDirection::Save)
                .unwrap(),
            &initial.commercial_history,
        );
        upload(&simulation, initial);
        simulation.clock.day = day;
        simulation.clearing().device_market(
            crate::simulation::market::MarketTurn::standard(
                Market::Input(Good::Tools),
                Phase::ProvisionPurchase,
                Trace::Discard,
                crate::simulation::market::MatchingRound::FIRST,
            ),
            &mut PhaseEvidence::default(),
        )?;
        simulation.download()
    }

    #[test]
    fn brokered_input_pays_commission_and_records_the_direct_trade_on_gpu() -> Result<()> {
        let goods = [Good::Tools, Good::Tools, Good::Cloth];
        let scenario = Scenario::new(brokered_config(&goods, |_| SITE, &[3])?)?;
        let Row(seller) = scenario.row_of(Identity(2)).unwrap();
        let Row(broker) = scenario.row_of(Identity(3)).unwrap();
        let Row(buyer) = scenario.row_of(Identity(4)).unwrap();
        let mut initial = scenario.initial()?;
        let count = initial.actors.len();
        for firm in [seller, broker, buyer] {
            initial.set_code(firm, EnterpriseState::Operating);
            initial.set(Field::FirstInput, firm, 0);
            initial.set(Field::SecondInput, firm, 0);
        }
        initial.set(Field::FirstInput, buyer, Good::Tools as u64);
        initial.set(Field::Tools, seller, 200);
        initial.set_code(broker, EnterpriseModel::Distributor);
        initial.set(Field::RetailOpen, broker, 100);
        initial.set(Field::Cash, broker, 0);
        initial.commercial_history =
            vec![0; (count - scenario.population_rows()) * PORTFOLIO_WORDS];
        let row = (broker - scenario.population_rows()) * PORTFOLIO_WORDS;
        let tools = Good::Tools as u32;
        relate(&mut initial.commercial_history, row, tools, seller);
        let state = trade(&scenario, &initial, 31 - buyer as u64)?;
        let activity = state.brokerage(&scenario, broker).unwrap();
        assert!(activity.units > 0);
        assert_eq!(activity.commission, 2 * activity.units);
        assert_eq!(state.get(Field::Cash, broker), activity.commission);
        assert_eq!(
            state.get(Field::Cash, seller) - initial.get(Field::Cash, seller),
            80 * activity.units
        );
        assert_eq!(
            initial.get(Field::Cash, buyer) - state.get(Field::Cash, buyer),
            82 * activity.units
        );
        assert_eq!(state.get(Field::Transit, buyer), activity.units);
        assert_eq!(state.get(Field::Transit, broker), 0);
        let relationship = state
            .trading_relationship(&scenario, buyer, Good::Tools)
            .unwrap();
        assert_eq!(relationship.supplier, Identity(2));
        assert_eq!(relationship.trade_volume, activity.units);
        Ok(())
    }

    #[test]
    fn remote_members_share_capacity_and_pay_multiple_referrers_on_gpu() -> Result<()> {
        let goods = [
            Good::Tools,
            Good::Tools,
            Good::Cloth,
            Good::Tools,
            Good::Cloth,
            Good::Tools,
        ];
        let at = |slot| match slot {
            1 => Position { x: 150, y: 150 },
            5 => Position { x: 850, y: 850 },
            _ => SITE,
        };
        let mut config = brokered_config(&goods, at, &[3, 5, 7])?;
        config.firms = 6;
        config.wage = 1;
        let scenario = Scenario::new(config)?;
        let Row(seller) = scenario.row_of(Identity(2)).unwrap();
        let Row(broker) = scenario.row_of(Identity(3)).unwrap();
        let Row(relay) = scenario.row_of(Identity(5)).unwrap();
        let Row(parent) = scenario.row_of(Identity(7)).unwrap();
        let buyers = [
            scenario.row_of(Identity(4)).unwrap().0,
            scenario.row_of(Identity(6)).unwrap().0,
        ];
        let mut initial = scenario.initial()?;
        let actors = initial.actors.len();
        for firm in scenario.population_rows()..actors {
            initial.set_code(firm, EnterpriseState::Operating);
            initial.set(Field::FirstInput, firm, 0);
            initial.set(Field::SecondInput, firm, 0);
        }
        for buyer in buyers {
            initial.set(Field::FirstInput, buyer, Good::Tools as u64);
            initial.set(Field::InputTicks, buyer, 5);
        }
        initial.set(Field::Tools, seller, 200);
        for venue in [broker, relay, parent] {
            initial.set_code(venue, EnterpriseModel::Distributor);
            initial.set(Field::Cash, venue, 0);
            initial.set(Field::RetailOpen, venue, 100);
        }
        initial.set(Field::RetailOpen, broker, 21);
        initial.commercial_history =
            vec![0; (actors - scenario.population_rows()) * PORTFOLIO_WORDS];
        let trade_good = Good::Tools as u32;
        for (buyer, counterparty, good) in [
            (parent, seller, trade_good),
            (relay, parent, trade_good + Good::COUNT as u32),
            (broker, relay, trade_good + Good::COUNT as u32),
            (buyers[0], broker, trade_good + Good::COUNT as u32),
            (buyers[1], broker, trade_good + Good::COUNT as u32),
        ] {
            let row = (buyer - scenario.population_rows()) * PORTFOLIO_WORDS;
            relate(&mut initial.commercial_history, row, good, counterparty);
            initial.commercial_history[row] = 41;
        }
        let state = trade(&scenario, &initial, 2)?;
        let local = state.brokerage(&scenario, broker).unwrap();
        let middle = state.brokerage(&scenario, relay).unwrap();
        let upstream = state.brokerage(&scenario, parent).unwrap();
        let mut total = 0;
        let mut commission = 0;
        let mut access = 0;
        let mut forwarded = 0;
        for buyer in buyers {
            let units = state.get(Field::Transit, buyer);
            assert!(units > 0);
            let fee = units * 80 * 41 / 1000;
            assert_eq!(
                initial.get(Field::Cash, buyer) - state.get(Field::Cash, buyer),
                units * 80 + fee
            );
            total += units;
            commission += fee;
            access += fee / 4;
            forwarded += fee / 4 / 4;
        }
        assert_eq!(total, 20);
        assert_eq!(local.units, total);
        assert_eq!(local.commission, commission - access);
        let book = (broker - scenario.population_rows()) * PORTFOLIO_WORDS;
        assert_eq!(
            u64::from(state.commercial_history[book + TURNOVER]),
            total * 80
        );
        assert_eq!(
            u64::from(state.commercial_history[book + REFERRAL_EXPENSE]),
            access
        );
        assert_eq!(middle.commission, access - forwarded);
        assert_eq!(middle.units, 0);
        assert_eq!(upstream.commission, forwarded);
        assert_eq!(upstream.units, 0);
        assert_eq!(
            state.get(Field::Cash, seller) - initial.get(Field::Cash, seller),
            total * 80
        );
        Ok(())
    }

    #[test]
    fn large_grain_markets_clear_identically_under_both_traces_on_gpu() -> Result<()> {
        let device = crate::tests::support::device(64)?;
        let scenario = Scenario::industrial(5000, 7, Experiment::Baseline)?;
        let mut warm = Simulation::new(scenario, device.clone())?;
        warm.advance()?;
        warm.advance()?;
        let saved = serde_json::to_vec(&warm.checkpoint()?)?;
        let cleared = |trace| -> Result<State> {
            let mut simulation =
                Simulation::from_checkpoint(serde_json::from_slice(&saved)?, device.clone())?;
            Phase::ALL
                .into_iter()
                .take_while(|&phase| phase != Phase::ProvisionPurchase)
                .try_for_each(|phase| simulation.phase(phase, Trace::Discard).map(|_| ()))?;
            ProvisionMarket {
                market: Market::Input(Good::Grain),
                provisioning: Provisioning::Standard,
            }
            .clear(&mut simulation, trace, &mut PhaseEvidence::default())?;
            simulation.download()
        };
        let discarded = cleared(Trace::Discard)?;
        let recorded = cleared(Trace::Record)?;
        let actors = discarded.actors.len();
        assert_eq!(
            discarded
                .values
                .iter()
                .zip(&recorded.values)
                .position(|(discard, record)| discard != record)
                .map(|index| (index / actors, index % actors)),
            None
        );
        assert!(discarded == recorded);
        Ok(())
    }

    #[test]
    fn pooled_checkout_settles_every_seller_range_at_empty_bread_shops_on_gpu() -> Result<()> {
        let scenario = Scenario::industrial(6145, 42, Experiment::Baseline)?;
        let mut initial = scenario.initial()?;
        let actors = initial.actors.len();
        let retail = scenario.fields() - RetailAccount::FIELDS;
        let households: Vec<usize> = (0..actors)
            .filter(|&actor| initial.actors.kind(actor).is_household())
            .collect();
        let shops: Vec<usize> = initial.actors.firm_indices().collect();
        for &household in &households {
            initial.set(Field::Bread, household, 0);
            initial.set(Field::Flour, household, 0);
            initial.set(Field::Grain, household, 0);
            initial.set(Field::LivingMembers, household, 3);
            initial.set(Field::FoodNeed, household, 3);
            initial.set(Field::NutritionNeed, household, 2);
            initial.set(Field::HouseholdBudget, household, 960);
            initial.set(Field::Cash, household, 10_000);
        }
        for &shop in &shops {
            initial.set_code(shop, EnterpriseModel::Store);
            initial.set_code(shop, EnterpriseState::Operating);
            initial.set(Field::RetailOpen, shop, 20);
            initial.set(Field::Price, shop, 20);
            initial.set(Field::Bread, shop, 0);
            initial.values[(retail + Good::Bread.index()) * actors + shop] = 20;
        }
        let device = crate::tests::support::device(64)?;
        let cleared = |trace| -> Result<State> {
            let mut simulation = Simulation::new(scenario.clone(), device.clone())?;
            upload(&simulation, &initial);
            ProvisionMarket {
                market: Market::Household,
                provisioning: Provisioning::Minimum,
            }
            .clear(&mut simulation, trace, &mut PhaseEvidence::default())?;
            simulation.download()
        };
        let pooled = cleared(Trace::Discard)?;
        let separate = cleared(Trace::Record)?;
        assert_eq!(
            pooled
                .values
                .iter()
                .zip(&separate.values)
                .position(|(pooled, separate)| pooled != separate)
                .map(|index| (index / actors, index % actors)),
            None
        );
        assert!(
            households
                .iter()
                .all(|&household| pooled.get(Field::Purchased, household) == 0
                    && pooled.get(Field::Cash, household) == 10_000)
        );
        Ok(())
    }

    #[test]
    fn sparse_staple_orders_preserve_checkout_lottery_inventory_and_unfilled_demand_on_gpu()
    -> Result<()> {
        let scenario = Scenario::industrial(6145, 42, Experiment::Baseline)?;
        let mut initial = scenario.initial()?;
        let actors = initial.actors.len();
        let scenario_households = scenario.population_rows();
        let retail = scenario.fields() - RetailAccount::FIELDS;
        for actor in 0..actors {
            if initial.actors.kind(actor).is_household() {
                initial.set(Field::Bread, actor, 0);
                initial.set(Field::Flour, actor, 0);
                initial.set(Field::Grain, actor, 0);
                initial.set(Field::LivingMembers, actor, 3);
                initial.set(Field::FoodNeed, actor, 3);
                initial.set(Field::NutritionNeed, actor, 2);
                initial.set(Field::LandPlots, actor, 1);
                initial.set(Field::HouseholdBudget, actor, 960);
                initial.set(
                    Field::Cash,
                    actor,
                    match actor % 10 {
                        0 => 0,
                        1 => 1,
                        _ => 10_000,
                    },
                );
            } else {
                let price = 2 + (actor % 23) as u64;
                initial.set_code(actor, EnterpriseModel::Store);
                initial.set_code(actor, EnterpriseState::Operating);
                initial.set(Field::RetailOpen, actor, 20);
                initial.set(Field::Sales, actor, 0);
                initial.set(Field::Price, actor, price);
                initial.set(Field::Bread, actor, 3);
                initial.set(Field::Flour, actor, actor as u64 % 7);
                initial.set(Field::Grain, actor, 5);
                for good in [Good::Bread, Good::Flour, Good::Grain] {
                    initial.values[(retail + good.index()) * actors + actor] = price;
                }
            }
        }
        let device = crate::tests::support::device(64)?;
        let mut actual = Simulation::new(scenario.clone(), device.clone())?;
        let mut reference = Simulation::new(scenario, device.clone())?;
        for simulation in [&actual, &reference] {
            upload(simulation, &initial);
        }
        for market in [
            Market::Household,
            Market::Input(Good::Flour),
            Market::Input(Good::Grain),
        ] {
            for (simulation, trace) in [
                (&mut actual, Trace::Discard),
                (&mut reference, Trace::Record),
            ] {
                ProvisionMarket {
                    market,
                    provisioning: match market {
                        Market::Household => Provisioning::Choice,
                        _ => Provisioning::Standard,
                    },
                }
                .clear(simulation, trace, &mut PhaseEvidence::default())?;
            }
            let observed = actual.download()?;
            let expected = reference.download()?;
            assert_eq!(
                observed
                    .values
                    .iter()
                    .zip(&expected.values)
                    .enumerate()
                    .find(|(_, (a, b))| a != b)
                    .map(|(i, (a, b))| (i / actors, i % actors, a, b)),
                None,
                "{market:?}"
            );
            assert_eq!(
                device.read_range(
                    &actual.market.work.feedback,
                    CONTROL_WORDS,
                    actors * TICK_WORDS
                )?,
                device.read_range(
                    &reference.market.work.feedback,
                    CONTROL_WORDS,
                    actors * TICK_WORDS
                )?
            );
            if market == Market::Input(Good::Flour) {
                assert!(
                    (0..scenario_households).any(|actor| observed.get(Field::Flour, actor) > 0)
                );
            }
            if market == Market::Input(Good::Grain) {
                assert!(
                    (0..scenario_households).any(|actor| observed.get(Field::Grain, actor) > 0)
                );
            }
            if market == Market::Household {
                assert!(
                    observed
                        .actors
                        .firm_indices()
                        .filter(|&shop| observed.get(Field::Sales, shop) > 0)
                        .count()
                        >= 9
                );
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod seller_feedback_canary {
    use super::*;
    use crate::{
        domain::{
            Experiment, Field, FirmSeed, HouseholdSeed, Identity, LayoutColumn, PerGood, PerMille,
            Population, Position, RetailAccount, Scenario, ScenarioConfig, State, Technique,
            enterprise::{CommercialNetworks, EnterpriseState, MerchantSite},
        },
        simulation::{
            Device, capabilities::Backend, economy::layout::ProposalLayout,
            storage::layout::TICK_WORDS,
        },
    };

    const HOUSEHOLDS: usize = 4096;
    const FIRST_STORE: usize = HOUSEHOLDS;
    const SECOND_STORE: usize = HOUSEHOLDS + 1;
    const THIRD_STORE: usize = HOUSEHOLDS + 2;

    #[derive(Clone, Copy, Debug)]
    enum Case {
        AlternateStore,
        NamedEmpty,
        TwoShortfalls,
    }

    impl Case {
        fn ration(self) -> u64 {
            match self {
                Self::TwoShortfalls => 4,
                Self::AlternateStore | Self::NamedEmpty => 2,
            }
        }

        fn shelves(self) -> [Shelf; 3] {
            match self {
                Self::AlternateStore => [(10, 5), (11, 24), (1001, 24)],
                Self::NamedEmpty => [(10, 5), (1000, 24), (1001, 24)],
                Self::TwoShortfalls => [(10, 9), (11, 2), (12, 24)],
            }
            .map(|(price, stock)| Shelf { price, stock })
        }
    }

    pub(super) struct Shelf {
        pub(super) price: u32,
        pub(super) stock: u64,
    }

    pub(super) struct BreadStores {
        pub(super) shelves: [Shelf; 3],
        pub(super) funded: usize,
        pub(super) rationed: usize,
        pub(super) ration: u64,
    }

    impl BreadStores {
        pub(super) fn open(
            self,
            device: &Device,
            configure: impl FnOnce(&mut ScenarioConfig),
            prepare: impl FnOnce(&mut State),
        ) -> Result<Simulation> {
            let mut config = Scenario::industrial(HOUSEHOLDS as u32, 42, Experiment::Baseline)?
                .config()
                .clone();
            config.coverage = 1;
            config.firms = 3;
            config.search_radius = config.map_size;
            config.commercial_networks = CommercialNetworks::Disabled;
            config.rent = None;
            config.research = None;
            config.railway = Default::default();
            config.distributors.clear();
            configure(&mut config);
            let position = Position { x: 500, y: 500 };
            config.stores = (FIRST_STORE..=THIRD_STORE)
                .map(|row| MerchantSite {
                    firm: Identity(row as u64 + 1),
                    good: Good::Bread,
                    handling_minutes: 1,
                    units_per_shift: 24,
                    reserve_days: 1,
                    margin_per_mille: PerMille::literal(250),
                })
                .collect();
            config.population = Some(Population {
                households: (0..HOUSEHOLDS)
                    .map(|row| HouseholdSeed {
                        identity: Identity(row as u64 + 1),
                        position,
                        cash: if row < self.funded { 100 } else { 0 },
                        inventories: PerGood::default(),
                        fatigue: 0,
                    })
                    .collect(),
                firms: self
                    .shelves
                    .into_iter()
                    .enumerate()
                    .map(|(index, shelf)| FirmSeed {
                        identity: Identity((FIRST_STORE + index + 1) as u64),
                        owner: Identity(1),
                        position,
                        good: Good::Bread,
                        cash: 1000,
                        inventories: Good::food([0, 0, shelf.stock]),
                        capacity: 1,
                        technique: Technique::new(1, 1, 2).expect("valid bread recipe"),
                        wage: 1,
                        price: shelf.price,
                    })
                    .collect(),
            });
            let scenario = Scenario::new(config)?;
            let mut state = scenario.initial()?;
            for buyer in 0..HOUSEHOLDS {
                let ration = u64::from(buyer < self.rationed) * self.ration;
                state.set(Field::FoodNeed, buyer, ration);
                state.set(Field::NutritionNeed, buyer, ration);
                state.set(Field::LandPlots, buyer, 0);
            }
            prepare(&mut state);
            for seller in FIRST_STORE..=THIRD_STORE {
                state.set_code(seller, EnterpriseState::Operating);
                state.set(Field::RetailOpen, seller, 24);
            }
            let simulation = Simulation::new(scenario, device.clone())?;
            super::tests::upload(&simulation, &state);
            Ok(simulation)
        }
    }

    fn fixture(device: &Device, case: Case) -> Result<Simulation> {
        BreadStores {
            shelves: case.shelves(),
            funded: 2,
            rationed: 3,
            ration: case.ration(),
        }
        .open(device, |_| (), |_| ())
    }

    fn metal() -> Result<Device> {
        let device = Device::headless(64)?;
        assert_eq!(device.capabilities.backend, Backend::Metal);
        Ok(device)
    }

    #[test]
    fn observed_partial_bread_orders() -> Result<()> {
        let device = metal()?;
        eprintln!("backend={}", device.name);
        for case in [Case::AlternateStore, Case::NamedEmpty, Case::TwoShortfalls] {
            for trace in [Trace::Discard, Trace::Record] {
                let mut first = fixture(&device, case)?;
                let matching = first.clearing().device_market(
                    crate::simulation::market::MarketTurn {
                        provisioning: Provisioning::Choice,
                        ..crate::simulation::market::MarketTurn::standard(
                            Market::Household,
                            Phase::ProvisionPurchase,
                            trace,
                            crate::simulation::market::MatchingRound::FIRST,
                        )
                    },
                    &mut PhaseEvidence::default(),
                )?;
                let path = match (trace, matching) {
                    (
                        Trace::Discard,
                        MatchingState::BreadOrders {
                            queue: CheckoutQueue::Tile,
                            ..
                        },
                    ) => "tiled",
                    (Trace::Record, MatchingState::Searching) => "traced",
                    _ => panic!("unexpected checkout flow for {trace:?}"),
                };
                let proposals = device.read_range(
                    &first.market.work.proposals,
                    0,
                    2 * ProposalLayout::WORDS,
                )?;
                let peers = [0, 1]
                    .map(|buyer| proposals[buyer * ProposalLayout::WORDS + ProposalLayout::ACTOR]);
                assert_eq!(peers, [FIRST_STORE as u32; 2]);
                let state = first.download()?;
                let mut first_buyer_bread =
                    [state.get(Field::Bread, 0), state.get(Field::Bread, 1)];
                first_buyer_bread.sort();
                let first_stock = case.shelves()[0].stock;
                assert_eq!(first_buyer_bread, [1, 2 * case.ration()]);
                assert_eq!(state.get(Field::Sales, FIRST_STORE), first_stock);
                assert_eq!(state.get(Field::Cash, FIRST_STORE), 1000 + 10 * first_stock);
                let cursor = CONTROL_WORDS + FIRST_STORE * TICK_WORDS;
                assert_eq!(
                    device.read_range(&first.market.work.feedback, cursor, TICK_WORDS)?,
                    [0, 0]
                );
                eprintln!(
                    "case={case:?} path={path} round=first peers={peers:?} buyer_bread={first_buyer_bread:?} first_store_sold={first_stock} first_store_feedback=0"
                );

                let mut full = fixture(&device, case)?;
                ProvisionMarket {
                    market: Market::Household,
                    provisioning: Provisioning::Choice,
                }
                .clear(&mut full, trace, &mut PhaseEvidence::default())?;
                full.faults().check()?;
                let records = full.download()?;
                let order_field = full.scenario.layout().column(LayoutColumn::Retail {
                    account: RetailAccount::Orders,
                    good: Good::Bread,
                });
                let stores = [FIRST_STORE, SECOND_STORE, THIRD_STORE];
                let orders = stores.map(|seller| records.get(order_field, seller));
                let missing =
                    stores.map(|seller| records.get(Field::PrimaryRetailUnfilled, seller));
                let sales = stores.map(|seller| records.get(Field::Sales, seller));
                let cash = stores.map(|seller| records.get(Field::Cash, seller));
                let stock = stores.map(|seller| records.get(Field::Bread, seller));
                let mut bread = [0, 1, 2].map(|buyer| records.get(Field::Bread, buyer));
                bread.sort();
                match case {
                    Case::AlternateStore => {
                        assert_eq!(orders, [8, 3, 0]);
                        assert_eq!(missing, [3, 0, 0]);
                        assert_eq!(sales, [5, 3, 0]);
                        assert_eq!(cash, [1050, 1033, 1000]);
                        assert_eq!(stock, [0, 21, 24]);
                        assert_eq!(bread, [0, 4, 4]);
                    }
                    Case::NamedEmpty => {
                        assert_eq!(orders, [8, 0, 0]);
                        assert_eq!(missing, [3, 0, 0]);
                        assert_eq!(sales, [5, 0, 0]);
                        assert_eq!(cash, [1050, 1000, 1000]);
                        assert_eq!(stock, [0, 24, 24]);
                        assert_eq!(bread, [0, 1, 4]);
                    }
                    Case::TwoShortfalls => {
                        assert_eq!(orders, [16, 7, 5]);
                        assert_eq!(missing, [7, 5, 0]);
                        assert_eq!(sales, [9, 2, 5]);
                        assert_eq!(cash, [1090, 1022, 1060]);
                        assert_eq!(stock, [0, 0, 19]);
                        assert_eq!(bread, [0, 8, 8]);
                    }
                }
                eprintln!(
                    "case={case:?} path={path} round=closing orders={orders:?} sales={sales:?} unfilled={missing:?} seller_cash={cash:?} seller_stock={stock:?} buyer_bread={bread:?}"
                );
            }
        }
        Ok(())
    }
    #[test]
    fn observed_home_flour_orders_survive_retries() -> Result<()> {
        let device = metal()?;
        for trace in [Trace::Discard, Trace::Record] {
            let mut simulation = fixture(&device, Case::AlternateStore)?;
            let mut initial = simulation.download()?;
            for household in 0..3 {
                initial.set(Field::LandPlots, household, 1);
                initial.set(Field::LivingMembers, household, 4);
                initial.set(Field::FoodNeed, household, 4);
                initial.set(Field::NutritionNeed, household, 4);
                initial.set(Field::HouseholdBudget, household, 960);
            }
            let layout = simulation.scenario.layout();
            let flour = |account| {
                layout.column(LayoutColumn::Retail {
                    account,
                    good: Good::Flour,
                })
            };
            let stores = [FIRST_STORE, SECOND_STORE, THIRD_STORE];
            for ((seller, stock), quote) in stores.into_iter().zip([5, 24, 24]).zip([10, 11, 1001])
            {
                initial.set(Field::Flour, seller, stock);
                initial.set(flour(RetailAccount::Quote), seller, quote);
            }
            super::tests::upload(&simulation, &initial);
            ProvisionMarket {
                market: Market::Input(Good::Flour),
                provisioning: Provisioning::Standard,
            }
            .clear(&mut simulation, trace, &mut PhaseEvidence::default())?;
            simulation.faults().check()?;
            let state = simulation.download()?;
            let mut purchases = [0, 1, 2].map(|buyer| state.get(Field::Flour, buyer));
            purchases.sort();
            let orders = stores.map(|seller| state.get(flour(RetailAccount::Orders), seller));
            let sales = stores.map(|seller| state.get(Field::Sales, seller));
            let stock = stores.map(|seller| state.get(Field::Flour, seller));
            eprintln!(
                "market=Flour trace={trace:?} orders={orders:?} sales={sales:?} stock={stock:?} purchases={purchases:?}"
            );
            assert_eq!(purchases, [0, 4, 4]);
            assert_eq!(orders, [8, 3, 0]);
            assert_eq!(sales, [5, 3, 0]);
            assert_eq!(stock, [0, 21, 24]);
        }
        Ok(())
    }

    #[test]
    fn seller_observation_capacity_replays_the_audited_day() -> Result<()> {
        use crate::simulation::economy::market::feedback::{RECORD_WORDS, fixed_words};
        let device = metal()?;
        let scenario = fixture(&device, Case::NamedEmpty)?.scenario;
        let mut expected = Simulation::new(scenario.clone(), device.clone())?;
        let mut actual = Simulation::new(scenario, device.clone())?;
        let count = actual.economy.config.actors as usize;
        let minimum_capacity = fixed_words(count) + count + 1 + RECORD_WORDS;
        actual.market.work.feedback = device.empty(minimum_capacity);
        expected.advance()?;
        actual.advance()?;
        assert!(actual.market.work.feedback.meta.num_elements() > minimum_capacity);
        let replayed = serde_json::to_vec(&actual.checkpoint()?)?;
        let original = serde_json::to_vec(&expected.checkpoint()?)?;
        assert!(replayed == original);
        Ok(())
    }

    #[test]
    fn seller_observation_capacity_replays_recorded_phases_from_the_audited_day() -> Result<()> {
        use crate::domain::Phase;
        use crate::simulation::economy::market::feedback::{RECORD_WORDS, fixed_words};
        let device = metal()?;
        let scenario = fixture(&device, Case::NamedEmpty)?.scenario;
        let mut expected = Simulation::new(scenario.clone(), device.clone())?;
        let mut actual = Simulation::new(scenario, device.clone())?;
        let count = actual.economy.config.actors as usize;
        let minimum_capacity = fixed_words(count) + count + 1 + RECORD_WORDS;
        actual.market.work.feedback = device.empty(minimum_capacity);
        Phase::ALL.into_iter().try_for_each(|phase| {
            assert_eq!(
                actual.phase(phase, Trace::Record)?,
                expected.phase(phase, Trace::Record)?,
                "{phase:?}"
            );
            Ok::<_, anyhow::Error>(())
        })?;
        assert!(actual.market.work.feedback.meta.num_elements() > minimum_capacity);
        let replayed = serde_json::to_vec(&actual.checkpoint()?)?;
        let original = serde_json::to_vec(&expected.checkpoint()?)?;
        assert!(replayed == original);
        Ok(())
    }
}

#[cfg(test)]
mod continuation {
    use crate::domain::{Experiment, Field, Good, Phase, Scenario};
    use crate::simulation::{
        Simulation, Trace,
        economy::{
            flags::{FEEDBACK_EVENTS_WORD, INPUT_RAIL_WORD, PREPARATION_ACTORS_WORD},
            transport::railway::RouteAvailability,
        },
        market::{FreightActivity, FreightExecution},
        storage::flags::{CONSTRUCTED_EVENTS_WORD, CONTROL_WORDS},
    };
    use anyhow::Result;

    #[test]
    fn exhausted_grain_continuations_keep_candidates_and_final_feedback_empty_on_gpu() -> Result<()>
    {
        let device = crate::tests::support::device(64)?;
        let scenario = Scenario::industrial(4097, 42, Experiment::Baseline)?;
        let mut simulation = Simulation::new(scenario, device.clone())?;
        simulation
            .economy
            .config
            .railway
            .replace_route_availability(RouteAvailability::Dormant);
        simulation.modes.freight_execution = FreightExecution::Buffered;
        let before = simulation.download()?;
        let capacity = before.actors.len();
        let mut control = vec![0; simulation.economy.control.meta.num_elements()];
        control[PREPARATION_ACTORS_WORD] = capacity as u32;
        control[INPUT_RAIL_WORD] = 1;
        device.write(&simulation.economy.control, &control);
        let feedback = vec![0; simulation.market.work.feedback.meta.num_elements()];
        device.write(&simulation.market.work.feedback, &feedback);
        for round in 1..simulation.economy.config.grain_rounds {
            simulation.clearing().continue_input(
                crate::simulation::market::MarketTurn::standard(
                    crate::domain::Market::Input(Good::Grain),
                    Phase::ProvisionPurchase,
                    Trace::Discard,
                    crate::simulation::market::MatchingRound::new(round as usize),
                ),
                capacity,
            )?;
        }
        let control = device.read(&simulation.economy.control)?;
        assert_eq!(control[PREPARATION_ACTORS_WORD], 0);
        assert_eq!(control[CONSTRUCTED_EVENTS_WORD], 0);
        assert_eq!(control[INPUT_RAIL_WORD], 0);
        let actual = device.read(&simulation.market.work.feedback)?;
        assert_eq!(actual[FEEDBACK_EVENTS_WORD], 0);
        assert_eq!(&actual[CONTROL_WORDS..], &feedback[CONTROL_WORDS..]);
        assert_eq!(simulation.download()?, before);
        Ok(())
    }

    #[test]
    fn dormant_rail_markets_restore_route_availability_on_gpu() -> Result<()> {
        let device = crate::tests::support::device(64)?;
        let scenario = Scenario::industrial(4097, 42, Experiment::Baseline)?;
        let mut simulation = Simulation::new(scenario, device)?;
        for _ in 0..2 {
            for phase in Phase::ALL {
                if let Phase::ProvisionPurchase = phase {
                    let mut state = simulation.download()?;
                    let firms = state.actors.firm_indices().collect::<Vec<_>>();
                    for firm in firms {
                        state.set(Field::RailOperating, firm, 0);
                    }
                    super::tests::upload(&simulation, &state);
                }
                simulation.phase(phase, Trace::Discard)?;
                assert_eq!(
                    simulation.economy.config.railway.route_availability(),
                    RouteAvailability::Available,
                );
            }
            assert_eq!(simulation.modes.freight_activity, FreightActivity::Dormant);
        }
        Ok(())
    }
}

#[cfg(test)]
mod shop_knowledge {
    use super::seller_feedback_canary::{BreadStores, Shelf};
    use super::*;
    use crate::domain::{Field, ShopDiscovery, State};
    use crate::simulation::Device;

    const HOUSEHOLDS: usize = 4096;
    const SHOPPERS: usize = 4;
    const DEAR: usize = HOUSEHOLDS;
    const CHEAP: usize = HOUSEHOLDS + 1;
    const MIDDLE: usize = HOUSEHOLDS + 2;

    #[derive(Clone, Copy, Debug)]
    enum Information {
        Unaware,
        Informed,
    }

    impl Information {
        fn discovery(self) -> Result<ShopDiscovery> {
            match self {
                Self::Unaware => ShopDiscovery::try_from(0),
                Self::Informed => Ok(ShopDiscovery::COMPLETE),
            }
        }

        fn regular(self, buyer: usize) -> u64 {
            match (self, buyer % 2) {
                (Self::Unaware, 0) => DEAR as u64 + 1,
                _ => CHEAP as u64 + 1,
            }
        }
    }

    fn fixture(device: &Device) -> Result<Simulation> {
        let unaware = ShopDiscovery::try_from(0)?;
        BreadStores {
            shelves: [12, 10, 11].map(|price| Shelf { price, stock: 24 }),
            funded: SHOPPERS,
            rationed: SHOPPERS,
            ration: 2,
        }
        .open(
            device,
            |config| config.behavior.shop_discovery = unaware,
            |state| {
                (0..SHOPPERS)
                    .filter(|buyer| buyer % 2 == 0)
                    .for_each(|buyer| state.set(Field::BreadShop, buyer, DEAR as u64 + 1))
            },
        )
    }

    fn shop(device: &Device, information: Information, trace: Trace) -> Result<State> {
        let mut simulation = fixture(device)?;
        simulation.set_shop_discovery(information.discovery()?);
        ProvisionMarket {
            market: Market::Household,
            provisioning: Provisioning::Choice,
        }
        .clear(&mut simulation, trace, &mut PhaseEvidence::default())?;
        simulation.faults().check()?;
        simulation.download()
    }

    #[test]
    fn households_compare_bread_prices_only_at_shops_they_know_on_gpu() -> Result<()> {
        let device = crate::tests::support::device(64)?;
        for information in [Information::Unaware, Information::Informed] {
            let checkout = shop(&device, information, Trace::Discard)?;
            let traced = shop(&device, information, Trace::Record)?;
            assert_eq!(checkout.values, traced.values, "{information:?}");
            let regulars = (0..SHOPPERS)
                .map(|buyer| checkout.get(Field::BreadShop, buyer))
                .collect::<Vec<_>>();
            let expected = (0..SHOPPERS)
                .map(|buyer| information.regular(buyer))
                .collect::<Vec<_>>();
            assert_eq!(regulars, expected, "{information:?}");
            let sales = [DEAR, CHEAP, MIDDLE].map(|store| checkout.get(Field::Sales, store));
            match information {
                Information::Unaware => {
                    assert!(
                        sales[0] > 0 && sales[0] == sales[1] && sales[2] == 0,
                        "{sales:?}"
                    )
                }
                Information::Informed => {
                    assert!(sales[0] == 0 && sales[1] > 0 && sales[2] == 0, "{sales:?}")
                }
            }
            assert!((0..SHOPPERS).all(|buyer| checkout.get(Field::Bread, buyer) > 0));
        }
        Ok(())
    }
}
