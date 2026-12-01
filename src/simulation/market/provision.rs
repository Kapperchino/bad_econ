use super::{
    FreightActivity, FreightExecution, MarketReplay, MatchingState, ProvisionMarket, Provisioning,
};
use crate::domain::{Good, Market, Phase, PhaseEvidence};
use crate::simulation::{
    Simulation, Trace,
    economy::{
        self, EconomyStage,
        market::staple_households::{HouseholdMarketOpen, STAPLE_HOUSEHOLDS_PROFILE},
        policy::MATCHING_ROUNDS,
        transport::railway::{self, RailStage},
    },
    settlement,
    storage::{
        flags::{CONTROL_WORDS, ControlLayout, FAULT_WORD, FaultFlags},
        layout::WORD_BYTES,
    },
};
use anyhow::Result;

impl ProvisionMarket {
    fn clear(
        self,
        simulation: &mut Simulation,
        trace: Trace,
        evidence: &mut PhaseEvidence,
    ) -> Result<()> {
        simulation.provisioning = self.provisioning;
        let market = self.market;
        match market {
            Market::Household => simulation.clear_bread_orders(trace, evidence)?,
            _ => self.clear_rounds(simulation, trace, evidence)?,
        }
        let parameters = simulation.parameters(
            Phase::ProvisionPurchase,
            market,
            0,
            simulation.metadata.actors.len(),
        )?;
        simulation.feedback_operation(
            EconomyStage::RetailOrders,
            simulation.metadata.actors.len() - simulation.config.first_firm as usize,
            &parameters,
        );
        simulation.matching_round = MATCHING_ROUNDS - 1;
        if let (Market::Household, Some(_), Provisioning::Standard | Provisioning::Choice) =
            (market, simulation.scenario.config().rent, self.provisioning)
        {
            let parameters = simulation.parameters(
                Phase::ProvisionPurchase,
                market,
                0,
                simulation.metadata.actors.len(),
            )?;
            simulation.economy(
                EconomyStage::HouseholdRent,
                simulation.metadata.actors.len(),
                &parameters,
                &simulation.work.proposals,
            );
            #[cfg(test)]
            if !matches!(simulation.market_execution, super::MarketExecution::Grouped) {
                simulation.fault_check()?;
            }
        }
        Ok(())
    }

    fn clear_rounds(
        &self,
        simulation: &mut Simulation,
        trace: Trace,
        evidence: &mut PhaseEvidence,
    ) -> Result<()> {
        let market = self.market;
        if market == Market::Input(Good::Flour)
            && simulation.market_profiling("BAD_ECON_PROFILE_STAPLE_PROCUREMENT")
        {
            simulation.report_bakery_flour_demand()?;
        }
        let rounds = self.provisioning.rounds(simulation.matching_rounds(market));
        use economy::market::search::diagnostics::Procurement;
        simulation.procurement_profile = match market {
            Market::Input(_) if simulation.market_profiling("BAD_ECON_PROFILE_COMMERCIAL") => {
                Some(Procurement::new(simulation))
            }
            _ => None,
        };
        let initial_graphs = simulation.market_graphs.counts();
        (0..rounds).try_fold(MatchingState::Searching, |state, round| {
            match (state, self.provisioning, market, round + 1 == rounds) {
                (MatchingState::Searching, _, _, _)
                | (
                    MatchingState::Exhausted,
                    Provisioning::Standard,
                    Market::Consumer(Good::Coal | Good::Wood),
                    true,
                ) => {
                    simulation.matching_round = round;
                    simulation.market(market, Phase::ProvisionPurchase, trace, evidence)
                }
                (MatchingState::DeviceInput { capacity }, _, _, _) => {
                    simulation.matching_round = round;
                    simulation.continue_input(market, capacity)
                }
                _ => Ok(MatchingState::Exhausted),
            }
        })?;
        if self.provisioning == Provisioning::Standard
            && matches!(simulation.market_execution, super::MarketExecution::Grouped)
        {
            let recovery = economy::market::search::exchange::SellerRecovery::for_market(
                simulation.config.commercial_networks,
                market,
                rounds,
            );
            let measure = recovery == economy::market::search::exchange::SellerRecovery::Collect
                && simulation.market_profiling("BAD_ECON_PROFILE_RECOVERY");
            let graphs = simulation.market_graphs.counts();
            let buyers = recovery.prepare(simulation)?;
            let start = measure.then(std::time::Instant::now);
            if buyers > 0 {
                simulation.matching_round = rounds;
                simulation.device_market(market, Phase::ProvisionPurchase, trace, evidence)?;
            }
            if let Some(start) = start {
                let after = simulation.market_graphs.counts();
                eprintln!(
                    "RECOVERY day={} market={market:?} buyers={buyers} follow_host_ns={} graph_records={} graph_replays={} primary_records={} primary_replays={}",
                    simulation.day + 1,
                    if buyers > 0 {
                        start.elapsed().as_nanos()
                    } else {
                        0
                    },
                    after[0] - graphs[0],
                    after[1] - graphs[1],
                    graphs[0] - initial_graphs[0],
                    graphs[1] - initial_graphs[1]
                );
            }
        }
        if let (Some(profile), Market::Input(good)) =
            (simulation.procurement_profile.take(), market)
        {
            simulation.readback_bytes += profile.report(simulation, good)?.readback_bytes;
        }
        Ok(())
    }
}

impl Simulation {
    fn clear_bread_orders(&mut self, trace: Trace, evidence: &mut PhaseEvidence) -> Result<()> {
        self.matching_round = 0;
        let profile = self
            .market_profiling(STAPLE_HOUSEHOLDS_PROFILE)
            .then(|| HouseholdMarketOpen::capture(self))
            .transpose()?;
        let mut matching = MatchingState::Searching;
        while !matches!(matching, MatchingState::Exhausted) {
            matching = match matching {
                MatchingState::BreadOrders { capacity, queue } => {
                    self.continue_checkout(capacity, queue)?
                }
                _ => {
                    let state = self.device_market(
                        Market::Household,
                        Phase::ProvisionPurchase,
                        trace,
                        evidence,
                    )?;
                    self.matching_round += 1;
                    state
                }
            };
        }
        if let Some(profile) = profile {
            profile.report(self)?;
        }
        Ok(())
    }

    fn continue_checkout(
        &mut self,
        capacity: usize,
        queue: super::CheckoutQueue,
    ) -> Result<MatchingState> {
        use crate::simulation::{
            economy::{
                configuration::{CHECKOUT_BATCH_ROUNDS, CHECKOUT_CLOCK_START},
                market::orders,
                parameters::MarketClock,
            },
            runtime::profiling::MarketProfile,
        };
        let mut round = super::MarketRound::new(
            self,
            Market::Household,
            Phase::ProvisionPurchase,
            Trace::Discard,
            &MarketProfile::Disabled,
        )?;
        round.parameters.sort_count = capacity as u32;
        round.parameters.clock = MarketClock::Device;
        let mut clock = [0u32; CHECKOUT_BATCH_ROUNDS + 1];
        for rotation in &mut clock[1..] {
            *rotation = self
                .parameters(Phase::ProvisionPurchase, Market::Household, 0, round.count)?
                .settlement_rotation;
            self.matching_round += 1;
        }
        let table = crate::simulation::gpu::tensor::word_slice(
            &self.config.market_table,
            CHECKOUT_CLOCK_START,
            clock.len(),
        );
        self.device.write(&table, &clock);
        round.submit_checkout_continuation(self, queue)?;
        let filled = self
            .device
            .read_range(&self.control, orders::BREAD_FILLED_WORD, 1)?;
        self.readback_bytes += WORD_BYTES as u64;
        Ok(match filled[0] {
            0 => MatchingState::Exhausted,
            _ => MatchingState::BreadOrders { capacity, queue },
        })
    }

    pub(in crate::simulation) fn provision(
        &mut self,
        trace: Trace,
        evidence: &mut PhaseEvidence,
    ) -> Result<()> {
        use crate::simulation::runtime::profiling::commercial_stage;
        commercial_stage(self, "DailyBrokerAccounts", || {
            economy::market::search::exchange::begin_day(self)
        });
        commercial_stage(self, "FreightQuotes", || self.refresh_freight_quotes());
        commercial_stage(self, "WholesaleQuotes", || {
            economy::market::search::wholesale::publish(self.gpu())
        });
        self.freight_activity = match self.freight_activity {
            #[cfg(test)]
            FreightActivity::Unconditional => FreightActivity::Unconditional,
            _ => self.measure_freight_activity()?,
        };
        if std::env::var_os("BAD_ECON_PROFILE_GRAPHS").is_some() {
            eprintln!(
                "FREIGHT_ACTIVITY {} {:?}",
                self.day + 1,
                self.freight_activity
            );
        }
        if let (FreightActivity::Active, FreightExecution::Buffered, Trace::Discard) =
            (self.freight_activity, self.freight_execution, trace)
        {
            settlement::reserve_active_market(&self.device, &mut self.config)?;
        }
        let heating = self.config.heating_per_person;
        let availability = match self.freight_activity {
            FreightActivity::Dormant => railway::RouteAvailability::Dormant,
            _ => railway::RouteAvailability::Available,
        };
        let routing = self.config.railway.replace_route_availability(availability);
        let result = ProvisionMarket::sequence(&self.scenario)
            .into_iter()
            .filter(|request| match (request.market, request.provisioning) {
                (Market::Consumer(Good::Coal | Good::Wood), Provisioning::Minimum) => heating > 2,
                (Market::Consumer(Good::Coal | Good::Wood), _) => heating > 0,
                _ => true,
            })
            .try_for_each(|request| request.clear(self, trace, evidence));
        self.provisioning = Provisioning::Standard;
        if let (FreightExecution::Buffered, Trace::Discard) = (self.freight_execution, trace) {
            self.railways(RailStage::DormantDemand);
        }
        self.config.railway.replace_route_availability(routing);
        result?;
        let parameters = self.parameters(Phase::ProvisionPurchase, Market::Household, 0, 0)?;
        self.feedback_operation(
            EconomyStage::ApplyFeedback,
            self.metadata.actors.len(),
            &parameters,
        );
        economy::transport::cartage::dispatch(
            self.gpu(),
            &self.control,
            self.day as u32,
            self.scenario.config().seed,
            &self.searches.requests,
            &self.work.proposals,
        );
        let [feedback, cartage] = self.device.read_prefixes([
            (&self.work.feedback, FAULT_WORD + 1),
            (&self.control, CONTROL_WORDS),
        ])?;
        self.readback_bytes += ((feedback.len() + cartage.len()) * WORD_BYTES) as u64;
        self.record_market_result(*ControlLayout::new(&cartage)?, evidence)?;
        FaultFlags::read(&feedback)?.into_result()?;
        self.market_replay = MarketReplay::Reusable;
        Ok(())
    }
    fn measure_freight_activity(&mut self) -> Result<FreightActivity> {
        match self.scenario.config().railway.companies.len() {
            0 => Ok(FreightActivity::Dormant),
            _ => {
                let words = self.config.railway.operating_counts(&self.device)?;
                self.readback_bytes += (words.len() * WORD_BYTES) as u64;
                Ok(match words.into_iter().any(|word| word != 0) {
                    true => FreightActivity::Active,
                    false => FreightActivity::Dormant,
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::{
        Experiment, Field, RetailAccount, Scenario,
        enterprise::{EnterpriseModel, EnterpriseState},
    };

    #[test]
    fn brokered_input_pays_commission_and_records_the_direct_trade_on_gpu() -> Result<()> {
        use crate::domain::{
            FirmSeed, HouseholdSeed, Population, Position, Technique, commerce::*,
            enterprise::CommercialNetworks,
        };
        let mut config = Scenario::baseline(1, 42, Experiment::Baseline)?
            .config()
            .clone();
        config.commercial_networks = CommercialNetworks::Enabled;
        config.population = Some(Population {
            households: vec![HouseholdSeed {
                identity: 1,
                position: Position { x: 500, y: 500 },
                cash: 1000,
                inventories: [0; Good::COUNT],
                fatigue: 0,
            }],
            firms: [(2, Good::Tools), (3, Good::Tools), (4, Good::Cloth)]
                .into_iter()
                .map(|(identity, good)| FirmSeed {
                    identity,
                    good,
                    owner: 1,
                    position: Position { x: 500, y: 500 },
                    cash: 10000,
                    inventories: [0; Good::COUNT],
                    capacity: 1,
                    technique: Technique::new(60, 1, 10).expect("valid recipe"),
                    wage: 1,
                    price: 80,
                })
                .collect(),
        });
        config.distributors = [3]
            .into_iter()
            .map(|firm| crate::domain::enterprise::MerchantSite {
                firm,
                good: Good::Tools,
                handling_minutes: 60,
                units_per_shift: 1,
                reserve_days: 3,
                margin_per_mille: 100,
            })
            .collect();
        let scenario = Scenario::new(config)?;
        let seller = scenario.index_of(2).unwrap();
        let broker = scenario.index_of(3).unwrap();
        let buyer = scenario.index_of(4).unwrap();
        let mut initial = scenario.initial()?;
        let count = initial.actors.len();
        for firm in [seller, broker, buyer] {
            initial.set(
                Field::EnterpriseStatus,
                firm,
                EnterpriseState::Operating as u64,
            );
            initial.set(Field::FirstInput, firm, 0);
            initial.set(Field::SecondInput, firm, 0);
        }
        initial.set(Field::FirstInput, buyer, Good::Tools as u64);
        initial.set(Field::Tools, seller, 200);
        initial.set(
            Field::EnterpriseModel,
            broker,
            EnterpriseModel::Distributor as u64,
        );
        initial.set(Field::RetailOpen, broker, 100);
        initial.set(Field::Cash, broker, 0);
        initial.commercial_history =
            vec![0; (count - scenario.population_rows()) * PORTFOLIO_WORDS];
        let slot = (broker - scenario.population_rows()) * PORTFOLIO_WORDS + PORTFOLIO_HEADER;
        initial.commercial_history[slot..slot + RELATIONSHIP_WORDS].copy_from_slice(&[
            Good::Tools as u32,
            seller as u32,
            0,
            100,
            0,
            0,
            0,
        ]);
        let device = crate::simulation::tests::device(64)?;
        let mut simulation = Simulation::new(scenario.clone(), device.clone())?;
        device.write(
            &simulation
                .config
                .portfolio_buffer(crate::simulation::CopyDirection::Save)
                .unwrap(),
            &initial.commercial_history,
        );
        let ledger = crate::simulation::encode(&crate::simulation::gpu::tensor::state_values(
            &initial.values,
            count,
            simulation.config.state_stride as usize,
        ));
        device.write(&simulation.state, bytemuck::cast_slice(&ledger));
        simulation.day = 31 - buyer as u64;
        simulation.device_market(
            Market::Input(Good::Tools),
            Phase::ProvisionPurchase,
            Trace::Discard,
            &mut PhaseEvidence::default(),
        )?;
        let state = simulation.download()?;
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
        assert_eq!(relationship.supplier, 2);
        assert_eq!(relationship.trade_volume, activity.units);
        Ok(())
    }

    #[test]
    fn remote_members_share_capacity_and_pay_multiple_referrers_on_gpu() -> Result<()> {
        use crate::domain::{
            FirmSeed, HouseholdSeed, Population, Position, Technique, commerce::*,
            enterprise::CommercialNetworks,
        };
        let mut config = Scenario::baseline(1, 42, Experiment::Baseline)?
            .config()
            .clone();
        config.commercial_networks = CommercialNetworks::Enabled;
        config.firms = 6;
        config.wage = 1;
        let site = Position { x: 500, y: 500 };
        config.population = Some(Population {
            households: vec![HouseholdSeed {
                identity: 1,
                position: site,
                cash: 1000,
                inventories: [0; Good::COUNT],
                fatigue: 0,
            }],
            firms: [
                Good::Tools,
                Good::Tools,
                Good::Cloth,
                Good::Tools,
                Good::Cloth,
                Good::Tools,
            ]
            .into_iter()
            .enumerate()
            .map(|(slot, good)| FirmSeed {
                identity: slot as u64 + 2,
                good,
                owner: 1,
                position: match slot {
                    1 => Position { x: 150, y: 150 },
                    5 => Position { x: 850, y: 850 },
                    _ => site,
                },
                cash: 10000,
                inventories: [0; Good::COUNT],
                capacity: 1,
                technique: Technique::new(60, 1, 10).expect("valid recipe"),
                wage: 1,
                price: 80,
            })
            .collect(),
        });
        config.distributors = [3, 5, 7]
            .into_iter()
            .map(|firm| crate::domain::enterprise::MerchantSite {
                firm,
                good: Good::Tools,
                handling_minutes: 60,
                units_per_shift: 1,
                reserve_days: 3,
                margin_per_mille: 100,
            })
            .collect();
        let scenario = Scenario::new(config)?;
        let seller = scenario.index_of(2).unwrap();
        let broker = scenario.index_of(3).unwrap();
        let relay = scenario.index_of(5).unwrap();
        let parent = scenario.index_of(7).unwrap();
        let buyers = [scenario.index_of(4).unwrap(), scenario.index_of(6).unwrap()];
        let mut initial = scenario.initial()?;
        let actors = initial.actors.len();
        for firm in scenario.population_rows()..actors {
            initial.set(
                Field::EnterpriseStatus,
                firm,
                EnterpriseState::Operating as u64,
            );
            initial.set(Field::FirstInput, firm, 0);
            initial.set(Field::SecondInput, firm, 0);
        }
        for buyer in buyers {
            initial.set(Field::FirstInput, buyer, Good::Tools as u64);
            initial.set(Field::InputTicks, buyer, 5);
        }
        initial.set(Field::Tools, seller, 200);
        for venue in [broker, relay, parent] {
            initial.set(
                Field::EnterpriseModel,
                venue,
                EnterpriseModel::Distributor as u64,
            );
            initial.set(Field::Cash, venue, 0);
            initial.set(Field::RetailOpen, venue, 100);
        }
        initial.set(Field::RetailOpen, broker, 21);
        initial.commercial_history =
            vec![0; (actors - scenario.population_rows()) * PORTFOLIO_WORDS];
        let trade = Good::Tools as u32;
        for (buyer, counterparty, good) in [
            (parent, seller, trade),
            (relay, parent, trade + Good::COUNT as u32),
            (broker, relay, trade + Good::COUNT as u32),
            (buyers[0], broker, trade + Good::COUNT as u32),
            (buyers[1], broker, trade + Good::COUNT as u32),
        ] {
            let row = (buyer - scenario.population_rows()) * PORTFOLIO_WORDS;
            let at = row + PORTFOLIO_HEADER;
            initial.commercial_history[at..at + RELATIONSHIP_WORDS].copy_from_slice(&[
                good,
                counterparty as u32,
                0,
                100,
                0,
                0,
                0,
            ]);
            initial.commercial_history[row] = 41;
        }
        let device = crate::simulation::tests::device(64)?;
        let mut simulation = Simulation::new(scenario.clone(), device.clone())?;
        device.write(
            &simulation
                .config
                .portfolio_buffer(crate::simulation::CopyDirection::Save)
                .unwrap(),
            &initial.commercial_history,
        );
        let ledger = crate::simulation::encode(&crate::simulation::gpu::tensor::state_values(
            &initial.values,
            actors,
            simulation.config.state_stride as usize,
        ));
        device.write(&simulation.state, bytemuck::cast_slice(&ledger));
        simulation.day = 2;
        simulation.device_market(
            Market::Input(Good::Tools),
            Phase::ProvisionPurchase,
            Trace::Discard,
            &mut PhaseEvidence::default(),
        )?;
        let state = simulation.download()?;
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
    fn sparse_staple_orders_preserve_checkout_lottery_inventory_and_unfilled_demand_on_gpu()
    -> Result<()> {
        let scenario = Scenario::industrial(6145, 42, Experiment::Baseline)?;
        let mut initial = scenario.initial()?;
        let actors = initial.actors.len();
        let scenario_households = scenario.population_rows();
        let retail = scenario.fields() - RetailAccount::FIELDS;
        for actor in 0..actors {
            if initial.actors.at(actor).kind == 0 {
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
                initial.set(Field::EnterpriseModel, actor, EnterpriseModel::Store as u64);
                initial.set(
                    Field::EnterpriseStatus,
                    actor,
                    EnterpriseState::Operating as u64,
                );
                initial.set(Field::RetailOpen, actor, 20);
                initial.set(Field::Sales, actor, 0);
                initial.set(Field::Price, actor, price);
                initial.set(Field::Bread, actor, 3);
                initial.set(Field::Flour, actor, actor as u64 % 7);
                initial.set(Field::Grain, actor, 5);
                for good in [Good::Bread, Good::Flour, Good::Grain] {
                    initial.values[(retail + good as usize - 1) * actors + actor] = price;
                }
            }
        }
        let device = crate::simulation::tests::device(64)?;
        let mut actual = Simulation::new(scenario.clone(), device.clone())?;
        let mut reference = Simulation::new(scenario, device.clone())?;
        let ledger = crate::simulation::encode(&crate::simulation::gpu::tensor::state_values(
            &initial.values,
            actors,
            actual.config.state_stride as usize,
        ));
        for simulation in [&actual, &reference] {
            device.write(&simulation.state, bytemuck::cast_slice(&ledger));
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
                &device.read(&actual.work.feedback)?[CONTROL_WORDS..],
                &device.read(&reference.work.feedback)?[CONTROL_WORDS..]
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
