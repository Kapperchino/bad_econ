use crate::Simulation;
use bad_econ_compute::{
    parallel::ScanMode,
    system,
    system::{Config, Tiling, dispatch},
};
use bad_econ_domain::{
    CommercialAccount, Experiment, FirmSeed, HouseholdSeed, Identity, Market, PerGood, Phase,
    Population, Position, Row, Scenario, Technique,
    commerce::{
        PORTFOLIO_HEADER, PORTFOLIO_SLOTS, PORTFOLIO_WORDS, PREVIOUS_ORDERS, RELATIONSHIP_WORDS,
        SETTLED_ORDERS,
    },
    enterprise::{CommercialNetworks, MerchantSite},
};
use bad_econ_economy::{
    market::{
        exchange::{
            Trade, age_flows,
            desks::BrokerLabor,
            open_desks,
            relationships::{self, Connection},
        },
        search::quotes::SearchLanes,
    },
    prelude::*,
};
use bad_econ_world::tables::{actor, firm};

pub(crate) mod tests {
    use super::*;

    fn tools_market() -> anyhow::Result<Scenario> {
        let mut settings = Scenario::baseline(1, 42, Experiment::Baseline)?
            .config()
            .clone();
        settings.commercial_networks = CommercialNetworks::Enabled;
        settings.firms = 11;
        settings.coverage = 1;
        let site = Position { x: 500, y: 500 };
        let technique = Technique::new(60, 1, 10)?;
        let furniture = Technique::new(60, 20, 10)?;
        settings.population = Some(Population {
            households: vec![HouseholdSeed {
                identity: Identity(1),
                position: site,
                cash: 1000,
                inventories: PerGood::default(),
                fatigue: 0,
            }],
            firms: (2..=12)
                .map(|identity| {
                    let mut inventories = PerGood::default();
                    if identity < 8 {
                        inventories[Good::Tools] = 100;
                    }
                    FirmSeed {
                        identity: Identity(identity),
                        good: if identity > 10 {
                            Good::Furniture
                        } else {
                            Good::Tools
                        },
                        owner: Identity(1),
                        position: site,
                        cash: if (8..=10).contains(&identity) {
                            0
                        } else {
                            10000
                        },
                        inventories,
                        capacity: 1,
                        technique: if identity > 10 { furniture } else { technique },
                        wage: 1,
                        price: 300 - identity as u32 * 20,
                    }
                })
                .collect(),
        });
        settings.distributors = (8..=10)
            .map(|firm| MerchantSite {
                firm: Identity(firm),
                good: Good::Tools,
                handling_minutes: 60,
                units_per_shift: 1,
                reserve_days: 3,
                margin_per_mille: bad_econ_domain::PerMille::literal(100),
            })
            .collect();
        Scenario::new(settings)
    }

    #[derive(CubeType, CubeLaunch)]
    struct SettlePortfolioInput {
        config: EconomyConfig,
        tables: MarketTables,
        parameters: EconomyParameters,
        buyer: u32,
        trades: Words,
        #[cube(comptime)]
        lanes: SearchLanes,
    }

    #[system(threads)]
    fn settle_portfolio(input: Config<SettlePortfolioInput>) {
        let mut input = input.value;
        for row in 0..input.trades.len() / 3 {
            input.parameters.good = input.trades.get(row * 3);
            Trade {
                buyer: input.buyer,
                peer: input.trades.get(row * 3 + 1),
                quantity: ticks(1, 0),
                value: ticks(input.trades.get(row * 3 + 2), 0),
            }
            .remember(
                &input.config,
                &mut input.tables,
                &input.parameters,
                comptime!(Connection::Supplier),
                comptime!(input.lanes),
            );
        }
    }

    #[test]
    fn remembered_suppliers_preserve_eviction_ties_on_gpu() -> anyhow::Result<()> {
        let scenario = tools_market()?;
        let first = scenario.population_rows();
        let Row(buyer) = scenario.row_of(Identity(11)).unwrap();
        let peers = [2, 3, 4, 5, 6].map(|id| scenario.row_of(Identity(id)).unwrap().word());
        let mut opening = scenario.initial()?;
        opening.day = 90;
        let tools = Good::Tools as u32;
        let bread = Good::Bread as u32;
        let start = (buyer - first) * PORTFOLIO_WORDS + PORTFOLIO_HEADER;
        let at = |slot: usize| start + slot * RELATIONSHIP_WORDS;
        opening.commercial_history = vec![0; (opening.actors.len() - first) * PORTFOLIO_WORDS];
        for (slot, key, peer, day, weight) in [
            (0, Good::Cloth as u32, peers[0], 0, 500),
            (2, tools, peers[0], 90, 50),
            (3, tools, peers[1], 90, 50),
            (4, tools, peers[2], 90, 80),
            (31, tools, peers[3], 90, 100),
        ] {
            opening.commercial_history[at(slot)..at(slot + 1)]
                .copy_from_slice(&[key, peer, day, 1, 0, weight, 0]);
        }
        let mut expected = opening.commercial_history[start..at(PORTFOLIO_SLOTS)].to_vec();
        for (slot, words) in [
            (31, [tools, peers[3], 90, 2, 0, 101, 0]),
            (2, [tools, peers[4], 90, 1, 0, 50, 0]),
            (0, [bread, peers[4], 90, 2, 0, 7, 0]),
        ] {
            expected[slot * RELATIONSHIP_WORDS..(slot + 1) * RELATIONSHIP_WORDS]
                .copy_from_slice(&words);
        }
        let device = bad_econ_compute::testing::device(64)?;
        let trades = device.tensor(&[
            tools, peers[3], 1, tools, peers[4], 50, bread, peers[4], 3, bread, peers[4], 4,
        ]);
        for lanes in [SearchLanes::Single, SearchLanes::of(&device)] {
            let simulation =
                Simulation::from_state(scenario.clone(), opening.clone(), device.clone())?;
            dispatch::<_, SettlePortfolioInput>(
                &device,
                settle_portfolio,
                Tiling::whole(ITEMS, lanes.width() as usize, lanes.width()),
                |_| SettlePortfolioInputLaunch {
                    config: simulation.world.economy.config.launch(),
                    tables: simulation.world.economy.config.commercial_tables(),
                    parameters: EconomyParameters {
                        day: 90,
                        ..EconomyParameters::new(
                            ScanMode::new(&device),
                            Phase::ProvisionPurchase,
                            Market::Input(Good::Tools).into(),
                        )
                    }
                    .launch(),
                    buyer: buyer as u32,
                    trades: trades.buffer_arg(),
                    lanes,
                },
            );
            assert_eq!(
                device.read_range(
                    &simulation.world.economy.config.portfolios,
                    start,
                    expected.len()
                )?,
                expected,
                "{lanes:?}"
            );
        }
        Ok(())
    }

    #[derive(CubeType, CubeLaunch)]
    struct RecordMissInput {
        config: EconomyConfig,
        tables: MarketTables,
        owner: u32,
        peer: u32,
        good: u32,
    }

    #[system(threads)]
    fn record_miss(input: Config<RecordMissInput>) {
        let mut input = input.value;
        relationships::missed(
            &input.config,
            &mut input.tables,
            input.owner,
            input.peer,
            input.good,
            90,
        );
    }

    #[test]
    fn missed_shortfalls_ignore_peers_past_the_firm_rows_on_gpu() -> anyhow::Result<()> {
        use bad_econ_domain::commerce::{FAILED_DAY, FAILED_GOOD, FAILED_PEER};
        let scenario = tools_market()?;
        let first = scenario.population_rows();
        let Row(owner) = scenario.row_of(Identity(11)).unwrap();
        let device = bad_econ_compute::testing::device(64)?;
        let simulation = Simulation::new(scenario, device.clone())?;
        let portfolios = &simulation.world.economy.config.portfolios;
        let before = device.read(portfolios)?;
        let live = before.len() / 2;
        let peer = (first + live / PORTFOLIO_WORDS + 1) as u32;
        let tools = Good::Tools as u32;
        dispatch::<_, RecordMissInput>(&device, record_miss, Tiling::whole(ITEMS, 1, 1), |_| {
            RecordMissInputLaunch {
                config: simulation.world.economy.config.launch(),
                tables: simulation.world.economy.config.commercial_tables(),
                owner: owner as u32,
                peer,
                good: tools,
            }
        });
        let after = device.read(portfolios)?;
        let changed = after
            .iter()
            .zip(&before)
            .enumerate()
            .filter(|(_, (word, previous))| word != previous)
            .map(|(at, (&word, _))| (at, word))
            .collect::<Vec<_>>();
        let book = (owner - first) * PORTFOLIO_WORDS;
        assert!(peer > simulation.world.economy.config.actors);
        assert_eq!(
            changed,
            [
                (book + FAILED_GOOD, tools),
                (book + FAILED_PEER, peer),
                (book + FAILED_DAY, 91),
            ]
        );
        Ok(())
    }

    #[test]
    fn broker_without_merchandise_funds_shifts_from_anticipated_commission_on_gpu()
    -> anyhow::Result<()> {
        use bad_econ_domain::commerce::{EXPECTED_FEES, REQUESTED_ORDERS, REQUESTED_UNITS};
        let scenario = tools_market()?;
        let device = bad_econ_compute::testing::device(64)?;
        let Row(broker) = scenario.row_of(Identity(10)).unwrap();
        let first = scenario.population_rows();
        for (cash, fees, hires) in [(10_000, 1000, true), (10_000, 10, false), (0, 1000, false)] {
            let mut settings = scenario.config().clone();
            settings
                .population
                .as_mut()
                .unwrap()
                .firms
                .iter_mut()
                .find(|f| f.identity == Identity(10))
                .unwrap()
                .cash = cash;
            let scenario = Scenario::new(settings)?;
            let mut initial = scenario.initial()?;
            initial.commercial_history = vec![0; (initial.actors.len() - first) * PORTFOLIO_WORDS];
            let row = (broker - first) * PORTFOLIO_WORDS;
            initial.commercial_history[row + REQUESTED_UNITS] = 3;
            initial.commercial_history[row + REQUESTED_ORDERS] = 2;
            initial.commercial_history[row + EXPECTED_FEES] = fees;
            let mut simulation = Simulation::from_state(scenario.clone(), initial, device.clone())?;
            simulation.run_stage("plan_production")?;
            let state = simulation.download()?;
            assert_eq!(
                state.get(Field::Plan, broker) > 0,
                hires,
                "cash {cash}, fees {fees}"
            );
        }
        Ok(())
    }

    #[test]
    fn broker_rates_reflect_labor_costs_and_survive_a_move_on_gpu() -> anyhow::Result<()> {
        use bad_econ_compute::gpu::tensor::same_buffer;
        use bad_econ_domain::RetailAccount;
        let scenario = tools_market()?;
        let first = scenario.population_rows();
        let mut state = scenario.initial()?;
        let count = state.actors.len();
        let base = scenario.fields() - RetailAccount::FIELDS - CommercialAccount::FIELDS;
        state.commercial_history = vec![0; (count - first) * PORTFOLIO_WORDS];
        for (identity, orders, wage) in [(8, 1, 1), (9, 10, 1), (10, 10, 20)] {
            let Row(broker) = scenario.row_of(Identity(identity)).unwrap();
            let row = (broker - first) * PORTFOLIO_WORDS;
            state.commercial_history[row + SETTLED_ORDERS] = orders;
            state.commercial_history[row + bad_econ_domain::commerce::TURNOVER] = 96000;
            state.set(Field::RetailOpen, broker, 100);
            state.set(Field::Wage, broker, wage);
            state.values[(base + CommercialAccount::BrokerageUnits as usize) * count + broker] = 20;
            state.values[(base + CommercialAccount::Commission as usize) * count + broker] = 2400;
        }
        let device = bad_econ_compute::testing::device(64)?;
        let mut simulation =
            Simulation::from_state(scenario.clone(), state.clone(), device.clone())?;
        open_desks(&simulation.world.hosted()?);
        let live = simulation.world.economy.config.portfolios.clone();
        let quotes = simulation.world.economy.config.price_table.clone();
        let Row(broker) = scenario.row_of(Identity(9)).unwrap();
        let mut actor = state.actors.at(broker);
        actor.position = Position { x: 100, y: 100 };
        state.actors.set(broker, actor);
        simulation
            .world
            .economy
            .config
            .relocate_brokers(&device, &state);
        assert!(same_buffer(
            &live,
            &simulation.world.economy.config.portfolios
        ));
        assert!(same_buffer(
            &quotes,
            &simulation.world.economy.config.price_table
        ));
        let history = device.read(&simulation.world.economy.config.portfolios)?;
        let rates = [8, 9, 10].map(|id| {
            history[(scenario.row_of(Identity(id)).unwrap().0 - first) * PORTFOLIO_WORDS]
        });
        assert_eq!(rates, [22, 22, 57]);
        let config = &simulation.world.economy.config;
        assert_eq!(
            device.read(&config.broker_table)?,
            config.broker_directory.actors.as_ref()
        );
        assert_eq!(
            config.broker_directory.actors.as_ref(),
            [9, 8, 10].map(|id| scenario.row_of(Identity(id)).unwrap().word())
        );
        Ok(())
    }

    #[test]
    fn steady_broker_costs_converge_and_idle_days_preserve_the_rate_on_gpu() -> anyhow::Result<()> {
        use bad_econ_compute::gpu::tensor::word_slice;
        use bad_econ_domain::commerce::{REFERRAL_EXPENSE, TURNOVER};
        let mut config = tools_market()?.config().clone();
        config.distributors[0].handling_minutes = 3;
        config.distributors[0].units_per_shift = 2;
        let scenario = Scenario::new(config)?;
        let Row(broker) = scenario.row_of(Identity(8)).unwrap();
        let row = (broker - scenario.population_rows()) * PORTFOLIO_WORDS;
        let mut state = scenario.initial()?;
        state.set(Field::Wage, broker, 10);
        state.set(Field::RetailMargin, broker, 100);
        state.set(Field::RetailOpen, broker, 100);
        let field = scenario
            .layout()
            .column(bad_econ_domain::LayoutColumn::Commercial(
                CommercialAccount::BrokerageUnits,
            ));
        let device = bad_econ_compute::testing::device(64)?;
        let simulation = Simulation::from_state(scenario, state, device.clone())?;
        let history = &simulation.world.economy.config.portfolios;
        let units = word_slice(
            &simulation.world.economy.state,
            2 * simulation
                .world
                .economy
                .config
                .shape()
                .cell(field, broker)
                .expect("brokers are firms"),
            2,
        );
        let mut previous = 25u32;
        for _ in 0..24 {
            device.write(&word_slice(history, row + SETTLED_ORDERS, 2), &[10, 10]);
            device.write(&word_slice(history, row + TURNOVER, 2), &[24000, 0]);
            device.write(&word_slice(history, row + REFERRAL_EXPENSE, 2), &[30, 0]);
            device.write(&units, &[60, 0]);
            open_desks(&simulation.world.hosted()?);
            let rate = device.read_range(history, row, 1)?[0];
            assert!((previous..=55).contains(&rate), "{previous} -> {rate}");
            previous = rate;
        }
        assert_eq!(previous, 55);
        open_desks(&simulation.world.hosted()?);
        assert_eq!(device.read_range(history, row, 1)?, [55]);
        assert_eq!(device.read_range(history, row + TURNOVER, 4)?, [0; 4]);
        Ok(())
    }

    #[derive(CubeType, CubeLaunch)]
    struct DeskUnitsInput {
        config: EconomyConfig,
        tables: MarketTables,
        state: Words,
        broker: u32,
        day: u32,
        units: Words,
    }

    #[system(threads)]
    #[access(reads(
        Actor::basic_labor_minutes,
        Actor::basic_output_ticks,
        Actor::retail_open,
        Actor::sales,
        Firm::brokerage
    ))]
    fn measure_desk_units(input: Config<DeskUnitsInput>) {
        let mut input = input.value;
        let ledger = Ledger::new(&input.state, &input.config);
        let units = BrokerLabor::of(&input.tables, &ledger, input.broker).units(
            &input.config,
            &input.tables,
            input.broker,
            input.day,
        );
        input.units.set(0u32, units);
    }

    fn desk_units(simulation: &Simulation, broker: usize) -> anyhow::Result<u32> {
        let device = &simulation.world.device;
        let units = device.empty(1);
        dispatch::<_, DeskUnitsInput>(
            device,
            measure_desk_units,
            Tiling::whole(ITEMS, 1, 1),
            |_| DeskUnitsInputLaunch {
                config: simulation.world.economy.config.launch(),
                tables: simulation.world.economy.config.commercial_tables(),
                state: simulation.world.economy.state.buffer_arg(),
                broker: broker as u32,
                day: simulation.world.clock.day as u32,
                units: units.buffer_arg(),
            },
        );
        Ok(device.read(&units)?[0])
    }

    #[test]
    fn idle_broker_closes_the_desk_and_tests_a_lower_rate_each_week_on_gpu() -> anyhow::Result<()> {
        use bad_econ_compute::gpu::tensor::word_slice;
        use bad_econ_domain::commerce::{QUIET_DAYS, TURNOVER};
        let scenario = tools_market()?;
        let Row(broker) = scenario.row_of(Identity(10)).unwrap();
        let first = scenario.population_rows();
        let row = (broker - first) * PORTFOLIO_WORDS;
        let mut initial = scenario.initial()?;
        initial.commercial_history = vec![0; (initial.actors.len() - first) * PORTFOLIO_WORDS];
        initial.commercial_history[row + PREVIOUS_ORDERS] = 1;
        initial.set(Field::RetailOpen, broker, 100);
        let device = bad_econ_compute::testing::device(64)?;
        let mut simulation = Simulation::from_state(scenario, initial, device.clone())?;
        for _ in 0..14 {
            open_desks(&simulation.world.hosted()?);
        }
        let history = simulation.world.economy.config.portfolios.clone();
        assert_eq!(device.read_range(&history, row + QUIET_DAYS, 1)?, [14]);
        assert!(device.read_range(&history, row, 1)?[0] < 25);
        simulation.world.clock.day = ((broker + 1) % 7) as u64;
        assert_eq!(desk_units(&simulation, broker)?, 0);
        simulation.world.clock.day = (broker % 7) as u64;
        assert!(desk_units(&simulation, broker)? > 0);
        device.write(&word_slice(&history, row + TURNOVER, 2), &[10000, 0]);
        open_desks(&simulation.world.hosted()?);
        assert_eq!(device.read_range(&history, row + QUIET_DAYS, 1)?, [0]);
        Ok(())
    }

    #[test]
    fn household_supply_history_decays_on_gpu_and_survives_rollback_and_restore()
    -> anyhow::Result<()> {
        use bad_econ_domain::commerce::{FLOW_WORDS, HOUSEHOLD_FLOW_WORDS};
        use bad_econ_economy::recovery::CopyDirection;

        let mut settings = tools_market()?.config().clone();
        settings.population.as_mut().unwrap().households[0].inventories[Good::Bread] = 100;
        let scenario = Scenario::new(settings)?;
        let mut opening = scenario.initial()?;
        let homes = scenario.population_rows();
        let firms = opening.actors.len() - homes;
        let tail = firms * PORTFOLIO_WORDS;
        opening.commercial_history = vec![0; tail + homes * HOUSEHOLD_FLOW_WORDS];
        opening.commercial_history[tail + FLOW_WORDS..tail + HOUSEHOLD_FLOW_WORDS]
            .copy_from_slice(&[0, 40, 0, 20, 0]);
        let device = bad_econ_compute::testing::device(64)?;
        let mut sim = Simulation::from_state(scenario, opening.clone(), device.clone())?;
        sim.world.clock.day = 1;
        let parameters = sim.markets_ref().context().first_round_parameters(
            Phase::ProvisionPurchase,
            Market::Input(Good::Bread),
            sim.world.economy.config.actors as usize,
        )?;
        age_flows(&sim.world.hosted()?, &parameters);
        let updated = sim.download()?.commercial_history;
        assert_eq!(&updated[tail + FLOW_WORDS..], &[1, 20, 0, 10, 0]);
        let checkpoint = sim.checkpoint()?;
        let mut restored = Simulation::from_checkpoint(checkpoint, device)?;
        assert_eq!(
            restored.download()?.commercial_history,
            opening.commercial_history
        );
        sim.transfer().copy_audited(CopyDirection::Restore)?;
        assert_eq!(
            sim.download()?.commercial_history,
            opening.commercial_history
        );
        Ok(())
    }

    #[derive(CubeType, CubeLaunch)]
    struct DeskWorkloadsInput {
        minutes: Words,
    }

    #[system(threads)]
    fn desk_workloads(input: Config<DeskWorkloadsInput>) {
        let mut input = input.value;
        let opening = BrokerLabor {
            capacity: 100,
            prior_orders: 0,
            minutes: 1,
            output: 1,
        };
        let shared = BrokerLabor {
            capacity: 100,
            prior_orders: 1,
            minutes: 60,
            output: 1,
        };
        input.minutes.set(0u32, opening.administration(1) as u32);
        input.minutes.set(1u32, shared.administration(44) as u32);
        input.minutes.set(2u32, shared.administration(45) as u32);
    }

    #[test]
    fn the_first_order_opens_the_desk_and_later_rounds_share_the_setup_on_gpu() -> anyhow::Result<()>
    {
        let device = bad_econ_compute::testing::device(64)?;
        let minutes = device.empty(3);
        dispatch::<_, DeskWorkloadsInput>(
            &device,
            desk_workloads,
            Tiling::whole(ITEMS, 1, 1),
            |_| DeskWorkloadsInputLaunch {
                minutes: minutes.buffer_arg(),
            },
        );
        assert_eq!(device.read(&minutes)?, [16, 0, 1]);
        Ok(())
    }
}
