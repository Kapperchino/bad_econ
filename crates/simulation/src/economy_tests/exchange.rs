use bad_econ_compute::system::Kernel;
use bad_econ_compute::system::System;
use bad_econ_compute::system::Tiling;
use bad_econ_domain::CommercialAccount;
use bad_econ_domain::commerce::PORTFOLIO_SLOTS;
use bad_econ_domain::commerce::SETTLED_ORDERS;
use bad_econ_domain::enterprise::CommercialNetworks;
use bad_econ_economy::configuration::Configuration;
use bad_econ_economy::flags::SEARCHES_WORD;
use bad_econ_economy::market::search::exchange::allocation::RequestTotals;
use bad_econ_economy::market::search::exchange::commissions::SellerRecovery;
use bad_econ_economy::market::search::exchange::commissions::begin_day;
use bad_econ_economy::market::search::exchange::geography::locate_customers;
use bad_econ_economy::market::search::exchange::labor::*;
use bad_econ_economy::market::search::exchange::layout::*;
use bad_econ_economy::market::search::exchange::listings::*;
use bad_econ_economy::market::search::exchange::masks::restore_topology;
use bad_econ_economy::market::search::exchange::masks::*;
use bad_econ_economy::market::search::exchange::quotes::Propagation;
use bad_econ_economy::market::search::exchange::relationships::Relationship;
use bad_econ_economy::market::search::exchange::relationships::Trade;
use bad_econ_economy::market::search::exchange::requests::mark;
use bad_econ_economy::market::search::exchange::reservation::*;
use bad_econ_economy::market::search::exchange::*;
use bad_econ_economy::market::search::stage::ExchangeStep;
use bad_econ_economy::market::search::stage::SearchStage;
use bad_econ_economy::market::search::stage::StatusReset;
use bad_econ_economy::market::search::*;
use bad_econ_economy::prelude::*;
use bad_econ_economy::stage::EconomyStage;

pub(crate) mod tests {
    use super::commissions::post_commissions;
    use super::*;
    use crate::Simulation;
    use bad_econ_compute::storage::flags::CONTROL_WORDS;
    use bad_econ_compute::system::Partitioning;
    use bad_econ_domain::{
        Experiment, FirmSeed, HouseholdSeed, Market, PerGood, Phase, PhaseEvidence, Population,
        Position, Scenario, Technique,
        commerce::{PORTFOLIO_HEADER, PORTFOLIO_WORDS, PREVIOUS_ORDERS, RELATIONSHIP_WORDS},
        enterprise::MerchantSite,
    };
    use bad_econ_domain::{Identity, Row};
    use bad_econ_economy::market::search::quotes::SearchLanes;

    #[derive(CubeType, CubeLaunch)]
    struct QuoteQuantitiesInput {
        inputs: Words,
        amounts: Words,
    }

    struct QuoteQuantities;

    #[cube]
    impl Kernel for QuoteQuantities {
        type Input = QuoteQuantitiesInput;

        fn execute(mut input: QuoteQuantitiesInput, space: &Partitioning) {
            for group in space {
                for unit in &group {
                    let members = Members::of(space, &unit);
                    let slot = members.item;
                    if slot < input.amounts.len() {
                        let row = slot * 6;
                        let cash = ticks(input.inputs.get(row + 3), input.inputs.get(row + 4));
                        let stock = ticks(input.inputs.get(row + 5), 0);
                        input.amounts.set(
                            slot,
                            funded_quantity(
                                input.inputs.get(row),
                                input.inputs.get(row + 1),
                                input.inputs.get(row + 2),
                                cash,
                                stock,
                            )
                            .extract(LOW_WORD),
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn broker_funding_preserves_rounded_commissions_and_wide_budgets_on_gpu() -> anyhow::Result<()>
    {
        let device = bad_econ_compute::testing::device(64)?;
        let mut inputs = Vec::new();
        let mut expected = Vec::new();
        for (ask, rate, budget, cash, stock) in [
            (1u32, 150u32, 1u32, 7u64, 100u32),
            (1, 150, 1, 8, 100),
            (117, 35, 123, 0, 20),
            (117, 35, 123, 100_000, 20),
            (100, 0, 103, 102, 10),
            (5_000_000, 100, 6_000_000, 4_000_000, 10),
            (980, 150, 1000, u64::from(u32::MAX) * 10, u32::MAX),
            (1_000_000_000, 150, 1_100_000_000, u64::MAX / 500, u32::MAX),
            (100, 1500, 101, 50_000, 1000),
        ] {
            inputs.extend([ask, rate, budget, cash as u32, (cash >> 32) as u32, stock]);
            let scale = u128::from(POLICY_SCALE);
            let price = u128::from(budget) * scale + u128::from(ask) * u128::from(rate);
            let affordable = ((u128::from(cash) + 1) * scale - 1) / price;
            expected.push(affordable.min(u128::from(stock)) as u32);
        }
        let output = device.empty(expected.len());
        QuoteQuantities::launch_tiled(
            &device,
            Tiling::whole(ITEMS, expected.len(), device.workgroup()),
            |_| QuoteQuantitiesInputLaunch {
                inputs: (device.tensor(&inputs)).buffer_arg(),
                amounts: output.buffer_arg(),
            },
        );
        assert_eq!(device.read(&output)?, expected);
        Ok(())
    }

    #[derive(CubeType, CubeLaunch)]
    struct SettlePortfolioInput {
        config: EconomyConfig,
        tables: MarketTables,
        buyer: u32,
        trades: Words,
    }

    struct SettlePortfolio;

    #[cube]
    impl Kernel for SettlePortfolio {
        type Input = SettlePortfolioInput;

        fn execute(mut input: SettlePortfolioInput, space: &Partitioning) {
            for group in space {
                for _unit in &group {
                    refresh_topology(&input.config, &mut input.tables, input.buyer);
                    for row in 0..input.trades.len() / 3 {
                        let trade = Trade {
                            buyer: input.buyer,
                            day: 90,
                            quantity: ticks(1, 0),
                            value: ticks(input.trades.get(row * 3 + 2), 0),
                        };
                        Relationship::record(
                            &input.config,
                            &mut input.tables,
                            &trade,
                            input.trades.get(row * 3 + 1),
                            input.trades.get(row * 3),
                            comptime!(SearchLanes::Single),
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn indexed_settlement_preserves_eviction_ties_and_dirty_portfolio_updates_on_gpu()
    -> anyhow::Result<()> {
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
        let simulation = Simulation::from_state(scenario, opening, device.clone())?;
        let trades = device.tensor(&[
            tools, peers[3], 1, tools, peers[4], 50, bread, peers[4], 3, bread, peers[4], 4,
        ]);
        SettlePortfolio::launch_tiled(&device, Tiling::whole(ITEMS, 1, 1), |_| {
            SettlePortfolioInputLaunch {
                config: simulation.world.economy.config.launch(),
                tables: simulation.world.economy.config.commercial_tables(),
                buyer: buyer as u32,
                trades: trades.buffer_arg(),
            }
        });
        assert_eq!(
            device.read_range(
                &simulation.world.economy.config.portfolios,
                start,
                expected.len()
            )?,
            expected
        );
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

    struct RecordMiss;

    #[cube]
    impl Kernel for RecordMiss {
        type Input = RecordMissInput;

        fn execute(mut input: RecordMissInput, space: &Partitioning) {
            for group in space {
                for _unit in &group {
                    relationships::missed(
                        &input.config,
                        &mut input.tables,
                        input.owner,
                        input.peer,
                        input.good,
                        90,
                    );
                }
            }
        }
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
        RecordMiss::launch_tiled(&device, Tiling::whole(ITEMS, 1, 1), |_| {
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
    fn topology_invalidation_stays_inside_a_price_table_without_exchange_rows_on_gpu()
    -> anyhow::Result<()> {
        let mut settings = Scenario::industrial(64, 42, Experiment::Baseline)?
            .config()
            .clone();
        settings.commercial_networks = CommercialNetworks::Disabled;
        let scenario = Scenario::new(settings)?;
        let households = scenario.population_rows();
        let firms = scenario.actors() - households;
        let mut simulation = Simulation::new(scenario, bad_econ_compute::testing::device(64)?)?;
        let device = simulation.world.device.clone();
        let table = device.read(&simulation.world.economy.config.price_table)?;
        let guard =
            vec![0xA5A5_A5A5u32; super::words(CommercialNetworks::Enabled, firms, households)];
        let padded = device.tensor(&[table.as_slice(), guard.as_slice()].concat());
        simulation.world.economy.config.price_table =
            bad_econ_compute::gpu::tensor::word_slice(&padded, 0, table.len());
        restore_topology(&simulation.world);
        assert!(firms > 0);
        assert_eq!(device.read(&padded)?[table.len()..], guard);
        Ok(())
    }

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

    #[test]
    fn forwarded_listings_keep_the_four_best_suppliers_across_portfolio_orders_on_gpu()
    -> anyhow::Result<()> {
        let device = bad_econ_compute::testing::device(64)?;
        let good = Good::Tools as u32;
        for (partners, member) in [([8, 9], None), ([9, 8], None), ([8, 9], Some(11))] {
            let mut settings = tools_market()?.config().clone();
            if let Some(customer) = member {
                for firm in &mut settings.population.as_mut().unwrap().firms {
                    firm.price = 160;
                    if [6, 7, customer].contains(&firm.identity.0) {
                        firm.position = Position { x: 600, y: 500 };
                    }
                }
            }
            let scenario = Scenario::new(settings)?;
            let mut initial = scenario.initial()?;
            let first = scenario.population_rows();
            let Row(hub) = scenario.row_of(Identity(10)).unwrap();
            let count = initial.actors.len();
            let mut history = vec![0; (count - first) * PORTFOLIO_WORDS];
            let mut link = |buyer, slot: usize, peer, code| {
                let row = (scenario.row_of(Identity(buyer)).unwrap().0 - first) * PORTFOLIO_WORDS
                    + PORTFOLIO_HEADER
                    + slot * RELATIONSHIP_WORDS;
                history[row..row + RELATIONSHIP_WORDS].copy_from_slice(&[
                    code,
                    scenario.row_of(Identity(peer)).unwrap().word(),
                    0,
                    100,
                    0,
                    10000,
                    0,
                ]);
            };
            for (slot, seller) in (2..6).enumerate() {
                link(8, slot, seller, good);
            }
            for (slot, seller) in (6..8).enumerate() {
                link(9, slot, seller, good);
            }
            for (slot, peer) in partners.into_iter().enumerate() {
                link(10, slot, peer, good + Good::COUNT as u32);
            }
            if let Some(customer) = member {
                link(customer, 0, 10, good + Good::COUNT as u32);
            }
            initial.commercial_history = history;
            for broker in 8..=10 {
                initial.set(
                    Field::RetailOpen,
                    scenario.row_of(Identity(broker)).unwrap().0,
                    100,
                );
            }
            let mut simulation =
                Simulation::from_state(scenario.clone(), initial.clone(), device.clone())?;
            simulation.markets().clearing().device_market(
                bad_econ_economy::trade::MarketTurn::standard(
                    Market::Input(Good::Tools),
                    Phase::ProvisionPurchase,
                    crate::Trace::Discard,
                    bad_econ_economy::trade::MatchingRound::FIRST,
                ),
                &mut PhaseEvidence::default(),
            )?;
            let config = &simulation.world.economy.config;
            let ids = &config.broker_directory.actors;
            let slot = ids.iter().position(|&actor| actor == hub as u32).unwrap();
            let first = BrokerTable::of(config).route_books(Good::Tools).start;
            let words = device.read_range(
                &config.broker_table,
                first + ids.len() * DIRECT_LISTINGS * Route::WORDS,
                ids.len() * DIRECT_LISTINGS * Route::WORDS,
            )?;
            let mut suppliers: Vec<_> = words
                .chunks_exact(ids.len() * Route::WORDS)
                .map(|listing| listing[slot] as usize)
                .collect();
            suppliers.sort_unstable();
            let expected = match member {
                Some(_) => [2, 3, 6, 7],
                None => [4, 5, 6, 7],
            }
            .map(|id| scenario.row_of(Identity(id)).unwrap().0);
            assert_eq!(suppliers, expected);
        }
        Ok(())
    }

    #[test]
    fn clean_referrals_are_reused_and_inventory_changes_invalidate_downstream_routes_on_gpu()
    -> anyhow::Result<()> {
        use bad_econ_compute::gpu::tensor::word_slice;
        let scenario = tools_market()?;
        let mut seed = scenario.initial()?;
        let first = scenario.population_rows();
        let Row(source) = scenario.row_of(Identity(7)).unwrap();
        let Row(origin) = scenario.row_of(Identity(8)).unwrap();
        let Row(relay) = scenario.row_of(Identity(9)).unwrap();
        let Row(hub) = scenario.row_of(Identity(10)).unwrap();
        let good = Good::Tools as u32;
        seed.commercial_history = vec![0; (seed.actors.len() - first) * PORTFOLIO_WORDS];
        for (owner, peer, key) in [
            (origin, source, good),
            (relay, origin, good + Good::COUNT as u32),
            (hub, relay, good + Good::COUNT as u32),
        ] {
            seed.set(Field::RetailOpen, owner, 100);
            let at = (owner - first) * PORTFOLIO_WORDS + PORTFOLIO_HEADER;
            seed.commercial_history[at..at + RELATIONSHIP_WORDS].copy_from_slice(&[
                key,
                peer as u32,
                0,
                100,
                0,
                0,
                0,
            ]);
        }
        let device = bad_econ_compute::testing::device(64)?;
        let sim = Simulation::from_state(scenario, seed, device.clone())?;
        let update = || -> anyhow::Result<()> {
            for stage in [
                SearchStage::Exchange(ExchangeStep::Reset),
                SearchStage::Exchange(ExchangeStep::List),
                SearchStage::Exchange(ExchangeStep::Share(Propagation::First)),
                SearchStage::Exchange(ExchangeStep::Share(Propagation::Second)),
                SearchStage::Exchange(ExchangeStep::Share(Propagation::Third)),
            ] {
                profile_stage(&sim, stage)?;
            }
            Ok(())
        };
        let field = |actor, field: BrokerField| {
            device
                .read_range(
                    &sim.world.economy.config.broker_table,
                    broker_offset(&sim.world.economy.config, actor as u32) + field as usize,
                    1,
                )
                .map(|v| v[0])
        };
        update()?;
        let listed = field(hub, BrokerField::Listings)?;
        assert_ne!(listed, 0);
        update()?;
        assert_eq!(field(hub, BrokerField::FirstDirty)?, 0);
        assert_eq!(field(hub, BrokerField::SecondDirty)?, 0);
        assert_eq!(field(hub, BrokerField::Listings)?, listed);
        let stock = word_slice(
            &sim.world.economy.state,
            2 * (Good::Tools as usize * sim.world.economy.config.state_stride as usize + source),
            2,
        );
        device.write(&stock, &[0, 0]);
        update()?;
        assert_ne!(
            field(hub, BrokerField::FirstDirty)? | field(hub, BrokerField::SecondDirty)?,
            0
        );
        assert_eq!(field(hub, BrokerField::Listings)?, 0);
        device.write(&stock, &[50, 0]);
        update()?;
        assert_eq!(field(hub, BrokerField::Listings)?, listed);
        Ok(())
    }

    #[test]
    fn direct_purchase_leaves_the_broker_free_for_a_new_customer_in_the_same_round_on_gpu()
    -> anyhow::Result<()> {
        let scenario = tools_market()?;
        let mut initial = scenario.initial()?;
        let first = scenario.population_rows();
        let Row(known) = scenario.row_of(Identity(11)).unwrap();
        let Row(newcomer) = scenario.row_of(Identity(12)).unwrap();
        let Row(broker) = scenario.row_of(Identity(10)).unwrap();
        let Row(source) = scenario.row_of(Identity(2)).unwrap();
        let Row(cheapest) = scenario.row_of(Identity(7)).unwrap();
        let trade = Good::Tools as u32;
        initial.set(Field::RetailOpen, broker, 21);
        initial.commercial_history = vec![0; (initial.actors.len() - first) * PORTFOLIO_WORDS];
        for (buyer, peer, key) in [
            (broker, source, trade),
            (known, broker, trade + Good::COUNT as u32),
        ] {
            let at = (buyer - first) * PORTFOLIO_WORDS + PORTFOLIO_HEADER;
            initial.commercial_history[at..at + RELATIONSHIP_WORDS].copy_from_slice(&[
                key,
                peer as u32,
                0,
                100,
                0,
                10000,
                0,
            ]);
        }
        let device = bad_econ_compute::testing::device(64)?;
        let mut simulation = Simulation::from_state(scenario.clone(), initial.clone(), device)?;
        simulation.world.clock.day = (known % 2) as u64;
        simulation.markets().clearing().device_market(
            bad_econ_economy::trade::MarketTurn::standard(
                Market::Input(Good::Tools),
                Phase::ProvisionPurchase,
                crate::Trace::Discard,
                bad_econ_economy::trade::MatchingRound::FIRST,
            ),
            &mut PhaseEvidence::default(),
        )?;
        let state = simulation.download()?;
        for buyer in [known, newcomer] {
            assert_eq!(state.get(Field::Transit, buyer), 20);
        }
        assert_eq!(state.get(Field::Sales, cheapest), 20);
        assert_eq!(state.get(Field::Sales, source), 20);
        assert_eq!(state.brokerage(&scenario, broker).unwrap().units, 20);
        assert_eq!(
            initial.get(Field::Cash, known) - state.get(Field::Cash, known),
            20 * initial.get(Field::Price, cheapest)
        );
        Ok(())
    }

    #[test]
    fn contested_cached_orders_retry_without_displacing_a_full_direct_fill_on_gpu()
    -> anyhow::Result<()> {
        let scenario = tools_market()?;
        let first = scenario.population_rows();
        let Row(broker) = scenario.row_of(Identity(10)).unwrap();
        let Row(seller) = scenario.row_of(Identity(7)).unwrap();
        let Row(backup) = scenario.row_of(Identity(2)).unwrap();
        let buyers = [
            scenario.row_of(Identity(11)).unwrap().0,
            scenario.row_of(Identity(12)).unwrap().0,
        ];
        let good = Good::Tools as u32;
        let device = bad_econ_compute::testing::device(64)?;
        for capacity in [20, 25] {
            let mut initial = scenario.initial()?;
            initial.set(Field::RetailOpen, broker, capacity + 1);
            initial.commercial_history = vec![0; (initial.actors.len() - first) * PORTFOLIO_WORDS];
            for (buyer, slot, peer, code) in [
                (broker, 0, seller, good),
                (buyers[0], 0, broker, good + Good::COUNT as u32),
                (buyers[1], 0, broker, good + Good::COUNT as u32),
                (buyers[0], 1, backup, good),
                (buyers[1], 1, backup, good),
            ] {
                let at = (buyer - first) * PORTFOLIO_WORDS
                    + PORTFOLIO_HEADER
                    + slot * RELATIONSHIP_WORDS;
                initial.commercial_history[at..at + RELATIONSHIP_WORDS].copy_from_slice(&[
                    code,
                    peer as u32,
                    0,
                    100,
                    0,
                    10000,
                    0,
                ]);
            }
            for buyer in buyers {
                initial.set(Field::Wage, buyer, 100);
            }
            let mut simulation =
                Simulation::from_state(scenario.clone(), initial.clone(), device.clone())?;
            simulation.markets().clearing().device_market(
                bad_econ_economy::trade::MarketTurn::standard(
                    Market::Input(Good::Tools),
                    Phase::ProvisionPurchase,
                    crate::Trace::Discard,
                    bad_econ_economy::trade::MatchingRound::FIRST,
                ),
                &mut PhaseEvidence::default(),
            )?;
            let counts = device.read_range(
                &simulation.world.economy.config.price_table,
                PriceTable::of(&simulation.world.economy.config).counter(Counter::Discoveries),
                2,
            )?;
            assert_eq!(
                counts,
                [0, 1],
                "initial discoveries and retries for capacity {capacity}"
            );
            let state = simulation.download()?;
            assert_eq!(state.get(Field::Sales, seller), 40);
            for buyer in buyers {
                assert_eq!(state.get(Field::Transit, buyer), 20);
            }
            assert_eq!(state.brokerage(&scenario, broker).unwrap().units, 20);
            let spent: u64 = buyers
                .into_iter()
                .map(|buyer| initial.get(Field::Cash, buyer) - state.get(Field::Cash, buyer))
                .sum();
            let ask = initial.get(Field::Price, seller);
            assert_eq!(spent, 40 * ask + 20 * ask * 25 / 1000);
        }
        Ok(())
    }

    #[test]
    fn seller_partial_shipment_reprices_fees_and_releases_broker_labor_on_gpu() -> anyhow::Result<()>
    {
        let mut settings = tools_market()?.config().clone();
        settings.food = Some(bad_econ_domain::food::FoodPolicy {
            income: bad_econ_domain::food::FoodIncome::PurchasingPower,
            ..Default::default()
        });
        settings
            .population
            .as_mut()
            .unwrap()
            .firms
            .iter_mut()
            .find(|f| f.identity == Identity(7))
            .unwrap()
            .inventories[Good::Tools] = 25;
        let scenario = Scenario::new(settings)?;
        let device = bad_econ_compute::testing::device(64)?;
        let first = scenario.population_rows();
        let Row(seller) = scenario.row_of(Identity(7)).unwrap();
        let Row(broker) = scenario.row_of(Identity(10)).unwrap();
        let buyers = [
            scenario.row_of(Identity(11)).unwrap().0,
            scenario.row_of(Identity(12)).unwrap().0,
        ];
        let good = Good::Tools as u32;
        let mut initial = scenario.initial()?;

        initial.set(Field::RetailOpen, broker, 60);
        initial.commercial_history = vec![0; (initial.actors.len() - first) * PORTFOLIO_WORDS];
        for (owner, peer, key) in [
            (broker, seller, good),
            (buyers[0], broker, good + Good::COUNT as u32),
            (buyers[1], broker, good + Good::COUNT as u32),
        ] {
            let row = (owner - first) * PORTFOLIO_WORDS + PORTFOLIO_HEADER;
            initial.commercial_history[row..row + RELATIONSHIP_WORDS].copy_from_slice(&[
                key,
                peer as u32,
                0,
                100,
                0,
                10000,
                0,
            ]);
            initial.set(Field::Wage, owner, 100);
        }
        let mut simulation = Simulation::from_state(scenario.clone(), initial.clone(), device)?;
        simulation.markets().clearing().device_market(
            bad_econ_economy::trade::MarketTurn::standard(
                Market::Input(Good::Tools),
                Phase::ProvisionPurchase,
                crate::Trace::Discard,
                bad_econ_economy::trade::MatchingRound::FIRST,
            ),
            &mut PhaseEvidence::default(),
        )?;
        let state = simulation.download()?;
        let mut filled = buyers.map(|b| state.get(Field::Transit, b));
        filled.sort();
        assert_eq!(filled, [5, 20]);
        let ask = initial.get(Field::Price, seller);
        let mut fee = 0;
        for buyer in buyers {
            let units = state.get(Field::Transit, buyer);
            let charge = units * ask * 25 / 1000;
            fee += charge;
            assert_eq!(
                initial.get(Field::Cash, buyer) - state.get(Field::Cash, buyer),
                units * ask + charge
            );
        }
        assert_eq!(state.get(Field::Tools, seller), 0);
        assert_eq!(state.get(Field::Sales, seller), 25);
        assert_eq!(state.brokerage(&scenario, broker).unwrap().units, 25);
        assert_eq!(state.brokerage(&scenario, broker).unwrap().commission, fee);
        assert!(
            state.commercial_history[(seller - first) * PORTFOLIO_WORDS
                + bad_econ_domain::commerce::SUPPLY_SHORTFALLS
                + good as usize
                - 1]
                > 0
        );
        let flow = (seller - first) * PORTFOLIO_WORDS
            + bad_econ_domain::commerce::SUPPLIER_FLOW
            + (good as usize - 1) * bad_econ_domain::commerce::FLOW_WORDS;
        assert_eq!(
            &state.commercial_history[flow + 1..flow + 5],
            &[40, 0, 25, 0]
        );
        let missing = simulation.world.device.read_range(
            &simulation.subsystems.economy.market.work.feedback,
            CONTROL_WORDS + seller * TICK_WORDS,
            2,
        )?;
        assert_eq!(missing, [15, 0]);
        let retry = SellerRecovery::Collect
            .prepare(&simulation.world, &simulation.subsystems.economy.market)?;
        assert_eq!(retry, 1);
        simulation.markets().clearing().device_market(
            bad_econ_economy::trade::MarketTurn::standard(
                Market::Input(Good::Tools),
                Phase::ProvisionPurchase,
                crate::Trace::Discard,
                bad_econ_economy::trade::MatchingRound::new(1),
            ),
            &mut PhaseEvidence::default(),
        )?;
        let recovered = simulation.download()?;
        assert_eq!(recovered.get(Field::Sales, seller), 25);
        assert_eq!(buyers.map(|b| recovered.get(Field::Transit, b)), [20; 2]);
        Ok(())
    }

    #[test]
    fn direct_memory_and_free_introductions_trade_without_broker_labor_or_fees_on_gpu()
    -> anyhow::Result<()> {
        let device = bad_econ_compute::testing::device(64)?;
        for mode in [
            CommercialNetworks::Relationships,
            CommercialNetworks::Information,
        ] {
            let mut settings = tools_market()?.config().clone();
            settings.commercial_networks = mode;
            let scenario = Scenario::new(settings)?;
            let first = scenario.population_rows();
            let Row(buyer) = scenario.row_of(Identity(11)).unwrap();
            let Row(seller) = scenario.row_of(Identity(2)).unwrap();
            let Row(broker) = scenario.row_of(Identity(10)).unwrap();
            let good = Good::Tools as u32;
            let mut initial = scenario.initial()?;
            initial.set(Field::RetailOpen, broker, 0);
            initial.set(Field::Wage, buyer, 100);
            initial.commercial_history = vec![0; (initial.actors.len() - first) * PORTFOLIO_WORDS];
            let links = match mode {
                CommercialNetworks::Relationships => vec![(buyer, seller, good)],
                _ => vec![
                    (buyer, broker, good + Good::COUNT as u32),
                    (broker, seller, good),
                ],
            };
            for (owner, peer, key) in links {
                let at = (owner - first) * PORTFOLIO_WORDS + PORTFOLIO_HEADER;
                initial.commercial_history[at..at + RELATIONSHIP_WORDS].copy_from_slice(&[
                    key,
                    peer as u32,
                    0,
                    100,
                    0,
                    10000,
                    0,
                ]);
            }
            let mut simulation =
                Simulation::from_state(scenario.clone(), initial.clone(), device.clone())?;
            simulation.world.clock.day = 1 + (buyer % 2) as u64;
            simulation.markets().clearing().device_market(
                bad_econ_economy::trade::MarketTurn::standard(
                    Market::Input(Good::Tools),
                    Phase::ProvisionPurchase,
                    crate::Trace::Discard,
                    bad_econ_economy::trade::MatchingRound::FIRST,
                ),
                &mut PhaseEvidence::default(),
            )?;
            let state = simulation.download()?;
            assert_eq!(state.get(Field::Sales, seller), 20, "{mode:?}");
            assert_eq!(state.get(Field::Transit, buyer), 20);
            assert_eq!(
                initial.get(Field::Cash, buyer) - state.get(Field::Cash, buyer),
                20 * initial.get(Field::Price, seller)
            );
            assert_eq!(
                initial.get(Field::Cash, broker),
                state.get(Field::Cash, broker)
            );
            assert!(
                state
                    .trading_relationships(&scenario, buyer, Good::Tools)
                    .iter()
                    .any(|r| r.supplier == Identity(2) && r.trade_volume >= 20)
            );
        }
        Ok(())
    }

    #[derive(CubeType, CubeLaunch)]
    struct SubmitProfiledQuoteInput {
        config: EconomyConfig,
        tables: MarketTables,
        parameters: EconomyParameters,
        control: Box<[u32]>,
        buyer: u32,
        broker: u32,
    }

    struct SubmitProfiledQuote;

    #[cube]
    impl Kernel for SubmitProfiledQuote {
        type Input = SubmitProfiledQuoteInput;

        fn execute(mut input: SubmitProfiledQuoteInput, space: &Partitioning) {
            for group in space {
                for _unit in &group {
                    mark(&input.config, &mut input.tables, input.buyer, input.broker);
                    if input.parameters.matching_round == 0 {
                        let mut totals = RequestTotals::none();
                        totals.add(&input.config, &input.tables, input.buyer, input.broker);
                        post_requests(
                            &input.config,
                            &mut input.tables,
                            &mut input.control,
                            input.broker,
                            &totals,
                            1u32,
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn congested_broker_quotes_keep_the_order_size_and_discount_expected_fees_on_gpu()
    -> anyhow::Result<()> {
        use bad_econ_domain::commerce::{
            EXPECTED_FEES, FLOW_WORDS, REQUESTED_UNITS, SUPPLIER_FLOW,
        };
        let device = bad_econ_compute::testing::device(64)?;
        let scenario = tools_market()?;
        let Row(buyer) = scenario.row_of(Identity(11)).unwrap();
        let Row(broker) = scenario.row_of(Identity(10)).unwrap();
        let Row(seller) = scenario.row_of(Identity(7)).unwrap();
        let Row(backup) = scenario.row_of(Identity(6)).unwrap();
        let first = scenario.population_rows();
        let good = Good::Tools as u32;
        for spare in [0, 100] {
            let mut settings = scenario.config().clone();
            for firm in &mut settings.population.as_mut().unwrap().firms {
                match firm.identity.0 {
                    2..=5 => firm.inventories[Good::Tools] = 0,
                    6 => firm.inventories[Good::Tools] = spare,
                    12 => firm.cash = 0,
                    _ => (),
                }
            }
            let scenario = Scenario::new(settings)?;
            let mut state = scenario.initial()?;
            state.set(Field::RetailOpen, broker, 100);
            state.commercial_history = vec![0; (state.actors.len() - first) * PORTFOLIO_WORDS];
            let row = |actor| (actor - first) * PORTFOLIO_WORDS;
            for (owner, peer, key) in [
                (broker, seller, good),
                (buyer, broker, good + Good::COUNT as u32),
            ] {
                let at = row(owner) + PORTFOLIO_HEADER;
                state.commercial_history[at..at + RELATIONSHIP_WORDS].copy_from_slice(&[
                    key,
                    peer as u32,
                    0,
                    100,
                    0,
                    10000,
                    0,
                ]);
            }
            let flow = row(seller) + SUPPLIER_FLOW + (good as usize - 1) * FLOW_WORDS;
            state.commercial_history[flow..flow + FLOW_WORDS].copy_from_slice(&[0, 200, 0, 100, 0]);
            let sim = quote_broker(&scenario, state.clone(), &device, buyer)?;
            profile_stage(&sim, SearchStage::Exchange(ExchangeStep::Enqueue))?;
            let offer = |column| quoted(&sim, buyer, column);
            assert_eq!(offer(Column::QuantityLow)?, 20);
            assert_eq!(offer(Column::Risk)?, 500);
            assert_eq!(offer(Column::DiscoveryPlan)?, DiscoveryPlan::Fill as u32);
            let params = sim.markets_ref().context().first_round_parameters(
                Phase::ProvisionPurchase,
                Market::Input(Good::Tools),
                sim.world.economy.config.actors as usize,
            )?;
            SubmitProfiledQuote::launch_tiled(&device, Tiling::whole(ITEMS, 1, 1), |_| {
                SubmitProfiledQuoteInputLaunch {
                    config: sim.world.economy.config.launch(),
                    tables: sim.world.economy.config.commercial_tables(),
                    parameters: params.launch(),
                    control: sim.world.economy.control.buffer_arg(),
                    buyer: buyer as u32,
                    broker: broker as u32,
                }
            });
            let forecast = device.read_range(
                &sim.world.economy.config.portfolios,
                row(broker) + REQUESTED_UNITS,
                EXPECTED_FEES + 2 - REQUESTED_UNITS,
            )?;
            assert_eq!(forecast[0], 20);
            assert_eq!(forecast[EXPECTED_FEES - REQUESTED_UNITS], 40);
            for (volume, proven, plan) in [
                (1, 1, DiscoveryPlan::Fill),
                (100, 100, DiscoveryPlan::Compare),
            ] {
                let mut calm = state.clone();
                calm.commercial_history[flow..flow + FLOW_WORDS].fill(0);
                let route = row(broker) + PORTFOLIO_HEADER;
                calm.commercial_history[route + 3] = volume;
                calm.commercial_history[route + 5] = 100 * volume;
                let calm = quote_broker(&scenario, calm, &device, buyer)?;
                assert_eq!(
                    [
                        Column::Venue,
                        Column::Risk,
                        Column::Proven,
                        Column::DiscoveryPlan
                    ]
                    .map(|column| quoted(&calm, buyer, column))
                    .into_iter()
                    .collect::<anyhow::Result<Vec<_>>>()?,
                    [broker as u32, 0, proven, plan as u32],
                    "spare {spare}, broker route volume {volume}"
                );
            }
            let mut sim = sim;
            sim.markets().clearing().device_market(
                bad_econ_economy::trade::MarketTurn::standard(
                    Market::Input(Good::Tools),
                    Phase::ProvisionPurchase,
                    crate::Trace::Discard,
                    bad_econ_economy::trade::MatchingRound::FIRST,
                ),
                &mut PhaseEvidence::default(),
            )?;
            let state = sim.download()?;
            assert_eq!(state.get(Field::Transit, buyer), 20);
            if spare > 0 {
                assert_eq!(state.get(Field::Sales, backup), 20);
            } else {
                assert_eq!(state.get(Field::Sales, seller), 20);
            }
        }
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
            let parameters = simulation.markets_ref().context().first_round_parameters(
                Phase::Proposal,
                Market::Labor,
                simulation.world.economy.config.actors as usize,
            )?;
            simulation.markets_ref().context().run_stage(
                EconomyStage::Local,
                parameters.count as usize,
                &parameters,
                &simulation.subsystems.economy.market.work.proposals,
            );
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
        begin_day(&simulation.world);
        let live = simulation.world.economy.config.portfolios.clone();
        let directory = simulation.world.economy.config.broker_table.clone();
        let quotes = simulation.world.economy.config.price_table.clone();
        let Row(broker) = scenario.row_of(Identity(9)).unwrap();
        let mut actor = state.actors.at(broker);
        actor.position = Position { x: 100, y: 100 };
        state.actors.set(broker, actor);
        simulation
            .world
            .economy
            .config
            .relocate_brokers(&device, &scenario, &state);
        assert!(same_buffer(
            &live,
            &simulation.world.economy.config.portfolios
        ));
        assert!(same_buffer(
            &directory,
            &simulation.world.economy.config.broker_table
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
        let slot = device.read_range(&directory, broker - first, 1)?[0] as usize;
        let members = device.read_range(
            &directory,
            BrokerTable::sized(count - first, 1).directory() + slot,
            1,
        )?;
        assert_eq!(members, [broker as u32]);
        Ok(())
    }

    #[test]
    fn steady_broker_costs_converge_and_idle_days_preserve_the_rate_on_gpu() -> anyhow::Result<()> {
        use bad_econ_compute::gpu::tensor::word_slice;
        use bad_econ_domain::{
            RetailAccount,
            commerce::{REFERRAL_EXPENSE, TURNOVER},
        };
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
        let field = scenario.fields() - RetailAccount::FIELDS - CommercialAccount::FIELDS
            + CommercialAccount::BrokerageUnits as usize;
        let device = bad_econ_compute::testing::device(64)?;
        let simulation = Simulation::from_state(scenario, state, device.clone())?;
        let history = &simulation.world.economy.config.portfolios;
        let units = word_slice(
            &simulation.world.economy.state,
            2 * (field * simulation.world.economy.config.state_stride as usize + broker),
            2,
        );
        let mut previous = 25u32;
        for _ in 0..24 {
            device.write(&word_slice(history, row + SETTLED_ORDERS, 2), &[10, 10]);
            device.write(&word_slice(history, row + TURNOVER, 2), &[24000, 0]);
            device.write(&word_slice(history, row + REFERRAL_EXPENSE, 2), &[30, 0]);
            device.write(&units, &[60, 0]);
            begin_day(&simulation.world);
            let rate = device.read_range(history, row, 1)?[0];
            assert!((previous..=55).contains(&rate), "{previous} -> {rate}");
            previous = rate;
        }
        assert_eq!(previous, 55);
        begin_day(&simulation.world);
        assert_eq!(device.read_range(history, row, 1)?, [55]);
        assert_eq!(device.read_range(history, row + TURNOVER, 4)?, [0; 4]);
        Ok(())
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
            begin_day(&simulation.world);
        }
        let history = simulation.world.economy.config.portfolios.clone();
        assert_eq!(device.read_range(&history, row + QUIET_DAYS, 1)?, [14]);
        assert!(device.read_range(&history, row, 1)?[0] < 25);
        let at = broker_offset(&simulation.world.economy.config, broker as u32)
            + BrokerField::QuotedUnits as usize;
        simulation.world.clock.day = ((broker + 1) % 7) as u64;
        profile_stage(&simulation, SearchStage::Exchange(ExchangeStep::List))?;
        assert_eq!(
            device.read_range(&simulation.world.economy.config.broker_table, at, 1)?,
            [0]
        );
        simulation.world.clock.day = (broker % 7) as u64;
        profile_stage(&simulation, SearchStage::Exchange(ExchangeStep::List))?;
        assert!(device.read_range(&simulation.world.economy.config.broker_table, at, 1)?[0] > 0);
        device.write(&word_slice(&history, row + TURNOVER, 2), &[10000, 0]);
        begin_day(&simulation.world);
        assert_eq!(device.read_range(&history, row + QUIET_DAYS, 1)?, [0]);
        Ok(())
    }

    fn quote_broker(
        scenario: &Scenario,
        state: bad_econ_domain::State,
        device: &bad_econ_compute::Device,
        buyer: usize,
    ) -> anyhow::Result<Simulation> {
        let sim = Simulation::from_state(scenario.clone(), state, device.clone())?;
        let actors = sim.world.economy.config.actors as usize;
        let requests = &sim.subsystems.economy.market.searches.requests;
        device.write(requests, &[buyer as u32]);
        for (column, value) in [(1, 20), (2, 0), (3, 10000), (4, 0)] {
            device.write(
                &bad_econ_compute::gpu::tensor::word_slice(requests, column * actors + buyer, 1),
                &[value],
            );
        }
        device.write(
            &bad_econ_compute::gpu::tensor::word_slice(
                &sim.world.economy.control,
                SEARCHES_WORD,
                1,
            ),
            &[1],
        );
        for stage in [
            SearchStage::Exchange(ExchangeStep::Reset),
            SearchStage::Exchange(ExchangeStep::List),
            SearchStage::Exchange(ExchangeStep::Share(Propagation::First)),
            SearchStage::Exchange(ExchangeStep::Share(Propagation::Second)),
            SearchStage::Exchange(ExchangeStep::Share(Propagation::Third)),
            SearchStage::Exchange(ExchangeStep::Request),
        ] {
            profile_stage(&sim, stage)?;
        }
        Ok(sim)
    }

    fn quoted(simulation: &Simulation, buyer: usize, column: Column) -> anyhow::Result<u32> {
        Ok(simulation.world.device.read_range(
            &simulation.world.economy.config.price_table,
            exchange_field(&simulation.world.economy.config, buyer, column),
            1,
        )?[0])
    }

    fn profile_stage(simulation: &Simulation, stage: SearchStage) -> anyhow::Result<()> {
        profile_good(simulation, stage, Good::Tools)
    }

    fn profile_good(simulation: &Simulation, stage: SearchStage, good: Good) -> anyhow::Result<()> {
        let config = &simulation.world.economy.config;
        let parameters = simulation.markets_ref().context().first_round_parameters(
            Phase::ProvisionPurchase,
            Market::Input(good),
            config.actors as usize,
        )?;
        let program = stage.program(config);
        MarketSearch::launch_tiled(
            &simulation.world.device,
            Tiling::whole(
                ITEMS,
                config.actors as usize,
                simulation.world.device.workgroup(),
            ),
            |_| SearchInputLaunch {
                state: simulation.world.economy.state.buffer_arg(),
                actors: simulation.world.economy.actors.buffer_arg(),
                config: config.launch(),
                tables: config.commercial_tables(),
                spatial: simulation.world.economy.spatial.buffer_arg(),
                proposals: simulation
                    .subsystems
                    .economy
                    .market
                    .work
                    .proposals
                    .buffer_arg(),
                searches: simulation
                    .subsystems
                    .economy
                    .market
                    .searches
                    .requests
                    .buffer_arg(),
                successes: simulation
                    .subsystems
                    .economy
                    .market
                    .searches
                    .successes
                    .buffer_arg(),
                scratch: simulation
                    .subsystems
                    .economy
                    .market
                    .work
                    .scratch
                    .buffer_arg(),
                control: simulation.world.economy.control.buffer_arg(),
                parameters: parameters.launch(),
                status_reset: StatusReset::Active,
                program,
            },
        );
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
        profile_good(
            &sim,
            SearchStage::Exchange(ExchangeStep::Reset),
            Good::Bread,
        )?;
        let updated = sim.download()?.commercial_history;
        assert_eq!(&updated[tail + FLOW_WORDS..], &[1, 20, 0, 10, 0]);
        let risk = PriceTable::of(&sim.world.economy.config).household_risk(0);
        assert_eq!(
            device.read_range(&sim.world.economy.config.price_table, risk, 1)?,
            [500]
        );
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

    fn exchange_field(config: &Configuration, actor: usize, column: Column) -> usize {
        PriceTable::of(config).column(actor - config.first_firm as usize, column)
    }

    fn broker_offset(config: &Configuration, broker: u32) -> usize {
        let members = &config.broker_directory.actors;
        let slot = members.iter().position(|id| *id == broker).unwrap();
        BrokerTable::of(config).row(slot as u32)
    }

    struct CustomerMarket {
        simulation: Simulation,
        broker: usize,
        buyers: [usize; 3],
    }

    impl CustomerMarket {
        fn new() -> anyhow::Result<Self> {
            use bad_econ_compute::gpu::tensor::word_slice;
            let scenario = tools_market()?;
            let first = scenario.population_rows();
            let Row(broker) = scenario.row_of(Identity(10)).unwrap();
            let buyers = [3, 7, 12].map(|id| scenario.row_of(Identity(id)).unwrap().0);
            let mut initial = scenario.initial()?;
            initial.commercial_history = vec![0; (initial.actors.len() - first) * PORTFOLIO_WORDS];
            for buyer in buyers {
                let at = (buyer - first) * PORTFOLIO_WORDS + PORTFOLIO_HEADER;
                initial.commercial_history[at..at + RELATIONSHIP_WORDS].copy_from_slice(&[
                    Good::Tools as u32 + Good::COUNT as u32,
                    broker as u32,
                    0,
                    1,
                    0,
                    100,
                    0,
                ]);
            }
            let at = (broker - first) * PORTFOLIO_WORDS + PORTFOLIO_HEADER;
            initial.commercial_history[at..at + RELATIONSHIP_WORDS].copy_from_slice(&[
                Good::Tools as u32 + Good::COUNT as u32,
                scenario.row_of(Identity(8)).unwrap().word(),
                0,
                1,
                0,
                100,
                0,
            ]);
            initial.set(Field::RetailOpen, broker, 100);
            let device = bad_econ_compute::testing::device(64)?;
            let simulation = Simulation::from_state(scenario, initial, device.clone())?;
            device.write(
                &word_slice(&simulation.world.economy.control, SEARCHES_WORD, 1),
                &[3],
            );
            Ok(Self {
                simulation,
                broker,
                buyers,
            })
        }

        fn locate(&mut self, order: [usize; 3], heavy: usize) -> anyhow::Result<Vec<u32>> {
            use bad_econ_compute::gpu::tensor::word_slice;
            let simulation = &mut self.simulation;
            let device = simulation.world.device.clone();
            let actors = simulation.world.economy.config.actors as usize;
            profile_stage(simulation, SearchStage::Exchange(ExchangeStep::List))?;
            device.write(
                &simulation.subsystems.economy.market.searches.requests,
                &order.map(|id| id as u32),
            );
            for (index, id) in self.buyers.into_iter().enumerate() {
                device.write(
                    &word_slice(
                        &simulation.subsystems.economy.market.searches.requests,
                        actors + id,
                        1,
                    ),
                    &[if index == heavy { u32::MAX } else { 2 }],
                );
            }
            let parameters = simulation.markets_ref().context().first_round_parameters(
                Phase::ProvisionPurchase,
                Market::Input(Good::Tools),
                actors,
            )?;
            locate_customers(
                &simulation.world,
                &mut simulation.subsystems.economy.market,
                &parameters,
            )?;
            profile_stage(
                simulation,
                SearchStage::Exchange(ExchangeStep::Share(Propagation::First)),
            )?;
            let config = &simulation.world.economy.config;
            device.read_range(
                &config.broker_table,
                broker_offset(config, self.broker as u32) + BrokerRow::CUSTOMERS,
                CUSTOMER_ZONES * CustomerZone::WORDS,
            )
        }
    }

    #[test]
    fn customer_demand_samples_real_destinations_and_carries_wide_zone_totals_on_gpu()
    -> anyhow::Result<()> {
        let mut market = CustomerMarket::new()?;
        let buyers = market.buyers;
        for heavy in 0..buyers.len() {
            for order in [buyers, [buyers[2], buyers[1], buyers[0]]] {
                let zones = market.locate(order, heavy)?;
                let occupied: Vec<_> = zones
                    .chunks_exact(CustomerZone::WORDS)
                    .filter(|z| z[2] != NO_ACTOR)
                    .collect();
                assert_eq!(occupied, [&[3, 1, buyers[heavy] as u32][..]]);
            }
        }
        Ok(())
    }

    #[test]
    fn customer_tallies_grow_an_undersized_journal_once_on_gpu() -> anyhow::Result<()> {
        let mut market = CustomerMarket::new()?;
        let buyers = market.buyers;
        let expected = market.locate(buyers, 0)?;
        let keys = market
            .simulation
            .world
            .economy
            .config
            .broker_directory
            .len()
            * CUSTOMER_ZONES;
        let words = super::geography::tally_words(keys, 1);
        market.simulation.subsystems.economy.market.work.journal =
            market.simulation.world.device.empty(1);
        for call in 0..2 {
            assert_eq!(market.locate(buyers, 0)?, expected, "call {call}");
            assert_eq!(
                market
                    .simulation
                    .subsystems
                    .economy
                    .market
                    .work
                    .journal
                    .meta
                    .num_elements(),
                words,
                "call {call}"
            );
        }
        Ok(())
    }

    #[test]
    fn publication_accounts_for_displaced_grants_and_refunds_unsettled_desk_work_on_gpu()
    -> anyhow::Result<()> {
        use bad_econ_compute::gpu::tensor::word_slice;
        let scenario = tools_market()?;
        let brokers = [8, 9].map(|id| scenario.row_of(Identity(id)).unwrap().word());
        let buyers = [2, 11, 12].map(|id| scenario.row_of(Identity(id)).unwrap().word());
        let seller = scenario.row_of(Identity(3)).unwrap().word();
        let mut initial = scenario.initial()?;
        for broker in brokers {
            initial.set(Field::RetailOpen, broker as usize, 50);
        }
        let device = bad_econ_compute::testing::device(64)?;
        let mut simulation = Simulation::from_state(scenario, initial, device.clone())?;
        let config = &simulation.world.economy.config;
        profile_stage(&simulation, SearchStage::Exchange(ExchangeStep::Reset))?;
        profile_stage(&simulation, SearchStage::Exchange(ExchangeStep::List))?;
        let put = |buyer, column: Column, value| {
            device.write(
                &word_slice(
                    &config.price_table,
                    exchange_field(config, buyer as usize, column),
                    1,
                ),
                &[value],
            )
        };
        let broker_put = |broker, field: BrokerField, value| {
            device.write(
                &word_slice(
                    &config.broker_table,
                    broker_offset(config, broker) + field as usize,
                    1,
                ),
                &[value],
            )
        };
        device.write(
            &simulation.subsystems.economy.market.searches.requests,
            &buyers,
        );
        device.write(
            &word_slice(&simulation.world.economy.control, SEARCHES_WORD, 1),
            &[3],
        );
        device.write(
            &simulation.subsystems.economy.market.work.proposals,
            &vec![NO_ACTOR; config.actors as usize * ProposalLayout::WORDS],
        );
        for (index, buyer) in buyers.into_iter().enumerate() {
            for (col, value) in [
                (Column::Matched, brokers[0]),
                (Column::Venue, brokers[0]),
                (Column::Seller, seller),
                (Column::QuantityLow, [3, 6, 7][index]),
                (Column::RequestQuantity, 10),
                (Column::PriceTarget, 10),
                (Column::FallbackHigh, if index == 0 { 0 } else { u32::MAX }),
                (Column::UnitScore, 1),
                (Column::Risk, 0),
                (Column::PriceTargetHigh, 0),
            ] {
                put(buyer, col, value);
            }
        }
        broker_put(brokers[0], BrokerField::Reserved, 16);
        broker_put(brokers[0], BrokerField::ReservedOrders, 3);
        profile_stage(
            &simulation,
            SearchStage::Exchange(ExchangeStep::QueueShortfalls),
        )?;
        for (buyer, quantity) in [(buyers[1], 9), (buyers[2], 4)] {
            put(buyer, Column::Matched, brokers[1]);
            put(buyer, Column::Venue, brokers[1]);
            put(buyer, Column::QuantityLow, quantity);
        }
        broker_put(brokers[1], BrokerField::Reserved, 13);
        broker_put(brokers[1], BrokerField::ReservedOrders, 2);
        profile_stage(&simulation, SearchStage::Exchange(ExchangeStep::Publish))?;
        let proposals = device.read(&simulation.subsystems.economy.market.work.proposals)?;
        for (buyer, broker, quantity) in [(buyers[1], brokers[1], 9), (buyers[2], brokers[0], 7)] {
            assert_eq!(
                quoted(&simulation, buyer as usize, Column::Matched)?,
                broker
            );
            assert_eq!(
                proposals[buyer as usize * ProposalLayout::WORDS + ProposalLayout::QUANTITY_LOW],
                quantity
            );
        }
        profile_stage(&simulation, SearchStage::Exchange(ExchangeStep::Reserve))?;
        let reserved = simulation.download()?;
        for broker in brokers {
            assert_eq!(reserved.get(Field::RetailOpen, broker as usize), 49);
        }
        post_commissions(
            &simulation.world,
            &simulation.subsystems.economy.market,
            bad_econ_compute::parallel::ScanMode::new(&device),
            SellerRecovery::Scheduled,
        );
        let refunded = simulation.download()?;
        for broker in brokers {
            assert_eq!(refunded.get(Field::RetailOpen, broker as usize), 50);
        }
        Ok(())
    }

    #[test]
    fn retry_on_the_held_broker_replaces_the_held_reservation_on_gpu() -> anyhow::Result<()> {
        use bad_econ_compute::gpu::tensor::word_slice;
        let scenario = tools_market()?;
        let broker = scenario.row_of(Identity(8)).unwrap().word();
        let buyer = scenario.row_of(Identity(11)).unwrap().word();
        let seller = scenario.row_of(Identity(3)).unwrap().word();
        let mut initial = scenario.initial()?;
        initial.set(Field::RetailOpen, broker as usize, 50);
        let device = bad_econ_compute::testing::device(64)?;
        let simulation = Simulation::from_state(scenario, initial, device.clone())?;
        let config = &simulation.world.economy.config;
        profile_stage(&simulation, SearchStage::Exchange(ExchangeStep::Reset))?;
        profile_stage(&simulation, SearchStage::Exchange(ExchangeStep::List))?;
        let put = |column: Column, value| {
            device.write(
                &word_slice(
                    &config.price_table,
                    exchange_field(config, buyer as usize, column),
                    1,
                ),
                &[value],
            )
        };
        device.write(
            &simulation.subsystems.economy.market.searches.requests,
            &[buyer],
        );
        device.write(
            &word_slice(&simulation.world.economy.control, SEARCHES_WORD, 1),
            &[1],
        );
        device.write(
            &simulation.subsystems.economy.market.work.proposals,
            &vec![NO_ACTOR; config.actors as usize * ProposalLayout::WORDS],
        );
        for (column, value) in [
            (Column::Matched, broker),
            (Column::Venue, broker),
            (Column::Seller, seller),
            (Column::QuantityLow, 6),
            (Column::RequestQuantity, 10),
            (Column::PriceTarget, 10),
            (Column::FallbackHigh, u32::MAX),
            (Column::UnitScore, 1),
            (Column::Risk, 0),
            (Column::PriceTargetHigh, 0),
        ] {
            put(column, value);
        }
        profile_stage(
            &simulation,
            SearchStage::Exchange(ExchangeStep::QueueShortfalls),
        )?;
        for (column, value) in [
            (Column::Matched, broker),
            (Column::Venue, broker),
            (Column::QuantityLow, 9),
        ] {
            put(column, value);
        }
        profile_stage(&simulation, SearchStage::Exchange(ExchangeStep::Publish))?;
        profile_stage(&simulation, SearchStage::Exchange(ExchangeStep::Reserve))?;
        let row = broker_offset(config, broker);
        let fields = device.read_range(&config.broker_table, row, BrokerField::COUNT)?;
        assert_eq!(
            [BrokerField::Reserved, BrokerField::ReservedOrders]
                .map(|field| fields[field as usize]),
            [9, 1]
        );
        assert_eq!(
            [Column::Matched, Column::QuantityLow]
                .map(|column| quoted(&simulation, buyer as usize, column))
                .into_iter()
                .collect::<anyhow::Result<Vec<_>>>()?,
            [broker, 9]
        );
        Ok(())
    }

    #[test]
    fn settling_more_units_than_the_desk_reserved_faults_instead_of_wrapping_on_gpu()
    -> anyhow::Result<()> {
        use bad_econ_compute::gpu::tensor::word_slice;
        use bad_econ_compute::storage::flags::FaultFlags;
        let scenario = tools_market()?;
        let broker = scenario.row_of(Identity(8)).unwrap().word();
        let buyer = scenario.row_of(Identity(11)).unwrap().word();
        let seller = scenario.row_of(Identity(3)).unwrap().word();
        let mut initial = scenario.initial()?;
        initial.set(Field::RetailOpen, broker as usize, 50);
        let device = bad_econ_compute::testing::device(64)?;
        let simulation = Simulation::from_state(scenario, initial, device.clone())?;
        let config = &simulation.world.economy.config;
        profile_stage(&simulation, SearchStage::Exchange(ExchangeStep::Reset))?;
        profile_stage(&simulation, SearchStage::Exchange(ExchangeStep::List))?;
        let put = |column: Column, value| {
            device.write(
                &word_slice(
                    &config.price_table,
                    exchange_field(config, buyer as usize, column),
                    1,
                ),
                &[value],
            )
        };
        device.write(
            &simulation.subsystems.economy.market.searches.requests,
            &[buyer],
        );
        device.write(
            &word_slice(&simulation.world.economy.control, SEARCHES_WORD, 1),
            &[1],
        );
        device.write(
            &simulation.subsystems.economy.market.work.proposals,
            &vec![NO_ACTOR; config.actors as usize * ProposalLayout::WORDS],
        );
        for (column, value) in [
            (Column::Matched, broker),
            (Column::Venue, broker),
            (Column::Seller, seller),
            (Column::QuantityLow, 9),
            (Column::RequestQuantity, 9),
            (Column::PriceTarget, 10),
            (Column::FallbackHigh, u32::MAX),
            (Column::UnitScore, 1),
            (Column::Risk, 0),
            (Column::PriceTargetHigh, 0),
        ] {
            put(column, value);
        }
        profile_stage(&simulation, SearchStage::Exchange(ExchangeStep::Publish))?;
        profile_stage(&simulation, SearchStage::Exchange(ExchangeStep::Reserve))?;
        let reserved = broker_offset(config, broker) + BrokerField::Reserved as usize;
        assert_eq!(device.read_range(&config.broker_table, reserved, 1)?, [9]);
        device.write(&word_slice(&config.broker_table, reserved, 1), &[2]);
        put(Column::Settlement, BrokerSettlement::New as u32);
        post_commissions(
            &simulation.world,
            &simulation.subsystems.economy.market,
            bad_econ_compute::parallel::ScanMode::new(&device),
            SellerRecovery::Scheduled,
        );
        assert_eq!(
            FaultFlags::read(&device.read(&simulation.world.economy.control)?)?,
            FaultFlags::ARITHMETIC_OVERFLOW
        );
        Ok(())
    }

    #[derive(CubeType, CubeLaunch)]
    struct DeskWorkloadsInput {
        grants: Words,
    }

    struct DeskWorkloads;

    #[cube]
    impl Kernel for DeskWorkloads {
        type Input = DeskWorkloadsInput;

        fn execute(mut input: DeskWorkloadsInput, space: &Partitioning) {
            for group in space {
                for unit in &group {
                    let members = Members::of(space, &unit);
                    let order = members.item;
                    if order < 100 {
                        let desk = BrokerLabor {
                            capacity: 100,
                            prior_orders: 0,
                            minutes: 1,
                            output: 1,
                        };
                        input
                            .grants
                            .set(order, desk.grant(u64::cast_from(order), order, 1));
                        if order == 0 {
                            input.grants.set(100u32, desk.grant(0, 0, 100));
                            let shared = BrokerLabor {
                                capacity: 100,
                                prior_orders: 1,
                                minutes: 60,
                                output: 1,
                            };
                            input
                                .grants
                                .set(101u32, shared.administration(1, 44) as u32);
                            input
                                .grants
                                .set(102u32, shared.administration(1, 45) as u32);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn paid_labor_serves_more_units_in_bulk_and_shares_setup_across_rounds_on_gpu()
    -> anyhow::Result<()> {
        let device = bad_econ_compute::testing::device(64)?;
        let grants = device.empty(103);
        DeskWorkloads::launch_tiled(&device, Tiling::whole(ITEMS, 100, 64), |_| {
            DeskWorkloadsInputLaunch {
                grants: grants.buffer_arg(),
            }
        });
        let amounts = device.read(&grants)?;
        assert_eq!(amounts[..100].iter().sum::<u32>(), 42);
        assert_eq!(&amounts[100..], &[84, 0, 1]);
        Ok(())
    }
}
