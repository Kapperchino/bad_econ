use crate::Simulation;
use bad_econ_core::{
    parameters, system,
    system::{Clock, Config, Group},
    table,
    table::Ref,
    testing::run_cases,
    world::TableStore,
};
use bad_econ_core::{
    table::{ColumnMarker, TableName},
    world::Version,
};
use bad_econ_domain::{
    CommercialAccount, Experiment, FirmSeed, HouseholdSeed, Identity, Market, PerGood, Population,
    Position, Row, Scenario, Technique,
    commerce::{
        PORTFOLIO_HEADER, PORTFOLIO_SLOTS, PORTFOLIO_WORDS, PREVIOUS_ORDERS, RELATIONSHIP_WORDS,
        SETTLED_ORDERS,
    },
    enterprise::{CommercialNetworks, MerchantSite},
};
use bad_econ_economy::{
    configuration::Configured,
    market::{
        eligibility::Trader,
        exchange::{AddressBook, Connection, Trade, desks::BrokerLabor, open_desks},
    },
    prelude::*,
};
use bad_econ_world::{
    commerce::portfolios,
    tables::{
        Actors, Broker, BrokerMirror, Contacts, Firm, Firms, Nation, Portfolio, PortfolioMirror,
        Portfolios, PricePoint, firm,
    },
};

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

    fn accounts(simulation: &Simulation) -> &TableStore {
        simulation.world.table(Portfolio::NAME)
    }

    fn read(simulation: &Simulation) -> anyhow::Result<PortfolioMirror> {
        accounts(simulation)
            .download(&simulation.world.device)
            .map(PortfolioMirror::from)
    }

    fn revise(
        simulation: &Simulation,
        change: impl FnOnce(&mut PortfolioMirror),
    ) -> anyhow::Result<()> {
        let mut mirror = read(simulation)?;
        change(&mut mirror);
        simulation.world.overwrite::<Portfolio>(&mirror.cells.words);
        Ok(())
    }

    fn history(simulation: &Simulation) -> anyhow::Result<Vec<u32>> {
        portfolios::history(&simulation.world, Version::Live)
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    enum Reading {
        Alone,
        Together,
    }

    #[table]
    pub struct Purchase {
        good: u32,
        peer: u32,
        value: Ticks,
    }

    #[parameters]
    struct Remembering {
        buyer: u32,
        #[cube(comptime)]
        reading: Reading,
    }

    #[system(over = Nation, lanes = Search)]
    fn remember_purchases(
        config: EconomyConfig,
        tables: MarketTables,
        contacts: Contacts,
        terms: Config<EconomyParameters>,
        remembering: Remembering,
        purchases: Purchases,
        group: Group,
    ) {
        match comptime!(remembering.reading) {
            Reading::Alone => {
                if group.leader() {
                    remember_each(
                        &config,
                        &tables,
                        &contacts,
                        terms.value.day,
                        remembering.buyer,
                        &purchases,
                        &Group::alone(),
                    );
                }
            }
            Reading::Together => remember_each(
                &config,
                &tables,
                &contacts,
                terms.value.day,
                remembering.buyer,
                &purchases,
                &group,
            ),
        }
    }

    #[cube]
    fn remember_each(
        config: &EconomyConfig,
        tables: &MarketTables,
        contacts: &Contacts,
        day: u32,
        buyer: u32,
        purchases: &Purchases,
        group: &Group,
    ) {
        for row in 0..purchases.count() {
            let purchase = purchases.at(Ref::<Purchase>::new(row));
            let mut book = AddressBook::open(config, contacts, buyer, day, group);
            book.record(
                config,
                tables,
                contacts,
                &Trade {
                    buyer,
                    peer: purchase.peer(),
                    quantity: ticks(1, 0),
                    value: purchase.value(),
                },
                Connection::code(purchase.good(), comptime!(Connection::Supplier)),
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
        let purchases = TableStore::filled::<Purchase, PurchaseMirror, _>(
            &device,
            [
                (tools, peers[3], 1),
                (tools, peers[4], 50),
                (bread, peers[4], 3),
                (bread, peers[4], 4),
            ],
            |purchases, row, (good, peer, value)| {
                purchases.set_good(row, good);
                purchases.set_peer(row, peer);
                purchases.set_value(row, value);
            },
        );
        let terms = EconomyParameters {
            day: 90,
            ..EconomyParameters::new(Market::Input(Good::Tools).into())
        };
        for reading in [Reading::Alone, Reading::Together] {
            let simulation =
                Simulation::from_state(scenario.clone(), opening.clone(), device.clone())?;
            let host = simulation.world.beside([purchases.clone()]);
            host.play()
                .tune(terms)
                .tune(Remembering {
                    buyer: buyer as u32,
                    reading,
                })
                .run(remember_purchases);
            let history = history(&simulation)?;
            assert_eq!(
                history[start..start + expected.len()],
                expected,
                "{reading:?}"
            );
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
            state.values.set(
                (base + CommercialAccount::BrokerageUnits as usize) * count + broker,
                20,
            );
            state.values.set(
                (base + CommercialAccount::Commission as usize) * count + broker,
                2400,
            );
        }
        let device = bad_econ_compute::testing::device(64)?;
        let mut simulation =
            Simulation::from_state(scenario.clone(), state.clone(), device.clone())?;
        open_desks(&simulation.world);
        let live = accounts(&simulation).buffer.clone();
        let quotes = simulation.world.table(PricePoint::NAME).buffer.clone();
        let Row(broker) = scenario.row_of(Identity(9)).unwrap();
        let mut actor = state.actors.at(broker);
        actor.position = Position { x: 100, y: 100 };
        state.actors.set(broker, actor);
        let mut config = simulation.world.config().clone();
        let brokers = config.relocate_brokers(&device, &state);
        simulation.world.reconfigure(Configured {
            config,
            rolls: brokers.into_iter().collect(),
        });
        assert!(same_buffer(&live, &accounts(&simulation).buffer));
        assert!(same_buffer(
            &quotes,
            &simulation.world.table(PricePoint::NAME).buffer
        ));
        let history = history(&simulation)?;
        let rates = [8, 9, 10].map(|id| {
            history[(scenario.row_of(Identity(id)).unwrap().0 - first) * PORTFOLIO_WORDS]
        });
        assert_eq!(rates, [22, 22, 57]);
        let config = simulation.world.config();
        let brokers = simulation.world.table(Broker::NAME);
        let rows = brokers.rows;
        let brokers = BrokerMirror::from(brokers.download(&device)?);
        assert_eq!(
            (0..rows).map(|slot| brokers.firm(slot)).collect::<Vec<_>>(),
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
        let mut config = tools_market()?.config().clone();
        config.distributors[0].handling_minutes = 3;
        config.distributors[0].units_per_shift = 2;
        let scenario = Scenario::new(config)?;
        let Row(broker) = scenario.row_of(Identity(8)).unwrap();
        let row = broker - scenario.population_rows();
        let mut state = scenario.initial()?;
        state.set(Field::Wage, broker, 10);
        state.set(Field::RetailMargin, broker, 100);
        state.set(Field::RetailOpen, broker, 100);
        let device = bad_econ_compute::testing::device(64)?;
        let simulation = Simulation::from_state(scenario, state, device.clone())?;
        let firms = simulation.world.table(Firm::NAME);
        let account = CommercialAccount::BrokerageUnits as u32;
        let units = firms.strip(firm::brokerage::ID, account).start;
        let units = word_slice(
            &firms.buffer,
            units + (broker - firms.origin) * TICK_WORDS,
            TICK_WORDS,
        );
        let mut previous = 25u32;
        for _ in 0..24 {
            revise(&simulation, |accounts| {
                accounts.set_settled_orders(row, 10);
                accounts.set_repeat_orders(row, 10);
                accounts.set_turnover(row, 24000);
                accounts.set_referral_expense(row, 30);
            })?;
            device.write(&units, &[60, 0]);
            open_desks(&simulation.world);
            let rate = read(&simulation)?.commission_rate(row);
            assert!((previous..=55).contains(&rate), "{previous} -> {rate}");
            previous = rate;
        }
        assert_eq!(previous, 55);
        open_desks(&simulation.world);
        let closed = read(&simulation)?;
        assert_eq!(closed.commission_rate(row), 55);
        assert_eq!(closed.turnover(row), 0);
        assert_eq!(closed.referral_expense(row), 0);
        Ok(())
    }

    #[table]
    pub struct Desk {
        broker: u32,
        units: u32,
    }

    #[system(over = Desk)]
    fn measure_desk(
        mut desk: DeskRow,
        config: EconomyConfig,
        actors: Actors,
        firms: Firms,
        portfolios: Portfolios,
        clock: Clock,
    ) {
        let broker = desk.broker();
        let trader = Trader::at(&actors, &firms, broker);
        let units = BrokerLabor::of(&config, &portfolios, &trader).units(
            &config,
            &portfolios,
            broker,
            clock.day(),
        );
        desk.set_units(units);
    }

    fn desk_units(simulation: &Simulation, broker: usize) -> anyhow::Result<u32> {
        let device = &simulation.world.device;
        let desks = TableStore::filled::<Desk, DeskMirror, _>(
            device,
            [broker as u32],
            DeskMirror::set_broker,
        );
        let host = simulation.world.beside([desks.clone()]);
        host.play().run(measure_desk);
        Ok(DeskMirror::from(desks.download(device)?).units(0))
    }

    #[test]
    fn idle_broker_closes_the_desk_and_tests_a_lower_rate_each_week_on_gpu() -> anyhow::Result<()> {
        let scenario = tools_market()?;
        let Row(broker) = scenario.row_of(Identity(10)).unwrap();
        let first = scenario.population_rows();
        let row = broker - first;
        let mut initial = scenario.initial()?;
        initial.commercial_history = vec![0; (initial.actors.len() - first) * PORTFOLIO_WORDS];
        initial.commercial_history[row * PORTFOLIO_WORDS + PREVIOUS_ORDERS] = 1;
        initial.set(Field::RetailOpen, broker, 100);
        let device = bad_econ_compute::testing::device(64)?;
        let mut simulation = Simulation::from_state(scenario, initial, device.clone())?;
        for _ in 0..14 {
            open_desks(&simulation.world);
        }
        let idle = read(&simulation)?;
        assert_eq!(idle.quiet_days(row), 14);
        assert!(idle.commission_rate(row) < 25);
        simulation.world.begin((broker as u64 + 1) % 7)?;
        assert_eq!(desk_units(&simulation, broker)?, 0);
        simulation.world.begin(broker as u64 % 7)?;
        assert!(desk_units(&simulation, broker)? > 0);
        revise(&simulation, |accounts| accounts.set_turnover(row, 10000))?;
        open_desks(&simulation.world);
        assert_eq!(read(&simulation)?.quiet_days(row), 0);
        Ok(())
    }

    #[table]
    pub struct Workload {
        prior_orders: u32,
        minutes: u32,
        orders: u32,
        administration: u32,
    }

    #[system(over = Workload)]
    fn administer(mut workload: WorkloadRow) {
        let labor = BrokerLabor {
            capacity: 100,
            prior_orders: workload.prior_orders(),
            minutes: workload.minutes(),
            output: 1,
        };
        let administration = labor.administration(workload.orders()) as u32;
        workload.set_administration(administration);
    }

    #[test]
    fn the_first_order_opens_the_desk_and_later_rounds_share_the_setup_on_gpu() -> anyhow::Result<()>
    {
        let device = bad_econ_compute::testing::device(64)?;
        let workloads = run_cases::<Workload, _>(
            &device,
            [[0, 1, 1], [1, 60, 44], [1, 60, 45]],
            |workloads, row, [prior_orders, minutes, orders]| {
                workloads.set_prior_orders(row, prior_orders);
                workloads.set_minutes(row, minutes);
                workloads.set_orders(row, orders);
            },
            administer,
        )?;
        assert_eq!(
            std::array::from_fn(|row| workloads.administration(row)),
            [16, 0, 1]
        );
        Ok(())
    }
}
