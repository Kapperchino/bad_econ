use super::*;
use crate::domain::{
    Experiment, FirmSeed, HouseholdSeed, Market, Phase, PhaseEvidence, Population, Position,
    Scenario, Technique,
    commerce::{PORTFOLIO_HEADER, PORTFOLIO_WORDS, RELATIONSHIP_WORDS},
    enterprise::MerchantSite,
};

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
            identity: 1,
            position: site,
            cash: 1000,
            inventories: [0; Good::COUNT],
            fatigue: 0,
        }],
        firms: (2..=12)
            .map(|identity| {
                let mut inventories = [0; Good::COUNT];
                if identity < 8 {
                    inventories[Good::Tools as usize - 1] = 100;
                }
                FirmSeed {
                    identity,
                    good: if identity > 10 {
                        Good::Furniture
                    } else {
                        Good::Tools
                    },
                    owner: 1,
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
            firm,
            good: Good::Tools,
            handling_minutes: 60,
            units_per_shift: 1,
            reserve_days: 3,
            margin_per_mille: 100,
        })
        .collect();
    Scenario::new(settings)
}

#[test]
fn forwarded_listings_keep_the_four_best_suppliers_across_portfolio_orders_on_gpu()
-> anyhow::Result<()> {
    let device = crate::simulation::tests::device(64)?;
    let good = Good::Tools as u32;
    for (partners, member) in [([8, 9], None), ([9, 8], None), ([8, 9], Some(11))] {
        let mut settings = tools_market()?.config().clone();
        if let Some(customer) = member {
            for firm in &mut settings.population.as_mut().unwrap().firms {
                firm.price = 160;
                if [6, 7, customer].contains(&firm.identity) {
                    firm.position = Position { x: 600, y: 500 };
                }
            }
        }
        let scenario = Scenario::new(settings)?;
        let mut initial = scenario.initial()?;
        let first = scenario.population_rows();
        let hub = scenario.index_of(10).unwrap();
        let count = initial.actors.len();
        let mut history = vec![0; (count - first) * PORTFOLIO_WORDS];
        let mut link = |buyer, slot: usize, peer, code| {
            let row = (scenario.index_of(buyer).unwrap() - first) * PORTFOLIO_WORDS
                + PORTFOLIO_HEADER
                + slot * RELATIONSHIP_WORDS;
            history[row..row + RELATIONSHIP_WORDS].copy_from_slice(&[
                code,
                scenario.index_of(peer).unwrap() as u32,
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
            initial.set(Field::RetailOpen, scenario.index_of(broker).unwrap(), 100);
        }
        let mut simulation =
            Simulation::from_state(scenario.clone(), initial.clone(), device.clone())?;
        simulation.device_market(
            Market::Input(Good::Tools),
            Phase::ProvisionPurchase,
            crate::simulation::Trace::Discard,
            &mut PhaseEvidence::default(),
        )?;
        let config = &simulation.config;
        let ids = &config.broker_directory.actors;
        let slot = ids.iter().position(|&actor| actor == hub as u32).unwrap();
        let row = config.broker_table.meta.num_elements() - (ids.len() - slot) * BROKER_WORDS;
        let words = device.read_range(
            &config.broker_table,
            row + LISTING_START + DIRECT_LISTINGS * LISTING_WORDS,
            DIRECT_LISTINGS * LISTING_WORDS,
        )?;
        let mut suppliers: Vec<_> = words
            .chunks_exact(LISTING_WORDS)
            .map(|listing| listing[0] as usize)
            .collect();
        suppliers.sort_unstable();
        let expected = match member {
            Some(_) => [2, 3, 6, 7],
            None => [4, 5, 6, 7],
        }
        .map(|id| scenario.index_of(id).unwrap());
        assert_eq!(suppliers, expected);
    }
    Ok(())
}

#[test]
fn direct_purchase_leaves_the_broker_free_for_a_new_customer_in_the_same_round_on_gpu()
-> anyhow::Result<()> {
    let scenario = tools_market()?;
    let mut initial = scenario.initial()?;
    let first = scenario.population_rows();
    let known = scenario.index_of(11).unwrap();
    let newcomer = scenario.index_of(12).unwrap();
    let broker = scenario.index_of(10).unwrap();
    let source = scenario.index_of(2).unwrap();
    let cheapest = scenario.index_of(7).unwrap();
    let trade = Good::Tools as u32;
    initial.set(Field::RetailOpen, broker, 20);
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
    let device = crate::simulation::tests::device(64)?;
    let mut simulation = Simulation::from_state(scenario.clone(), initial.clone(), device)?;
    simulation.day = (known % 2) as u64;
    simulation.device_market(
        Market::Input(Good::Tools),
        Phase::ProvisionPurchase,
        crate::simulation::Trace::Discard,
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
fn contested_cached_orders_retry_without_displacing_a_full_direct_fill_on_gpu() -> anyhow::Result<()>
{
    let scenario = tools_market()?;
    let first = scenario.population_rows();
    let broker = scenario.index_of(10).unwrap();
    let seller = scenario.index_of(7).unwrap();
    let backup = scenario.index_of(2).unwrap();
    let buyers = [
        scenario.index_of(11).unwrap(),
        scenario.index_of(12).unwrap(),
    ];
    let good = Good::Tools as u32;
    let device = crate::simulation::tests::device(64)?;
    for capacity in [20, 25] {
        let mut initial = scenario.initial()?;
        initial.set(Field::RetailOpen, broker, capacity);
        initial.commercial_history = vec![0; (initial.actors.len() - first) * PORTFOLIO_WORDS];
        for (buyer, slot, peer, code) in [
            (broker, 0, seller, good),
            (buyers[0], 0, broker, good + Good::COUNT as u32),
            (buyers[1], 0, broker, good + Good::COUNT as u32),
            (buyers[0], 1, backup, good),
            (buyers[1], 1, backup, good),
        ] {
            let at =
                (buyer - first) * PORTFOLIO_WORDS + PORTFOLIO_HEADER + slot * RELATIONSHIP_WORDS;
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
        simulation.device_market(
            Market::Input(Good::Tools),
            Phase::ProvisionPurchase,
            crate::simulation::Trace::Discard,
            &mut PhaseEvidence::default(),
        )?;
        let firms = initial.actors.len() - first;
        let base = crate::domain::wholesale::TRIP_FARES
            + crate::domain::wholesale::fare_words(simulation.config.search_radius)
            + crate::domain::wholesale::quote_words(firms);
        let counts =
            device.read_range(&simulation.config.price_table, base + DISCOVERY_COUNT, 2)?;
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
fn brokerage_scale_savings_require_covered_labor_and_survive_a_move_on_gpu() -> anyhow::Result<()> {
    use crate::domain::RetailAccount;
    use crate::simulation::gpu::tensor::same_buffer;
    let scenario = tools_market()?;
    let first = scenario.population_rows();
    let mut state = scenario.initial()?;
    let count = state.actors.len();
    let base = scenario.fields() - RetailAccount::FIELDS - CommercialAccount::FIELDS;
    state.commercial_history = vec![0; (count - first) * PORTFOLIO_WORDS];
    for (identity, orders, wage) in [(8, 1, 1), (9, 10, 1), (10, 10, 20)] {
        let broker = scenario.index_of(identity).unwrap();
        state.commercial_history[(broker - first) * PORTFOLIO_WORDS + 2] = orders;
        state.set(Field::RetailOpen, broker, 100);
        state.set(Field::Wage, broker, wage);
        state.values[(base + CommercialAccount::BrokerageUnits as usize) * count + broker] = 20;
        state.values[(base + CommercialAccount::Commission as usize) * count + broker] = 2400;
    }
    let device = crate::simulation::tests::device(64)?;
    let mut simulation = Simulation::from_state(scenario.clone(), state.clone(), device.clone())?;
    begin_day(&simulation);
    let live = simulation.config.portfolios.clone();
    let directory = simulation.config.broker_table.clone();
    let quotes = simulation.config.price_table.clone();
    let broker = scenario.index_of(9).unwrap();
    let mut actor = state.actors.at(broker);
    actor.position = Position { x: 100, y: 100 };
    state.actors.set(broker, actor);
    simulation
        .config
        .relocate_brokers(&device, &scenario, &state);
    assert!(same_buffer(&live, &simulation.config.portfolios));
    assert!(same_buffer(&directory, &simulation.config.broker_table));
    assert!(same_buffer(&quotes, &simulation.config.price_table));
    let history = device.read(&simulation.config.portfolios)?;
    let rates =
        [8, 9, 10].map(|id| history[(scenario.index_of(id).unwrap() - first) * PORTFOLIO_WORDS]);
    assert_eq!(rates, [25, 24, 25]);
    let slot = device.read_range(&directory, broker - first, 1)?[0] as usize;
    let members = device.read_range(&directory, count - first + REGIONS + 1 + slot, 1)?;
    assert_eq!(members, [broker as u32]);
    Ok(())
}
