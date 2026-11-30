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
    let scenario = tools_market()?;
    let mut initial = scenario.initial()?;
    let first = scenario.population_rows();
    let good = Good::Tools as u32;
    let hub = scenario.index_of(10).unwrap();
    let count = initial.actors.len();
    let device = crate::simulation::tests::device(64)?;
    for partners in [[8, 9], [9, 8]] {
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
        let row = config.price_table.meta.num_elements() - (ids.len() - slot) * BROKER_WORDS;
        let words = device.read_range(
            &config.price_table,
            row + BROKER_HEADER + MASKS + DIRECT_LISTINGS * LISTING_WORDS,
            DIRECT_LISTINGS * LISTING_WORDS,
        )?;
        let mut suppliers: Vec<_> = words
            .chunks_exact(LISTING_WORDS)
            .map(|listing| listing[0] as usize)
            .collect();
        suppliers.sort_unstable();
        let expected: Vec<_> = (4..8).map(|id| scenario.index_of(id).unwrap()).collect();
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
