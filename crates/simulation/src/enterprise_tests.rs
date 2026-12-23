use bad_econ_domain::Field;
use bad_econ_domain::Good;
use bad_econ_domain::enterprise::EnterpriseState;
use bad_econ_economy::registry::records::PendingRecord;
use bad_econ_enterprise::transitions::transitions;
use bad_econ_enterprise::*;

pub(crate) mod tests {
    use super::*;
    use crate::Simulation;
    use crate::economy_tests::news::revise;
    use crate::registry::request::{HouseholdSplit, Request, RequestKind, RequestWord};
    use anyhow::{Context, Result};
    use bad_econ_compute::Device;
    use bad_econ_compute::testing::device;
    use bad_econ_core::world::Version;
    use bad_econ_domain::{
        Experiment, FirmSeed, HouseholdLiquidity, HouseholdSeed, PerGood, Population, Position,
        Scenario, ScenarioConfig, State, Technique,
    };
    use bad_econ_domain::{Identity, Row};
    use bad_econ_world::tables::LocalMarket;

    #[derive(Clone, Copy, Debug)]
    enum Outlook {
        Open,
        CustomersServed,
        NoInputs,
        NoTools,
    }

    fn migration_scenario() -> anyhow::Result<Scenario> {
        let mut config = Scenario::industrial(257, 42, Experiment::Baseline)?
            .config()
            .clone();
        config.entrepreneurship.interested_per_mille = bad_econ_domain::PerMille::ZERO;
        config.commute_speed = 1;
        config.delivery_penalty = 10_000;
        config.household_liquidity = HouseholdLiquidity::Uniform;
        config.household_cash = 1_000_000;
        Scenario::new(config)
    }

    fn entry_scenario() -> anyhow::Result<Scenario> {
        let mut config = Scenario::industrial(3000, 42, Experiment::Baseline)?
            .config()
            .clone();
        config.entrepreneurship.interested_per_mille = bad_econ_domain::PerMille::WHOLE;
        config.household_liquidity = HouseholdLiquidity::Uniform;
        config.household_cash = 10_000_000;
        Scenario::new(config)
    }

    fn post_prices(simulation: &Simulation, good: Good, price: u32) -> Result<()> {
        let towns = simulation.world.config().towns.map.populations.len();
        revise::<LocalMarket>(simulation, |markets| {
            (0..towns).for_each(|town| {
                let market = town * Good::COUNT + good.index();
                markets.set_sellers(market, 1);
                markets.set_asking(market, price.into());
            });
        })
    }

    fn post_shortage(simulation: &Simulation, good: Good) -> Result<()> {
        let residents = simulation.world.config().towns.map.populations.clone();
        revise::<LocalMarket>(simulation, |markets| {
            residents.iter().enumerate().for_each(|(town, &seekers)| {
                let market = town * Good::COUNT + good.index();
                markets.set_seekers(market, seekers);
                markets.set_unserved(market, 1_000 * u64::from(seekers));
            });
        })
    }

    fn propose(simulation: &mut Simulation, device: &Device, day: u32) -> Result<Vec<RequestWord>> {
        simulation.world.begin(day.into())?;
        let petitions = super::propose(&simulation.world);
        Ok(PendingRecord::read(device, &petitions)?.into_iter().fold(
            vec![RequestWord::NONE; simulation.actors().len()],
            |mut requests, record| {
                requests[record.actor as usize] = record.request;
                requests
            },
        ))
    }

    #[test]
    fn transitions_reject_investments_and_purchases_without_a_target() -> Result<()> {
        let scenario = Scenario::baseline(4, 42, Experiment::Concentrated)?;
        let initial = scenario.initial()?;
        [RequestKind::Invest, RequestKind::Purchase]
            .into_iter()
            .try_for_each(|kind| {
                let mut requests = vec![RequestWord::NONE; initial.actors.len()];
                requests[0] = RequestWord::bare(kind);
                let mut state = initial.clone();
                assert!(transitions(&mut state, &scenario, &requests).is_err());
                anyhow::Ok(())
            })
    }

    #[test]
    fn cached_migration_needs_select_reachable_destinations_on_gpu() -> anyhow::Result<()> {
        #[derive(Clone, Copy, Debug)]
        enum Supplies {
            Available,
            MissingFood,
            MissingHeat,
        }

        let device = bad_econ_compute::testing::device(64)?;
        let scenario = migration_scenario()?;
        for day in [1, 20, 30, 120] {
            for supplies in [
                Supplies::Available,
                Supplies::MissingFood,
                Supplies::MissingHeat,
            ] {
                let mut actual = Simulation::new(scenario.clone(), device.clone())?;
                let mut initial = scenario.initial()?;
                let firms = initial.actors.firm_indices().collect::<Vec<_>>();
                let urban = firms
                    .iter()
                    .copied()
                    .filter(|&firm| {
                        initial.actors.kind(firm) == bad_econ_domain::ActorKind::Firm(Good::Bread)
                    })
                    .collect::<Vec<_>>();
                for owner in 0..scenario.config().households as usize {
                    let position = initial.actors.at(owner).position;
                    let employer = urban
                        .iter()
                        .copied()
                        .max_by_key(|&firm| position.distance(initial.actors.at(firm).position))
                        .expect("urban employer");
                    let rural = owner >= 64;
                    let employed = !(128..192).contains(&owner);
                    initial.set(
                        Field::Employer,
                        owner,
                        if employed { employer as u64 + 1 } else { 0 },
                    );
                    initial.set(Field::Employed, owner, u64::from(employed));
                    initial.set(Field::LivingMembers, owner, 1);
                    initial.set(Field::LandPlots, owner, u64::from(rural));
                    initial.set(Field::HouseholdBudget, owner, 480);
                    initial.set(
                        Field::Hours,
                        owner,
                        if (64..100).contains(&owner) { 480 } else { 20 },
                    );
                    initial.set(Field::IncomeForecast, owner, 4_800_000);
                    initial.set(
                        Field::FoodPrice,
                        owner,
                        if owner >= 192 { 9_000 } else { 100 },
                    );
                    initial.set(Field::NutritionNeed, owner, 1);
                    initial.set(Field::HeatingNeed, owner, 2);
                    initial.set(Field::MoveDue, owner, 0);
                    initial.set(Field::MoveTarget, owner, 0);
                    initial.set(Field::Shortage, owner, 0);
                    initial.set(Field::EquityInvested, owner, 1);
                }
                for firm in firms {
                    initial.set(
                        Field::EnterpriseStatus,
                        firm,
                        EnterpriseState::Operating as u64,
                    );
                    initial.set(Field::Cash, firm, 1_000_000);
                    initial.set(Field::Wage, firm, 10);
                    initial.set(Field::LaborMinutes, firm, 480);
                    initial.set(Field::Slots, firm, 100);
                    initial.set(Field::Price, firm, 1);
                    initial.set(Field::RetailOpen, firm, 1_000_000);
                    for good in [Good::Coal, Good::Wood] {
                        let field = scenario.fields() - bad_econ_domain::RetailAccount::FIELDS
                            + good as usize
                            - 1;
                        initial.values.set(field * scenario.actors() + firm, 1);
                    }
                    initial.set(
                        Field::Bread,
                        firm,
                        match supplies {
                            Supplies::MissingFood => 0,
                            _ => 1_000_000,
                        },
                    );
                    for field in [Field::Coal, Field::Wood] {
                        initial.set(
                            field,
                            firm,
                            match supplies {
                                Supplies::MissingHeat => 0,
                                _ => 1_000_000,
                            },
                        );
                    }
                }
                actual.world.write_state(&initial.values);
                propose(&mut actual, &device, day)?;
                let values = actual.world.ledger(Version::Live)?;
                let start = Field::MoveTarget as usize * actual.world.metadata.actors.len();
                let targets = values.read(start..start + scenario.config().households as usize);
                assert!(targets[100..].iter().all(|&target| target == 0));
                let farm_moves = (64..100)
                    .filter(|&owner| targets[owner] > 0)
                    .collect::<Vec<_>>();
                assert!(
                    farm_moves
                        .iter()
                        .all(|&owner| (day as usize + owner).is_multiple_of(30))
                );
                match supplies {
                    Supplies::Available => {
                        assert!(targets[..64].iter().any(|&target| target > 0));
                        assert!(!farm_moves.is_empty(), "day {day}");
                    }
                    _ => assert!(targets.iter().all(|&target| target == 0)),
                }
            }
        }
        Ok(())
    }

    #[test]
    fn migrants_pass_over_unaffordable_top_wages_for_affordable_work_on_gpu() -> anyhow::Result<()>
    {
        #[derive(Clone, Copy, Debug)]
        enum TopEmployerRent {
            Ordinary,
            Unaffordable,
        }

        let device = bad_econ_compute::testing::device(64)?;
        let scenario = migration_scenario()?;
        let households = scenario.config().households as usize;
        let landlord = households - 1;
        let mut initial = scenario.initial()?;
        let firms = initial.actors.firm_indices().collect::<Vec<_>>();
        let urban = firms
            .iter()
            .copied()
            .filter(|&firm| {
                !matches!(
                    initial.actors.kind(firm).good(),
                    Some(
                        Good::Grain
                            | Good::Flax
                            | Good::Cotton
                            | Good::Dye
                            | Good::Housing
                            | Good::Railway
                    )
                )
            })
            .collect::<Vec<_>>();
        let top = *urban
            .first()
            .ok_or_else(|| anyhow::anyhow!("the industrial scenario has urban employers"))?;
        for owner in 0..households {
            initial.set(Field::Employer, owner, 0);
            initial.set(Field::Employed, owner, 0);
            initial.set(Field::LivingMembers, owner, 1);
            initial.set(Field::LandPlots, owner, 0);
            initial.set(Field::HouseholdBudget, owner, 480);
            initial.set(Field::Hours, owner, 20);
            initial.set(Field::IncomeForecast, owner, 4_800_000);
            initial.set(Field::FoodPrice, owner, 100);
            initial.set(Field::NutritionNeed, owner, 1);
            initial.set(Field::HeatingNeed, owner, 2);
            initial.set(Field::MoveDue, owner, 0);
            initial.set(Field::MoveTarget, owner, 0);
            initial.set(Field::Shortage, owner, 0);
            initial.set(Field::EquityInvested, owner, 1);
        }
        initial.set(Field::Price, landlord, 1_000_000);
        for &firm in &firms {
            initial.set(
                Field::EnterpriseStatus,
                firm,
                EnterpriseState::Operating as u64,
            );
            initial.set(Field::Cash, firm, 1_000_000);
            initial.set(Field::Wage, firm, 10);
            initial.set(Field::LaborMinutes, firm, 480);
            initial.set(Field::Slots, firm, 100);
            initial.set(Field::Price, firm, 1);
            initial.set(Field::RetailOpen, firm, 1_000_000);
            for good in [Good::Coal, Good::Wood] {
                let field =
                    scenario.fields() - bad_econ_domain::RetailAccount::FIELDS + good as usize - 1;
                initial.values.set(field * scenario.actors() + firm, 1);
            }
            for field in [Field::Bread, Field::Coal, Field::Wood] {
                initial.set(field, firm, 1_000_000);
            }
        }
        initial.set(Field::Wage, top, 20);
        let targets = |rent: TopEmployerRent| -> anyhow::Result<Vec<u64>> {
            let mut state = initial.clone();
            state.set(
                Field::Landlord,
                top,
                match rent {
                    TopEmployerRent::Ordinary => 0,
                    TopEmployerRent::Unaffordable => landlord as u64 + 1,
                },
            );
            let mut simulation = Simulation::new(scenario.clone(), device.clone())?;
            simulation
                .world
                .configure(|config| config.household_rent = 1);
            simulation.world.write_state(&state.values);
            propose(&mut simulation, &device, 1)?;
            let values = simulation.world.ledger(Version::Live)?;
            let start = Field::MoveTarget as usize * simulation.world.metadata.actors.len();
            Ok(values.read(start..start + landlord))
        };
        let ordinary = targets(TopEmployerRent::Ordinary)?;
        let drawn = (0..landlord)
            .filter(|&owner| ordinary[owner] == top as u64 + 1)
            .collect::<Vec<_>>();
        assert!(!drawn.is_empty());
        let unaffordable = targets(TopEmployerRent::Unaffordable)?;
        assert!(unaffordable.iter().all(|&target| target != top as u64 + 1));
        assert!(drawn.iter().all(|&owner| {
            unaffordable[owner]
                .checked_sub(1)
                .is_some_and(|firm| urban.contains(&(firm as usize)))
        }));
        Ok(())
    }

    #[test]
    fn pooled_founding_reviews_scale_with_interested_adults_on_gpu() -> anyhow::Result<()> {
        #[derive(Clone, Copy, Debug)]
        enum Interest {
            Universal,
            Absent,
        }

        let device = bad_econ_compute::testing::device(64)?;
        for interest in [Interest::Universal, Interest::Absent] {
            let mut config = Scenario::for_people(
                3000,
                bad_econ_domain::CohortSizes {
                    workers: std::num::NonZeroU32::new(30).expect("cohort size"),
                    farmers: std::num::NonZeroU32::new(30).expect("cohort size"),
                },
                bad_econ_domain::Economy::Industrial,
                42,
                Experiment::Baseline,
            )?
            .config()
            .clone();
            config.entrepreneurship.interested_per_mille = match interest {
                Interest::Universal => bad_econ_domain::PerMille::WHOLE,
                Interest::Absent => bad_econ_domain::PerMille::ZERO,
            };
            let scenario = Scenario::new(config)?;
            let mut simulation = Simulation::new(scenario.clone(), device.clone())?;
            let mut initial = scenario.initial()?;
            let pooled = (0..scenario.population_rows())
                .filter(|&row| {
                    initial.actors.kind(row).is_household() && initial.actors.at(row).capacity > 1
                })
                .collect::<Vec<_>>();
            assert!(pooled.len() >= 30, "only {} pooled rows", pooled.len());
            let adults = |row: usize| (row % 30 + 1) as u64;
            for &row in &pooled {
                for (field, value) in [
                    (Field::LivingMembers, adults(row)),
                    (Field::YoungAdults, adults(row)),
                    (Field::OlderAdults, 0),
                    (Field::Cash, adults(row) * 10_000_000),
                    (Field::InvestmentFirm, 0),
                    (Field::InvestmentGood, 0),
                    (Field::RentArrears, 0),
                    (Field::SplitPerson, 0),
                    (Field::CohortDelegate, 1),
                    (Field::MoveDue, 1_000_000),
                ] {
                    initial.set(field, row, value);
                }
            }
            for firm in initial.actors.firm_indices().collect::<Vec<_>>() {
                let good = initial
                    .actors
                    .kind(firm)
                    .good()
                    .ok_or_else(|| anyhow::anyhow!("expected a firm"))?;
                initial.set(
                    Field::EnterpriseStatus,
                    firm,
                    EnterpriseState::Operating as u64,
                );
                initial.set(Field::inventory(good), firm, 1_000);
                initial.set(Field::Price, firm, 10);
                initial.set(Field::Sales, firm, 0);
                initial.set(Field::Demand, firm, 0);
            }
            for good in [Good::Flour, Good::Construction, Good::Tools] {
                post_prices(&simulation, good, 1)?;
            }
            post_shortage(&simulation, Good::Bread)?;
            simulation.run_stage("carry_news")?;
            let mut founding_days = vec![0u64; pooled.len()];
            for day in 1..=30 {
                simulation.world.write_state(&initial.values);
                let requests = propose(&mut simulation, &device, day)?;
                founding_days
                    .iter_mut()
                    .zip(&pooled)
                    .for_each(|(days, &row)| {
                        *days += u64::from(
                            requests[row] == RequestWord::household(HouseholdSplit::SeparateOwner)
                                || requests[row].enters_enterprise(),
                        );
                    });
            }
            pooled
                .iter()
                .zip(&founding_days)
                .for_each(|(&row, &days)| match interest {
                    Interest::Universal => assert_eq!(days, adults(row), "row {row}"),
                    Interest::Absent => assert_eq!(days, 0, "row {row}"),
                });
        }
        Ok(())
    }

    #[test]
    fn founders_budget_construction_at_the_price_heard_in_town_or_the_opening_price_on_gpu()
    -> anyhow::Result<()> {
        #[derive(Clone, Copy, Debug)]
        enum Builders {
            Cheap,
            Dear,
            Unheard,
        }

        #[derive(Clone, Copy, Debug)]
        enum Entry {
            Admitted,
            Refused,
        }

        let device = bad_econ_compute::testing::device(64)?;
        let scenario = entry_scenario()?;
        for (builders, entry) in [
            (Builders::Cheap, Entry::Admitted),
            (Builders::Dear, Entry::Refused),
            (Builders::Unheard, Entry::Admitted),
        ] {
            let mut simulation = Simulation::new(scenario.clone(), device.clone())?;
            let mut initial = scenario.initial()?;
            for owner in 0..scenario.config().households as usize {
                initial.set(
                    Field::LivingMembers,
                    owner,
                    u64::from(scenario.config().demography.initial_household_members),
                );
                initial.set(Field::InvestmentFirm, owner, 0);
                initial.set(Field::InvestmentGood, owner, 1);
                initial.set(Field::Tools, owner, 3);
            }
            for firm in initial.actors.firm_indices().collect::<Vec<_>>() {
                let good = initial
                    .actors
                    .kind(firm)
                    .good()
                    .ok_or_else(|| anyhow::anyhow!("expected a firm"))?;
                let (status, price, unfilled) = match good {
                    Good::Bread => (
                        EnterpriseState::Operating,
                        u64::from(bad_econ_domain::arithmetic::PRICE_LIMIT),
                        1_000_000,
                    ),
                    _ => (EnterpriseState::Dormant, 1, 0),
                };
                initial.set(Field::EnterpriseStatus, firm, status as u64);
                initial.set(Field::Price, firm, price);
                initial.set(Field::inventory(good), firm, 0);
                initial.set(Field::Unfilled, firm, unfilled);
            }
            simulation.world.write_state(&initial.values);
            post_prices(&simulation, Good::Flour, 1)?;
            match builders {
                Builders::Cheap => post_prices(&simulation, Good::Construction, 1)?,
                Builders::Dear => post_prices(&simulation, Good::Construction, 1_000_000)?,
                Builders::Unheard => (),
            }
            propose(&mut simulation, &device, 1)?;
            let values = simulation.world.ledger(Version::Live)?;
            let stride = simulation.world.metadata.actors.len();
            let producers = (0..scenario.config().households as usize)
                .filter(|&owner| {
                    values.at(Field::InvestmentGood as usize * stride + owner)
                        >> RequestWord::KIND_SHIFT
                        == u64::from(RequestKind::ProducerEntry.code())
                })
                .count();
            match entry {
                Entry::Admitted => assert!(producers > 0, "{builders:?} builders blocked entry"),
                Entry::Refused => assert_eq!(producers, 0, "{builders:?} builders admitted entry"),
            }
        }
        Ok(())
    }

    #[test]
    fn founders_copy_a_trade_only_with_unserved_customers_inputs_and_tools_on_gpu()
    -> anyhow::Result<()> {
        let device = bad_econ_compute::testing::device(64)?;
        let scenario = entry_scenario()?;
        for (day, outlook) in [1, 20, 30, 120].into_iter().flat_map(|day| {
            [
                Outlook::Open,
                Outlook::CustomersServed,
                Outlook::NoInputs,
                Outlook::NoTools,
            ]
            .map(|outlook| (day, outlook))
        }) {
            let mut actual = Simulation::new(scenario.clone(), device.clone())?;
            let mut initial = scenario.initial()?;
            for owner in 0..scenario.config().households as usize {
                initial.set(
                    Field::LivingMembers,
                    owner,
                    u64::from(scenario.config().demography.initial_household_members),
                );
                initial.set(Field::InvestmentFirm, owner, 0);
                initial.set(Field::InvestmentGood, owner, 1);
                initial.set(
                    Field::Tools,
                    owner,
                    match outlook {
                        Outlook::NoTools => 0,
                        _ => 3,
                    },
                );
                initial.set(Field::Wood, owner, 10);
            }
            for firm in initial.actors.firm_indices().collect::<Vec<_>>() {
                let good = initial
                    .actors
                    .kind(firm)
                    .good()
                    .ok_or_else(|| anyhow::anyhow!("expected a firm"))?;
                initial.set(
                    Field::EnterpriseStatus,
                    firm,
                    match good {
                        Good::Bread | Good::Flour | Good::Construction => {
                            EnterpriseState::Operating as u64
                        }
                        _ => EnterpriseState::Dormant as u64,
                    },
                );
                match good {
                    Good::Bread => {
                        initial.set(
                            Field::Price,
                            firm,
                            u64::from(bad_econ_domain::arithmetic::PRICE_LIMIT),
                        );
                        initial.set(Field::Bread, firm, 0);
                        initial.set(
                            Field::Unfilled,
                            firm,
                            match outlook {
                                Outlook::CustomersServed => 0,
                                _ => 1_000_000,
                            },
                        );
                    }
                    Good::Flour => initial.set(Field::Flour, firm, 0),
                    _ => (),
                }
            }
            actual.world.write_state(&initial.values);
            post_prices(
                &actual,
                Good::Flour,
                match outlook {
                    Outlook::NoInputs => 0,
                    _ => 1,
                },
            )?;
            propose(&mut actual, &device, day)?;
            let values = actual.world.ledger(Version::Live)?;
            let stride = actual.world.metadata.actors.len();
            let producers = (0..scenario.config().households as usize)
                .filter(|&owner| {
                    crate::registry::request::RequestWord::from_bits(
                        values.at(Field::InvestmentGood as usize * stride + owner) as u32,
                    )
                    .is(crate::registry::request::RequestKind::ProducerEntry)
                })
                .collect::<Vec<_>>();
            match outlook {
                Outlook::Open => {
                    assert!(!producers.is_empty(), "day {day}: no producer discoveries");
                    for owner in producers {
                        assert_eq!(
                            values.at(Field::ReplacementCost as usize * stride + owner),
                            1
                        );
                        assert_eq!(
                            values.at(Field::SecondInputCost as usize * stride + owner),
                            0
                        );
                    }
                }
                _ => assert!(producers.is_empty(), "day {day}: entered with {outlook:?}"),
            }
        }
        Ok(())
    }

    fn fuel_firms(simulation: &mut Simulation) -> Result<Vec<Record>> {
        let state = simulation.download()?;
        Ok(state
            .actors
            .firm_indices()
            .filter(|&firm| {
                matches!(
                    state.actors.kind(firm).good(),
                    Some(Good::Coal | Good::Wood)
                )
            })
            .map(|firm| Record {
                status: state.get(Field::EnterpriseStatus, firm),
                tools: state.get(Field::InstalledTools, firm),
                position: state.actors.at(firm).position,
                good: state.actors.kind(firm).good(),
            })
            .collect())
    }

    struct Record {
        status: u64,
        tools: u64,
        position: Position,
        good: Option<Good>,
    }

    #[test]
    fn families_start_the_fuel_trade_a_farming_town_lacks_and_wait_for_a_builder_on_gpu()
    -> Result<()> {
        let mut config = Scenario::baseline(1000, 42, Experiment::Baseline)?
            .config()
            .clone();
        config.entrepreneurship.interested_per_mille = bad_econ_domain::PerMille::literal(100);
        config.household_liquidity = HouseholdLiquidity::Uniform;
        config.household_cash = 100_000;
        let scenario = Scenario::new(config)?;
        let mut simulation = Simulation::new(scenario.clone(), device(64)?)?;
        assert!(fuel_firms(&mut simulation)?.is_empty());
        for _ in 0..90 {
            simulation.advance()?;
        }
        let founded = fuel_firms(&mut simulation)?;
        assert!(founded.iter().any(|firm| firm.tools > 0));
        assert!(founded.iter().all(|firm| {
            firm.status == EnterpriseState::Forming as u64
                && firm
                    .good
                    .is_some_and(|good| scenario.has_resource(good, firm.position))
        }));
        Ok(())
    }

    fn observed(simulation: &mut Simulation) -> Result<()> {
        assert_eq!(simulation.observe()?, simulation.snapshot);
        Ok(())
    }

    fn acquisition_config(seed: u64) -> Result<ScenarioConfig> {
        let mut config = Scenario::baseline(4, seed, Experiment::Concentrated)?
            .config()
            .clone();
        config.reserve = 0;
        let position = Position { x: 1, y: 1 };
        config.population = Some(Population {
            households: (1..=4)
                .map(|identity| HouseholdSeed {
                    identity: Identity(identity),
                    position,
                    cash: 0,
                    inventories: Good::food([0, 0, 30]),
                    fatigue: 0,
                })
                .collect(),
            firms: (5..=7)
                .map(|identity| FirmSeed {
                    identity: Identity(identity),
                    position,
                    owner: Identity(match identity {
                        5 => 1,
                        _ => 2,
                    }),
                    good: Good::Bread,
                    cash: match identity {
                        5 => 10_000,
                        6 => 40,
                        _ => 41,
                    },
                    inventories: PerGood::default(),
                    capacity: 1,
                    technique: Technique {
                        labor_minutes: 60,
                        input_ticks: bad_econ_domain::InputTicks::each(1),
                        output_ticks: 1,
                        crew: bad_econ_domain::Technique::SINGLE,
                    },
                    wage: 1,
                    price: 10,
                })
                .collect(),
        });
        Ok(config)
    }

    fn monthly_review_state(scenario: &Scenario) -> Result<State> {
        let mut state = scenario.initial()?;
        state.day = 30;
        for household in 0..4 {
            state.set(Field::LivingMembers, household, 1);
        }
        Ok(state)
    }

    #[test]
    fn company_purchases_price_all_sites_and_respect_each_shareholder_on_gpu() -> Result<()> {
        use bad_econ_domain::{
            company::Company,
            enterprise::{Ownership, OwnershipShare},
        };

        let device = device(64)?;
        for (seed, opening, closing, reserve, sold) in [
            (2, 50, 50, 0, true),
            (1, 50, 50, 0, false),
            (2, 50, 100, 0, false),
            (1, 100, 50, 0, true),
            (2, 50, 50, 9900, false),
        ] {
            let mut config = acquisition_config(seed)?;
            config.reserve = reserve;
            config.companies = vec![Company {
                identity: Identity(6),
                sites: vec![Identity(6), Identity(7)],
            }];
            config.ownership = vec![Ownership {
                firm: Identity(6),
                shares: vec![
                    OwnershipShare {
                        household: Identity(2),
                        units: 250_000,
                    },
                    OwnershipShare {
                        household: Identity(3),
                        units: 750_000,
                    },
                ],
            }];
            let scenario = Scenario::new(config)?;
            let mut state = monthly_review_state(&scenario)?;
            state.set(Field::BusinessOpeningCash, 6, opening);
            state.set(Field::BusinessClosingCash, 6, closing);
            state.set(Field::BusinessRevenue, 6, closing);
            state.set(Field::BusinessOpeningCash, 4, 60);
            state.set(Field::BusinessClosingCash, 4, 50);
            let mut sim = Simulation::from_state(scenario, state, device.clone())?;
            sim.enterprises().commit_enterprises()?;
            observed(&mut sim)?;
            let actual = sim.download()?;
            assert_eq!(
                actual.company_identity(Identity(7)) == Identity(5),
                sold,
                "seed {seed} with profit {} and reserve {reserve}",
                i128::from(closing) - i128::from(opening)
            );
            let price = if sold { 281 } else { 0 };
            assert_eq!(actual.get(Field::Cash, 4), 10_000 - price);
            assert_eq!(actual.get(Field::Cash, 1), price / 4);
            assert_eq!(actual.get(Field::Cash, 2), price - price / 4);
            assert_eq!(actual.get(Field::Cash, 5), 40);
            assert_eq!(actual.get(Field::Cash, 6), 41);
            assert_eq!(actual.actors.at(6).owner, Row(usize::from(!sold)));
            assert_eq!(actual.ownership[2].shares, actual.ownership[1].shares);
            assert_eq!(
                actual.get(Field::InvestmentFirm, 1),
                if sold { 0 } else { 7 }
            );
            {
                let rows = crate::reporting::company_report::CompanyReport::new(
                    crate::reporting::company_report::FirmSite::read_all(&sim)?,
                )?
                .companies;
                assert_eq!(rows.len(), if sold { 1 } else { 2 });
                let owner = rows
                    .iter()
                    .find(|company| company.identity == actual.company_identity(Identity(7)))
                    .unwrap();
                assert_eq!(owner.size.sites, if sold { 3 } else { 2 });
                assert_eq!(owner.size.worker_capacity, owner.size.sites as u64);
                assert_eq!(
                    owner.profit,
                    i128::from(closing) - i128::from(opening) - if sold { 10 } else { 0 }
                );
            }
            sim.world.save()?;
            let mut replay = Simulation::from_checkpoint(sim.checkpoint()?, device.clone())?;
            assert_eq!(actual, replay.download()?);
        }
        Ok(())
    }

    #[test]
    fn company_purchases_prefer_familiar_lines_and_require_scale_to_diversify_on_gpu() -> Result<()>
    {
        use bad_econ_domain::{company::Company, enterprise::Distributor};

        #[derive(Clone, Copy, Debug)]
        enum Target {
            OtherProduct,
            OtherModel,
            MixedCompany,
            FamiliarAlternative,
        }

        let device = device(64)?;
        for (target, capacity, site_count, acquired) in [
            (Target::OtherProduct, 249, 2, false),
            (Target::OtherProduct, 250, 2, true),
            (Target::OtherProduct, 24, 24, false),
            (Target::OtherProduct, 25, 25, true),
            (Target::OtherModel, 249, 2, false),
            (Target::OtherModel, 250, 2, true),
            (Target::MixedCompany, 249, 1, false),
            (Target::FamiliarAlternative, 250, 1, true),
        ] {
            let mut config = acquisition_config(2)?;
            let population = config
                .population
                .as_mut()
                .context("acquisition population")?;
            let base = population.firms[0].clone();
            let buyer = &mut population.firms[0];
            buyer.capacity = capacity - (site_count - 1);
            let mut buyer_sites = vec![buyer.identity];
            for number in 1..site_count {
                let id = 7 + u64::from(number);
                buyer_sites.push(Identity(id));
                population.firms.push(FirmSeed {
                    identity: Identity(id),
                    cash: 0,
                    capacity: 1,
                    ..base.clone()
                });
            }
            config.firms = population.firms.len() as u32;
            config.companies = vec![Company {
                identity: Identity(5),
                sites: buyer_sites,
            }];
            match target {
                Target::OtherProduct => {
                    population.firms[1].good = Good::Flour;
                    population.firms[2].good = Good::Flour;
                }
                Target::OtherModel => {
                    config.distributors = [6, 7]
                        .map(|firm| Distributor {
                            firm: Identity(firm),
                            good: Good::Bread,
                            handling_minutes: 60,
                            units_per_shift: 2,
                            reserve_days: 1,
                            margin_per_mille: bad_econ_domain::PerMille::literal(100),
                        })
                        .to_vec();
                }
                Target::MixedCompany => {
                    population.firms[1].good = Good::Flour;
                    config.companies.push(Company {
                        identity: Identity(6),
                        sites: vec![Identity(6), Identity(7)],
                    });
                }
                Target::FamiliarAlternative => {
                    population.firms[1].good = Good::Flour;
                }
            }
            let scenario = Scenario::new(config)?;
            let initial = monthly_review_state(&scenario)?;
            let mut simulation = Simulation::from_state(scenario, initial, device.clone())?;
            simulation.enterprises().commit_enterprises()?;
            observed(&mut simulation)?;
            let state = simulation.download()?;
            let bought = [6, 7]
                .into_iter()
                .filter(|&id| state.company_identity(Identity(id)) == Identity(5))
                .collect::<Vec<_>>();
            assert_eq!(
                bought.len(),
                usize::from(acquired),
                "{target:?} at {capacity} worker places and {site_count} sites"
            );
            if let Target::FamiliarAlternative = target {
                assert_eq!(bought, vec![7]);
            }
        }
        Ok(())
    }

    #[test]
    fn small_companies_bid_only_for_companies_in_their_lines_on_gpu() -> Result<()> {
        use bad_econ_domain::company::Company;

        #[derive(Clone, Copy, Debug)]
        enum Case {
            Unfamiliar,
            Familiar,
            Diversified,
            SecondLine,
            MixedTarget,
        }

        let device = device(64)?;
        for (case, targets) in [
            (Case::Unfamiliar, vec![]),
            (Case::Familiar, vec![6]),
            (Case::Diversified, vec![5, 6]),
            (Case::SecondLine, vec![5, 6]),
            (Case::MixedTarget, vec![]),
        ] {
            let mut config = acquisition_config(2)?;
            let population = config
                .population
                .as_mut()
                .context("acquisition population")?;
            let base = population.firms[0].clone();
            population.firms[1].good = Good::Flour;
            match case {
                Case::Unfamiliar => population.firms[2].good = Good::Flour,
                Case::Familiar => (),
                Case::Diversified => {
                    population.firms[0].capacity = 250;
                    population.firms[2].good = Good::Flour;
                }
                Case::SecondLine => {
                    population.firms[2].good = Good::Flour;
                    population.firms.push(FirmSeed {
                        identity: Identity(8),
                        good: Good::Flour,
                        cash: 0,
                        ..base
                    });
                    config.companies = vec![Company {
                        identity: Identity(5),
                        sites: vec![Identity(5), Identity(8)],
                    }];
                }
                Case::MixedTarget => {
                    config.companies = vec![Company {
                        identity: Identity(6),
                        sites: vec![Identity(6), Identity(7)],
                    }];
                }
            }
            config.firms = population.firms.len() as u32;
            let scenario = Scenario::new(config)?;
            let initial = monthly_review_state(&scenario)?;
            let mut simulation = Simulation::from_state(scenario, initial, device.clone())?;
            let requests = propose(&mut simulation, &device, 30)?;
            let bid = match requests[4].decode() {
                Request::Purchase(target) => Some(target),
                _ => None,
            };
            assert_eq!(bid.is_some(), !targets.is_empty(), "{case:?} bid {bid:?}");
            assert!(
                bid.is_none_or(|target| targets.contains(&target)),
                "{case:?} bid {bid:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn entrepreneurs_buy_whole_businesses_in_any_line_on_gpu() -> Result<()> {
        use bad_econ_domain::{company::Company, enterprise::OwnershipShare};

        #[derive(Clone, Copy, Debug)]
        enum Funds {
            Ample,
            Short,
        }

        let device = device(64)?;
        for funds in [Funds::Ample, Funds::Short] {
            let mut config = acquisition_config(2)?;
            config.entrepreneurship.interested_per_mille = bad_econ_domain::PerMille::WHOLE;
            config.household_production =
                bad_econ_domain::enterprise::HouseholdProduction::industrial();
            config.companies = vec![Company {
                identity: Identity(6),
                sites: vec![Identity(6), Identity(7)],
            }];
            let population = config
                .population
                .as_mut()
                .context("acquisition population")?;
            population.households[3].cash = match funds {
                Funds::Ample => 100_000,
                Funds::Short => 30_000,
            };
            population.firms[1].good = Good::Flour;
            population
                .firms
                .iter_mut()
                .enumerate()
                .for_each(|(offset, firm)| {
                    firm.cash = match (funds, offset) {
                        (Funds::Ample, 0) => 200_000,
                        (Funds::Ample, _) => firm.cash,
                        (Funds::Short, _) => 30_000,
                    }
                });
            let scenario = Scenario::new(config)?;
            let mut initial = monthly_review_state(&scenario)?;
            initial.day = 27;
            for firm in 4..7 {
                initial.set(Field::Demand, firm, 0);
            }
            let mut simulation = Simulation::from_state(scenario, initial.clone(), device.clone())?;
            let requests = propose(&mut simulation, &device, 27)?;
            assert!(
                matches!(requests[3].decode(), Request::Purchase(_)),
                "{funds:?} request {:?}",
                requests[3].decode()
            );
            simulation.enterprises().commit_enterprises()?;
            observed(&mut simulation)?;
            let state = simulation.download()?;
            let bought = (4..7)
                .filter(|&firm| state.actors.at(firm).owner == Row(3))
                .collect::<Vec<_>>();
            let paid = initial.get(Field::Cash, 3) - state.get(Field::Cash, 3);
            let received = (0..2)
                .map(|household| {
                    state.get(Field::Cash, household) - initial.get(Field::Cash, household)
                })
                .sum::<u64>();
            assert_eq!(paid, received, "{funds:?}");
            assert_eq!(state.get(Field::InvestmentGood, 3), 0, "{funds:?}");
            match funds {
                Funds::Ample => {
                    assert_eq!(bought, vec![5, 6]);
                    assert!(paid > 0);
                    assert_eq!(
                        state.company_sites(Identity(7)),
                        vec![Identity(6), Identity(7)]
                    );
                    assert!(bought.iter().all(|&firm| {
                        state
                            .ownership
                            .iter()
                            .find(|ownership| ownership.firm == state.actors.at(firm).identity)
                            .is_some_and(|ownership| {
                                ownership.shares
                                    == vec![OwnershipShare {
                                        household: Identity(4),
                                        units: 1_000_000,
                                    }]
                            })
                    }));
                    assert!(
                        state
                            .assigned(Field::InvestmentFirm, 3)
                            .row()
                            .is_some_and(|firm| bought.contains(&firm))
                    );
                }
                Funds::Short => {
                    assert!(bought.is_empty());
                    assert_eq!(paid, 0);
                }
            }
        }
        Ok(())
    }
}
