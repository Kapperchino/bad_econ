use super::*;
use crate::domain::{Experiment, HouseholdLiquidity, Scenario};
use crate::simulation::registry::request::{HouseholdSplit, RequestKind, RequestWord};
use crate::simulation::{Simulation, decode, encode};

#[derive(Clone, Copy, Debug)]
enum EntryInputs {
    Stocked,
    Missing,
}

#[derive(Clone, Copy, Debug)]
enum IncumbentDemand {
    Served,
    Unserved,
}

#[test]
fn cached_migration_needs_preserve_destinations_and_compacted_records_on_gpu() -> anyhow::Result<()>
{
    #[derive(Clone, Copy, Debug)]
    enum Supplies {
        Available,
        MissingFood,
        MissingHeat,
    }

    let device = crate::simulation::tests::device(64)?;
    let mut config = Scenario::industrial(257, 42, Experiment::Baseline)?
        .config()
        .clone();
    config.entrepreneurship.interested_per_mille = crate::domain::PerMille::ZERO;
    config.commute_speed = 1;
    config.delivery_penalty = 10_000;
    config.household_liquidity = HouseholdLiquidity::Uniform;
    config.household_cash = 1_000_000;
    let scenario = Scenario::new(config)?;
    for day in [1, 20, 30, 120] {
        for supplies in [
            Supplies::Available,
            Supplies::MissingFood,
            Supplies::MissingHeat,
        ] {
            let expected = Simulation::new(scenario.clone(), device.clone())?;
            let actual = Simulation::new(scenario.clone(), device.clone())?;
            let mut initial = scenario.initial()?;
            let firms = initial.actors.firm_indices().collect::<Vec<_>>();
            let urban = firms
                .iter()
                .copied()
                .filter(|&firm| {
                    initial.actors.kind(firm) == crate::domain::ActorKind::Firm(Good::Bread)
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
                    let field = scenario.fields() - crate::domain::RetailAccount::FIELDS
                        + good as usize
                        - 1;
                    initial.values[field * scenario.actors() + firm] = 1;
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
            for (simulation, mode) in [
                (&expected, EntryQuoteMode::Sampled),
                (&actual, EntryQuoteMode::Cached),
            ] {
                device.write(
                    &simulation.economy.state,
                    bytemuck::cast_slice(&encode(&crate::simulation::gpu::tensor::state_values(
                        &initial.values,
                        initial.actors.len(),
                        simulation.economy.config.state_stride as usize,
                    ))),
                );
                let records = RecordBuffers {
                    requests: &simulation.runtimes.enterprise_requests,
                    births: simulation.runtimes.demography.birth_buffer(),
                    scratch: &simulation.market.work.scratch,
                };
                propose_quotes(
                    DeviceEconomy {
                        device: &device,
                        ..simulation.gpu()
                    },
                    &simulation.economy.spatial,
                    records,
                    day,
                    mode,
                );
            }
            let values = device.read(&actual.economy.state)?;
            assert_eq!(
                values,
                device.read(&expected.economy.state)?,
                "day {day}, {supplies:?}"
            );
            let values = decode(&values);
            let start = Field::MoveTarget as usize * actual.economy.config.state_stride as usize;
            let targets = &values[start..start + scenario.config().households as usize];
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
            let pending = |simulation: &Simulation| {
                crate::simulation::registry::records::PendingRecords::read(
                    &device,
                    RecordBuffers {
                        requests: &simulation.runtimes.enterprise_requests,
                        births: simulation.runtimes.demography.birth_buffer(),
                        scratch: &simulation.market.work.scratch,
                    },
                    &simulation.market.searches.requests,
                )
            };
            assert_eq!(pending(&actual)?.records, pending(&expected)?.records);
        }
    }
    Ok(())
}

#[test]
fn migrants_pass_over_unaffordable_top_wages_for_affordable_work_on_gpu() -> anyhow::Result<()> {
    #[derive(Clone, Copy, Debug)]
    enum TopEmployerRent {
        Ordinary,
        Unaffordable,
    }

    let device = crate::simulation::tests::device(64)?;
    let mut config = Scenario::industrial(257, 42, Experiment::Baseline)?
        .config()
        .clone();
    config.entrepreneurship.interested_per_mille = crate::domain::PerMille::ZERO;
    config.commute_speed = 1;
    config.delivery_penalty = 10_000;
    config.household_liquidity = HouseholdLiquidity::Uniform;
    config.household_cash = 1_000_000;
    let scenario = Scenario::new(config)?;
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
                scenario.fields() - crate::domain::RetailAccount::FIELDS + good as usize - 1;
            initial.values[field * scenario.actors() + firm] = 1;
        }
        for field in [Field::Bread, Field::Coal, Field::Wood] {
            initial.set(field, firm, 1_000_000);
        }
    }
    initial.set(Field::Wage, top, 20);
    let targets = |rent: TopEmployerRent, mode: EntryQuoteMode| -> anyhow::Result<Vec<u64>> {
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
        simulation.economy.config.household_rent = 1;
        device.write(
            &simulation.economy.state,
            bytemuck::cast_slice(&encode(&crate::simulation::gpu::tensor::state_values(
                &state.values,
                state.actors.len(),
                simulation.economy.config.state_stride as usize,
            ))),
        );
        propose_quotes(
            DeviceEconomy {
                device: &device,
                ..simulation.gpu()
            },
            &simulation.economy.spatial,
            RecordBuffers {
                requests: &simulation.runtimes.enterprise_requests,
                births: simulation.runtimes.demography.birth_buffer(),
                scratch: &simulation.market.work.scratch,
            },
            1,
            mode,
        );
        let values = decode(&device.read(&simulation.economy.state)?);
        let start = Field::MoveTarget as usize * simulation.economy.config.state_stride as usize;
        Ok(values[start..start + landlord].to_vec())
    };
    let ordinary = targets(TopEmployerRent::Ordinary, EntryQuoteMode::Cached)?;
    let drawn = (0..landlord)
        .filter(|&owner| ordinary[owner] == top as u64 + 1)
        .collect::<Vec<_>>();
    assert!(!drawn.is_empty());
    let unaffordable = targets(TopEmployerRent::Unaffordable, EntryQuoteMode::Cached)?;
    assert_eq!(
        unaffordable,
        targets(TopEmployerRent::Unaffordable, EntryQuoteMode::Sampled)?
    );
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

    let device = crate::simulation::tests::device(64)?;
    for interest in [Interest::Universal, Interest::Absent] {
        let mut config = Scenario::for_people(
            3000,
            crate::domain::CohortSizes {
                workers: std::num::NonZeroU32::new(30).expect("cohort size"),
                farmers: std::num::NonZeroU32::new(30).expect("cohort size"),
            },
            crate::domain::Economy::Industrial,
            42,
            Experiment::Baseline,
        )?
        .config()
        .clone();
        config.entrepreneurship.interested_per_mille = match interest {
            Interest::Universal => crate::domain::PerMille::WHOLE,
            Interest::Absent => crate::domain::PerMille::ZERO,
        };
        let scenario = Scenario::new(config)?;
        let simulation = Simulation::new(scenario.clone(), device.clone())?;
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
                (Field::Cash, adults(row) * 1_000_000),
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
        let mut founding_days = vec![0u64; pooled.len()];
        for day in 1..=30 {
            device.write(
                &simulation.economy.state,
                bytemuck::cast_slice(&encode(&initial.values)),
            );
            propose_quotes(
                DeviceEconomy {
                    device: &device,
                    ..simulation.gpu()
                },
                &simulation.economy.spatial,
                RecordBuffers {
                    requests: &simulation.runtimes.enterprise_requests,
                    births: simulation.runtimes.demography.birth_buffer(),
                    scratch: &simulation.market.work.scratch,
                },
                day,
                opportunities::EntryQuoteMode::Cached,
            );
            let requests = device.read(&simulation.runtimes.enterprise_requests)?;
            founding_days
                .iter_mut()
                .zip(&pooled)
                .for_each(|(days, &row)| {
                    *days += u64::from(
                        requests[row]
                            == RequestWord::household(HouseholdSplit::SeparateOwner).bits()
                            || RequestKind::from_code(requests[row] >> RequestWord::KIND_SHIFT)
                                .is_some_and(RequestKind::is_sourced_entry),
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
fn producer_entry_budgets_construction_at_the_cheapest_operating_builder_or_opening_price_on_gpu()
-> anyhow::Result<()> {
    #[derive(Clone, Copy, Debug)]
    enum Builders {
        Cheap,
        Dear,
        Idle,
    }

    #[derive(Clone, Copy, Debug)]
    enum Entry {
        Admitted,
        Refused,
    }

    let device = crate::simulation::tests::device(64)?;
    let mut config = Scenario::industrial(3000, 42, Experiment::Baseline)?
        .config()
        .clone();
    config.entrepreneurship.interested_per_mille = crate::domain::PerMille::WHOLE;
    config.household_liquidity = HouseholdLiquidity::Uniform;
    config.household_cash = 1_000_000;
    let scenario = Scenario::new(config)?;
    for (builders, entry) in [
        (Builders::Cheap, Entry::Admitted),
        (Builders::Dear, Entry::Refused),
        (Builders::Idle, Entry::Admitted),
    ] {
        let simulation = Simulation::new(scenario.clone(), device.clone())?;
        let mut initial = scenario.initial()?;
        for owner in 0..scenario.config().households as usize {
            initial.set(
                Field::LivingMembers,
                owner,
                u64::from(scenario.config().demography.initial_household_members),
            );
            initial.set(Field::InvestmentFirm, owner, 0);
            initial.set(Field::InvestmentGood, owner, 1);
        }
        for firm in initial.actors.firm_indices().collect::<Vec<_>>() {
            let good = initial
                .actors
                .kind(firm)
                .good()
                .ok_or_else(|| anyhow::anyhow!("expected a firm"))?;
            let supply =
                u64::from(initial.actors.at(firm).capacity) * initial.get(Field::OutputTicks, firm);
            let (status, price, stock, demand) = match (good, builders) {
                (Good::Bread, _) => (
                    EnterpriseState::Operating,
                    u64::from(scenario.config().maximum_price),
                    0,
                    supply + 1_000_000,
                ),
                (Good::Flour, _) => (EnterpriseState::Operating, 1, 1_000_000, 0),
                (Good::Construction, Builders::Cheap) => (EnterpriseState::Operating, 1, 0, 0),
                (Good::Construction, Builders::Dear) => {
                    (EnterpriseState::Operating, 1_000_000, 0, 0)
                }
                _ => (EnterpriseState::Dormant, 1, 0, 0),
            };
            initial.set(Field::EnterpriseStatus, firm, status as u64);
            initial.set(Field::Price, firm, price);
            initial.set(Field::inventory(good), firm, stock);
            initial.set(Field::Demand, firm, demand);
        }
        device.write(
            &simulation.economy.state,
            bytemuck::cast_slice(&encode(&initial.values)),
        );
        propose_quotes(
            DeviceEconomy {
                device: &device,
                ..simulation.gpu()
            },
            &simulation.economy.spatial,
            RecordBuffers {
                requests: &simulation.runtimes.enterprise_requests,
                births: simulation.runtimes.demography.birth_buffer(),
                scratch: &simulation.market.work.scratch,
            },
            1,
            opportunities::EntryQuoteMode::Cached,
        );
        let values = decode(&device.read(&simulation.economy.state)?);
        let stride = simulation.economy.config.state_stride as usize;
        let producers = (0..scenario.config().households as usize)
            .filter(|&owner| {
                values[Field::InvestmentGood as usize * stride + owner] >> RequestWord::KIND_SHIFT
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
fn cached_entry_quotes_preserve_sampled_proposals_and_household_state_on_gpu() -> anyhow::Result<()>
{
    let device = crate::simulation::tests::device(64)?;
    let mut config = Scenario::industrial(3000, 42, Experiment::Baseline)?
        .config()
        .clone();
    config.entrepreneurship.interested_per_mille = crate::domain::PerMille::WHOLE;
    config.household_liquidity = HouseholdLiquidity::Uniform;
    config.household_cash = 1_000_000;
    let scenario = Scenario::new(config)?;
    for (day, inputs, demand) in [1, 20, 30, 120].into_iter().flat_map(|day| {
        [EntryInputs::Stocked, EntryInputs::Missing]
            .into_iter()
            .flat_map(move |inputs| {
                [IncumbentDemand::Unserved, IncumbentDemand::Served]
                    .into_iter()
                    .map(move |demand| (day, inputs, demand))
            })
    }) {
        let expected = Simulation::new(scenario.clone(), device.clone())?;
        let actual = Simulation::new(scenario.clone(), device.clone())?;
        let mut initial = scenario.initial()?;
        for owner in 0..scenario.config().households as usize {
            initial.set(
                Field::LivingMembers,
                owner,
                u64::from(scenario.config().demography.initial_household_members),
            );
            initial.set(Field::InvestmentFirm, owner, 0);
            initial.set(Field::InvestmentGood, owner, 1);
            initial.set(Field::Tools, owner, 2);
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
                        u64::from(scenario.config().maximum_price),
                    );
                    initial.set(Field::Bread, firm, 0);
                    let supply = u64::from(initial.actors.at(firm).capacity)
                        * initial.get(Field::OutputTicks, firm);
                    initial.set(
                        Field::Demand,
                        firm,
                        match demand {
                            IncumbentDemand::Served => supply,
                            IncumbentDemand::Unserved => supply + 1_000_000,
                        },
                    );
                }
                Good::Flour => {
                    initial.set(Field::Price, firm, 1);
                    initial.set(Field::Demand, firm, 0);
                    initial.set(
                        Field::Flour,
                        firm,
                        match inputs {
                            EntryInputs::Stocked => 1_000_000,
                            EntryInputs::Missing => 0,
                        },
                    );
                }
                _ => (),
            }
        }
        for (simulation, quote_mode) in [
            (&expected, opportunities::EntryQuoteMode::Sampled),
            (&actual, opportunities::EntryQuoteMode::Cached),
        ] {
            device.write(
                &simulation.economy.state,
                bytemuck::cast_slice(&encode(&initial.values)),
            );
            propose_quotes(
                DeviceEconomy {
                    device: &device,
                    ..simulation.gpu()
                },
                &simulation.economy.spatial,
                RecordBuffers {
                    requests: &simulation.runtimes.enterprise_requests,
                    births: simulation.runtimes.demography.birth_buffer(),
                    scratch: &simulation.market.work.scratch,
                },
                day,
                quote_mode,
            );
        }
        let state = device.read(&actual.economy.state)?;
        assert_eq!(
            state,
            device.read(&expected.economy.state)?,
            "day {day}, {inputs:?}, {demand:?}"
        );
        assert_eq!(
            device.read(&actual.runtimes.enterprise_requests)?,
            device.read(&expected.runtimes.enterprise_requests)?,
            "day {day}, {inputs:?}, {demand:?}"
        );
        let values = decode(&state);
        let stride = actual.economy.config.state_stride as usize;
        let producers = (0..scenario.config().households as usize)
            .filter(|&owner| {
                crate::simulation::registry::request::RequestWord::from_bits(
                    values[Field::InvestmentGood as usize * stride + owner] as u32,
                )
                .is(crate::simulation::registry::request::RequestKind::ProducerEntry)
            })
            .collect::<Vec<_>>();
        match (inputs, demand) {
            (EntryInputs::Stocked, IncumbentDemand::Unserved) => {
                assert!(!producers.is_empty(), "day {day}: no producer discoveries");
                for owner in producers {
                    assert_eq!(values[Field::ReplacementCost as usize * stride + owner], 1);
                    assert_eq!(values[Field::SecondInputCost as usize * stride + owner], 0);
                }
            }
            (EntryInputs::Stocked, IncumbentDemand::Served) => assert!(
                producers.is_empty(),
                "day {day}: a fully served incumbent attracted producer entry"
            ),
            (EntryInputs::Missing, _) => assert!(
                producers.is_empty(),
                "day {day}: unavailable input was accepted"
            ),
        }
    }
    Ok(())
}
