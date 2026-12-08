use bad_econ_economy::trade::*;

pub(crate) mod tests {
    use crate::{Simulation, Trace};
    use anyhow::{Context, Result};
    use bad_econ_compute::storage::layout::encode;
    use bad_econ_compute::testing::device;
    use bad_econ_domain::ledger::Decision;
    use bad_econ_domain::*;
    use bad_econ_economy::layout::ProposalLayout;

    struct MarketFault {
        phase: Phase,
        field: Field,
        actor: usize,
    }

    #[test]
    fn market_faults_match_across_traces_and_restore_the_audited_state() -> Result<()> {
        let cases = [
            MarketFault {
                phase: Phase::Commitment,
                field: Field::Due,
                actor: 0,
            },
            MarketFault {
                phase: Phase::Commitment,
                field: Field::Escrow,
                actor: 3,
            },
            MarketFault {
                phase: Phase::Commitment,
                field: Field::Pipeline,
                actor: 3,
            },
            MarketFault {
                phase: Phase::Commitment,
                field: Field::Used,
                actor: 4,
            },
            MarketFault {
                phase: Phase::ProvisionPurchase,
                field: Field::Sales,
                actor: 5,
            },
            MarketFault {
                phase: Phase::ProvisionPurchase,
                field: Field::Purchased,
                actor: 0,
            },
        ];
        for case in cases {
            let scenario = Scenario::baseline(3, 42, Experiment::Concentrated)?;
            let initial = scenario.initial()?;
            let mut messages = Vec::new();
            for trace in [Trace::Record, Trace::Discard] {
                let mut simulation = Simulation::new(scenario.clone(), device(64)?)?;
                for phase in Phase::ALL
                    .into_iter()
                    .take_while(|phase| *phase != case.phase)
                {
                    simulation.phase(phase, Trace::Record)?;
                }
                let mut state = simulation.download()?;
                match case.phase {
                    Phase::Commitment => {
                        for firm in 3..6 {
                            state.set(Field::Slots, firm, 1);
                        }
                        if case.actor == 4 {
                            state.set(Field::Slots, 3, 0);
                        }
                    }
                    _ => {
                        for household in 0..3 {
                            state.set(Field::Bread, household, 0);
                        }
                    }
                }
                state.set(case.field, case.actor, u64::MAX);
                simulation.world.device.write(
                    &simulation.world.economy.state,
                    bytemuck::cast_slice(&encode(&state.values)),
                );
                messages.push(simulation.phase(case.phase, trace).unwrap_err().to_string());
                assert_eq!(simulation.download()?, initial);
            }
            assert!(messages.iter().all(|message| message == &messages[0]));
        }
        Ok(())
    }

    fn sparse_market_scenario() -> Result<Scenario> {
        let generated = Scenario::industrial(67, 42, Experiment::Concentrated)?;
        let initial = generated.initial()?;
        let mut config = generated.config().clone();
        if let Some(food) = config.food.as_mut() {
            food.milling = bad_econ_domain::food::MillCalibration::Historical;
        }
        let households = config.households as usize;
        config.population = Some(Population {
            households: (0..households)
                .map(|household| {
                    let actor = initial.actors.at(household);
                    let mut inventories =
                        PerGood::from_fn(|good| initial.get(Field::inventory(good), household));
                    inventories[Good::Bread] = match household % 3 {
                        0 => 500,
                        _ => 0,
                    };
                    HouseholdSeed {
                        identity: actor.identity,
                        position: actor.position,
                        cash: match household % 4 {
                            0 => 1,
                            _ => 5000,
                        },
                        inventories,
                        fatigue: initial.get(Field::Fatigue, household) as u32,
                    }
                })
                .collect(),
            firms: (households..initial.actors.len())
                .map(|firm| {
                    let actor = initial.actors.at(firm);
                    Ok(FirmSeed {
                        identity: actor.identity,
                        position: actor.position,
                        owner: initial.actors.at(actor.owner.0).identity,
                        good: actor
                            .kind
                            .good()
                            .ok_or_else(|| anyhow::anyhow!("expected a firm"))?,
                        cash: initial.get(Field::Cash, firm),
                        inventories: PerGood::from_fn(|good| {
                            initial.get(Field::inventory(good), firm)
                        }),
                        capacity: actor.capacity,
                        technique: generated.configured_technique(firm),
                        wage: initial.get(Field::Wage, firm) as u32,
                        price: initial.get(Field::Price, firm) as u32,
                    })
                })
                .collect::<Result<Vec<_>>>()?,
        });
        Scenario::new(config)
    }

    #[test]
    fn device_markets_and_checkpoint_replay_match_original_gpu_phases() -> Result<()> {
        #[derive(Clone, Copy, Debug)]
        enum Comparison {
            OriginalReplay,
            SparseTrace,
        }

        let device = device(64)?;
        let mut original = Scenario::industrial(193, 42, Experiment::Baseline)?
            .config()
            .clone();
        original.commercial_networks = bad_econ_domain::enterprise::CommercialNetworks::Disabled;
        original.demography.annual_births_per_million_fertile_women = 1_000_000;
        for (case, scenario) in [
            (Comparison::OriginalReplay, Scenario::new(original)?),
            (Comparison::SparseTrace, sparse_market_scenario()?),
        ] {
            let mut actual = Simulation::new(scenario.clone(), device.clone())?;
            let mut expected = Simulation::new(scenario, device.clone())?;
            let traces = match case {
                Comparison::OriginalReplay => [Trace::Record; 3],
                Comparison::SparseTrace => [Trace::Discard, Trace::Record, Trace::Discard],
            };
            let mut purchases = 0;
            for (day, trace) in traces.into_iter().enumerate() {
                if day == 1 {
                    actual = Simulation::from_checkpoint(expected.checkpoint()?, device.clone())?;
                }
                for phase in Phase::ALL {
                    let reference = expected.phase(phase, Trace::Record)?;
                    let result = actual.phase(phase, trace)?;
                    if let Trace::Record = trace {
                        assert_eq!(
                            result.decisions, reference.decisions,
                            "{case:?} {day} {phase:?}"
                        );
                    }
                    assert_eq!(
                        result.frontier_depth, reference.frontier_depth,
                        "{case:?} {day} {phase:?}"
                    );
                    assert_eq!(result.events, reference.events, "{case:?} {day} {phase:?}");
                    assert_eq!(
                        actual.download()?,
                        expected.download()?,
                        "{case:?} {day} {phase:?}"
                    );
                    assert_eq!(actual.snapshot, expected.snapshot);
                    if phase == Phase::ProvisionPurchase {
                        purchases += reference
                            .decisions
                            .iter()
                            .filter(|decision| **decision == Decision::Accepted)
                            .count();
                    }
                }
            }
            assert!(purchases > 0, "{case:?} completed without a purchase");
            assert_eq!(actual.checkpoint()?, expected.checkpoint()?);
        }
        Ok(())
    }

    #[test]
    fn speculative_candidates_only_commit_faults_inside_the_visited_prefix() -> Result<()> {
        let mut config = Scenario::baseline(1, 42, Experiment::Concentrated)?
            .config()
            .clone();
        config.firms = 9;
        config.bargaining = Some(bad_econ_domain::bargaining::BargainingPolicy {
            legal_minimum: 1,
            quantum: 1,
            daily_cash_cost: 1_000_000,
            funded_other: 0,
            participating_adults: 1,
            normal_day_minutes: 1440,
            work_cost_per_minute: 0,
            desired_wage: 1000,
            mandate: bad_econ_domain::PerMille::literal(500),
            withdrawal: bad_econ_domain::PerMille::ZERO,
            alternatives: bad_econ_domain::PerMille::ZERO,
            concentration: bad_econ_domain::PerMille::ZERO,
            replacements: bad_econ_domain::PerMille::ZERO,
        });
        config.household_production =
            bad_econ_domain::enterprise::HouseholdProduction::industrial();
        config.population = Some(Population {
            households: vec![HouseholdSeed {
                identity: Identity(1),
                position: Position { x: 500, y: 500 },
                cash: 5000,
                inventories: Good::food([0, 0, 100]),
                fatigue: 0,
            }],
            firms: (2..=10)
                .map(|identity| FirmSeed {
                    identity: Identity(identity),
                    position: Position { x: 500, y: 500 },
                    owner: Identity(1),
                    good: Good::Bread,
                    cash: 5000,
                    inventories: PerGood::default(),
                    capacity: 1,
                    technique: Technique::new(1, 1, 1).expect("one-minute packet"),
                    wage: 1,
                    price: 1,
                })
                .collect(),
        });
        let scenario = Scenario::new(config)?;
        for available in [8, 7] {
            let mut simulation = Simulation::new(scenario.clone(), device(64)?)?;
            let mut state = simulation.download()?;
            state.set(Field::Time, 0, u64::from(u32::MAX));
            for firm in 1..=9 {
                state.set(
                    Field::Slots,
                    firm,
                    u64::from(firm <= available || firm == 9),
                );
                state.set(Field::LaborMinutes, firm, 1);
                state.set(Field::InputTicks, firm, 0);
                state.set(Field::EquipmentCondition, firm, 1000);
            }
            state.set(Field::LaborMinutes, 9, u64::from(u32::MAX));
            state.set(Field::EquipmentCondition, 9, u64::from(u32::MAX));
            simulation.world.device.write(
                &simulation.world.economy.state,
                bytemuck::cast_slice(&encode(&state.values)),
            );
            let mut evidence = PhaseEvidence::default();
            let result = simulation.markets().clearing().run_market(
                bad_econ_economy::trade::MarketTurn::standard(
                    Market::Labor,
                    Phase::Commitment,
                    Trace::Record,
                    bad_econ_economy::trade::MatchingRound::FIRST,
                ),
                &mut evidence,
            );
            match available {
                8 => {
                    result?;
                    assert_eq!(
                        simulation
                            .world
                            .device
                            .read(&simulation.subsystems.economy.market.work.proposals)?
                            [ProposalLayout::ACTOR],
                        1
                    );
                }
                _ => assert!(
                    result
                        .err()
                        .context("visited fault")?
                        .to_string()
                        .contains("ARITHMETIC_OVERFLOW")
                ),
            }
        }
        Ok(())
    }

    #[test]
    fn regional_market_paths_start_exactly_where_lane_batching_stops() {
        use super::{LargeTier, MarketScale};
        assert!(matches!(
            MarketScale::of(MarketScale::REGIONAL - 1),
            MarketScale::Large(LargeTier::Batchable)
        ));
        assert!(matches!(
            MarketScale::of(MarketScale::REGIONAL),
            MarketScale::Large(LargeTier::Regional)
        ));
    }
}
