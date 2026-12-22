pub(crate) mod tests {
    use crate::{Simulation, Trace};
    use anyhow::Result;

    use bad_econ_compute::testing::device;
    use bad_econ_domain::*;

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
                field: Field::BatchWork,
                actor: 3,
            },
            MarketFault {
                phase: Phase::Commitment,
                field: Field::BatchWork,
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
                simulation.world.write_state(&state.values);
                messages.push(simulation.phase(case.phase, trace).unwrap_err().to_string());
                let opening = bad_econ_domain::State {
                    ground: simulation.world.metadata.ground.clone(),
                    ..initial.clone()
                };
                assert_eq!(simulation.download()?, opening);
            }
            assert!(messages.iter().all(|message| message == &messages[0]));
        }
        Ok(())
    }
}
