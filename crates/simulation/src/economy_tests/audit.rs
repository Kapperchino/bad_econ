use anyhow::Result;
use bad_econ_economy::accounting::audit::*;
use bad_econ_economy::{prelude::*, profiles::ProfileSource};

pub(crate) mod tests {
    use super::*;
    use crate::{
        Simulation,
        registry::{
            request::{RequestKind, RequestWord},
            tests::Filed,
        },
        reporting::observation::{DayAudit, launch, observe_rings},
        runtime::Audit,
    };
    use bad_econ_compute::testing::device;
    use bad_econ_core::{operator::TickPatch, table::ColumnMarker, world::Version};
    use bad_econ_domain::{Experiment, Scenario};
    use bad_econ_economy::accounting::audit;
    use bad_econ_world::tables::actor;

    fn summary(simulation: &Simulation) -> Result<Vec<u32>> {
        let world = &simulation.world;
        world.device.read(&audit::summary(world))
    }

    #[test]
    fn incremental_audit_invalidates_changed_balances_on_gpu() -> Result<()> {
        let scenario = Scenario::baseline(97, 42, Experiment::Baseline)?;
        let mut simulation = Simulation::new(scenario, device(64)?)?;
        simulation.audit = Audit::Incremental;
        let check = |simulation: &Simulation| {
            DayAudit::start(
                simulation,
                RingValidation::Occupied {
                    changed: Vec::new(),
                },
            )
            .finish(simulation)
        };
        assert!(check(&simulation)?.is_none());
        for (column, expected) in [
            (actor::public_revenue::ID, "public accounts"),
            (actor::goods_consumed::ID, "goods conservation"),
            (actor::cash::ID, "cash conservation"),
        ] {
            simulation.world.amend(&[TickPatch {
                column,
                row: 0,
                key: 0,
                value: 777,
            }])?;
            let error = check(&simulation).expect_err("the changed balance must be counted");
            assert!(error.to_string().contains(expected), "{error:#}");
            simulation.rewind()?;
            assert!(check(&simulation)?.is_none());
        }
        Ok(())
    }

    #[test]
    fn incremental_failure_rewinds_to_the_last_checked_day_on_gpu() -> Result<()> {
        let scenario = Scenario::baseline(97, 42, Experiment::Baseline)?;
        let mut simulation = Simulation::new(scenario, device(64)?)?;
        simulation.advance_with(Audit::Incremental)?;
        let previous = simulation.checkpoint()?;
        simulation.world.amend(&[TickPatch {
            column: actor::public_revenue::ID,
            row: 0,
            key: 0,
            value: 777,
        }])?;
        let error = simulation
            .advance_with(Audit::Incremental)
            .expect_err("a public account mismatch must undo the day");
        assert!(
            format!("{error:#}").contains("public accounts"),
            "{error:#}"
        );
        assert_eq!(simulation.day(), 1);
        assert_eq!(simulation.checkpoint()?, previous);
        assert!(simulation.current_snapshot().is_none());
        Ok(())
    }

    #[test]
    fn incremental_days_match_strict_reports_and_checkpoints_on_gpu() -> Result<()> {
        let scenario = Scenario::baseline(257, 42, Experiment::Transport)?;
        let gpu = device(64)?;
        let mut strict = Simulation::new(scenario.clone(), gpu.clone())?;
        let mut periodic = Simulation::new(scenario, gpu)?;
        for day in 1..=4 {
            strict.advance_with(Audit::Full)?;
            let audit = match day {
                4 => Audit::Full,
                _ => Audit::Incremental,
            };
            periodic.advance_with(audit)?;
            assert_eq!(periodic.day(), day);
            assert_eq!(periodic.checkpoint()?, strict.checkpoint()?);
            assert_eq!(periodic.current_snapshot().is_some(), day == 4);
        }
        assert_eq!(periodic.snapshot, strict.snapshot);
        Ok(())
    }

    #[test]
    fn full_and_selected_audits_have_every_filled_ring_saved_on_gpu() -> Result<()> {
        let scenario = Scenario::baseline(4097, 42, Experiment::Baseline)?;
        for workgroup in [32, 256] {
            let mut simulation = Simulation::new(scenario.clone(), device(workgroup)?)?;
            let device = simulation.world.device.clone();
            let mut state = scenario.initial()?;
            let opening = state.values.clone();
            let count = state.actors.len();
            let good = Good::COUNT - 1;
            let field = BASE_FIELDS + good * scenario.ring() + scenario.ring() - 1;
            for actor in [0, 31, 32, count - 1] {
                let amount = actor as u64 + 1;
                let transit_field = match actor % 2 {
                    0 => field,
                    _ => field + Good::COUNT * scenario.ring(),
                };
                state.values.set(transit_field * count + actor, amount);
                state
                    .values
                    .set((TRANSIT_FIELDS + good) * count + actor, amount);
                state.set(Field::Transit, actor, amount);
            }
            let everyone = Suspect::listed(&device, &(0..count as u32).collect::<Vec<_>>());
            for rings in [
                RingValidation::All,
                RingValidation::Occupied {
                    changed: vec![&everyone],
                },
            ] {
                simulation.world.write_state(&state.values);
                launch(&simulation, rings);
                simulation.world.check()?;
                simulation.world.save()?;
                assert!(simulation.world.ledger(Version::Audited)? == state.values);
                simulation.world.write_state(&opening);
                simulation.world.save()?;
                assert!(simulation.world.ledger(Version::Audited)? == opening);
            }
        }
        Ok(())
    }

    #[derive(Clone, Copy)]
    enum TransitCase {
        Unchanged,
        Mismatch,
        RingOverflow,
        TotalOverflow,
    }

    #[test]
    fn sparse_ring_validation_matches_full_snapshots_and_faults_on_gpu() -> Result<()> {
        let scenario = Scenario::baseline(97, 42, Experiment::Transport)?;
        let workgroup = 64;
        let mut simulation = Simulation::new(scenario.clone(), device(workgroup)?)?;
        let count = scenario.actors();
        let last = (count as u32 - 65..count as u32).collect::<Vec<_>>();
        let indices = Suspect::listed(&simulation.world.device, &last);
        let entries = Suspect::listed(&simulation.world.device, &[0]);
        for case in [
            TransitCase::Unchanged,
            TransitCase::Mismatch,
            TransitCase::RingOverflow,
            TransitCase::TotalOverflow,
        ] {
            let mut state = scenario.initial()?;
            let ring = BASE_FIELDS + scenario.ring() * (Good::COUNT - 1);
            let expected = match case {
                TransitCase::Unchanged => FaultFlags::empty(),
                TransitCase::Mismatch => {
                    state.values.set(ring * count + count - 1, 7);
                    FaultFlags::TRANSIT_MISMATCH
                }
                TransitCase::RingOverflow => {
                    state.values.set(ring * count + count - 1, u64::MAX);
                    state.values.set((ring + 1) * count + count - 1, 1);
                    state
                        .values
                        .set((TRANSIT_FIELDS + Good::COUNT - 1) * count + count - 1, 7);
                    state.set(Field::Transit, count - 1, 7);
                    FaultFlags::ARITHMETIC_OVERFLOW | FaultFlags::TRANSIT_MISMATCH
                }
                TransitCase::TotalOverflow => {
                    state.values.set(BASE_FIELDS * count, u64::MAX);
                    state.values.set((BASE_FIELDS + scenario.ring()) * count, 1);
                    state.values.set(TRANSIT_FIELDS * count, u64::MAX);
                    state.values.set((TRANSIT_FIELDS + 1) * count, 1);
                    state.set(Field::Transit, 0, 0);
                    FaultFlags::ARITHMETIC_OVERFLOW
                }
            };
            simulation.world.write_state(&state.values);
            let sparse = observe_rings(
                &simulation,
                RingValidation::Occupied {
                    changed: vec![&indices],
                },
            );
            let selected = summary(&simulation)?;
            let control = simulation.world.device.read(&simulation.world.faults)?;
            let full = simulation.observe();
            assert_eq!(full.is_ok(), expected.is_empty());
            assert_eq!(sparse.is_ok(), full.is_ok());
            assert_eq!(selected, summary(&simulation)?);
            assert_eq!(
                control,
                simulation.world.device.read(&simulation.world.faults)?
            );
            assert_eq!(FaultFlags::read(&control)?, expected);
            let combined = observe_rings(
                &simulation,
                RingValidation::Occupied {
                    changed: vec![&entries, &indices],
                },
            );
            assert_eq!(combined.is_ok(), full.is_ok());
            assert_eq!(
                control,
                simulation.world.device.read(&simulation.world.faults)?
            );
            assert_eq!(selected, summary(&simulation)?);
            if let (Ok(sparse), Ok(full), Ok(combined)) = (sparse, full, combined) {
                assert_eq!(sparse, full);
                assert_eq!(combined, full);
                assert_eq!(
                    observe_rings(
                        &simulation,
                        RingValidation::Occupied {
                            changed: Vec::new()
                        }
                    )?,
                    full
                );
            }
        }
        Ok(())
    }

    #[test]
    fn reused_capacity_snapshot_preserves_existing_gpu_faults_on_gpu() -> Result<()> {
        let scenario = Scenario::baseline(97, 42, Experiment::Baseline)?;
        let mut simulation = Simulation::new(scenario.clone(), device(64)?)?;
        let mut requests = vec![RequestWord::NONE; scenario.actors()];
        let firm = scenario.config().households as usize;
        requests[firm] = RequestWord::new(RequestKind::Expand, 1);
        let pending = Filed::requests(&simulation, &requests)?;
        let mut control = simulation.world.device.read(&simulation.world.faults)?;
        control[bad_econ_compute::storage::flags::FAULT_WORD] =
            FaultFlags::ARITHMETIC_OVERFLOW.bits();
        simulation
            .world
            .device
            .write(&simulation.world.faults, &control);
        let actors = simulation.world.metadata.actors.clone();
        let error = pending
            .commit(&mut simulation)
            .expect_err("the existing GPU fault must propagate");
        assert!(error.to_string().contains("ArithmeticOverflow"));
        simulation.rewind()?;
        assert_eq!(simulation.world.metadata.actors, actors);
        Ok(())
    }

    #[test]
    fn audits_flag_firm_overflow_among_any_number_of_firms_on_gpu() -> Result<()> {
        #[derive(Clone, Copy)]
        enum Population {
            Households,
            FewFirms,
            ManyFirms,
        }
        #[derive(Clone, Copy)]
        enum Amounts {
            Wide,
            Overflow,
        }
        let workgroup = 64;
        for population in [
            Population::Households,
            Population::FewFirms,
            Population::ManyFirms,
        ] {
            let mut config = Scenario::baseline(4097, 42, Experiment::Baseline)?
                .config()
                .clone();
            config.firms = match population {
                Population::Households => 3,
                Population::FewFirms => 7,
                Population::ManyFirms => 4097,
            };
            let scenario = Scenario::new(config)?;
            let mut simulation = Simulation::new(scenario.clone(), device(workgroup)?)?;
            let mut initial = scenario.initial()?;
            for index in 0..initial.actors.len() {
                let mut actor = initial.actors.at(index);
                if let Population::Households = population {
                    actor.kind = bad_econ_domain::ActorKind::Household;
                    initial.actors.set(index, actor.clone());
                }
                let wage = match actor.kind {
                    bad_econ_domain::ActorKind::Household => u64::MAX,
                    bad_econ_domain::ActorKind::Firm(_) => (1u64 << 40) + index as u64,
                };
                initial.set(Field::Wage, index, wage);
                initial.set(Field::Price, index, (1u64 << 41) + index as u64);
                initial.set(
                    Field::EnterpriseStatus,
                    index,
                    match index % 2 {
                        0 => bad_econ_domain::enterprise::EnterpriseState::Operating as u64,
                        _ => bad_econ_domain::enterprise::EnterpriseState::Closed as u64,
                    },
                );
                initial.set(Field::EnterpriseModel, index, (index % 2) as u64);
                initial.set(Field::HousingStatus, index, (index % 2) as u64);
                initial.set(Field::LivingMembers, index, (index % 3) as u64);
            }
            let profiles = ProfileSource {
                scenario: &scenario,
                actors: &initial.actors,
            }
            .table(&simulation.world.device);
            simulation.world.adopt([profiles]);
            simulation
                .world
                .revise(|metadata| metadata.actors = initial.actors.clone());
            for amounts in [Amounts::Wide, Amounts::Overflow] {
                if let Amounts::Overflow = amounts {
                    for index in 0..initial.actors.len() {
                        initial.set(Field::Wage, index, u64::from(u32::MAX));
                        initial.set(
                            Field::EnterpriseStatus,
                            index,
                            bad_econ_domain::enterprise::EnterpriseState::Operating as u64,
                        );
                    }
                }
                simulation.world.write_state(&initial.values);
                let observed = simulation.observe();
                let control = simulation.world.device.read(&simulation.world.faults)?;
                let faults = match (amounts, population) {
                    (Amounts::Overflow, Population::FewFirms | Population::ManyFirms) => {
                        FaultFlags::ARITHMETIC_OVERFLOW
                    }
                    _ => FaultFlags::empty(),
                };
                assert_eq!(FaultFlags::read(&control)?, faults);
                assert!(faults.is_empty() || observed.is_err());
            }
        }
        Ok(())
    }
}
