use anyhow::Context;
use anyhow::Result;
use bad_econ_demography::*;
use bad_econ_domain::Field;
use bad_econ_domain::Identity;
use bad_econ_domain::Phase;
use bad_econ_domain::Scenario;
use bad_econ_domain::State;
use bad_econ_domain::demography::*;
use bad_econ_economy::registry::records::PendingRecord;
use std::sync::Arc;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Simulation;
    use bad_econ_domain::Experiment;

    #[derive(Clone, Copy, Debug)]
    enum RecordedShortage {
        Wide,
        AboveNeed,
    }

    #[test]
    fn mortality_reads_whole_shortages_and_faults_shortages_above_food_need_on_gpu() -> Result<()> {
        use bad_econ_compute::storage::flags::FaultFlags;
        use bad_econ_domain::{CohortSizes, Economy};
        let device = bad_econ_compute::testing::device(64)?;
        for scenario in [
            Scenario::baseline(4, 42, Experiment::Baseline)?,
            Scenario::for_people(
                40,
                CohortSizes::default(),
                Economy::Industrial,
                11,
                Experiment::Baseline,
            )?,
        ] {
            for case in [RecordedShortage::Wide, RecordedShortage::AboveNeed] {
                let (need, shortage, faults, famine) = match case {
                    RecordedShortage::Wide => ((1u64 << 32) + 5, 3, FaultFlags::empty(), false),
                    RecordedShortage::AboveNeed => (5, 10, FaultFlags::ARITHMETIC_OVERFLOW, true),
                };
                let mut state = scenario.initial()?;
                state.set(Field::FoodNeed, 0, need);
                state.set(Field::Shortage, 0, shortage);
                state.set(Field::NutritionNeed, 0, 1000);
                let mut simulation =
                    Simulation::from_state(scenario.clone(), state, device.clone())?;
                simulation.subsystems.demography.after(
                    simulation.world.gpu(),
                    &simulation.world.economy.control,
                    Phase::PhysicalClose,
                    0,
                )?;
                let model = simulation.subsystems.demography.model;
                let context = format!("{model:?}, {case:?}");
                assert_eq!(
                    FaultFlags::read(&device.read(&simulation.world.economy.control)?)?,
                    faults,
                    "{context}"
                );
                let exposure = match model {
                    PopulationModel::Cohorts => {
                        simulation.download()?.get(Field::CohortFamineExposure, 0)
                    }
                    PopulationModel::Individuals => {
                        let words = device.read(&simulation.subsystems.demography.people)?;
                        bytemuck::cast_slice::<u32, PersonLayout>(&words)
                            .iter()
                            .take(simulation.subsystems.demography.count)
                            .filter(|person| person.household == 0)
                            .map(|person| u64::from(person.exposure))
                            .max()
                            .context("household 0 has members")?
                    }
                };
                assert_eq!(exposure > 0, famine, "{context}, exposure {exposure}");
            }
        }
        Ok(())
    }

    #[test]
    fn fused_person_growth_snapshots_preserve_shared_mutations_formations_and_restore_on_gpu()
    -> Result<()> {
        use bad_econ_compute::MemoryBudget;
        use bad_econ_economy::recovery::CopyDirection;
        use bad_econ_economy::registry::HouseholdFormation;

        let scenario = Scenario::baseline(97, 42, Experiment::Baseline)?;
        for workgroup in [32, 256] {
            let simulation = Simulation::new(
                scenario.clone(),
                bad_econ_compute::testing::device(workgroup)?,
            )?;
            let actors = simulation.actors().len();
            let mut births = vec![0; actors];
            births[0] = 1;
            births[31] = 2;
            births[96] = 1;
            let records = births
                .iter()
                .enumerate()
                .filter(|(_, birth)| **birth > 0)
                .map(|(actor, &birth)| PendingRecord {
                    actor: actor as u32,
                    request: crate::registry::request::RequestWord::NONE,
                    birth: crate::registry::records::BirthCode::new(birth),
                })
                .collect::<Vec<_>>();
            simulation
                .world
                .device
                .write(simulation.subsystems.demography.birth_buffer(), &births);
            let fused = simulation.subsystems.demography.grow_births(
                &simulation.world.device,
                &records,
                simulation.world.metadata.next_identity,
                &simulation.subsystems.economy.market.work.scratch,
            )?;
            assert!(!Arc::ptr_eq(
                &simulation.subsystems.demography.snapshot,
                &fused.snapshot
            ));
            assert_eq!(
                *fused.snapshot.lock().expect("person snapshot state"),
                PersonSnapshot::Current,
            );
            let grown = simulation.world.device.read(&fused.people)?;
            assert_eq!(grown, simulation.world.device.read(&fused.audited)?);
            let shared = fused.clone();
            assert!(Arc::ptr_eq(&shared.snapshot, &fused.snapshot));
            fused.before(
                simulation.world.gpu(),
                &simulation.world.economy.control,
                Phase::Observation,
                0,
            )?;
            assert_eq!(
                *shared.snapshot.lock().expect("person snapshot state"),
                PersonSnapshot::Dirty,
            );
            assert_eq!(
                *simulation
                    .subsystems
                    .demography
                    .snapshot
                    .lock()
                    .expect("person snapshot state"),
                PersonSnapshot::Current,
            );
            shared.copy(&simulation.world.device, CopyDirection::Save);
            assert_eq!(
                *fused.snapshot.lock().expect("person snapshot state"),
                PersonSnapshot::Current,
            );
            let observed = simulation.world.device.read(&fused.people)?;
            assert_eq!(observed, simulation.world.device.read(&fused.audited)?);
            let person = bytemuck::cast_slice::<u32, PersonLayout>(&observed)[0];
            let formations = [HouseholdFormation {
                parent: 0,
                household: actors,
                person: person.identity(),
            }];
            let formed =
                fused.form_households(&simulation.world.device, &formations, actors + 1)?;
            assert!(!Arc::ptr_eq(&formed.snapshot, &fused.snapshot));
            assert_eq!(
                *formed.snapshot.lock().expect("person snapshot state"),
                PersonSnapshot::Dirty,
            );
            formed.copy(&simulation.world.device, CopyDirection::Save);
            let households = simulation.world.device.read(&formed.people)?;
            assert_eq!(households, simulation.world.device.read(&formed.audited)?);
            let mut corrupted = households.clone();
            corrupted[PersonLayout::AGE] ^= 0x1234_5678;
            simulation.world.device.write(&formed.people, &corrupted);
            formed.copy(&simulation.world.device, CopyDirection::Restore);
            assert_eq!(households, simulation.world.device.read(&formed.people)?);
            let mut constrained = simulation.world.device.clone();
            constrained.memory_budget = MemoryBudget::Reported { available_bytes: 2 };
            assert!(
                fused
                    .grow_births(
                        &constrained,
                        &records,
                        simulation
                            .world
                            .metadata
                            .next_identity
                            .advanced(3)
                            .context("identity capacity exhausted")?,
                        &simulation.subsystems.economy.market.work.scratch,
                    )
                    .is_err()
            );
            assert_eq!(observed, simulation.world.device.read(&fused.people)?);
            assert_eq!(observed, simulation.world.device.read(&fused.audited)?);
            assert_eq!(
                *fused.snapshot.lock().expect("person snapshot state"),
                PersonSnapshot::Current,
            );
        }
        Ok(())
    }
}

mod remapping_tests {
    use super::*;
    use crate::Simulation;
    use bad_econ_compute::storage::layout::{decode, encode};
    use bad_econ_domain::{
        Checkpoint, Experiment, Field,
        demography::{LivingState, Occupation, Person, PersonIdentity, PersonSeed, Sex},
    };
    use bad_econ_economy::recovery::CopyDirection;

    fn fixture() -> Result<Simulation> {
        let mut config = Scenario::industrial(4, 42, Experiment::Baseline)?
            .config()
            .clone();
        config.demography.annual_births_per_million_fertile_women = 0;
        config.demography.mortality.background_annual_ppm = [0; 5];
        config.demography.mortality.occupational_annual_ppm = [0; bad_econ_domain::Good::COUNT];
        config.demography.mortality.famine_daily_ppm_at_thirty_days = 0;
        config.demography.mortality.cold_daily_ppm_at_seven_days = 0;
        config.demography.people = (0..4u64)
            .flat_map(|household| {
                [30, 25, 20]
                    .into_iter()
                    .enumerate()
                    .map(move |(offset, age)| PersonSeed {
                        identity: PersonIdentity(10_000 + household * 10 + offset as u64),
                        household: Identity(household + 1),
                        age_days: age * DAYS_PER_YEAR,
                        sex: Sex::Female,
                    })
            })
            .collect();
        let mut simulation = Simulation::new(
            Scenario::new(config)?,
            bad_econ_compute::testing::device(64)?,
        )?;
        simulation.advance()?;
        Ok(simulation)
    }

    fn worker_identity(state: &State, household: usize) -> PersonIdentity {
        let person = &state.people[state.get(Field::Worker, household) as usize];
        assert_eq!(person.household, state.actors.at(household).identity);
        person.identity
    }

    #[test]
    fn births_preserve_worker_identities_occupations_and_audited_rollback_on_gpu() -> Result<()> {
        let mut simulation = fixture()?;
        let previous = simulation.download()?;
        let checkpoint = simulation.checkpoint()?;
        let before = simulation.subsystems.demography.observation(
            &simulation.world.device,
            &simulation.world.economy.state,
            &simulation.world.economy.config,
        )?;
        let mut births = vec![0; previous.actors.len()];
        births[0] = 1;
        births[3] = 2;
        simulation
            .world
            .device
            .write(simulation.subsystems.demography.birth_buffer(), &births);
        let records = crate::registry::records::from_dense(
            &vec![crate::registry::request::RequestWord::NONE; births.len()],
            &births,
        )?;
        let grown = simulation.subsystems.demography.grow_births(
            &simulation.world.device,
            &records,
            previous.next_identity,
            &simulation.subsystems.economy.market.work.scratch,
        )?;
        grown.remap_workers_from(
            &simulation.world.device,
            &simulation.world.economy.state,
            simulation.world.economy.config.state_stride,
            &simulation.subsystems.demography,
        );
        let mut actual = previous.clone();
        actual.people = grown.download(&simulation.world.device, &actual, CopyDirection::Save)?;
        let workers = decode(&simulation.world.device.read_range(
            &simulation.world.economy.state,
            Field::Worker as usize * simulation.world.economy.config.state_stride as usize * 2,
            previous.actors.len() * 2,
        )?);
        for (household, &worker) in workers.iter().enumerate().take(4) {
            actual.set(Field::Worker, household, worker);
            assert_eq!(
                worker_identity(&actual, household),
                worker_identity(&previous, household)
            );
        }
        let after = grown.observation(
            &simulation.world.device,
            &simulation.world.economy.state,
            &simulation.world.economy.config,
        )?;
        for occupation in Occupation::ALL {
            let additional = match occupation {
                Occupation::Dependent => 2,
                _ => 0,
            };
            assert_eq!(
                after.occupations[occupation],
                before.occupations[occupation] + additional
            );
        }
        assert_ne!(workers[1], previous.get(Field::Worker, 1));
        simulation.transfer().copy_audited(CopyDirection::Restore)?;
        assert_eq!(simulation.download()?, previous);
        assert_eq!(simulation.checkpoint()?, checkpoint);
        simulation.world.device.memory_budget =
            bad_econ_compute::MemoryBudget::Reported { available_bytes: 2 };
        assert!(simulation.advance().is_err());
        assert_eq!(simulation.download()?, previous);
        assert_eq!(simulation.checkpoint()?, checkpoint);
        Ok(())
    }

    #[test]
    fn formation_and_combined_births_preserve_workers_and_match_constructor_reference_on_gpu()
    -> Result<()> {
        #[derive(Clone, Copy)]
        enum Growth {
            Formation,
            BirthsAndFormation,
        }
        for growth in [Growth::Formation, Growth::BirthsAndFormation] {
            let mut simulation = fixture()?;
            let mut original = simulation.download()?;
            let parent = 3;
            let selected = original
                .people
                .iter()
                .rposition(|person| person.household == original.actors.at(parent).identity)
                .expect("selected departing adult");
            original.set(Field::Worker, parent, selected as u64);
            simulation.world.device.write(
                &simulation.world.economy.state,
                bytemuck::cast_slice(&encode(&original.values)),
            );
            let identity = original.people[selected].identity;
            let mut expected = original.clone();
            let mut births = vec![0; original.actors.len()];
            let grown = match growth {
                Growth::Formation => simulation.subsystems.demography.clone(),
                Growth::BirthsAndFormation => {
                    births[0] = 1;
                    simulation
                        .world
                        .device
                        .write(simulation.subsystems.demography.birth_buffer(), &births);
                    let records = crate::registry::records::from_dense(
                        &vec![crate::registry::request::RequestWord::NONE; births.len()],
                        &births,
                    )?;
                    expected.people.push(Person {
                        identity: expected.next_identity.person(),
                        household: expected.actors.at(0).identity,
                        age_days: 0,
                        sex: Sex::Female,
                        state: LivingState::Living,
                        employer: None,
                        work_minutes: 0,
                        fatigue: 0,
                        famine_exposure: 0,
                        cold_exposure: 0,
                        birth_cooldown: 0,
                    });
                    expected.next_identity = expected
                        .next_identity
                        .advanced(1)
                        .context("identity capacity exhausted")?;
                    simulation.subsystems.demography.grow_births(
                        &simulation.world.device,
                        &records,
                        original.next_identity,
                        &simulation.subsystems.economy.market.work.scratch,
                    )?
                }
            };
            expected.set(Field::SplitPerson, parent, identity.0);
            let mut requests =
                vec![crate::registry::request::RequestWord::NONE; original.actors.len()];
            requests[parent] = crate::registry::request::RequestWord::household(
                crate::registry::request::HouseholdSplit::Form,
            );
            bad_econ_enterprise::transitions(&mut expected, &simulation.world.scenario, &requests)?;
            let household = original.actors.len();
            let formed = grown.form_households(
                &simulation.world.device,
                &[bad_econ_economy::registry::HouseholdFormation {
                    parent,
                    household,
                    person: identity,
                }],
                expected.actors.len(),
            )?;
            let target = simulation
                .world
                .device
                .tensor(bytemuck::cast_slice(&encode(&expected.values)));
            formed.remap_workers_from(
                &simulation.world.device,
                &target,
                expected.actors.len() as u32,
                &simulation.subsystems.demography,
            );
            let mut actual = expected.clone();
            actual.values = decode(&simulation.world.device.read(&target)?);
            actual.people =
                formed.download(&simulation.world.device, &actual, CopyDirection::Save)?;
            assert_eq!(worker_identity(&actual, household), identity);
            assert_ne!(worker_identity(&actual, parent), identity);
            for existing in 0..parent {
                assert_eq!(
                    worker_identity(&actual, existing),
                    worker_identity(&original, existing)
                );
            }
            let mut reference = Simulation::from_checkpoint(
                Checkpoint::new(&simulation.world.scenario, &expected)?,
                simulation.world.device.clone(),
            )?;
            assert_eq!(actual, reference.download()?);
            assert_eq!(
                formed.observation(
                    &simulation.world.device,
                    &target,
                    &reference.world.economy.config
                )?,
                reference.snapshot.population
            );
            let checkpoint = Checkpoint::new(&simulation.world.scenario, &actual)?;
            assert_eq!(checkpoint.restore()?.state, actual);
        }
        Ok(())
    }

    #[test]
    fn reordered_checkpoint_people_preserve_selected_worker_identities_on_gpu() -> Result<()> {
        let mut simulation = fixture()?;
        let previous = simulation.download()?;
        let mut reordered = previous.clone();
        reordered.people.reverse();
        for household in 0..4 {
            let identity = worker_identity(&previous, household);
            let selected = reordered
                .people
                .iter()
                .position(|person| person.identity == identity)
                .expect("selected worker");
            reordered.set(Field::Worker, household, selected as u64);
        }
        let mut restored = Simulation::from_checkpoint(
            Checkpoint::new(&simulation.world.scenario, &reordered)?,
            simulation.world.device.clone(),
        )?;
        let actual = restored.download()?;
        for household in 0..4 {
            assert_eq!(
                worker_identity(&actual, household),
                worker_identity(&previous, household)
            );
        }
        assert_eq!(actual, previous);
        Ok(())
    }
}
