use anyhow::Context;
use anyhow::Result;
use bad_econ_core::world::Version;
use bad_econ_demography::{tables::Resident, *};
use bad_econ_domain::Field;
use bad_econ_domain::Identity;
use bad_econ_domain::Scenario;
use bad_econ_domain::State;
use bad_econ_domain::demography::*;
use bad_econ_economy::registry::records::PendingRecord;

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
                simulation.run_stage("age_population")?;
                let model = simulation.demography.model;
                let context = format!("{model:?}, {case:?}");
                assert_eq!(
                    FaultFlags::read(&device.read(&simulation.world.faults)?)?,
                    faults,
                    "{context}"
                );
                let exposure = match model {
                    PopulationModel::Cohorts => {
                        simulation.download()?.get(Field::CohortFamineExposure, 0)
                    }
                    PopulationModel::Individuals => {
                        RegisteredPerson::read(&simulation.world.read::<Resident>()?)
                            .iter()
                            .filter(|person| person.household == 0)
                            .map(|person| u64::from(person.famine_exposure))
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
    fn grown_and_formed_households_are_saved_and_rewound_with_the_world_on_gpu() -> Result<()> {
        use bad_econ_compute::MemoryBudget;
        use bad_econ_economy::registry::HouseholdFormation;

        let scenario = Scenario::baseline(97, 42, Experiment::Baseline)?;
        for workgroup in [32, 256] {
            let mut simulation = Simulation::new(
                scenario.clone(),
                bad_econ_compute::testing::device(workgroup)?,
            )?;
            let actors = simulation.actors().len();
            let records = [(0, 1), (31, 2), (96, 1)].map(|(actor, birth)| PendingRecord {
                actor,
                request: crate::registry::request::RequestWord::NONE,
                birth: crate::registry::records::BirthCode::new(birth),
            });
            let next_identity = simulation.world.metadata.next_identity;
            let device = simulation.world.device.clone();
            let opening = simulation.world.read_store::<Resident>(Version::Live)?;
            let grown = simulation
                .populace()
                .grow_births(&device, &records, next_identity)?;
            simulation.demography = grown.settle(&mut simulation.world);
            let audited = simulation.world.read_store::<Resident>(Version::Audited)?;
            assert_eq!(audited, opening);
            simulation.run_stage("observe_households")?;
            simulation.world.save()?;
            let observed = simulation.world.read_store::<Resident>(Version::Live)?;
            let audited = simulation.world.read_store::<Resident>(Version::Audited)?;
            assert_eq!(audited, observed);
            let people = RegisteredPerson::read(&simulation.world.read::<Resident>()?);
            assert_eq!(people.len(), opening_people(&simulation) + records.len());
            let formations = [HouseholdFormation {
                parent: 0,
                household: actors,
                person: people[0].identity,
            }];
            let formed = simulation.populace().form_households(
                &simulation.world,
                &formations,
                actors + 1,
            )?;
            let before = simulation.demography.clone();
            simulation.demography = formed.settle(&mut simulation.world);
            assert_ne!(
                simulation.world.read_store::<Resident>(Version::Live)?,
                observed
            );
            simulation.world.rewind()?;
            simulation.demography = before;
            assert_eq!(
                simulation.world.read_store::<Resident>(Version::Live)?,
                observed
            );
            let mut constrained = device.clone();
            constrained.memory_budget = MemoryBudget::Reported { available_bytes: 2 };
            let refused = simulation.populace().grow_births(
                &constrained,
                &records,
                next_identity
                    .advanced(3)
                    .context("identity capacity exhausted")?,
            );
            assert!(refused.is_err());
            assert_eq!(
                simulation.world.read_store::<Resident>(Version::Live)?,
                observed
            );
        }
        Ok(())
    }

    fn opening_people(simulation: &Simulation) -> usize {
        simulation.world.metadata.initial_population as usize
    }
}

mod remapping_tests {
    use super::*;
    use crate::Simulation;
    use bad_econ_domain::{
        Checkpoint, Experiment, Field,
        demography::{PersonIdentity, PersonSeed, Sex},
    };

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
