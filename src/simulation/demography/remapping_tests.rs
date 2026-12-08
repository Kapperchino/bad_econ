use super::*;
use crate::domain::{
    Checkpoint, Experiment, Field,
    demography::{LivingState, Occupation, Person, PersonIdentity, PersonSeed, Sex},
};
use crate::simulation::{
    Simulation,
    runtime::checkpoint::CopyDirection,
    storage::layout::{decode, encode},
};

fn fixture() -> Result<Simulation> {
    let mut config = Scenario::industrial(4, 42, Experiment::Baseline)?
        .config()
        .clone();
    config.demography.annual_births_per_million_fertile_women = 0;
    config.demography.mortality.background_annual_ppm = [0; 5];
    config.demography.mortality.occupational_annual_ppm = [0; crate::domain::Good::COUNT];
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
    let mut simulation =
        Simulation::new(Scenario::new(config)?, crate::tests::support::device(64)?)?;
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
    let before = simulation.runtimes.demography.observation(
        &simulation.device,
        &simulation.economy.state,
        &simulation.economy.config,
    )?;
    let mut births = vec![0; previous.actors.len()];
    births[0] = 1;
    births[3] = 2;
    simulation
        .device
        .write(simulation.runtimes.demography.birth_buffer(), &births);
    let records = crate::simulation::registry::records::from_dense(
        &vec![crate::simulation::registry::request::RequestWord::NONE; births.len()],
        &births,
    )?;
    let grown = simulation.runtimes.demography.grow_births(
        &simulation.device,
        &records,
        previous.next_identity,
        &simulation.market.work.scratch,
    )?;
    grown.remap_workers_from(
        &simulation.device,
        &simulation.economy.state,
        simulation.economy.config.state_stride,
        &simulation.runtimes.demography,
    );
    let mut actual = previous.clone();
    actual.people = grown.download(&simulation.device, &actual, CopyDirection::Save)?;
    let workers = decode(&simulation.device.read_range(
        &simulation.economy.state,
        Field::Worker as usize * simulation.economy.config.state_stride as usize * 2,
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
        &simulation.device,
        &simulation.economy.state,
        &simulation.economy.config,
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
    simulation.device.memory_budget =
        crate::simulation::MemoryBudget::Reported { available_bytes: 2 };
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
        simulation.device.write(
            &simulation.economy.state,
            bytemuck::cast_slice(&encode(&original.values)),
        );
        let identity = original.people[selected].identity;
        let mut expected = original.clone();
        let mut births = vec![0; original.actors.len()];
        let grown = match growth {
            Growth::Formation => simulation.runtimes.demography.clone(),
            Growth::BirthsAndFormation => {
                births[0] = 1;
                simulation
                    .device
                    .write(simulation.runtimes.demography.birth_buffer(), &births);
                let records = crate::simulation::registry::records::from_dense(
                    &vec![crate::simulation::registry::request::RequestWord::NONE; births.len()],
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
                simulation.runtimes.demography.grow_births(
                    &simulation.device,
                    &records,
                    original.next_identity,
                    &simulation.market.work.scratch,
                )?
            }
        };
        expected.set(Field::SplitPerson, parent, identity.0);
        let mut requests =
            vec![crate::simulation::registry::request::RequestWord::NONE; original.actors.len()];
        requests[parent] = crate::simulation::registry::request::RequestWord::household(
            crate::simulation::registry::request::HouseholdSplit::Form,
        );
        crate::simulation::enterprise::transitions(&mut expected, &simulation.scenario, &requests)?;
        let household = original.actors.len();
        let formed = grown.form_households(
            &simulation.device,
            &[crate::simulation::enterprise::HouseholdFormation {
                parent,
                household,
                person: identity,
            }],
            expected.actors.len(),
        )?;
        let target = simulation
            .device
            .tensor(bytemuck::cast_slice(&encode(&expected.values)));
        formed.remap_workers_from(
            &simulation.device,
            &target,
            expected.actors.len() as u32,
            &simulation.runtimes.demography,
        );
        let mut actual = expected.clone();
        actual.values = decode(&simulation.device.read(&target)?);
        actual.people = formed.download(&simulation.device, &actual, CopyDirection::Save)?;
        assert_eq!(worker_identity(&actual, household), identity);
        assert_ne!(worker_identity(&actual, parent), identity);
        for existing in 0..parent {
            assert_eq!(
                worker_identity(&actual, existing),
                worker_identity(&original, existing)
            );
        }
        let mut reference = Simulation::from_checkpoint(
            Checkpoint::new(&simulation.scenario, &expected)?,
            simulation.device.clone(),
        )?;
        assert_eq!(actual, reference.download()?);
        assert_eq!(
            formed.observation(&simulation.device, &target, &reference.economy.config)?,
            reference.snapshot.population
        );
        let checkpoint = Checkpoint::new(&simulation.scenario, &actual)?;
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
        Checkpoint::new(&simulation.scenario, &reordered)?,
        simulation.device.clone(),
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
