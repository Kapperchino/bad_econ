use super::fixtures::ScenarioFixture;
use anyhow::Result;
use bad_econ_compute::testing as support;
use bad_econ_domain::*;
use bad_econ_simulation::{Simulation, runtime::SimulationCommand};

#[test]
fn household_formation_and_inheritance_preserve_assets_and_pending_deliveries() -> Result<()> {
    use bad_econ_domain::demography::{PersonIdentity, PersonSeed, Sex};
    use bad_econ_domain::enterprise::{EnterpriseState, HouseholdProduction};
    let mut config = ScenarioFixture::baseline(3, 3, Experiment::Concentrated)?
        .stable_population()
        .without_cold()
        .config();
    config.household_cash = 10_000;
    config.household_production = HouseholdProduction::industrial();
    config.shipment_speed = 500;
    config.demography.mortality.famine_daily_ppm_at_thirty_days = 100_000;
    config.demography.mortality.famine_vulnerability_per_mille = [4000; 5];
    config.demography.people = vec![
        PersonSeed {
            identity: PersonIdentity(100),
            household: Identity(1),
            age_days: 30 * 365,
            sex: Sex::Female,
        },
        PersonSeed {
            identity: PersonIdentity(365),
            household: Identity(1),
            age_days: 18 * 365,
            sex: Sex::Male,
        },
        PersonSeed {
            identity: PersonIdentity(200),
            household: Identity(2),
            age_days: 30 * 365,
            sex: Sex::Male,
        },
        PersonSeed {
            identity: PersonIdentity(300),
            household: Identity(3),
            age_days: 30 * 365,
            sex: Sex::Female,
        },
    ];
    let scenario = Scenario::new(config)?;
    let mut simulation = Simulation::new(scenario.clone(), support::device(64)?)?;
    simulation.advance()?;
    let mut state = simulation.download()?;
    assert_eq!(state.actors.len(), scenario.actors() + 1);
    let child = scenario.actors();
    assert_eq!(state.get(Field::ParentHousehold, child), 1);
    assert_eq!(
        state
            .people
            .iter()
            .find(|person| person.identity == PersonIdentity(365))
            .unwrap()
            .household,
        state.actors.at(child).identity
    );
    state
        .people
        .iter_mut()
        .find(|person| person.identity == PersonIdentity(100))
        .unwrap()
        .famine_exposure = 90_000;
    let bread = state.get(Field::Bread, 0);
    assert!(bread > 0);
    state.set(Field::Bread, 0, bread - 1);
    let slot = ((state.day + 1) % scenario.ring() as u64) as usize;
    let delivery = state
        .shipment_coordinate(Good::Bread, slot, scenario.layout(), 0)
        .0 as usize;
    state.values.set(delivery, state.values.at(delivery) + 1);
    state.values.set(
        (TRANSIT_FIELDS + Good::Bread as usize - 1) * state.actors.len(),
        state
            .values
            .at((TRANSIT_FIELDS + Good::Bread as usize - 1) * state.actors.len())
            + 1,
    );
    state.set(Field::Transit, 0, state.get(Field::Transit, 0) + 1);
    let prior_cash = state.initial_cash;
    state.set(Field::EnterpriseStatus, 3, EnterpriseState::Forming as u64);
    state.set(
        Field::ProjectStatus,
        3,
        property::ProjectStatus::Building as u64,
    );
    state.set(Field::ConstructionRemaining, 3, 20);
    let checkpoint = Checkpoint::new(&scenario, &state)?;
    simulation.command(SimulationCommand::Restore(Box::new(checkpoint)))?;
    simulation.advance()?;
    let inherited = simulation.download()?;
    assert_eq!(
        simulation.snapshot.population.deaths[demography::DeathCause::Famine],
        1
    );
    assert_eq!(inherited.get(Field::Cash, 0), 0);
    assert_eq!(inherited.get(Field::EstateSettled, 0), 1);
    assert_eq!(inherited.actors.at(3).owner, Row(child));
    assert_eq!(simulation.snapshot.cash, prior_cash);
    let inherited_delivery = inherited
        .shipment_coordinate(Good::Bread, slot, scenario.layout(), child)
        .0 as usize;
    assert!(inherited.values.at(inherited_delivery) > 0);
    assert_eq!(inherited.values.at(delivery), 0);
    simulation.checkpoint()?.restore()?;
    simulation.advance()?;
    let delivered = simulation.download()?;
    assert_eq!(delivered.values.at(inherited_delivery), 0);
    assert_eq!(delivered.get(Field::InvestmentFirm, child), 4);
    assert_eq!(delivered.get(Field::ConstructionRemaining, 3), 20);
    assert_eq!(simulation.snapshot.produced[Good::Construction], 0);
    Ok(())
}

#[test]
fn exhausted_person_growth_budget_restores_the_complete_audited_day() -> Result<()> {
    use bad_econ_compute::MemoryBudget;
    use bad_econ_simulation::Trace;
    let mut config = ScenarioFixture::baseline(3000, 19, Experiment::Concentrated)?
        .without_background_deaths()
        .without_cold()
        .config();
    config.demography.annual_births_per_million_fertile_women = 1_000_000;
    let mut simulation = Simulation::new(Scenario::new(config)?, support::device(64)?)?;
    let initial = simulation.download()?;
    for phase in Phase::ALL
        .into_iter()
        .filter(|phase| *phase != Phase::Audit)
    {
        simulation.phase(phase, Trace::Record)?;
    }
    let prior_budget = simulation.device().memory_budget;
    simulation.set_memory_budget(MemoryBudget::Reported {
        available_bytes: simulation.memory_usage().in_use_bytes * 2,
    });
    let error = simulation.phase(Phase::Audit, Trace::Record).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("person registry capacity exhausted")
    );
    simulation.set_memory_budget(prior_budget);
    assert_eq!(simulation.download()?, initial);
    let checkpoint = simulation.checkpoint()?;
    assert_eq!(checkpoint.clone().restore()?.state, initial);
    simulation.command(SimulationCommand::Restore(checkpoint.into()))?;
    simulation.advance()?;
    let state = simulation.download()?;
    let births = simulation.snapshot.population.births;
    assert!(births > 0);
    assert!(simulation.snapshot.population.dependents > 0);
    assert_eq!(simulation.snapshot.cash, initial.initial_cash);
    assert_eq!(
        state.people.len() as u64,
        initial.initial_population + births
    );
    assert!(
        state
            .people
            .iter()
            .filter(|person| person.age_days < 1)
            .all(|person| person.work_minutes == 0 && person.employer.is_none())
    );
    let checkpoint = simulation.checkpoint()?;
    simulation.advance()?;
    let expected = simulation.download()?;
    simulation.command(SimulationCommand::Restore(checkpoint.into()))?;
    simulation.advance()?;
    assert_eq!(simulation.download()?, expected);
    Ok(())
}

#[test]
fn households_formed_later_work_shop_and_survive_on_gpu() -> Result<()> {
    let scenario = Scenario::for_people(
        10_000,
        CohortSizes::default(),
        Economy::Industrial,
        42,
        Experiment::Baseline,
    )?;
    let opening = scenario.population_rows();
    let mut simulation = Simulation::new(scenario, support::device(64)?)?;
    let mut state_after = |days: u32| {
        (0..days).try_for_each(|_| simulation.advance())?;
        simulation.download()
    };
    let formed = state_after(35)?;
    let households = (opening..formed.actors.len())
        .filter(|&row| formed.actors.at(row).kind.is_household())
        .collect::<Vec<_>>();
    let total = |state: &State, field: Field| {
        households
            .iter()
            .map(|&row| state.get(field, row))
            .sum::<u64>()
    };
    let settled = state_after(45)?;
    let people = total(&formed, Field::LivingMembers);
    assert!(people > 0);
    assert!(total(&settled, Field::LivingMembers) * 10 >= people * 9);
    assert!(total(&settled, Field::Job) > 0);
    assert!(total(&settled, Field::Bread) >= people);
    Ok(())
}
