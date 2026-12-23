use super::fixtures::*;
use anyhow::Result;
use bad_econ_domain::*;

fn scenario() -> Result<Scenario> {
    let mut config = WoodFirms {
        seed: 1,
        firm_cash: 100_000,
        labor_minutes: 7,
    }
    .configuration()?;
    for household in &mut config.population.as_mut().unwrap().households {
        household.inventories[Good::Wood] = 1_000;
    }
    config.payroll = Some(PayrollPolicy {
        base_rate: 100,
        employee_charge: 50,
        brackets: vec![TaxBracket {
            threshold: 100,
            marginal_rate: 300,
        }],
    });
    Scenario::new(config)
}

#[test]
fn graduated_payroll_conserves_fractional_claims_across_checkpoints() -> Result<()> {
    use bad_econ_simulation::runtime::SimulationCommand;
    let mut simulation = simulate(&scenario()?)?;
    let opening = simulation.snapshot.cash;
    let mut incumbents = Vec::new();
    for day in 1..=16 {
        let gross = 7u64 * day;
        let tax_ticks = gross.min(100) * 100 + gross.saturating_sub(100) * 300;
        let charge_ticks = gross * 50;
        let net = (gross * 1000 - tax_ticks - charge_ticks) / 1000;
        let tax = tax_ticks / 1000;
        let charge = charge_ticks / 1000;
        let state = next_day(&mut simulation)?;
        let employers: Vec<_> = (0..3).map(|row| state.get(Field::Employer, row)).collect();
        if day == 1 {
            incumbents = employers.clone();
        }
        assert_eq!(employers, incumbents);
        for household in 0..3 {
            assert_eq!(
                state.get(Field::JobDaysRemaining, household),
                (14 - day % 14) % 14
            );
            assert_eq!(state.get(Field::GrossIncome, household), gross);
            assert_eq!(state.get(Field::Cash, household), net);
            assert_eq!(state.get(Field::TaxTreasury, household), tax);
            assert_eq!(state.get(Field::ChargeTreasury, household), charge);
            assert_eq!(
                state.get(Field::PayrollReserve, household),
                gross - net - tax - charge
            );
        }
        assert_eq!(simulation.snapshot.income_tax, 3 * tax);
        assert_eq!(simulation.snapshot.employee_charges, 3 * charge);
        assert_eq!(simulation.snapshot.cash, opening);
        assert_audited(&simulation, &state)?;
    }
    let checkpoint = simulation.checkpoint()?;
    let expected = next_day(&mut simulation)?;
    simulation.command(SimulationCommand::Restore(checkpoint.into()))?;
    assert_eq!(next_day(&mut simulation)?, expected);
    Ok(())
}

#[test]
fn regular_hires_review_competing_offers_at_expiry_and_can_replace_lost_shifts_on_gpu() -> Result<()>
{
    let mut config = scenario()?.config().clone();
    config.economy = Economy::Industrial;
    config.search_radius = 50;
    let population = config.population.as_mut().unwrap();
    population.households[1].position.x = 50;
    population.households[2].position.x = 200;
    population.firms[1].wage = 3;
    population.firms[2].position.x = 100;
    population.firms[2].inventories[Good::Wood] = 1000;
    let scenario = Scenario::new(config)?;
    let mut state = scenario.initial()?;
    employ(&mut state, 0, 3, 1);
    employ(&mut state, 1, 5, 5);
    let mut simulation = resume_state(&scenario, &state)?;
    let last_day = next_day(&mut simulation)?;
    assert_eq!(last_day.get(Field::Employer, 0), 4);
    assert_eq!(last_day.get(Field::JobDaysRemaining, 0), 0);
    assert_eq!(last_day.get(Field::JobDaysRemaining, 1), 4);
    assert_eq!(last_day.get(Field::Job, 1), 6);
    for field in [
        Field::Employer,
        Field::Employed,
        Field::Hours,
        Field::GrossIncome,
    ] {
        assert_eq!(last_day.get(field, 1), 0);
    }
    let mut renewed = next_day(&mut simulation)?;
    assert_eq!(renewed.get(Field::Employer, 0), 5);
    assert_eq!(renewed.get(Field::JobDaysRemaining, 0), 13);
    let cash = renewed.get(Field::Cash, 3) + renewed.get(Field::Cash, 4);
    renewed.set(Field::Cash, 3, cash);
    renewed.set(Field::Cash, 4, 0);
    let mut resumed = resume_state(&scenario, &renewed)?;
    let replacement = next_day(&mut resumed)?;
    assert_eq!(replacement.get(Field::Employer, 0), 4);
    assert_eq!(replacement.get(Field::JobDaysRemaining, 0), 13);
    Ok(())
}

#[test]
fn farm_service_day_labour_and_colliery_hires_use_different_terms_on_gpu() -> Result<()> {
    let mut config = scenario()?.config().clone();
    config.search_radius = 50;
    config.land_access = farmland(1, [2]);
    config.resources = deposits_everywhere(&config, [Good::Grain, Good::Coal])?;
    let population = config.population.as_mut().unwrap();
    for (row, good) in [Good::Grain, Good::Grain, Good::Coal]
        .into_iter()
        .enumerate()
    {
        let x = 100 * row as u32;
        population.households[row].position.x = x;
        population.firms[row].position.x = x;
        population.firms[row].good = good;
    }
    let scenario = Scenario::new(config)?;
    let mut state = scenario.initial()?;
    state.day = 100;
    let mut simulation = resume_state(&scenario, &state)?;
    let first = next_day(&mut simulation)?;
    for (row, remaining) in [364, 0, 29].into_iter().enumerate() {
        assert_eq!(first.get(Field::Employer, row), row as u64 + 4);
        assert_eq!(first.get(Field::JobDaysRemaining, row), remaining);
        let request = InspectionRequest::new(Identity(row as u64 + 1), &scenario)?;
        assert_eq!(simulation.inspect(request)?.job_days_remaining, remaining);
    }
    assert_eq!(first.get(Field::Job, 1), 0);
    let mut invalid = first.clone();
    invalid.set(Field::JobDaysRemaining, 2, 365);
    assert!(Checkpoint::new(&scenario, &invalid).is_err());
    let mut restored = replica(&mut simulation)?;
    let second = next_day(&mut restored)?;
    assert_eq!(second.get(Field::JobDaysRemaining, 0), 363);
    assert_eq!(second.get(Field::JobDaysRemaining, 2), 28);
    Ok(())
}
