use super::fixtures::*;
use anyhow::{Context, Result};
use bad_econ_domain::{finance::*, research::*, *};
use bad_econ_simulation::{Trace, runtime::SimulationCommand};

fn configuration() -> Result<ScenarioConfig> {
    WoodFirms {
        seed: 42,
        firm_cash: 0,
        labor_minutes: 80,
    }
    .configuration()
}

fn finance() -> FinanceConfig {
    FinanceConfig {
        banks: vec![bank()],
        loans: vec![LoanContract {
            requested: 80,
            target_cash: 80,
            daily_rate: 0,
            collateral: 100,
            ..loan(Identity(4))
        }],
        support: Some(household_support(6, [2, 4, 6])),
    }
}

#[test]
fn bank_credit_funds_real_production_and_support_uses_real_household_cash() -> Result<()> {
    let mut config = configuration()?;
    config.finance = Some(finance());
    config.payroll = Some(PayrollPolicy {
        base_rate: 100,
        employee_charge: 50,
        brackets: vec![],
    });
    let mut simulation = simulate(&Scenario::new(config)?)?;
    assert_eq!(simulation.snapshot.cash, 106);
    let state = next_day(&mut simulation)?;
    assert_eq!(state.get(Field::Produced, 3), 1);
    let worker = (0..3)
        .find(|&household| state.get(Field::Employed, household) > 0)
        .context("funded work must pay a household")?;
    assert_eq!(state.get(Field::Cash, worker), 68);
    assert_eq!(state.get(Field::GrossIncome, worker), 80);
    assert_eq!(
        (0..3)
            .filter(|&household| household != worker)
            .map(|household| state.get(Field::Cash, household))
            .sum::<u64>(),
        6
    );
    assert_eq!(simulation.snapshot.financial_cash, 20);
    assert_eq!(simulation.snapshot.loan_principal, 80);
    assert_eq!(simulation.snapshot.active_loans, 1);
    assert_eq!(simulation.snapshot.cash, 106);
    assert_audited(&simulation, &state)?;
    let checkpoint = simulation.checkpoint()?;
    let expected = run_days(&mut simulation, 3)?;
    assert_eq!(simulation.snapshot.overdue_loans, 1);
    simulation.command(SimulationCommand::Restore(checkpoint.into()))?;
    assert_eq!(run_days(&mut simulation, 3)?, expected);
    Ok(())
}

fn research_configuration() -> Result<Scenario> {
    let mut config = configuration()?;
    let firm = &mut config.population.as_mut().unwrap().firms[0];
    firm.good = Good::Flour;
    firm.inventories[Good::Grain] = 20;
    firm.cash = 1000;
    firm.technique = Technique::new(80, 1, 1)?;
    let mut lab = research_lab(Identity(4), Technology::Mechanization);
    lab.production_requirements = Technology::Mechanization as u32;
    lab.projects[0].inputs = Good::food([1, 0, 0]).into_array();
    lab.projects[0].labor_minutes = 16;
    config.research = Some(ResearchConfig {
        labs: vec![lab],
        equipment: vec![Equipment {
            remaining_service: 2,
            nameplate: 1,
            maintenance_good: Good::Grain,
            ..equipment(Identity(4))
        }],
        natural_stocks: vec![NaturalStock {
            firm: Identity(4),
            stock: 4,
            capacity: 4,
            renewal_rate: 0,
            extraction_per_packet: 1,
        }],
        strikes: vec![StrikePolicy {
            household: Identity(3),
            grievance: 1000,
            solidarity: 1000,
            trust: 1000,
            efficacy: 1000,
            peers: 1000,
            cost: 0,
            risk: 0,
        }],
    });
    Scenario::new(config)
}

#[test]
fn research_adoption_equipment_and_natural_stocks_constrain_real_production() -> Result<()> {
    let mut simulation = simulate(&research_configuration()?)?;
    simulation.advance()?;
    assert_eq!(simulation.snapshot.produced[Good::Flour], 0);
    assert_eq!(simulation.snapshot.research.attempts, 1);
    assert_eq!(simulation.snapshot.research.discoveries, 1);
    assert_eq!(simulation.snapshot.research.consumed, Good::food([1, 0, 0]));
    let checkpoint = simulation.checkpoint()?;
    run_until(&mut simulation, Phase::AccountsDecisions, Trace::Discard)?;
    assert_eq!(simulation.checkpoint()?, checkpoint);
    simulation.command(SimulationCommand::Restore(checkpoint.clone().into()))?;
    let expected = run_days(&mut simulation, 4)?;
    assert_eq!(simulation.snapshot.produced[Good::Flour], 2);
    assert!(simulation.snapshot.research.striking <= 1);
    assert_eq!(simulation.snapshot.research.remaining_service, 0);
    assert_eq!(simulation.snapshot.research.natural_stock, 2);
    assert_audited(&simulation, &expected)?;
    simulation.command(SimulationCommand::Restore(checkpoint.into()))?;
    assert_eq!(run_days(&mut simulation, 4)?, expected);
    Ok(())
}
