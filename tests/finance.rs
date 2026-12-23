use super::fixtures::*;
use anyhow::Result;
use bad_econ_compute::{Device, system::System, testing as support};
use bad_econ_core::world::Version;
use bad_econ_domain::{Experiment, Field, Identity, Scenario, StateValues, finance::*};
use bad_econ_finance::*;
use bad_econ_world::{
    configuration::Configured,
    world::{Opening, World},
};

struct Economy {
    world: World,
    layout: FinanceLayout,
}

impl Economy {
    fn new(device: &Device, finance: &FinanceConfig, cash: &[u64]) -> Result<Self> {
        let scenario = Scenario::baseline(4, 42, Experiment::Baseline)?;
        let mut state = scenario.initial()?;
        cash.iter()
            .enumerate()
            .for_each(|(row, &cash)| state.set(Field::Cash, row, cash));
        let layout = finance.layout(state.values.len())?;
        state.values.append(&finance.initial_values());
        let config = Configured::new(device, &scenario, &state);
        let contracts = contracts(device, finance, &state.actors)?;
        let opening = Opening {
            scenario,
            capacity: state.actors.len(),
            state,
            config,
            balances: balances(finance),
        };
        let mut world = World::new(device, opening)?;
        world.adopt(contracts);
        Ok(Self { world, layout })
    }

    fn run<S: System>(&mut self, day: u64, system: S) -> Result<()> {
        self.world.begin(day)?;
        self.world.play().run(system);
        self.world.check()
    }

    fn values(&self) -> Result<StateValues> {
        self.world.ledger(Version::Live)
    }

    fn cash(&self, row: usize) -> Result<u64> {
        Ok(self.world.read_column(Field::Cash, row..row + 1)?[0])
    }
}

#[test]
fn funded_loan_creation_accrual_repayment_and_balance_sheet_run_on_device() -> Result<()> {
    let device = support::device(64)?;
    let config = FinanceConfig::new(
        FinanceConfig {
            banks: vec![bank()],
            loans: vec![loan(Identity(1))],
            support: None,
        },
        &[Identity(1)],
        &[Identity(1)],
    )?;
    let mut economy = Economy::new(&device, &config, &[20])?;
    let layout = economy.layout;
    economy.run(0, issue_loans)?;
    let issued = economy.values()?;
    assert_eq!(economy.cash(0)?, 60);
    assert_eq!(issued.at(layout.banks as usize), 60);
    assert_eq!(issued.at(layout.loans as usize), 40);
    assert_eq!(
        FinanceStateView::new(&config, layout, &issued, 0)?.cash + economy.cash(0)?,
        120
    );
    economy.run(1, collect_loans)?;
    let day_one = observe(&economy.world)?;
    assert_eq!(day_one.principal, 40);
    assert_eq!(day_one.interest_due, 4);
    economy.run(1, collect_loans)?;
    assert_eq!(observe(&economy.world)?, day_one);
    economy.run(2, collect_loans)?;
    let settled = economy.values()?;
    assert_eq!(economy.cash(0)?, 12);
    assert_eq!(settled.at(layout.banks as usize), 108);
    assert_eq!(settled.at(layout.bank(BankField::Equity, 0)), 108);
    assert_eq!(
        settled.at(layout.loan(LoanField::Status, 0)),
        LoanStatus::Repaid as u64
    );
    assert_eq!(observe(&economy.world)?.principal, 0);
    assert_eq!(
        FinanceStateView::new(&config, layout, &settled, 2)?.cash + economy.cash(0)?,
        120
    );
    Ok(())
}

#[test]
fn support_rounding_preserves_treasury_and_individual_bounds_at_u64_width() -> Result<()> {
    let device = support::device(64)?;
    let needs = [1, (1_u64 << 62) - 1, 1_u64 << 62, (1_u64 << 63) - 1];
    let capacity = u64::MAX - 17;
    let config = FinanceConfig::new(
        FinanceConfig {
            banks: vec![],
            loans: vec![],
            support: Some(household_support(capacity, needs)),
        },
        &[1, 2, 3, 4].map(Identity),
        &[1, 2, 3, 4].map(Identity),
    )?;
    let economy = Economy::new(&device, &config, &[0; 4])?;
    economy
        .world
        .play()
        .run(request_support)
        .run(pay_support)
        .run(debit_treasury);
    economy.world.check()?;
    assert_eq!(grants(&economy.world)?.len(), 3);
    let received = economy.world.read_column(Field::Cash, 0..4)?;
    let total = needs.iter().map(|&need| u128::from(need)).sum::<u128>();
    let mut prefix = 0_u128;
    let mut paid = 0_u128;
    for (index, need) in needs.into_iter().enumerate() {
        prefix += u128::from(need);
        let due = u128::from(capacity) * prefix / total;
        assert_eq!(u128::from(received[index]), due - paid);
        assert!(received[index] <= need);
        paid = due;
    }
    assert_eq!(paid, u128::from(capacity));
    let treasury = economy.values()?.at(economy.layout.treasury as usize);
    assert_eq!(treasury, 0);
    Ok(())
}

#[test]
fn loan_arithmetic_fault_restores_the_simulations_entire_audited_boundary() -> Result<()> {
    use bad_econ_simulation::runtime::RuntimeState;
    let mut scenario = Scenario::baseline(3, 42, Experiment::Baseline)?
        .config()
        .clone();
    scenario.finance = Some(FinanceConfig {
        banks: vec![bank()],
        loans: vec![LoanContract {
            requested: 1,
            surplus: u64::MAX,
            target_cash: u64::MAX,
            ..loan(Identity(4))
        }],
        support: None,
    });
    let mut simulation = simulate(&Scenario::new(scenario)?)?;
    let audited = simulation.download()?;
    assert!(simulation.advance().is_err());
    assert!(matches!(
        simulation.status,
        RuntimeState::Fault {
            last_audited_day: 0,
            ..
        }
    ));
    assert_eq!(simulation.download()?, audited);
    assert_eq!(simulation.checkpoint()?.restore()?.state, audited);
    Ok(())
}
