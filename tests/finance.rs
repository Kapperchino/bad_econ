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
        let config = Configured::new(device, &scenario, &state, &bad_econ_routing::Transports);
        let contracts = Contracts::new(device, finance, &actors(cash.len()))?;
        let opening = Opening {
            scenario,
            capacity: state.actors.len(),
            state,
            config,
            balances: balances(finance),
        };
        let mut world = World::new(device, opening)?;
        world.adopt(contracts.tables());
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

fn actors(count: usize) -> Vec<FinancialActor> {
    (0..count)
        .map(|index| FinancialActor {
            identity: Identity(index as u64 + 1),
            row: index as u32,
            kind: FinancialActorKind::Household,
        })
        .collect()
}

fn bank() -> BankSeed {
    BankSeed {
        identity: BankIdentity(10),
        reserves: 100,
        minimum_capital: 100,
        risk_weight: 1000,
    }
}

fn loan(identity: LoanIdentity, borrower: Identity, requested: u64) -> LoanContract {
    LoanContract {
        identity,
        bank: BankIdentity(10),
        borrower,
        requested,
        target_cash: 60,
        first_day: 0,
        term: 2,
        daily_rate: 100,
        surplus: 100,
        debt_service: 0,
        service_fraction: 1000,
        advance: 1000,
        collateral: 1000,
        secured: 0,
        consent: Consent::Granted,
    }
}

#[test]
fn funded_loan_creation_accrual_repayment_and_balance_sheet_run_on_device() -> Result<()> {
    let device = support::device(64)?;
    let config = FinanceConfig::new(
        FinanceConfig {
            banks: vec![bank()],
            loans: vec![loan(LoanIdentity(1), Identity(1), 40)],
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
            support: Some(SupportPolicy {
                treasury: capacity,
                recipients: needs
                    .into_iter()
                    .enumerate()
                    .map(|(index, target_cash)| SupportRecipient {
                        household: Identity(index as u64 + 1),
                        target_cash,
                        consent: Consent::Granted,
                    })
                    .collect(),
            }),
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
    use bad_econ_simulation::{Simulation, runtime::RuntimeState};
    let mut scenario = Scenario::baseline(3, 42, Experiment::Baseline)?
        .config()
        .clone();
    let mut contract = loan(LoanIdentity(1), Identity(4), 1);
    contract.surplus = u64::MAX;
    contract.target_cash = u64::MAX;
    scenario.finance = Some(FinanceConfig {
        banks: vec![bank()],
        loans: vec![contract],
        support: None,
    });
    let mut simulation = Simulation::new(Scenario::new(scenario)?, support::device(64)?)?;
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
