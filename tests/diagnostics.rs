use super::fixtures::ScenarioFixture;
use anyhow::Result;
use bad_econ_compute::testing as support;
use bad_econ_domain::ActorKind;
use bad_econ_domain::PerMille;
use bad_econ_domain::*;
use bad_econ_simulation::{Simulation, Trace};

fn economy() -> Result<Scenario> {
    let mut config = ScenarioFixture::industrial(100, 42, Experiment::Concentrated)?
        .stable_population()
        .without_entrepreneurs()
        .config();
    config.expansion = enterprise::ExpansionPolicy {
        small_business_per_mille: PerMille::ZERO,
        industrial_per_mille: PerMille::ZERO,
    };
    Scenario::new(config)
}

#[test]
fn business_accounts_measure_trading_cash_before_price_changes_and_payouts_on_gpu() -> Result<()> {
    let scenario = economy()?;
    let mut simulation = Simulation::new(scenario.clone(), support::device(64)?)?;
    for phase in [Phase::Opening, Phase::Observation, Phase::Proposal] {
        simulation.phase(phase, Trace::Discard)?;
    }
    let opening = simulation.download()?;
    for phase in [
        Phase::Commitment,
        Phase::WorkPayment,
        Phase::ProvisionPurchase,
        Phase::PhysicalClose,
    ] {
        simulation.phase(phase, Trace::Discard)?;
    }
    let trading = simulation.download()?;
    for phase in [Phase::AccountsDecisions, Phase::Audit] {
        simulation.phase(phase, Trace::Discard)?;
    }
    let closing = simulation.download()?;
    let accounts = &simulation.snapshot.economy.accounts;
    assert!(accounts.values().any(|account| account.profit() < 0));
    assert!(accounts.values().any(|account| account.revenue > 0));
    for (index, actor) in closing
        .actors
        .iter()
        .enumerate()
        .filter(|(_, actor)| actor.kind.is_firm())
    {
        let rent_received =
            closing.get(Field::RentalIncome, index) - opening.get(Field::RentalIncome, index);
        let sold = |good| {
            opening.get(Field::inventory(good), index) - trading.get(Field::inventory(good), index)
        };
        let quote = |good| {
            trading.get(
                scenario.layout().column(LayoutColumn::Retail {
                    account: RetailAccount::Quote,
                    good,
                }),
                index,
            )
        };
        let handmade = |good| {
            let account = RetailAccount::Sold;
            let units = scenario
                .layout()
                .column(LayoutColumn::Retail { account, good });
            trading.get(units, index) * quote(good)
        };
        let revenue = match actor.kind {
            ActorKind::Firm(Good::Housing) => rent_received,
            ActorKind::Firm(Good::Railway) => {
                trading.get(Field::RailRevenue, index) + trading.get(Field::CartageIncome, index)
            }
            _ if trading.get(Field::EnterpriseModel, index) != 0 => Good::ALL
                .into_iter()
                .map(|good| {
                    let price = if ActorKind::Firm(good) == actor.kind {
                        trading.get(Field::Price, index)
                    } else {
                        quote(good)
                    };
                    sold(good) * price
                })
                .sum(),
            ActorKind::Firm(Good::Grain) => {
                sold(Good::Grain) * trading.get(Field::Price, index)
                    + sold(Good::Fodder) * quote(Good::Fodder)
                    + handmade(Good::Wood)
                    + handmade(Good::Tools)
            }
            _ => trading.get(Field::Sales, index) * trading.get(Field::Price, index),
        };
        assert_eq!(
            closing.get(Field::BusinessOpeningCash, index),
            opening.get(Field::Cash, index)
        );
        assert_eq!(
            closing.get(Field::BusinessClosingCash, index),
            trading.get(Field::Cash, index) + rent_received
        );
        assert_eq!(closing.get(Field::BusinessRevenue, index), revenue);
        let inspection = simulation.inspect(InspectionRequest::new(actor.identity, &scenario)?)?;
        let account = inspection.business_account.unwrap();
        assert_eq!(account.revenue, revenue);
        assert!(account.outlays() >= 0);
        assert_eq!(account.profit() + account.outlays(), i128::from(revenue));
    }
    assert_eq!(
        simulation.snapshot,
        ObservationSnapshot::from_state(&scenario, &closing)?
    );
    assert_eq!(
        simulation
            .snapshot
            .economy
            .active_by_good
            .values()
            .sum::<u64>(),
        closing
            .actors
            .iter()
            .enumerate()
            .filter(|(index, actor)| actor.kind.is_firm()
                && closing.get(Field::EnterpriseStatus, *index)
                    < enterprise::EnterpriseState::Closed as u64)
            .count() as u64
    );
    Ok(())
}
