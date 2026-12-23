use super::fixtures::*;
use anyhow::Result;
use bad_econ_domain::*;
use bad_econ_simulation::Trace;

fn economy() -> Result<Scenario> {
    let mut config = ScenarioFixture::industrial(100, 42, Experiment::Concentrated)?
        .stable_population()
        .without_entrepreneurs()
        .config();
    config.expansion = NO_EXPANSION;
    Scenario::new(config)
}

#[test]
fn business_accounts_measure_trading_cash_before_price_changes_and_payouts_on_gpu() -> Result<()> {
    let scenario = economy()?;
    let mut simulation = simulate(&scenario)?;
    run_until(&mut simulation, Phase::Commitment, Trace::Discard)?;
    let opening = simulation.download()?;
    run_until(&mut simulation, Phase::AccountsDecisions, Trace::Discard)?;
    let trading = simulation.download()?;
    run_until(&mut simulation, Phase::Opening, Trace::Discard)?;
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
        let quote = |good| trading.get(retail(&scenario, RetailAccount::Quote, good), index);
        let handmade =
            |good| trading.get(retail(&scenario, RetailAccount::Sold, good), index) * quote(good);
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
    assert_audited(&simulation, &closing)?;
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
