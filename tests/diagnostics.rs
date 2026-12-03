use super::support;
use anyhow::Result;
use bad_econ::domain::ActorKind;
use bad_econ::domain::PerMille;
use bad_econ::{
    domain::*,
    simulation::{Simulation, Trace},
};

fn economy() -> Result<Scenario> {
    let mut config = Scenario::industrial(100, 42, Experiment::Concentrated)?
        .config()
        .clone();
    config.entrepreneurship.interested_per_mille = PerMille::ZERO;
    config.expansion = enterprise::ExpansionPolicy {
        small_business_per_mille: PerMille::ZERO,
        industrial_per_mille: PerMille::ZERO,
    };
    config.demography.annual_births_per_million_fertile_women = 0;
    config.demography.mortality.background_annual_ppm = [0; 5];
    config.demography.mortality.occupational_annual_ppm = [0; Good::COUNT];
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
    assert!(accounts.iter().any(|account| account.profit() < 0));
    assert!(accounts.iter().any(|account| account.revenue > 0));
    for (index, actor) in closing
        .actors
        .iter()
        .enumerate()
        .filter(|(_, actor)| actor.kind.is_firm())
    {
        let rent_received =
            closing.get(Field::RentalIncome, index) - opening.get(Field::RentalIncome, index);
        let revenue = match actor.kind {
            ActorKind::Firm(Good::Housing) => rent_received,
            ActorKind::Firm(Good::Railway) => {
                trading.get(Field::RailRevenue, index) + trading.get(Field::CartageIncome, index)
            }
            _ if trading.get(Field::EnterpriseModel, index) != 0 => Good::ALL
                .into_iter()
                .map(|good| {
                    let sold = opening.get(Field::inventory(good), index)
                        - trading.get(Field::inventory(good), index);
                    let quotes = scenario.fields() - RetailAccount::FIELDS;
                    let price = match ActorKind::Firm(good) == actor.kind {
                        true => trading.get(Field::Price, index),
                        false => {
                            trading.values
                                [(quotes + good as usize - 1) * trading.actors.len() + index]
                        }
                    };
                    sold * price
                })
                .sum(),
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
            .iter()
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
    let checkpoint = simulation.checkpoint()?;
    let mut replay = Simulation::from_checkpoint(checkpoint, support::device(64)?)?;
    assert_eq!(simulation.snapshot, replay.snapshot);
    simulation.advance()?;
    replay.advance()?;
    assert_eq!(simulation.snapshot, replay.snapshot);
    Ok(())
}
