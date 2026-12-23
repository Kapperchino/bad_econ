use super::fixtures::*;
use anyhow::Result;
use bad_econ_domain::{enterprise::HouseholdProduction, *};
use bad_econ_simulation::Trace;

#[test]
fn daily_rent_conserves_cash_and_replays_arrears_on_gpu() -> Result<()> {
    let mut config = ScenarioFixture::baseline(6, 42, Experiment::Concentrated)?
        .stable_population()
        .without_famine()
        .retained_profits()
        .config();
    config.rent = Some(RentPolicy {
        household_daily: 60,
        firm_daily: 60,
    });
    config.household_production = HouseholdProduction::industrial();
    config.household_cash = 30;
    config.firm_cash = 600;
    let scenario = Scenario::new(config)?;
    let mut initial = scenario.initial()?;
    for actor in 6..initial.actors.len() {
        initial.set(Field::Demand, actor, 0);
    }
    let landlord = initial
        .actors
        .iter()
        .position(|actor| actor.kind == ActorKind::Firm(Good::Housing))
        .expect("rent creates a landlord");
    initial.set(Field::OccupiedPlots, landlord, 1);
    let landless = (0..6)
        .filter(|&household| initial.get(Field::LandPlots, household) == 0)
        .collect::<Vec<_>>();
    for household in landless {
        initial.set(Field::Landlord, household, landlord as u64 + 1);
        initial.set(Field::HousingAvailable, household, 1);
    }
    let mut simulation = resume_state(&scenario, &initial)?;
    run_until(&mut simulation, Phase::WorkPayment, Trace::Record)?;
    let before = simulation.download()?;
    assert_eq!(before.get(Field::RentTreasury, 1), 0);
    simulation.phase(Phase::WorkPayment, Trace::Record)?;
    let paid = simulation.download()?;
    for household in 0..6 {
        assert_eq!(paid.get(Field::Cash, household), 30);
        assert_eq!(paid.get(Field::RentTreasury, household), 0);
        assert_eq!(paid.get(Field::RentArrears, household), 0);
    }
    for firm in (6..paid.actors.len())
        .filter(|&firm| paid.actors.kind(firm) != ActorKind::Firm(Good::Housing))
    {
        assert_eq!(
            paid.get(Field::Cash, firm),
            before.get(Field::Cash, firm) - 60
        );
        assert_eq!(paid.get(Field::RentTreasury, firm), 60);
        assert_eq!(paid.get(Field::RentArrears, firm), 0);
    }
    simulation.phase(Phase::ProvisionPurchase, Trace::Record)?;
    let purchased = simulation.download()?;
    for household in 0..6 {
        match initial.get(Field::LandPlots, household) {
            0 => {
                assert_eq!(purchased.get(Field::Cash, household), 0);
                assert_eq!(purchased.get(Field::RentTreasury, household), 30);
                assert_eq!(purchased.get(Field::RentArrears, household), 30);
            }
            _ => {
                assert_eq!(purchased.get(Field::Cash, household), 30);
                assert_eq!(purchased.get(Field::RentTreasury, household), 0);
                assert_eq!(purchased.get(Field::RentArrears, household), 0);
            }
        }
    }
    run_until(&mut simulation, Phase::Opening, Trace::Record)?;
    assert_eq!(simulation.snapshot.rent_collected, 270);
    assert_eq!(simulation.snapshot.rent_arrears, 90);
    assert_eq!(simulation.snapshot.cash, initial.initial_cash);
    let state = simulation.download()?;
    assert_audited(&simulation, &state)?;
    let request = InspectionRequest::new(Identity(2), &scenario)?;
    assert_eq!(
        simulation.inspect(request.clone())?,
        Inspection::from_state(&scenario, &state, &request)?
    );
    let encoded = serde_json::to_string(&simulation.checkpoint()?)?;
    let mut resumed = resume(serde_json::from_str(&encoded)?)?;
    for day in 2..=4 {
        assert_same_day(&mut simulation, &mut resumed)?;
        assert_eq!(simulation.snapshot, resumed.snapshot);
        assert_eq!(
            simulation.snapshot.rent_collected + simulation.snapshot.rent_arrears,
            360 + 180 * (day - 1)
        );
        assert_eq!(simulation.snapshot.cash, initial.initial_cash);
    }
    Ok(())
}
