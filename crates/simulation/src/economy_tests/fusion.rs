use crate::Simulation;
use anyhow::Result;
use bad_econ_compute::testing::device;
use bad_econ_core::{
    schedule::{StageLaunch, StageTiling},
    tally::Totals,
};
use bad_econ_domain::{CohortSizes, Economy, Experiment, RentPolicy, Scenario, State};
use bad_econ_economy::phases::actors::{collect_firm_rent, collect_household_rent};

const PEOPLE: u32 = 4000;
const WARM_DAYS: usize = 3;

#[derive(Clone, Copy)]
enum Launching {
    Separate,
    Fused,
}

fn collected(scenario: &Scenario, initial: &State, launching: Launching) -> Result<State> {
    let mut simulation = Simulation::from_state(scenario.clone(), initial.clone(), device(64)?)?;
    let world = &simulation.world;
    match launching {
        Launching::Separate => {
            world
                .play()
                .run(collect_firm_rent)
                .run(collect_household_rent);
        }
        Launching::Fused => world.launch_stage(StageLaunch {
            systems: &[
                world.instance(collect_firm_rent),
                world.instance(collect_household_rent),
            ],
            configs: Vec::new(),
            tiling: StageTiling::Extent,
            totals: &Totals::default(),
        }),
    }
    simulation.world.check()?;
    simulation.download()
}

#[test]
fn fused_rent_systems_match_separate_launches_on_gpu() -> Result<()> {
    let mut config = Scenario::for_people(
        PEOPLE,
        CohortSizes::default(),
        Economy::Industrial,
        42,
        Experiment::Baseline,
    )?
    .config()
    .clone();
    config.rent = Some(RentPolicy {
        household_daily: 60,
        firm_daily: 60,
    });
    let scenario = Scenario::new(config)?;
    let mut warm = Simulation::new(scenario.clone(), device(64)?)?;
    (0..WARM_DAYS).try_for_each(|_| warm.advance())?;
    let initial = warm.download()?;
    let separate = collected(&scenario, &initial, Launching::Separate)?;
    assert_ne!(separate.digest(), initial.digest());
    assert_eq!(
        collected(&scenario, &initial, Launching::Fused)?.digest(),
        separate.digest()
    );
    Ok(())
}
