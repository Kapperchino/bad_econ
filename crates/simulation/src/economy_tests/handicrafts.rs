use crate::Simulation;
use anyhow::Result;
use bad_econ_compute::testing::device;
use bad_econ_domain::{
    ActorKind, Economy, Experiment, Good, GroupTarget, Scenario, StateColumn,
    handicrafts::Handicraft,
};
use bad_econ_world::tables::LocalMarket;

const DAYS: u64 = 63;

#[test]
fn families_on_woodland_farms_make_a_little_wood_and_a_few_tools_on_gpu() -> Result<()> {
    let scenario = Scenario::for_people(
        20_000,
        GroupTarget::usual(20_000),
        Economy::Agrarian,
        5,
        Experiment::Baseline,
    )?;
    let mut simulation = Simulation::new(scenario.clone(), device(64)?)?;
    for _ in 0..DAYS {
        simulation.advance()?;
    }
    let state = simulation.download()?;
    let made = |good, firm| state.get(StateColumn::HouseholdOutput(good), firm);
    let turns = DAYS.div_ceil(u64::from(Handicraft::DAYS_APART));
    let (woodland, others): (Vec<_>, Vec<_>) = state.actors.firm_indices().partition(|&firm| {
        let actor = state.actors.at(firm);
        actor.kind == ActorKind::Firm(Good::Grain)
            && scenario.has_resource(Good::Wood, actor.position)
    });
    for craft in Handicraft::ALL {
        let good = craft.good();
        let lot = u64::from(craft.recipe(&scenario).technique.output_ticks);
        assert!(woodland.iter().any(|&farm| made(good, farm) > 0));
        assert!(
            woodland
                .iter()
                .all(|&farm| made(good, farm) <= turns * lot && made(good, farm) % lot == 0)
        );
        assert!(others.iter().all(|&firm| made(good, firm) == 0));
    }
    let timber = u64::from(
        Handicraft::Toolmaking
            .recipe(&scenario)
            .technique
            .input_ticks
            .first(),
    );
    assert!(woodland.iter().all(|&farm| {
        state.get(StateColumn::Used(Good::Wood), farm) == made(Good::Tools, farm) * timber
    }));
    Ok(())
}

#[test]
fn a_town_knows_what_farm_tools_cost_and_still_lacks_a_toolmaker_on_gpu() -> Result<()> {
    let scenario = Scenario::for_people(
        20_000,
        GroupTarget::usual(20_000),
        Economy::Agrarian,
        5,
        Experiment::Baseline,
    )?;
    let mut simulation = Simulation::new(scenario, device(64)?)?;
    simulation.advance()?;
    let markets = simulation.world.read::<LocalMarket>()?;
    let towns = simulation.world.config().towns.map.populations.len();
    let selling = (0..towns)
        .map(|town| town * Good::COUNT + Good::Tools.index())
        .filter(|&market| markets.sellers(market) > 0)
        .collect::<Vec<_>>();
    assert!(!selling.is_empty());
    assert!(
        selling
            .iter()
            .all(|&market| markets.asking(market) > 0 && markets.rivals(market) == 0)
    );
    Ok(())
}
