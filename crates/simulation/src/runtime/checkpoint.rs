use crate::Simulation;
use anyhow::Result;
use bad_econ_core::world::Version;
use bad_econ_domain::State;
use bad_econ_world::{chapters, commerce::portfolios, crews, purses, towns};

pub(crate) fn state(simulation: &Simulation, version: Version) -> Result<State> {
    let Simulation {
        world,
        demography,
        research,
        ..
    } = simulation;
    let (day, legislation) = match version {
        Version::Live => (world.clock.day, world.config().legislation),
        Version::Audited => (world.clock.audited_day, world.metadata.legislation),
    };
    Ok(State {
        day,
        legislation,
        bill: world.metadata.bill.filter(|bill| *bill != legislation),
        values: world.ledger(version)?,
        commercial_history: portfolios::history(world, version)?,
        chapters: chapters::history(world, &world.scenario, version)?,
        purses: purses::history(world, version)?,
        crews: crews::history(world, version)?,
        news: towns::news(world, version)?,
        people: demography.people(world, version)?,
        research: research
            .as_ref()
            .map(|research| research.snapshot(world, version))
            .transpose()?,
        ..State::clone(&world.metadata)
    })
}
