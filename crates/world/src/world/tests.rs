use super::*;
use crate::{
    ledger::{FIRM_ALIGNMENT, state_capacity},
    tables::LaterActor,
    transport::NoTransport,
};
use bad_econ_compute::testing::device;
use bad_econ_domain::Experiment;

#[derive(Debug, PartialEq)]
struct Origins {
    firms: usize,
    later: usize,
}

impl Origins {
    fn of(world: &World) -> Self {
        Self {
            firms: world.table(Firm::NAME).origin,
            later: world.table(LaterActor::NAME).origin,
        }
    }
}

#[test]
fn ledger_overlays_keep_their_origins_through_growth_and_rewind_on_gpu() -> Result<()> {
    let device = device(64)?;
    let scenario = Scenario::industrial(600, 42, Experiment::Baseline)?;
    let state = scenario.initial()?;
    let population = scenario.population_rows();
    let expected = Origins {
        firms: population / FIRM_ALIGNMENT * FIRM_ALIGNMENT,
        later: population,
    };
    assert_ne!(expected.firms, expected.later);
    let mut world = World::new(
        &device,
        Opening {
            scenario: scenario.clone(),
            config: Configured::new(&device, &scenario, &state, &NoTransport),
            capacity: state.actors.len(),
            state: state.clone(),
            balances: Vec::new(),
        },
    )?;
    let rows = world.table(Actor::NAME).rows;
    assert_eq!(Origins::of(&world), expected);
    assert_eq!(world.table(Firm::NAME).rows, rows - expected.firms);
    world.save()?;
    let grown = rows + 300;
    let growth = world.ledger_growth(grown, state_capacity(grown));
    world.grow(growth);
    assert_eq!(Origins::of(&world), expected);
    assert_eq!(world.table(Firm::NAME).rows, grown - expected.firms);
    world.rewind()?;
    assert_eq!(Origins::of(&world), expected);
    assert_eq!(world.table(Firm::NAME).rows, rows - expected.firms);
    world.reconfigure(Configured::new(&device, &scenario, &state, &NoTransport));
    assert_eq!(Origins::of(&world), expected);
    Ok(())
}
