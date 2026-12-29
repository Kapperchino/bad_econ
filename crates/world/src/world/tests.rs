use super::*;
use crate::{ledger::FIRM_ALIGNMENT, tables::LaterActor};
use bad_econ_compute::testing::device;
use bad_econ_domain::{Detail, Economy, Experiment, GroupTarget, labor::CHAPTER_WORDS};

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
            config: Configured::new(&device, &scenario, &state),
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
    let growth = world.ledger_growth(grown, grown + FIRM_ALIGNMENT);
    world.grow(growth);
    assert_eq!(Origins::of(&world), expected);
    assert_eq!(world.table(Firm::NAME).rows, grown - expected.firms);
    world.rewind()?;
    assert_eq!(Origins::of(&world), expected);
    assert_eq!(world.table(Firm::NAME).rows, rows - expected.firms);
    world.reconfigure(Configured::new(&device, &scenario, &state));
    assert_eq!(Origins::of(&world), expected);
    Ok(())
}

#[test]
fn grouped_chapters_restore_each_saved_field_on_gpu() -> Result<()> {
    let device = device(64)?;
    let scenario = Scenario::for_people(
        100_000,
        Detail {
            firms: GroupTarget::at_least_one(400),
            ..Detail::from(GroupTarget::at_least_one(400))
        },
        Economy::Industrial,
        42,
        Experiment::Baseline,
    )?;
    let mut state = scenario.initial()?;
    let rows = scenario.firm_rows() * scenario.config().chapters() as usize;
    let saved = (1..=(rows * CHAPTER_WORDS) as u32).collect::<Vec<_>>();
    state.chapters = saved.clone();
    let world = World::new(
        &device,
        Opening {
            config: Configured::new(&device, &scenario, &state),
            scenario,
            capacity: state.actors.len(),
            state,
            balances: Vec::new(),
        },
    )?;
    let table = world.core.read::<Chapter>()?;
    for (row, record) in saved.chunks_exact(CHAPTER_WORDS).enumerate() {
        assert_eq!(
            record,
            [
                table.members(row),
                table.dispute(row),
                table.days(row),
                table.wage(row),
                table.fear(row),
                table.notoriety(row),
            ]
        );
        assert_eq!(table.hunted(row), 0);
    }
    assert_eq!(
        chapters::history(&world, &world.scenario, Version::Live)?,
        saved
    );
    Ok(())
}

#[test]
fn only_worlds_with_large_stocks_open_with_room_for_large_amounts_on_gpu() -> Result<()> {
    let device = device(64)?;
    let narrow = |people| {
        let scenario = Scenario::for_people(
            people,
            GroupTarget::at_least_one(2_000),
            Economy::Industrial,
            42,
            Experiment::Baseline,
        )?;
        let state = scenario.initial()?;
        let config = Configured::new(&device, &scenario, &state);
        let world = World::new(
            &device,
            Opening {
                scenario,
                capacity: state.actors.len(),
                state,
                config,
                balances: Vec::new(),
            },
        )?;
        let tables = [Actor::NAME, Firm::NAME, LaterActor::NAME].map(|name| world.table(name));
        let columns = world.table(Actor::NAME).schema.columns.iter();
        anyhow::Ok(
            columns
                .map(|column| column.id)
                .filter(|column| !world.extents.whole().contains(column))
                .filter(|&column| {
                    tables
                        .iter()
                        .any(|table| table.layout.narrow().any(|span| span.column == column))
                })
                .count(),
        )
    };
    assert!(narrow(20_000)? > 0);
    assert_eq!(narrow(1_000_000_000)?, 0);
    Ok(())
}
