use bad_econ_domain::ActorKind;
use bad_econ_domain::Good;
use bad_econ_domain::Scenario;
use bad_econ_domain::enterprise::CommercialNetworks;
use bad_econ_economy::configuration::*;

pub(crate) mod tests {
    use super::*;
    use anyhow::{Context, Result};
    use bad_econ_domain::{Actor, Establishments, Experiment, Position};
    use bad_econ_domain::{Identity, Row};

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn empty_ring_tracking_preserves_new_bookings_and_dense_audits_on_gpu() -> Result<()> {
        use crate::{Simulation, reporting::observation::observe_rings};
        use bad_econ_core::{table::TableName, world::Version};
        use bad_econ_domain::{FirmSeed, HouseholdSeed, PerGood, Population, Technique};
        use bad_econ_economy::accounting::audit::RingValidation;
        use bad_econ_world::tables::Actor as ActorTable;

        let device = bad_econ_compute::testing::device(64)?;
        let mut config = Scenario::baseline(29, 42, Experiment::Transport)?
            .config()
            .clone();
        config.population = Some(Population {
            households: (1..=29)
                .map(|identity| HouseholdSeed {
                    identity: Identity(identity),
                    position: Position { x: 0, y: 0 },
                    cash: 100_000,
                    inventories: PerGood::default(),
                    fatigue: 0,
                })
                .collect(),
            firms: [Good::Grain, Good::Flour, Good::Bread]
                .into_iter()
                .map(|good| {
                    let mut inventories = PerGood::default();
                    inventories[good] = 1_000;
                    Ok(FirmSeed {
                        identity: Identity(29 + good as u64),
                        position: Position { x: 100, y: 0 },
                        owner: Identity(1),
                        good,
                        cash: 1_000,
                        inventories,
                        capacity: 1,
                        technique: Technique::new(60, u32::from(good != Good::Grain), 3)?,
                        wage: 1,
                        price: 10,
                    })
                })
                .collect::<Result<_>>()?,
        });
        let scenario = Scenario::new(config)?;
        let mut simulation = Simulation::new(scenario, device.clone())?;
        assert_eq!(simulation.world.table(ActorTable::NAME).stride % 32, 0);
        assert_eq!(simulation.snapshot.transit, PerGood::default());
        simulation.world.track_rings();
        simulation.advance()?;
        let tracked = observe_rings(
            &simulation,
            RingValidation::Occupied {
                changed: Vec::new(),
            },
        )?;
        simulation.world.save()?;
        let world = &simulation.world;
        assert_eq!(
            world.ledger(Version::Audited)?,
            world.ledger(Version::Live)?
        );
        assert!(tracked.transit[Good::Flour] > 0);
        assert_eq!(tracked.transit[Good::Bread], 0);
        assert_eq!(simulation.observe()?, tracked);
        Ok(())
    }

    #[test]
    fn grown_portfolios_keep_firm_rows_on_gpu() -> Result<()> {
        use bad_econ_core::world::{Growth, Version};
        use bad_econ_domain::commerce::PORTFOLIO_WORDS;
        use bad_econ_world::{
            commerce::portfolios,
            tables::{Contact, Portfolio},
            world::{Opening, World},
        };
        let device = bad_econ_compute::testing::device(64)?;
        let mut config = Scenario::baseline(4, 42, Experiment::Baseline)?
            .config()
            .clone();
        config.commercial_networks = CommercialNetworks::Relationships;
        let scenario = Scenario::new(config)?;
        let mut state = scenario.initial()?;
        let firms = state.actors.len() - scenario.population_rows();
        let mut history = (1..=(firms * PORTFOLIO_WORDS) as u32).collect::<Vec<_>>();
        state.commercial_history.clone_from(&history);
        let opening = Opening {
            config: Configured::new(&device, &scenario, &state),
            scenario,
            capacity: state.actors.len(),
            state,
            balances: Vec::new(),
        };
        let mut world = World::new(&device, opening)?;
        world.save()?;
        [3, 70].into_iter().try_for_each(|entries| {
            let rows = portfolios::Rows::of(firms + entries);
            let growth = [
                Growth::to::<Portfolio>(rows.accounts),
                Growth::to::<Contact>(rows.contacts),
            ];
            world.grow(growth);
            let mut grown = history.clone();
            grown.resize((firms + entries) * PORTFOLIO_WORDS, 0);
            assert_eq!(portfolios::history(&world, Version::Live)?, grown);
            assert_eq!(portfolios::history(&world, Version::Audited)?, history);
            world.rewind()?;
            assert_eq!(portfolios::history(&world, Version::Live)?, history);
            world.grow(growth);
            world.save()?;
            history.clone_from(&grown);
            world.rewind()?;
            assert_eq!(portfolios::history(&world, Version::Live)?, grown);
            anyhow::Ok(())
        })
    }

    enum RentalChange {
        Migration,
        Ownership,
        Entry,
        Housing,
        BuildingMigration,
        Capacity,
    }

    #[test]
    fn cached_rental_configuration_matches_rebuilt_assignments_on_gpu() -> Result<()> {
        let scenario = Scenario::industrial(128, 42, Experiment::Baseline)?;
        let device = bad_econ_compute::testing::device(64)?;
        let mut state = scenario.initial()?;
        let mut cached = Configured::new(&device, &scenario, &state).config;
        for change in [
            RentalChange::Migration,
            RentalChange::Ownership,
            RentalChange::Entry,
            RentalChange::Housing,
            RentalChange::BuildingMigration,
            RentalChange::Capacity,
        ] {
            let previous = state.actors.clone();
            let housing = state
                .actors
                .iter()
                .position(|actor| actor.kind == ActorKind::Firm(Good::Housing))
                .unwrap();
            let changed = match change {
                RentalChange::Migration => {
                    let mut actor = state.actors.at(2);
                    actor.position = Position { x: 1, y: 1 };
                    state.actors.set(2, actor);
                    2
                }
                RentalChange::Ownership => {
                    let firm = state
                        .actors
                        .iter()
                        .position(|actor| actor.kind == ActorKind::Firm(Good::Bread))
                        .unwrap();
                    let mut actor = state.actors.at(firm);
                    actor.owner = Row(2);
                    state.actors.set(firm, actor);
                    firm
                }
                RentalChange::Entry | RentalChange::Housing => {
                    let kind = match change {
                        RentalChange::Entry => Good::Bread,
                        _ => Good::Housing,
                    };
                    state.actors.extend([Actor {
                        identity: state.next_identity.actor(),
                        position: Position { x: 2, y: 2 },
                        kind: ActorKind::Firm(kind),
                        owner: Row(3),
                        capacity: 1,
                        establishments: Establishments::ONE,
                    }]);
                    state.next_identity = state
                        .next_identity
                        .advanced(1)
                        .context("rental identity capacity exhausted")?;
                    state.actors.len() - 1
                }
                RentalChange::BuildingMigration => {
                    let mut actor = state.actors.at(housing);
                    actor.position = Position { x: 1, y: 2 };
                    state.actors.set(housing, actor);
                    housing
                }
                RentalChange::Capacity => {
                    let mut actor = state.actors.at(housing);
                    actor.capacity += 1;
                    state.actors.set(housing, actor);
                    housing
                }
            };
            match previous.len() == state.actors.len() {
                true => {
                    if let Some(rentals) = cached.plan_rentals(&scenario, &state.actors, [changed])
                    {
                        cached.let_by(rentals);
                    }
                }
                false => cached = cached.updated(&device, &scenario, &previous, &state).config,
            }
            let rebuilt = Configured::new(&device, &scenario, &state).config;
            assert_eq!(cached.rental_businesses, rebuilt.rental_businesses);
            cached
                .rental_tables(&device)
                .into_iter()
                .zip(rebuilt.rental_tables(&device))
                .try_for_each(|(cached, rebuilt)| {
                    assert_eq!(cached.download(&device)?, rebuilt.download(&device)?);
                    anyhow::Ok(())
                })?;
        }
        Ok(())
    }
}
