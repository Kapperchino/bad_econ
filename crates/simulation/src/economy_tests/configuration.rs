use bad_econ_domain::ActorKind;
use bad_econ_domain::Good;
use bad_econ_domain::Scenario;
use bad_econ_domain::enterprise::CommercialNetworks;
use bad_econ_economy::configuration::*;
use bad_econ_economy::recovery::CopyDirection;

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use anyhow::{Context, Result};
    use bad_econ_domain::{Actor, Experiment, Position};
    use bad_econ_domain::{Identity, Row};

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn empty_ring_tracking_preserves_new_bookings_and_dense_audits_on_gpu() -> Result<()> {
        use crate::Simulation;
        use bad_econ_domain::{FirmSeed, HouseholdSeed, PerGood, Population, Technique};
        use bad_econ_economy::accounting::audit::RingValidation;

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
        assert_eq!(simulation.world.economy.config.state_stride % 32, 0);
        assert_eq!(simulation.snapshot.transit, PerGood::default());
        simulation
            .world
            .economy
            .config
            .enable_ring_occupancy(&device);
        simulation.advance()?;
        let tracked = simulation
            .observer()
            .observe_rings(RingValidation::Occupied)?;
        let tracked_mask = device.read(
            simulation
                .world
                .recovery
                .snapshot_copy
                .ring_mask()
                .expect("ring mask"),
        )?;
        assert!(tracked.transit[Good::Flour] > 0);
        assert_eq!(tracked.transit[Good::Bread], 0);
        assert_eq!(simulation.observe()?, tracked);
        assert_eq!(
            device.read(
                simulation
                    .world
                    .recovery
                    .snapshot_copy
                    .ring_mask()
                    .expect("ring mask")
            )?,
            tracked_mask
        );
        Ok(())
    }

    #[test]
    fn grown_portfolios_keep_firm_rows_when_population_rows_change_on_gpu() -> Result<()> {
        use bad_econ_domain::commerce::PORTFOLIO_WORDS;
        let device = bad_econ_compute::testing::device(64)?;
        let mut config = Scenario::baseline(4, 42, Experiment::Baseline)?
            .config()
            .clone();
        config.commercial_networks = CommercialNetworks::Relationships;
        let before = Scenario::new(config.clone())?;
        config.households += 2;
        let after = Scenario::new(config)?;
        let mut state = before.initial()?;
        let firm_words = (state.actors.len() - before.population_rows()) * PORTFOLIO_WORDS;
        state.commercial_history = (1..=firm_words).map(|word| word as u32).collect();
        let cached = Configuration::new(&device, &before, &state, &bad_econ_routing::Transports);
        let grown = after.initial()?;
        assert_eq!(
            grown.actors.len() - after.population_rows(),
            state.actors.len() - before.population_rows()
        );
        let updated = cached.updated(&device, &after, &state.actors, &grown);
        assert_eq!(
            updated.commercial_history(&device, CopyDirection::Save)?,
            state.commercial_history
        );
        Ok(())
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
        let mut cached =
            Configuration::new(&device, &scenario, &state, &bad_econ_routing::Transports);
        for change in [
            RentalChange::Migration,
            RentalChange::Ownership,
            RentalChange::Entry,
            RentalChange::Housing,
            RentalChange::BuildingMigration,
            RentalChange::Capacity,
        ] {
            let previous = state.actors.clone();
            let previous_accounts = cached.rental_tables.tenants.clone();
            let previous_businesses = cached.rental_businesses;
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
                    let plan = cached.plan_rentals(&scenario, &state.actors, [changed]);
                    cached.update_rentals(&device, plan);
                }
                false => cached = cached.updated(&device, &scenario, &previous, &state),
            }
            let rebuilt =
                Configuration::new(&device, &scenario, &state, &bad_econ_routing::Transports);
            if (previous.len(), previous_accounts.rows, previous_businesses)
                == (
                    state.actors.len(),
                    rebuilt.rental_tables.tenants.rows,
                    rebuilt.rental_businesses,
                )
            {
                assert!(bad_econ_compute::gpu::tensor::same_buffer(
                    &previous_accounts.buffer,
                    &cached.rental_tables.tenants.buffer,
                ));
            }
            assert_eq!(cached.rental_businesses, rebuilt.rental_businesses);
            let cached = [
                &cached.rental_tables.landlords,
                &cached.rental_tables.tenants,
            ];
            let rebuilt = [
                &rebuilt.rental_tables.landlords,
                &rebuilt.rental_tables.tenants,
            ];
            cached
                .iter()
                .zip(rebuilt)
                .try_for_each(|(cached, rebuilt)| {
                    assert_eq!(cached.download(&device)?, rebuilt.download(&device)?);
                    anyhow::Ok(())
                })?;
        }
        Ok(())
    }
}
