use anyhow::Result;
use bad_econ_economy::accounting::audit::*;
use bad_econ_economy::prelude::*;

pub(crate) mod tests {
    use super::*;
    use crate::{
        Simulation,
        registry::{
            self,
            request::{RequestKind, RequestWord},
        },
    };
    use bad_econ_compute::capabilities::PlaneWidth;
    use bad_econ_compute::{
        gpu::{control::ControlWords, tensor},
        storage::layout::encode,
        testing::device,
    };
    use bad_econ_domain::{Experiment, Scenario};

    #[test]
    fn plane_ring_masks_match_individual_marks_with_partial_actor_groups_on_gpu() -> Result<()> {
        let scenario = Scenario::baseline(4097, 42, Experiment::Baseline)?;
        for workgroup in [32, 256] {
            let simulation = Simulation::new(scenario.clone(), device(workgroup)?)?;
            let mut state = scenario.initial()?;
            let count = state.actors.len();
            let good = Good::COUNT - 1;
            let field = BASE_FIELDS + good * scenario.ring() + scenario.ring() - 1;
            for actor in [0, 31, 32, count - 1] {
                let amount = actor as u64 + 1;
                let transit_field = match actor % 2 {
                    0 => field,
                    _ => field + Good::COUNT * scenario.ring(),
                };
                state.values[transit_field * count + actor] = amount;
                state.values[(TRANSIT_FIELDS + good) * count + actor] = amount;
                state.set(Field::Transit, actor, amount);
            }
            simulation.world.device.write(
                &simulation.world.economy.state,
                bytemuck::cast_slice(&encode(&bad_econ_compute::gpu::tensor::state_values(
                    &state.values,
                    count,
                    simulation.world.economy.config.state_stride as usize,
                ))),
            );
            let mask = simulation
                .world
                .recovery
                .snapshot_copy
                .ring_mask()
                .expect("ring mask");
            let tracking = match (
                parallel::ScanMode::new(&simulation.world.device),
                simulation.world.device.capabilities.plane_width(),
            ) {
                (parallel::ScanMode::Plane, PlaneWidth::Fixed(32)) => RingTracking::ObservedPlane,
                _ => RingTracking::Observed,
            };
            bad_econ_compute::gpu::snapshot::reset_ring_mask(
                &simulation.world.device,
                mask,
                bad_econ_compute::gpu::snapshot::RingMaskState::Empty,
            );
            let histograms = simulation
                .world
                .device
                .empty(count.div_ceil(workgroup as usize) * HISTOGRAM_BINS as usize);
            ActorValidation::launch_tiled(
                &simulation.world.device,
                dispatch(
                    workgroup,
                    count.div_ceil(workgroup as usize),
                    Good::COUNT + 1,
                ),
                |_| ValidationInputLaunch {
                    state: simulation.world.economy.state.buffer_arg(),
                    actors: simulation.world.economy.actors.buffer_arg(),
                    config: simulation.world.economy.config.launch(),
                    tables: simulation.world.economy.config.tables(),
                    control: simulation.world.economy.control.buffer_arg(),
                    ring_mask: mask.buffer_arg(),
                    histograms: histograms.buffer_arg(),
                    ring_tracking: tracking,
                    ring_seeding: RingSeeding::Seeded,
                },
            );
            let coalesced = simulation.world.device.read(mask)?;
            bad_econ_compute::gpu::snapshot::reset_ring_mask(
                &simulation.world.device,
                mask,
                bad_econ_compute::gpu::snapshot::RingMaskState::Empty,
            );
            let indices = simulation
                .world
                .device
                .tensor(&(0..count as u32).collect::<Vec<_>>());
            SelectedValidation::launch_tiled(
                &simulation.world.device,
                dispatch(workgroup, count.div_ceil(workgroup as usize), Good::COUNT),
                |_| SelectedValidationInputLaunch {
                    state: simulation.world.economy.state.buffer_arg(),
                    indices: indices.buffer_arg(),
                    config: simulation.world.economy.config.launch(),
                    tables: simulation.world.economy.config.tables(),
                    control: simulation.world.economy.control.buffer_arg(),
                    ring_mask: mask.buffer_arg(),
                    ring_tracking: RingTracking::Observed,
                    ring_seeding: RingSeeding::Seeded,
                },
            );
            assert_eq!(coalesced, simulation.world.device.read(mask)?);
            for actor in [0, 31] {
                let field = field + actor % 2 * Good::COUNT * scenario.ring();
                let word = (field * simulation.world.economy.config.state_stride as usize + actor)
                    * TICK_WORDS;
                assert_eq!(
                    coalesced[word / bad_econ_compute::gpu::snapshot::SNAPSHOT_BLOCK_WORDS],
                    1
                );
            }
            assert_eq!(
                ControlWords::record(&simulation.world.device, &simulation.world.economy.control)?
                    .fault_flags()?,
                FaultFlags::empty()
            );
        }
        Ok(())
    }

    #[derive(Clone, Copy)]
    enum TransitCase {
        Unchanged,
        Mismatch,
        RingOverflow,
        TotalOverflow,
    }

    #[test]
    fn sparse_ring_validation_matches_full_snapshots_and_faults_on_gpu() -> Result<()> {
        let scenario = Scenario::baseline(97, 42, Experiment::Transport)?;
        let workgroup = 64;
        let mut simulation = Simulation::new(scenario.clone(), device(workgroup)?)?;
        let count = scenario.actors();
        let indices = simulation
            .world
            .device
            .tensor(&(count as u32 - 65..count as u32).collect::<Vec<_>>());
        let entries = simulation.world.device.tensor(&[0]);
        for case in [
            TransitCase::Unchanged,
            TransitCase::Mismatch,
            TransitCase::RingOverflow,
            TransitCase::TotalOverflow,
        ] {
            let mut state = scenario.initial()?;
            let ring = BASE_FIELDS + scenario.ring() * (Good::COUNT - 1);
            let expected = match case {
                TransitCase::Unchanged => FaultFlags::empty(),
                TransitCase::Mismatch => {
                    state.values[ring * count + count - 1] = 7;
                    FaultFlags::TRANSIT_MISMATCH
                }
                TransitCase::RingOverflow => {
                    state.values[ring * count + count - 1] = u64::MAX;
                    state.values[(ring + 1) * count + count - 1] = 1;
                    state.values[(TRANSIT_FIELDS + Good::COUNT - 1) * count + count - 1] = 7;
                    state.set(Field::Transit, count - 1, 7);
                    FaultFlags::ARITHMETIC_OVERFLOW | FaultFlags::TRANSIT_MISMATCH
                }
                TransitCase::TotalOverflow => {
                    state.values[BASE_FIELDS * count] = u64::MAX;
                    state.values[(BASE_FIELDS + scenario.ring()) * count] = 1;
                    state.values[TRANSIT_FIELDS * count] = u64::MAX;
                    state.values[(TRANSIT_FIELDS + 1) * count] = 1;
                    state.set(Field::Transit, 0, 0);
                    FaultFlags::ARITHMETIC_OVERFLOW
                }
            };
            simulation.world.device.write(
                &simulation.world.economy.state,
                bytemuck::cast_slice(&encode(&state.values)),
            );
            let sparse = simulation
                .observer()
                .observe_rings(RingValidation::Selected(&indices));
            let summary = simulation.world.device.read_range(
                &simulation.subsystems.economy.observation.summary,
                0,
                SummaryLayout::WORDS,
            )?;
            let control = simulation
                .world
                .device
                .read(&simulation.world.economy.control)?;
            let full = simulation.observe();
            assert_eq!(sparse.is_ok(), full.is_ok());
            assert_eq!(
                summary,
                simulation.world.device.read_range(
                    &simulation.subsystems.economy.observation.summary,
                    0,
                    SummaryLayout::WORDS,
                )?
            );
            assert_eq!(
                control,
                simulation
                    .world
                    .device
                    .read(&simulation.world.economy.control)?
            );
            assert_eq!(FaultFlags::read(&control)?, expected);
            let combined = simulation
                .observer()
                .observe_rings(RingValidation::Changed {
                    entries: &entries,
                    settlements: &indices,
                });
            assert_eq!(combined.is_ok(), full.is_ok());
            assert_eq!(
                control,
                simulation
                    .world
                    .device
                    .read(&simulation.world.economy.control)?
            );
            assert_eq!(
                summary,
                simulation.world.device.read_range(
                    &simulation.subsystems.economy.observation.summary,
                    0,
                    SummaryLayout::WORDS
                )?,
            );
            if let (Ok(sparse), Ok(full), Ok(combined)) = (sparse, full, combined) {
                assert_eq!(sparse, full);
                assert_eq!(combined, full);
                assert_eq!(
                    simulation
                        .observer()
                        .observe_rings(RingValidation::Unchanged)?,
                    full
                );
            }
        }
        Ok(())
    }

    #[derive(Clone, Copy)]
    enum RegistryCase {
        Capacity,
        Estate,
        Migration,
    }

    #[test]
    fn registry_snapshots_match_full_audits_for_births_estates_and_migration_on_gpu() -> Result<()>
    {
        let scenario = Scenario::baseline(129, 42, Experiment::Baseline)?;
        let count = scenario.actors();
        let firm = scenario.config().households as usize;
        for case in [
            RegistryCase::Capacity,
            RegistryCase::Estate,
            RegistryCase::Migration,
        ] {
            let mut initial = scenario.initial()?;
            let mut requests = vec![RequestWord::NONE; count];
            let mut births = vec![0; count];
            match case {
                RegistryCase::Capacity => {
                    initial.set(Field::PendingCapacity, firm, 2);
                    requests[firm] = RequestWord::new(RequestKind::Expand, 2);
                    births[0] = 1;
                }
                RegistryCase::Estate => {
                    initial.set(Field::EstateSettled, 0, 1);
                    requests[0] = RequestWord::bare(RequestKind::Estate);
                }
                RegistryCase::Migration => {
                    requests[0] = RequestWord::targeting(RequestKind::Move, firm);
                }
            }
            let records = registry::records::from_dense(&requests, &births)?;
            let mut simulation = Simulation::new(scenario.clone(), device(64)?)?;
            simulation.world.device.write(
                &simulation.world.economy.state,
                bytemuck::cast_slice(&encode(&initial.values)),
            );
            simulation.world.device.write(
                &simulation.enterprise_requests,
                bytemuck::cast_slice(&requests),
            );
            simulation
                .world
                .device
                .write(simulation.subsystems.demography.birth_buffer(), &births);
            simulation.snapshot = simulation.observe()?;
            let before = simulation.snapshot.economy.household_cash;
            let plan = registry::RegistryPlan::new(
                &scenario,
                &simulation.world.metadata,
                &simulation.migrations,
                &records,
                0,
            )?
            .expect("supported registry changes");
            simulation.transitions().commit_registry(plan, &records)?;
            match case {
                RegistryCase::Capacity | RegistryCase::Estate => {
                    assert_eq!(simulation.snapshot.economy.household_cash, before);
                }
                RegistryCase::Migration => {
                    assert_eq!(simulation.snapshot.economy.household_cash, before - 100);
                }
            }
            assert_eq!(simulation.observe()?, simulation.snapshot);
        }
        Ok(())
    }

    #[test]
    fn reused_capacity_snapshot_preserves_existing_gpu_faults_on_gpu() -> Result<()> {
        let scenario = Scenario::baseline(97, 42, Experiment::Baseline)?;
        let mut simulation = Simulation::new(scenario.clone(), device(64)?)?;
        let mut requests = vec![RequestWord::NONE; scenario.actors()];
        let firm = scenario.config().households as usize;
        requests[firm] = RequestWord::new(RequestKind::Expand, 1);
        simulation.world.device.write(
            &simulation.enterprise_requests,
            bytemuck::cast_slice(&requests),
        );
        let records = registry::records::from_dense(&requests, &vec![0; requests.len()])?;
        let plan = registry::RegistryPlan::new(
            &scenario,
            &simulation.world.metadata,
            &simulation.migrations,
            &records,
            0,
        )?
        .expect("capacity registry plan");
        let mut control = simulation
            .world
            .device
            .read(&simulation.world.economy.control)?;
        control[bad_econ_compute::storage::flags::FAULT_WORD] =
            FaultFlags::ARITHMETIC_OVERFLOW.bits();
        simulation
            .world
            .device
            .write(&simulation.world.economy.control, &control);
        let actors = simulation.world.metadata.actors.clone();
        let error = simulation
            .transitions()
            .commit_registry(plan, &records)
            .expect_err("the existing GPU fault must propagate");
        assert!(error.to_string().contains("ARITHMETIC_OVERFLOW"));
        assert_eq!(simulation.world.metadata.actors, actors);
        Ok(())
    }

    #[test]
    fn partitioned_audits_flag_firm_overflow_across_tiles_on_gpu() -> Result<()> {
        #[derive(Clone, Copy)]
        enum Population {
            Households,
            SparseFirms,
            MultipleFirmTiles,
        }
        #[derive(Clone, Copy)]
        enum Amounts {
            Wide,
            Overflow,
        }
        let workgroup = 64;
        for population in [
            Population::Households,
            Population::SparseFirms,
            Population::MultipleFirmTiles,
        ] {
            let mut config = Scenario::baseline(4097, 42, Experiment::Baseline)?
                .config()
                .clone();
            config.firms = match population {
                Population::Households => 3,
                Population::SparseFirms => 7,
                Population::MultipleFirmTiles => 4097,
            };
            let scenario = Scenario::new(config)?;
            let mut simulation = Simulation::new(scenario.clone(), device(workgroup)?)?;
            let mut initial = scenario.initial()?;
            for index in 0..initial.actors.len() {
                let mut actor = initial.actors.at(index);
                if let Population::Households = population {
                    actor.kind = bad_econ_domain::ActorKind::Household;
                    initial.actors.set(index, actor.clone());
                }
                let wage = match actor.kind {
                    bad_econ_domain::ActorKind::Household => u64::MAX,
                    bad_econ_domain::ActorKind::Firm(_) => (1u64 << 40) + index as u64,
                };
                initial.set(Field::Wage, index, wage);
                initial.set(Field::Price, index, (1u64 << 41) + index as u64);
                initial.set(
                    Field::EnterpriseStatus,
                    index,
                    match index % 2 {
                        0 => bad_econ_domain::enterprise::EnterpriseState::Operating as u64,
                        _ => bad_econ_domain::enterprise::EnterpriseState::Closed as u64,
                    },
                );
                initial.set(Field::EnterpriseModel, index, (index % 2) as u64);
                initial.set(Field::HousingStatus, index, (index % 2) as u64);
                initial.set(Field::LivingMembers, index, (index % 3) as u64);
            }
            simulation.world.economy.actors = simulation
                .world
                .device
                .tensor(&ActorMetadataRows::from_actors(&scenario, &initial.actors).words());
            simulation.world.economy.spatial = simulation
                .world
                .device
                .tensor(&SpatialIndex::new(&scenario, &initial).words);
            simulation.subsystems.economy.observation.audit =
                bad_econ_economy::accounting::audit::AuditBuffers::new(
                    &simulation.world.device,
                    &initial.actors,
                );
            simulation.world.metadata.actors = initial.actors.clone();
            for amounts in [Amounts::Wide, Amounts::Overflow] {
                if let Amounts::Overflow = amounts {
                    for index in 0..initial.actors.len() {
                        initial.set(Field::Wage, index, u64::from(u32::MAX));
                        initial.set(
                            Field::EnterpriseStatus,
                            index,
                            bad_econ_domain::enterprise::EnterpriseState::Operating as u64,
                        );
                    }
                }
                simulation.world.device.write(
                    &simulation.world.economy.state,
                    bytemuck::cast_slice(&encode(&tensor::state_values(
                        &initial.values,
                        initial.actors.len(),
                        simulation.world.economy.config.state_stride as usize,
                    ))),
                );
                let poison = match amounts {
                    Amounts::Wide => u32::MAX,
                    Amounts::Overflow => 0,
                };
                simulation.world.device.write(
                    &simulation.subsystems.economy.market.work.events,
                    &vec![
                        poison;
                        simulation
                            .subsystems
                            .economy
                            .market
                            .work
                            .events
                            .meta
                            .num_elements()
                    ],
                );
                let observed = simulation.observe();
                let control = simulation
                    .world
                    .device
                    .read(&simulation.world.economy.control)?;
                let faults = match (amounts, population) {
                    (
                        Amounts::Overflow,
                        Population::SparseFirms | Population::MultipleFirmTiles,
                    ) => FaultFlags::ARITHMETIC_OVERFLOW,
                    _ => FaultFlags::empty(),
                };
                assert_eq!(FaultFlags::read(&control)?, faults);
                assert!(faults.is_empty() || observed.is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn parallel_transit_audits_flag_mismatch_and_overflow_on_gpu() -> Result<()> {
        let scenario = Scenario::baseline(97, 42, Experiment::Transport)?;
        let workgroup = 64;
        let mut simulation = Simulation::new(scenario.clone(), device(workgroup)?)?;
        let mut state = scenario.initial()?;
        let count = state.actors.len();
        state.values[(BASE_FIELDS + scenario.ring() * (Good::COUNT - 1)) * count + count - 1] =
            u64::MAX;
        state.values[(BASE_FIELDS + scenario.ring() * (Good::COUNT - 1) + 1) * count + count - 1] =
            1;
        state.values[(TRANSIT_FIELDS + Good::COUNT - 1) * count + count - 1] = 7;
        simulation.world.device.write(
            &simulation.world.economy.state,
            bytemuck::cast_slice(&encode(&state.values)),
        );
        assert!(simulation.observe().is_err());
        let actual = FaultFlags::read(
            &simulation
                .world
                .device
                .read(&simulation.world.economy.control)?,
        )?;
        assert_eq!(
            actual,
            FaultFlags::ARITHMETIC_OVERFLOW | FaultFlags::TRANSIT_MISMATCH
        );
        Ok(())
    }
}
