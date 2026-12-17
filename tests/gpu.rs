use anyhow::{Context, Result};
use bad_econ_compute::system::{PROBE, WORD};
use bad_econ_compute::testing as support;
use bad_econ_compute::{
    MemoryBudget, system,
    system::{Config, Partitioning, Tiling, dispatch},
};
use bad_econ_domain::*;
use bad_econ_simulation::{MemoryEstimate, Simulation};
use cubecl::prelude::*;
use cubecl::tile::TileTensor;

#[derive(CubeType, CubeLaunch)]
struct ProbeInput {
    buffer: TileTensor<'static>,
    positions: TileTensor<'static>,
    count: u32,
    seed: u32,
}

#[cube]
fn coordinate(first: u32) -> Sequence<u32> {
    let mut coordinates = Sequence::<u32>::new();
    coordinates.push(first);
    coordinates
}

#[system(raw)]
fn buffer_probes(input: Config<ProbeInput>, space: &Partitioning) {
    let mut input = input.value;
    let positions = input.positions.tile(space);
    let mut buffer = input.buffer.tile_mut(space);
    for group in space {
        for unit in &group {
            let item = unit.origin(PROBE) as u32;
            if item < input.count {
                let position = positions
                    .values()
                    .read::<u32>(comptime!(vec![PROBE]), &coordinate(item));
                let mut view = buffer.view_mut::<u32, Const<1>>();
                view.write(
                    coordinate(position),
                    Vector::<u32, Const<1>>::cast_from(position ^ input.seed),
                );
            }
        }
    }
}

#[test]
#[ignore = "allocates the reported 3.46 GB buffer; requires sufficient GPU memory"]
fn gpu_buffer_larger_than_two_gib_preserves_distant_writes() -> Result<()> {
    let device = support::device(64)?;
    let words = 3_458_240_000 / size_of::<u32>();
    let boundary = (1usize << 31) / size_of::<u32>();
    let positions =
        [0, boundary - 1, boundary, boundary + 1, words - 1].map(|position| position as u32);
    eprintln!("{}: {} bytes", device.name, words * size_of::<u32>());
    assert!(device.memory_budget.bytes() >= (words * size_of::<u32>()) as u64);
    let buffer = device.empty(words);
    let probes = device.tensor(&positions);
    for seed in [0x923a5ce1, 0x6dc5a31e] {
        dispatch::<_, ProbeInput>(
            &device,
            buffer_probes,
            Tiling::over(PROBE, positions.len(), device.workgroup()).axis(WORD, words),
            |binder| ProbeInputLaunch {
                buffer: binder.bind(&buffer, &[WORD], &[words]),
                positions: binder.bind(&probes, &[PROBE], &[positions.len()]),
                count: positions.len() as u32,
                seed,
            },
        );
        for position in positions {
            assert_eq!(
                device.read_range(&buffer, position as usize, 1)?,
                vec![position ^ seed],
                "word {position}"
            );
        }
    }
    Ok(())
}

#[test]
fn gpu_memory_budget_rejects_scenarios_before_allocation() -> Result<()> {
    let scenario = Scenario::baseline(1_000_000, 42, Experiment::Transport)?;
    assert!(MemoryEstimate::of(&scenario).bytes() > 4 * 1024 * 1024 * 1024);
    let mut device = support::device(64)?;
    #[cfg(target_os = "macos")]
    assert_eq!(
        device.capabilities.backend,
        bad_econ_compute::capabilities::Backend::Metal
    );
    eprintln!("{} memory budget: {:?}", device.name, device.memory_budget);
    assert!(matches!(
        device.memory_budget,
        MemoryBudget::Reported { .. } | MemoryBudget::Dedicated { .. }
    ));
    assert!(device.memory_budget.bytes() > 0);
    device.memory_budget = MemoryBudget::Reported {
        available_bytes: (MemoryEstimate::of(&scenario).bytes() - 1) * 2,
    };
    let client = device.client.clone();
    let reserved = client
        .memory_report(cubecl::MemoryScope::Device)
        .usage()
        .reserved_bytes;
    let error = Simulation::new(scenario, device)
        .err()
        .context("scenario should exceed the selected device budget")?;
    assert!(
        error
            .to_string()
            .contains("exceeding the device memory budget")
    );
    assert_eq!(
        client
            .memory_report(cubecl::MemoryScope::Device)
            .usage()
            .reserved_bytes,
        reserved
    );
    Ok(())
}

#[test]
fn gpu_memory_budget_reclaims_released_buffers_and_survives_restore() -> Result<()> {
    use bad_econ_simulation::runtime::{RuntimeState, SimulationCommand};
    let scenario = Scenario::baseline(48, 42, Experiment::Baseline)?;
    let mut constrained = Simulation::new(scenario, support::device(64)?)?;
    constrained.advance()?;
    let mut reference =
        Simulation::from_checkpoint(constrained.checkpoint()?, support::device(64)?)?;
    let before = constrained.memory_usage().reserved_bytes;
    let budget = MemoryEstimate::of(constrained.scenario())
        .bytes()
        .max(before + 32 * 1024 * 1024);
    let spare = constrained
        .device()
        .empty((budget as usize + 32 * 1024 * 1024) / size_of::<u32>());
    constrained.device().sync()?;
    let inflated = constrained.memory_usage().reserved_bytes;
    drop(spare);
    assert!(inflated > budget);
    constrained.set_memory_budget(MemoryBudget::Reported {
        available_bytes: budget * 2,
    });
    for _ in 0..2 {
        constrained.advance()?;
        reference.advance()?;
        assert!(constrained.memory_usage().reserved_bytes <= budget);
        assert_eq!(constrained.download()?, reference.download()?);
    }
    drop(reference);
    let checkpoint = constrained.checkpoint()?;
    constrained.command(SimulationCommand::Restore(checkpoint.into()))?;
    assert_eq!(constrained.device().memory_budget.bytes(), budget);
    constrained.set_memory_budget(MemoryBudget::Reported { available_bytes: 2 });
    assert!(constrained.advance().is_err());
    assert!(matches!(constrained.status, RuntimeState::Fault { .. }));
    Ok(())
}

#[test]
fn growing_gpu_readbacks_preserve_ranges_and_bound_cached_staging() -> Result<()> {
    let device = support::device(64)?;
    let before = device
        .client
        .memory_report(cubecl::MemoryScope::Device)
        .usage();
    for generation in 0..8usize {
        let count = 4 * 1024 * 1024 + generation * 101 + 17;
        let expected = (0..count)
            .map(|index| index as u32 ^ 0x923a5ce1)
            .collect::<Vec<_>>();
        let buffer = device.tensor(&expected);
        assert_eq!(device.read(&buffer)?, expected);
        for (start, length) in [(13, count - 37), (count - 1027, 1027), (count, 0)] {
            assert_eq!(
                device.read_range(&buffer, start, length)?,
                expected[start..start + length]
            );
        }
    }
    device.sync()?;
    device.client.memory_cleanup()?;
    let after = device
        .client
        .memory_report(cubecl::MemoryScope::Device)
        .usage();
    assert!(
        after.reserved_bytes <= before.reserved_bytes + 96 * 1024 * 1024,
        "{after:?}"
    );
    Ok(())
}

#[test]
fn scarce_work_is_accessible_beyond_the_first_identity_block() -> Result<()> {
    let mut config = Scenario::baseline(1000, 42, Experiment::Concentrated)?
        .config()
        .clone();
    config.firms = 3;
    config.land_access = Some(enterprise::LandAccess {
        total_plots: 1000,
        allocations: (1..=1000)
            .map(|household| enterprise::LandGrant {
                household: Identity(household),
                plots: 1,
            })
            .collect(),
    });
    config.distribution_rate = PerMille::ZERO;
    config.forecast_weight = PerMille::ZERO;
    config.demography.annual_births_per_million_fertile_women = 0;
    config.demography.mortality.background_annual_ppm = [0; 5];
    config.demography.mortality.occupational_annual_ppm = [0; Good::COUNT];
    config.demography.mortality.famine_daily_ppm_at_thirty_days = 0;
    config.resources = ResourceMap::Explicit {
        regions: vec![ResourceRegion::new(
            Good::Grain,
            Position { x: 0, y: 0 },
            Position { x: 1000, y: 1000 },
            1000,
        )?],
    };
    config.population = Some(Population {
        households: (1..=1000)
            .map(|identity| HouseholdSeed {
                identity: Identity(identity),
                position: Position { x: 500, y: 500 },
                cash: 0,
                inventories: PerGood::default(),
                fatigue: 0,
            })
            .collect(),
        firms: (1001..=1003)
            .map(|identity| FirmSeed {
                identity: Identity(identity),
                position: Position { x: 500, y: 500 },
                owner: Identity(1),
                good: Good::Grain,
                cash: if identity == 1001 { 1_000_000 } else { 0 },
                inventories: PerGood::default(),
                capacity: 25,
                technique: Technique {
                    labor_minutes: 60,
                    input_ticks: bad_econ_domain::InputTicks::each(0),
                    output_ticks: 1,
                    crew: bad_econ_domain::Technique::SINGLE,
                },
                wage: 1,
                price: 1,
            })
            .collect(),
    });
    let scenario = Scenario::new(config)?;
    let mut state = scenario.initial()?;
    state.day = 59;
    state.set(Field::Demand, 1000, 1000);
    let checkpoint = Checkpoint::new(&scenario, &state)?;
    let mut simulation = Simulation::from_checkpoint(checkpoint.clone(), support::device(64)?)?;
    let mut replay = Simulation::from_checkpoint(checkpoint, support::device(64)?)?;
    let mut worked = vec![0; 1000];
    for _ in 0..12 {
        simulation.advance()?;
        replay.advance()?;
        let state = simulation.download()?;
        assert_eq!(state, replay.download()?);
        assert_eq!(simulation.snapshot.employed, 25);
        for (index, days) in worked.iter_mut().enumerate() {
            *days += state.get(Field::Employed, index);
        }
    }
    assert!(worked.iter().filter(|&&days| days > 0).count() > 200);
    assert!(worked[750..].iter().any(|&days| days > 0));
    assert_eq!(worked.iter().sum::<u64>(), 12 * 25);
    simulation.checkpoint()?.restore()?;
    Ok(())
}

#[test]
#[ignore = "runs the full billion-person industrial economy on the GPU"]
fn billion_people_advance_as_cohorts() -> Result<()> {
    let people = 1_000_000_000;
    let size = std::num::NonZeroU32::new(10_000).unwrap();
    let scenario = Scenario::for_people(
        people,
        CohortSizes {
            workers: size,
            farmers: size,
        },
        Economy::Industrial,
        42,
        Experiment::Baseline,
    )?;
    assert!(scenario.population_rows() < 200_000);
    let mut sim = Simulation::new(scenario, support::device(64)?)?;
    assert_eq!(sim.snapshot.population.living, u64::from(people));
    sim.advance()?;
    let population = &sim.snapshot.population;
    assert_eq!(
        population.living + population.deaths.total(),
        u64::from(people) + population.births
    );
    assert!(population.work_minutes > u64::from(u32::MAX));
    let state = sim.download()?;
    assert!(state.people.is_empty());
    assert_eq!(
        sim.snapshot,
        ObservationSnapshot::from_state(sim.scenario(), &state)?
    );
    Ok(())
}
