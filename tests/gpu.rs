use super::fixtures::*;
use anyhow::{Context, Result};
use bad_econ_compute::MemoryBudget;
use bad_econ_compute::testing as support;
use bad_econ_domain::*;
use bad_econ_simulation::{MemoryEstimate, Simulation};
use std::num::NonZeroU32;

#[test]
fn gpu_memory_budget_rejects_scenarios_before_allocation() -> Result<()> {
    let scenario = Scenario::baseline(1_000_000, 42, Experiment::Transport)?;
    assert!(MemoryEstimate::of(&scenario).bytes() > 1024 * 1024 * 1024);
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
    let mut constrained = simulate(&scenario)?;
    constrained.advance()?;
    let mut reference = replica(&mut constrained)?;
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
fn markets_that_count_their_customers_first_end_every_day_alike_on_gpu() -> Result<()> {
    let one = NonZeroU32::MIN;
    let sizes = CohortSizes {
        workers: one,
        farmers: one,
    };
    let scenario =
        Scenario::for_people(2_000, sizes, Economy::Industrial, 42, Experiment::Baseline)?;
    let roomy = support::device(64)?;
    let mut counting = roomy.clone();
    counting.flagged_rows = 0;
    let [mut roomy, mut counting] = [
        Simulation::new(scenario.clone(), roomy)?,
        Simulation::new(scenario, counting)?,
    ];
    for _ in 0..3 {
        for _ in 0..8 {
            roomy.advance()?;
            counting.advance()?;
        }
        assert!(roomy.download()? == counting.download()?);
    }
    Ok(())
}

#[test]
fn storing_rare_columns_apart_ends_every_day_alike_on_gpu() -> Result<()> {
    let one = NonZeroU32::MIN;
    let sizes = CohortSizes {
        workers: one,
        farmers: one,
    };
    let scenario =
        Scenario::for_people(2_000, sizes, Economy::Industrial, 42, Experiment::Baseline)?;
    let mut plain = support::device(64)?;
    plain.lodged_rows = usize::MAX;
    let mut lodging = plain.clone();
    lodging.lodged_rows = 0;
    let [mut plain, mut lodging] = [
        Simulation::new(scenario.clone(), plain)?,
        Simulation::new(scenario, lodging)?,
    ];
    for _ in 0..4 {
        for _ in 0..8 {
            plain.advance()?;
            lodging.advance()?;
        }
        assert!(plain.download()? == lodging.download()?);
    }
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
    let mut config = ScenarioFixture::baseline(1000, 42, Experiment::Concentrated)?
        .stable_population()
        .without_famine()
        .retained_profits()
        .fixed_forecasts()
        .config();
    config.firms = 3;
    let technique = Technique::new(60, 0, 1)?;
    config.land_access = farmland(1000, 1..=1000);
    config.resources = deposits_everywhere(&config, [Good::Grain])?;
    config.population = Some(Population {
        households: Households {
            position: Position { x: 500, y: 500 },
            cash: 0,
            inventories: PerGood::default(),
        }
        .seeds(1..=1000),
        firms: (1001..=1003)
            .map(|identity| FirmSeed {
                identity: Identity(identity),
                position: Position { x: 500, y: 500 },
                owner: Identity(1),
                good: Good::Grain,
                cash: if identity == 1001 { 1_000_000 } else { 0 },
                inventories: PerGood::default(),
                capacity: 25,
                technique,
                wage: 1,
                price: 1,
            })
            .collect(),
    });
    let scenario = Scenario::new(config)?;
    let mut state = scenario.initial()?;
    state.day = 59;
    state.set(Field::Demand, 1000, 1000);
    let mut simulation = resume_state(&scenario, &state)?;
    let mut worked = vec![0; 1000];
    for _ in 0..12 {
        let state = next_day(&mut simulation)?;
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
