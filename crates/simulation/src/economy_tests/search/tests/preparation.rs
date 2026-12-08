use super::market::MarketStart;
use super::*;
use bad_econ_compute::storage::flags::CONTROL_WORDS;
use bad_econ_compute::storage::flags::{FAULT_KINDS, FAULT_WORD, FaultFlags};
use bad_econ_compute::system::Tiling;
use bad_econ_domain::StateColumn;
use bad_econ_economy::{flags, scratch};

#[derive(Debug, PartialEq, Eq)]
struct PreparedRequests {
    actors: Vec<u32>,
    demand: Vec<u32>,
    candidates: Vec<u32>,
    statuses: Vec<u32>,
    faults: u32,
}

#[test]
fn inactive_household_input_preparation_preserves_inventory_faults_on_gpu() -> Result<()> {
    for good in Good::ALL {
        let mut probe = SearchProbe::new(SupplyCase::Capped, 0, Market::Input(Good::Linen))?;
        probe.parameters.good = good as u32;
        probe.state.set(Field::LivingMembers, 0, 0);
        for inventory in [0, u64::MAX] {
            probe.state.set(Field::inventory(good), 0, inventory);
            probe.state.set(StateColumn::Transit(good), 0, 1);
            let outcome = probe.outcome(SearchExecution::Prepare)?;
            assert_eq!(
                outcome.faults == 0,
                inventory == 0,
                "{good:?}, inventory {inventory}"
            );
        }
    }
    Ok(())
}

#[test]
fn consumer_preparation_clears_inactive_requests_and_preserves_captured_retries_on_gpu()
-> Result<()> {
    let scenario = Scenario::industrial(129, 42, Experiment::Baseline)?;
    let device = device(64)?;
    let simulation = Simulation::new(scenario.clone(), device.clone())?;
    let count = scenario.actors();
    for good in Good::ALL
        .into_iter()
        .filter(|good| good.consumption_interval() > 1 || matches!(good, Good::Coal | Good::Wood))
    {
        let mut state = scenario.initial()?;
        let substitute = match good {
            Good::Coal => Good::Wood,
            _ => Good::Coal,
        };
        let firms = state.actors.firm_indices().collect::<Vec<_>>();
        for actor in firms {
            state.set(Field::inventory(substitute), actor, 0);
        }
        let households = (0..count)
            .filter(|&actor| state.actors.kind(actor).is_household())
            .collect::<Vec<_>>();
        for &actor in &households {
            state.set(Field::LivingMembers, actor, 3);
            state.set(Field::HeatingNeed, actor, 9);
            state.set(Field::Bread, actor, 100_000);
            state.set(Field::Cash, actor, 1_000_000);
            state.set(Field::Coal, actor, 0);
            state.set(Field::Wood, actor, 0);
            state.set(Field::Clothes, actor, 1);
            state.set(Field::Furniture, actor, 1);
            state.set(Field::inventory(good), actor, 0);
        }
        if good.consumption_interval() > 1 {
            state.set(Field::Bread, count - 1, u64::MAX);
            state.set(StateColumn::Transit(Good::Bread), count - 1, 1);
        }
        let mut remaining = state.clone();
        for actor in households {
            match actor % 3 {
                0 => remaining.set(Field::inventory(good), actor, 1_000_000),
                1 => remaining.set(Field::Cash, actor, 500_000),
                _ => remaining.set(Field::CartagePayable, actor, 5),
            }
        }
        let mut expected = Vec::new();
        let cached = (good.consumption_interval() > 1).then_some(ConsumerReserves::Capture);
        for reserves in [ConsumerReserves::Ledger].into_iter().chain(cached) {
            let parameters = simulation.markets_ref().context().first_round_parameters(
                Phase::ProvisionPurchase,
                Market::Consumer(good),
                count,
            )?;
            device.write(
                &simulation.world.economy.state,
                bytemuck::cast_slice(&encode(&state.values)),
            );
            device.write(&simulation.world.economy.control, &[0; CONTROL_WORDS + 4]);
            device.write(
                &simulation.subsystems.economy.market.searches.requests,
                &vec![37; 6 * count],
            );
            device.write(
                &simulation.subsystems.economy.market.work.scratch,
                &vec![u32::MAX; scratch::scratch_words(count)],
            );
            let mut observations = Vec::new();
            for stage in [
                SearchStage::Prepare(PreparationRound::Capture),
                SearchStage::Prepare(PreparationRound::Selected),
            ] {
                let workgroup = device.workgroup();
                let dispatch = match stage {
                    SearchStage::Prepare(PreparationRound::Selected) => {
                        orders::prepare_dispatch(
                            &device,
                            &simulation.world.economy.control,
                            &simulation.subsystems.economy.market.searches.dispatches,
                            count,
                        );
                        Tiling::whole(
                            ITEMS,
                            count.div_ceil(workgroup as usize) * workgroup as usize,
                            workgroup,
                        )
                        .indirect(
                            &simulation.subsystems.economy.market.searches.dispatches,
                            orders::PREPARATION_DISPATCH,
                        )
                    }
                    _ => Tiling::whole(ITEMS, count, workgroup),
                };
                let resets = orders::search_counts_offset(count) + orders::search_blocks(count);
                device.write(
                    &simulation.subsystems.economy.market.searches.successes,
                    &vec![37; resets],
                );
                let mut program = stage.program(&simulation.world.economy.config);
                program.options.consumer_reserves = match (stage, reserves) {
                    (
                        SearchStage::Prepare(PreparationRound::Selected),
                        ConsumerReserves::Capture,
                    ) => ConsumerReserves::Cached,
                    _ => reserves,
                };
                MarketSearch::launch_tiled(&device, dispatch, |_| {
                    SearchLaunch::new(&simulation).search_input(
                        simulation.world.economy.config.tables(),
                        parameters,
                        StatusReset::Full,
                        program,
                    )
                });
                SearchLaunch::new(&simulation).search_followups(
                    parameters,
                    StatusReset::Full,
                    program,
                );
                assert_eq!(
                    device.read_range(
                        &simulation.subsystems.economy.market.searches.successes,
                        0,
                        resets
                    )?,
                    vec![0; resets],
                );
                let mut control = device.read(&simulation.world.economy.control)?;
                assert_eq!(control[LATCH_WORD], 0);
                let requests =
                    device.read(&simulation.subsystems.economy.market.searches.requests)?;
                let mut actors = requests[..control[SEARCHES_WORD] as usize].to_vec();
                let mut candidates = requests
                    [5 * count..5 * count + control[flags::PREPARATION_ACTORS_WORD] as usize]
                    .to_vec();
                actors.sort_unstable();
                candidates.sort_unstable();
                for actor in 0..count {
                    match actors.binary_search(&(actor as u32)) {
                        Ok(_) => assert!(requests[count + actor] > 0),
                        Err(_) => {
                            assert_eq!(requests[count + actor], 0);
                            assert_eq!(requests[2 * count + actor], 0);
                        }
                    }
                }
                observations.push(PreparedRequests {
                    actors,
                    demand: requests[count..5 * count].to_vec(),
                    candidates,
                    statuses: device.read_range(
                        &simulation.subsystems.economy.market.work.scratch,
                        4 * count,
                        count,
                    )?,
                    faults: FaultFlags::read(&control)?.bits(),
                });
                control[SEARCHES_WORD] = 0;
                control[FAULT_WORD..FAULT_WORD + FAULT_KINDS].fill(0);
                device.write(&simulation.world.economy.control, &control);
                device.write(
                    &simulation.world.economy.state,
                    bytemuck::cast_slice(&encode(&remaining.values)),
                );
            }
            match reserves {
                ConsumerReserves::Ledger => expected = observations,
                _ => assert_eq!(observations, expected, "{good:?}, reserves {reserves:?}"),
            }
        }
        assert!(!expected[0].actors.is_empty());
        assert!(expected[1].actors.len() < expected[0].actors.len());
        assert_eq!(expected[1].candidates, expected[0].candidates);
        if good.consumption_interval() > 1 {
            assert_eq!(expected[0].faults, FaultFlags::ARITHMETIC_OVERFLOW.bits());
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
enum PreparationEligibility {
    InactiveSeller,
    GrainCashless,
    GrainStocked,
    Building,
    Distributor,
}

#[test]
fn sparse_input_preparation_preserves_stable_eligibility_and_all_round_requests_on_gpu()
-> Result<()> {
    let workgroup = 64;
    for case in [
        PreparationEligibility::InactiveSeller,
        PreparationEligibility::GrainCashless,
        PreparationEligibility::GrainStocked,
        PreparationEligibility::Building,
        PreparationEligibility::Distributor,
    ] {
        let mut dense =
            SearchProbe::with_suppliers(SupplyCase::Capped, 0, Market::Input(Good::Linen), 65)?;
        let mut sparse =
            SearchProbe::with_suppliers(SupplyCase::Capped, 0, Market::Input(Good::Linen), 65)?;
        let good = match case {
            PreparationEligibility::InactiveSeller => Good::Bread,
            PreparationEligibility::GrainCashless | PreparationEligibility::GrainStocked => {
                Good::Grain
            }
            PreparationEligibility::Building => Good::Construction,
            PreparationEligibility::Distributor => Good::Linen,
        };
        for probe in [&mut dense, &mut sparse] {
            probe.simulation.world.device.set_workgroup(workgroup)?;
            probe.parameters.good = good as u32;
            probe.state.set(Field::Cash, 0, 0);
            match case {
                PreparationEligibility::InactiveSeller => {
                    probe.state.set(Field::LivingMembers, 0, 0);
                    probe.state.set(Field::Bread, 0, 100);
                }
                PreparationEligibility::GrainCashless | PreparationEligibility::GrainStocked => {
                    probe.state.set(Field::LandPlots, 0, 1)
                }
                PreparationEligibility::Building => {
                    probe.parameters.market = MarketFlag::from(Market::Input(Good::Construction));
                    probe
                        .state
                        .set_code(0, bad_econ_domain::property::ProjectStatus::Building);
                    probe.state.set(Field::ConstructionRemaining, 0, 7);
                }
                PreparationEligibility::Distributor => {
                    probe.state.set(Field::EnterpriseModel, 0, 1)
                }
            }
            if let PreparationEligibility::GrainStocked = case {
                probe.state.set(Field::Grain, 0, 10_000);
                probe.state.set(Field::Cash, 0, 5_000);
            }
            probe.clear_preparation();
        }
        dense.first_round(
            &sparse,
            format_args!("{case:?}, workgroup {workgroup}, first"),
        )?;
        let count = sparse.state.actors.len();
        let first = match case {
            PreparationEligibility::InactiveSeller => 1,
            _ => 0,
        };
        assert_eq!(
            sparse.candidates()?,
            (first..count as u32).collect::<Vec<_>>()
        );
        for round in 1..4 {
            for probe in [&mut dense, &mut sparse] {
                probe.state.set(Field::Cash, 0, 5_000);
                probe.state.set(Field::inventory(good), 0, 0);
            }
            dense.next_round(
                &sparse,
                format_args!("{case:?}, workgroup {workgroup}, round {round}"),
            )?;
        }
        if !matches!(case, PreparationEligibility::InactiveSeller) {
            for probe in [&mut dense, &mut sparse] {
                probe.state.set(Field::inventory(good), 0, u64::MAX);
                probe.state.set(StateColumn::Transit(good), 0, 1);
            }
            let expected = dense.next_round(
                &sparse,
                format_args!("{case:?}, workgroup {workgroup}, repeated demand overflow"),
            )?;
            assert_ne!(expected.faults, 0);
        }
    }
    Ok(())
}

#[test]
fn grain_capture_skips_stable_household_nonbuyers_and_keeps_firm_retries_on_gpu() -> Result<()> {
    #[derive(Clone, Copy, Debug)]
    enum HouseholdDemand {
        FullStock,
        Cashless,
        Searching,
    }

    for workgroup in [64, 256] {
        for demand in [
            HouseholdDemand::FullStock,
            HouseholdDemand::Cashless,
            HouseholdDemand::Searching,
        ] {
            let mut dense =
                SearchProbe::with_suppliers(SupplyCase::Capped, 0, Market::Input(Good::Grain), 65)?;
            let mut sparse =
                SearchProbe::with_suppliers(SupplyCase::Capped, 0, Market::Input(Good::Grain), 65)?;
            for probe in [&mut dense, &mut sparse] {
                probe.simulation.world.device.set_workgroup(workgroup)?;
                probe.simulation.world.economy.config.firm_rent = 0;
                probe.state.set(Field::LandPlots, 0, 1);
                probe.state.set(
                    Field::Grain,
                    0,
                    match demand {
                        HouseholdDemand::FullStock => 10_000,
                        _ => 0,
                    },
                );
                probe.state.set(
                    Field::Cash,
                    0,
                    match demand {
                        HouseholdDemand::Cashless => 0,
                        _ => 5000,
                    },
                );
                for (field, value) in [
                    (Field::EnterpriseModel, 1),
                    (Field::Demand, 10),
                    (Field::StockCoverage, 3),
                    (Field::Cash, 0),
                    (Field::Grain, 0),
                    (Field::Wage, 0),
                    (Field::LaborMinutes, 0),
                ] {
                    probe.state.set(field, 1, value);
                }
                probe.clear_preparation();
            }
            dense.first_round(&sparse, format_args!(""))?;
            let count = sparse.state.actors.len();
            let first = match demand {
                HouseholdDemand::Searching => 0,
                _ => 1,
            };
            assert_eq!(
                sparse.candidates()?,
                (first..count as u32).collect::<Vec<_>>()
            );
            for round in 1..4 {
                for probe in [&mut dense, &mut sparse] {
                    probe.state.set(Field::Cash, 1, 5000);
                    if let HouseholdDemand::Searching = demand {
                        let transit =
                            3 * u64::from(
                                probe.simulation.world.economy.config.coverage
                                    + probe.simulation.world.economy.config.ring,
                            ) * round
                                / 3;
                        probe
                            .state
                            .set(StateColumn::Transit(Good::Grain), 0, transit);
                        probe.state.set(Field::Transit, 0, transit);
                        probe.state.set(Field::Cash, 0, 5000 - 10 * transit);
                    }
                }
                let expected = dense.next_round(
                    &sparse,
                    format_args!("{demand:?}, WG{workgroup}, round {round}"),
                )?;
                assert!(expected.queue.contains(&1));
            }
        }
    }
    Ok(())
}

#[test]
fn sparse_input_preparation_preserves_first_round_inventory_faults_on_gpu() -> Result<()> {
    let workgroup = 64;
    let mut probe =
        SearchProbe::with_suppliers(SupplyCase::Capped, 0, Market::Input(Good::Linen), 65)?;
    probe.simulation.world.device.set_workgroup(workgroup)?;
    probe.state.set(Field::LivingMembers, 0, 0);
    probe.state.set(Field::Linen, 0, u64::MAX);
    let count = probe.state.actors.len();
    probe.state.set(StateColumn::Transit(Good::Linen), 0, 1);
    probe.clear_preparation();
    let first = probe.prepared_inputs(
        MarketStart::ResetCandidatesAndOrders,
        SearchStage::Prepare(PreparationRound::Capture),
    )?;
    assert_ne!(first.faults, 0);
    let sentinel = 0x1234_5678;
    probe.simulation.world.device.write(
        &probe.simulation.subsystems.economy.market.work.scratch,
        &vec![
            sentinel;
            probe
                .simulation
                .subsystems
                .economy
                .market
                .work
                .scratch
                .meta
                .num_elements()
        ],
    );
    let repeated = probe.prepared_inputs(
        MarketStart::ResetOrders,
        SearchStage::Prepare(PreparationRound::Selected),
    )?;
    assert_eq!(repeated.faults, first.faults);
    assert_eq!(repeated.statuses, vec![sentinel; count]);
    assert!(repeated.queue.is_empty());
    Ok(())
}

#[test]
fn selected_fuel_retries_include_buyers_with_only_freezing_reserves_on_gpu() -> Result<()> {
    for good in [Good::Coal, Good::Wood] {
        let mut dense =
            SearchProbe::with_suppliers(SupplyCase::Capped, 0, Market::Consumer(good), 65)?;
        let mut selected =
            SearchProbe::with_suppliers(SupplyCase::Capped, 0, Market::Consumer(good), 65)?;
        let units = match good {
            Good::Coal => 2,
            _ => 1,
        };
        let horizon = u64::from(2 * dense.simulation.world.economy.config.coverage);
        let freezing = 2 * horizon / units;
        let comfort = 4 * horizon / units;
        for probe in [&mut dense, &mut selected] {
            probe.simulation.world.economy.config.food.income =
                bad_econ_domain::food::FoodIncome::PurchasingPower;
            probe.simulation.world.economy.config.heating_per_person = 4;
            probe.state.set(Field::HeatingNeed, 0, 4);
            probe.state.set(Field::LivingMembers, 0, 1);
            probe.state.set(Field::FoodNeed, 0, 1);
            probe.state.set(Field::Bread, 0, 100);
            probe.state.set(Field::Cash, 0, 5_000);
            probe.state.set(Field::Coal, 0, 0);
            probe.state.set(Field::Wood, 0, 0);
            probe.state.set(Field::inventory(good), 0, freezing / 2);
            let delivery = freezing - freezing / 2;
            probe.state.set(StateColumn::Transit(good), 0, delivery);
            probe.state.set(Field::Transit, 0, delivery);
            probe.clear_preparation();
        }
        let expected =
            dense.first_round(&selected, format_args!("{good:?} initial freezing demand"))?;
        assert!(expected.queue.is_empty());
        assert_eq!(expected.faults, 0);
        let count = selected.state.actors.len();
        let control = selected
            .simulation
            .world
            .device
            .read(&selected.simulation.world.economy.control)?;
        assert_eq!(control[flags::PREPARATION_ACTORS_WORD], 1);
        assert_eq!(
            selected.simulation.world.device.read_range(
                &selected
                    .simulation
                    .subsystems
                    .economy
                    .market
                    .searches
                    .requests,
                5 * count,
                1,
            )?,
            [0],
        );
        for round in 1..MATCHING_ROUNDS {
            for probe in [&mut dense, &mut selected] {
                probe.parameters.matching_round = round as u32;
            }
            let actual = dense.next_round(&selected, format_args!("{good:?} round {round}"))?;
            match MATCHING_ROUNDS - round {
                1 => {
                    assert_eq!(actual.queue, [0]);
                    let wanted =
                        u64::from(actual.payload[0]) | (u64::from(actual.payload[count]) << 32);
                    assert_eq!(wanted, comfort - freezing);
                }
                _ => assert!(actual.queue.is_empty()),
            }
        }
    }
    Ok(())
}

#[test]
fn selected_fuel_buyers_match_dense_requests_and_reset_trace_statuses_on_gpu() -> Result<()> {
    let households = 97usize;
    let scenario = Scenario::baseline(households as u32, 42, Experiment::Concentrated)?;
    for good in [Good::Coal, Good::Wood] {
        let units = match good {
            Good::Coal => 2,
            _ => 1,
        };
        let target = 3 * (2 * u64::from(scenario.config().coverage));
        let reserve = target.div_ceil(units);
        let probe = || -> Result<SearchProbe> {
            let simulation = Simulation::new(scenario.clone(), device(64)?)?;
            let mut state = scenario.initial()?;
            for household in 0..households {
                state.set(Field::HeatingNeed, household, 3);
                state.set(Field::FoodNeed, household, 3);
                state.set(Field::LivingMembers, household, 3);
                state.set(
                    Field::Cash,
                    household,
                    match household % 4 {
                        1 => 0,
                        _ => 5_000,
                    },
                );
                state.set(
                    Field::Bread,
                    household,
                    match household % 4 {
                        3 => 0,
                        _ => 100,
                    },
                );
                state.set(
                    Field::inventory(good),
                    household,
                    match household % 4 {
                        2 => reserve,
                        _ => 0,
                    },
                );
            }
            for firm in households..state.actors.len() {
                state.set(Field::inventory(good), firm, 1_000);
            }
            let parameters = simulation.markets_ref().context().first_round_parameters(
                Phase::ProvisionPurchase,
                Market::Consumer(good),
                state.actors.len(),
            )?;
            let probe = SearchProbe {
                simulation,
                state,
                parameters,
            };
            probe.clear_preparation();
            Ok(probe)
        };
        let mut dense = probe()?;
        let mut selected = probe()?;
        dense.first_round(&selected, format_args!(""))?;
        let count = selected.state.actors.len();
        assert_eq!(
            selected.candidates()?,
            (0..households as u32).step_by(4).collect::<Vec<_>>()
        );
        for round in 1..4u64 {
            for probe in [&mut dense, &mut selected] {
                for household in (0..households).step_by(4) {
                    probe.state.set(
                        Field::Cash,
                        household,
                        match round {
                            3 => 0,
                            _ => 5_000 - round * 1_000,
                        },
                    );
                    let delivered = match round {
                        1 => reserve / 2,
                        _ => reserve,
                    };
                    probe
                        .state
                        .set(StateColumn::Transit(good), household, delivered);
                    probe.state.set(Field::Transit, household, delivered);
                }
                for firm in households..count {
                    probe.state.set(Field::Cash, firm, 100_000 + round * 100);
                    probe.state.set(Field::Sales, firm, round * 10);
                    probe
                        .state
                        .set(Field::inventory(good), firm, 1_000 - round * 10);
                }
                let simulation = &probe.simulation;
                simulation.world.device.write(
                    &simulation.subsystems.economy.market.work.scratch,
                    &vec![
                        u32::MAX;
                        simulation
                            .subsystems
                            .economy
                            .market
                            .work
                            .scratch
                            .meta
                            .num_elements()
                    ],
                );
                simulation.world.device.write(
                    &simulation.subsystems.economy.market.searches.successes,
                    &vec![
                        u32::MAX;
                        simulation
                            .subsystems
                            .economy
                            .market
                            .searches
                            .successes
                            .meta
                            .num_elements()
                    ],
                );
            }
            dense.next_round(&selected, format_args!("{good:?} round {round}"))?;
            let resets = count.div_ceil(32) + orders::search_blocks(count);
            assert_eq!(
                selected.simulation.world.device.read_range(
                    &selected
                        .simulation
                        .subsystems
                        .economy
                        .market
                        .searches
                        .successes,
                    0,
                    resets,
                )?,
                vec![0; resets],
            );
        }
    }
    Ok(())
}

#[test]
fn every_preparation_round_keeps_the_staple_and_reserve_options_it_reads_on_gpu() -> Result<()> {
    let probe = SearchProbe::new(SupplyCase::Capped, 0, Market::Input(Good::Flour))?;
    let options = ProgramOptions {
        local_shops: StapleShops::Indexed,
        consumer_reserves: ConsumerReserves::Capture,
        ..ProgramOptions::default()
    };
    for round in [
        PreparationRound::First,
        PreparationRound::Continue,
        PreparationRound::Capture,
        PreparationRound::Selected,
    ] {
        let program = SearchStage::Prepare(round).configured(
            &probe.simulation.world.economy.config,
            options,
            BrokerLanes::Serial,
        );
        assert_eq!(
            (
                program.options.local_shops,
                program.options.consumer_reserves
            ),
            (StapleShops::Indexed, ConsumerReserves::Capture),
            "{round:?}"
        );
    }
    Ok(())
}
