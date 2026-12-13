use bad_econ_compute::parallel;
use bad_econ_compute::storage::flags::*;
use bad_econ_compute::system::AsBufferArg;
use bad_econ_compute::system::Kernel;
use bad_econ_compute::system::System;
use bad_econ_economy::flags::*;
use bad_econ_economy::layout::proposal_word;
use bad_econ_economy::market::orders::*;
use bad_econ_economy::prelude::*;
use bad_econ_economy::scratch::ScratchRegion;

pub(crate) mod tests {
    use super::*;
    use crate::economy_tests::search::tests::fixture::SearchLaunch;
    use anyhow::Result;
    use bad_econ_compute::gpu::control::ControlWords;
    use bad_econ_compute::parallel::{
        ACTIVE_SCAN_ITEMS, ActiveScanTile, HistogramDispatch, scan_active,
    };
    use bad_econ_compute::storage::tiles::Words;
    use bad_econ_compute::system::{ITEMS, Members, Partitioning, Tiling};
    use bad_econ_compute::{
        Device,
        parallel::ScanMode,
        storage::{codes::no_actor, layout::NO_ACTOR},
    };
    use bad_econ_domain::Phase;
    pub(crate) use bad_econ_economy::market::orders::testing::{
        ControlWord, SEARCH_CONTROL_WORDS, search_control,
    };
    use bad_econ_economy::scratch::scratch_words;
    use bad_econ_economy::{EconomyStage, layout::ProposalLayout};
    use bad_econ_world::host::EconomyHost;
    use burn_wgpu::CubeTensor;

    #[derive(CubeType, CubeLaunch)]
    struct DispatchProbeInput {
        executed: Words,
    }

    struct DispatchProbe;

    #[cube]
    impl Kernel for DispatchProbe {
        type Input = DispatchProbeInput;

        fn execute(input: DispatchProbeInput, space: &Partitioning) {
            let mut executed = input.executed;
            for group in space {
                for unit in &group {
                    let members = Members::of(space, &unit);
                    if members.unit == 0 {
                        executed.set(members.group, 1);
                    }
                }
            }
        }
    }

    #[test]
    fn empty_indirect_queues_skip_work_after_active_dispatches_on_gpu() -> Result<()> {
        let device = bad_econ_compute::testing::device(64)?;
        let dispatches = SearchBuffers::dispatch_buffer(&device);
        let control = device.empty(SEARCH_CONTROL_WORDS);
        let groups = 129usize.div_ceil(device.workgroup() as usize);
        let executed = device.tensor(&vec![0; groups]);
        for active in [0u32, 1, 64, 65, 129, 0] {
            device.write(&executed, &vec![0; groups]);
            device.write(
                &control,
                &search_control([ControlWord {
                    word: CONSTRUCTED_EVENTS_WORD,
                    value: active,
                }]),
            );
            prepare_dispatch(&device, &control, &dispatches, 129);
            DispatchProbe::launch_tiled(
                &device,
                Tiling::whole(ITEMS, 129, device.workgroup()).indirect(&dispatches, SORT_DISPATCH),
                |_| DispatchProbeInputLaunch {
                    executed: executed.buffer_arg(),
                },
            );
            assert_eq!(
                device.read(&executed)?.iter().sum::<u32>(),
                active.div_ceil(device.workgroup())
            );
        }
        Ok(())
    }

    #[test]
    fn compaction_and_ranges_preserve_buffers_after_unlatched_faults_on_gpu() -> Result<()> {
        use crate::Simulation;
        use bad_econ_domain::{Experiment, Good, Market, Scenario};
        use bad_econ_economy::market::search;
        let scenario = Scenario::baseline(97, 42, Experiment::Baseline)?;
        let simulation = Simulation::new(scenario, bad_econ_compute::testing::device(64)?)?;
        let count = simulation.world.metadata.actors.len();
        let mut parameters = simulation.markets_ref().context().first_round_parameters(
            Phase::Commitment,
            Market::Input(Good::Grain),
            count,
        )?;
        parameters.settlement_rotation = 0;
        let mut control = vec![0; simulation.world.economy.control.meta.num_elements()];
        control[FAULT_WORD] = FaultFlags::ARITHMETIC_OVERFLOW.bits();
        control[CONSTRUCTED_EVENTS_WORD] = 1;
        control[SEARCHES_WORD] = 1;
        let mut scratch = vec![
            0;
            simulation
                .subsystems
                .economy
                .market
                .work
                .scratch
                .meta
                .num_elements()
        ];
        scratch[0] = 1;
        let mut proposals = vec![
            NO_ACTOR;
            simulation
                .subsystems
                .economy
                .market
                .work
                .proposals
                .meta
                .num_elements()
        ];
        proposals[ProposalLayout::ACTOR] = 2;
        let mut successes = vec![
            0;
            simulation
                .subsystems
                .economy
                .market
                .searches
                .successes
                .meta
                .num_elements()
        ];
        successes[0] = 1;
        successes[search_counts_offset(count) + search_blocks(count) - 1] = 1;
        let requests = vec![
            0;
            simulation
                .subsystems
                .economy
                .market
                .searches
                .requests
                .meta
                .num_elements()
        ];
        for (buffer, words) in [
            (&simulation.world.economy.control, &control),
            (&simulation.subsystems.economy.market.work.scratch, &scratch),
            (
                &simulation.subsystems.economy.market.work.proposals,
                &proposals,
            ),
            (
                &simulation.subsystems.economy.market.searches.successes,
                &successes,
            ),
            (
                &simulation.subsystems.economy.market.searches.requests,
                &requests,
            ),
        ] {
            simulation.world.device.write(buffer, words);
        }
        let preserved = || -> Result<()> {
            for (buffer, words) in [
                (&simulation.subsystems.economy.market.work.scratch, &scratch),
                (&simulation.world.economy.control, &control),
                (
                    &simulation.subsystems.economy.market.work.proposals,
                    &proposals,
                ),
            ] {
                assert_eq!(&simulation.world.device.read(buffer)?, words);
            }
            Ok(())
        };
        for stage in [EconomyStage::GroupCompactFill, EconomyStage::GroupRanges] {
            simulation.markets_ref().context().run_stage(
                stage,
                count,
                &parameters,
                &simulation.subsystems.economy.market.work.proposals,
            );
            preserved()?;
        }
        SearchLaunch::new(&simulation)
            .search_input(
                simulation.world.economy.config.tables(),
                parameters,
                search::StatusReset::Full,
                search::SearchStage::Compact.program(&simulation.world.economy.config),
            )
            .launch(
                &simulation.world.hosted()?,
                Tiling::whole(ITEMS, count, simulation.world.device.workgroup()),
            );
        preserved()
    }

    #[test]
    fn indexed_feedback_ignores_stale_statuses_on_gpu() -> Result<()> {
        use crate::Simulation;
        use bad_econ_compute::storage::layout::TICK_WORDS;
        use bad_econ_domain::{Experiment, Market, Scenario};
        #[derive(Clone, Copy)]
        enum FeedbackCase {
            Active,
            Empty,
            Faulted,
            Overflow,
        }
        let scenario = Scenario::baseline(97, 42, Experiment::Baseline)?;
        let initial = scenario.initial()?;
        let mut simulation = Simulation::new(scenario, bad_econ_compute::testing::device(64)?)?;
        let count = initial.actors.len();
        let firm = 97;
        let mut parameters = simulation.markets_ref().context().first_round_parameters(
            Phase::ProvisionPurchase,
            Market::Household,
            count,
        )?;
        parameters.status_start = ScratchRegion::Statuses.start(count) as u32;
        parameters.sort_source = ScratchRegion::AlternatePeers.start(count) as u32;
        let mut proposals = vec![
            0;
            simulation
                .subsystems
                .economy
                .market
                .work
                .proposals
                .meta
                .num_elements()
        ];
        for actor in 0..count {
            proposals[actor * ProposalLayout::WORDS + ProposalLayout::ACTOR] = firm as u32;
            proposals[actor * ProposalLayout::WORDS + ProposalLayout::QUANTITY_LOW] = 7;
        }
        proposals[64 * ProposalLayout::WORDS + ProposalLayout::QUANTITY_LOW] = 9;
        simulation.world.device.write(
            &simulation.subsystems.economy.market.work.proposals,
            &proposals,
        );
        for case in [
            FeedbackCase::Active,
            FeedbackCase::Empty,
            FeedbackCase::Faulted,
            FeedbackCase::Overflow,
        ] {
            let active = match case {
                FeedbackCase::Empty => 0,
                _ => 3,
            };
            let mut control = vec![0; simulation.world.economy.control.meta.num_elements()];
            control[CONSTRUCTED_EVENTS_WORD] = active;
            if let FeedbackCase::Faulted = case {
                control[FAULT_WORD] = FaultFlags::ARITHMETIC_OVERFLOW.bits();
            }
            simulation
                .world
                .device
                .write(&simulation.world.economy.control, &control);
            let mut feedback = vec![
                0;
                simulation
                    .subsystems
                    .economy
                    .market
                    .work
                    .feedback
                    .meta
                    .num_elements()
            ];
            let base = FeedbackHeader::WORDS + firm * TICK_WORDS;
            if let FeedbackCase::Overflow = case {
                feedback[base] = u32::MAX - 8;
                feedback[base + 1] = u32::MAX;
            }
            let buyers = ScratchRegion::AlternateBuyers.start(count);
            let statuses = ScratchRegion::Statuses.start(count);
            let mut scratch = vec![
                0;
                simulation
                    .subsystems
                    .economy
                    .market
                    .work
                    .scratch
                    .meta
                    .num_elements()
            ];
            scratch[buyers..buyers + 3].copy_from_slice(&[64, 37, 3]);
            scratch[statuses..statuses + count].fill(EventStatus::Rejected as u32);
            scratch[statuses + 37] = EventStatus::Accepted as u32;
            simulation.world.write_state(&initial.values);
            simulation.world.device.write(
                &simulation.subsystems.economy.market.work.feedback,
                &feedback,
            );
            simulation
                .world
                .device
                .write(&simulation.subsystems.economy.market.work.scratch, &scratch);
            simulation.markets().journal().record_feedback(
                count,
                &parameters,
                FeedbackOrigin::Boundary(FeedbackSource::Constructed),
            )?;
            let actual = simulation
                .world
                .device
                .read(&simulation.subsystems.economy.market.work.feedback)?;
            let expected = match case {
                FeedbackCase::Active => [16, 0, 0],
                FeedbackCase::Empty | FeedbackCase::Faulted => [0, 0, 0],
                FeedbackCase::Overflow => [7, 0, FaultFlags::DEMAND_OVERFLOW.bits()],
            };
            assert_eq!(
                [
                    actual[base],
                    actual[base + 1],
                    FaultFlags::read(&actual)?.bits()
                ],
                expected
            );
        }
        Ok(())
    }

    #[test]
    fn undersized_feedback_journal_grows_once_and_keeps_feedback_on_gpu() -> Result<()> {
        use crate::Simulation;
        use bad_econ_domain::{Experiment, Market, Scenario};
        use bad_econ_economy::market::feedback::{FeedbackOrder, FeedbackTile};
        let scenario = Scenario::baseline(97, 42, Experiment::Baseline)?;
        let count = scenario.initial()?.actors.len();
        let device = bad_econ_compute::testing::device(64)?;
        let mut simulation = Simulation::new(scenario, device.clone())?;
        let mut parameters = simulation.markets_ref().context().first_round_parameters(
            Phase::ProvisionPurchase,
            Market::Household,
            count,
        )?;
        parameters.status_start = ScratchRegion::Statuses.start(count) as u32;
        let words =
            FeedbackTile::of(FeedbackOrder::of(&parameters), device.workgroup()).words(count);
        let opening = device.read(&simulation.subsystems.economy.market.work.feedback)?;
        let record = |simulation: &mut Simulation| -> Result<Vec<u32>> {
            device.write(
                &simulation.subsystems.economy.market.work.feedback,
                &opening,
            );
            simulation.markets().journal().record_feedback(
                count,
                &parameters,
                FeedbackOrigin::Boundary(FeedbackSource::Constructed),
            )?;
            device.read(&simulation.subsystems.economy.market.work.feedback)
        };
        let expected = record(&mut simulation)?;
        simulation.subsystems.economy.market.work.journal = device.empty(1);
        assert_eq!(record(&mut simulation)?, expected);
        assert_eq!(
            simulation
                .subsystems
                .economy
                .market
                .work
                .journal
                .meta
                .num_elements(),
            words
        );
        assert_eq!(record(&mut simulation)?, expected);
        assert_eq!(
            simulation
                .subsystems
                .economy
                .market
                .work
                .journal
                .meta
                .num_elements(),
            words
        );
        Ok(())
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct SortItem {
        key: u32,
        item: u32,
    }

    #[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
    enum ProposalStage {
        CountDirect,
        FillDirect,
        RecordSearch,
        CompactSearch,
    }

    #[derive(CubeType, CubeLaunch)]
    struct ProposalInput {
        proposals: Words,
        searches: Words,
        successes: Box<[u32]>,
        scratch: Words,
        control: Box<[u32]>,
        parameters: EconomyParameters,
        #[cube(comptime)]
        stage: ProposalStage,
    }

    struct ProposalSystem;

    #[cube]
    impl Kernel for ProposalSystem {
        type Input = ProposalInput;

        fn execute(mut input: ProposalInput, space: &Partitioning) {
            for group in space {
                for unit in &group {
                    let members = Members::of(space, &unit);
                    let id = members.item;
                    let count = input.parameters.count;
                    match comptime!(input.stage) {
                        ProposalStage::CountDirect => {
                            let mut peer = no_actor();
                            if id < count {
                                let actor = (id + input.parameters.settlement_rotation) % count;
                                peer = input.proposals.get(proposal_word(actor, 0usize));
                            }
                            compact_proposal(
                                peer,
                                &mut input.scratch,
                                &input.parameters,
                                id,
                                &members,
                            );
                        }
                        ProposalStage::FillDirect => compact_fill(
                            &mut input.proposals,
                            &mut input.scratch,
                            &mut input.control,
                            &input.parameters,
                            id,
                            &members,
                        ),
                        ProposalStage::RecordSearch => {
                            if id < input.control[SEARCHES_WORD] {
                                let actor = input.searches.get(id);
                                let peer = input.proposals.get(proposal_word(actor, 0usize));
                                if peer != NO_ACTOR {
                                    bad_econ_economy::market::search::record_success(
                                        count,
                                        &input.searches,
                                        &mut input.successes,
                                        &input.parameters,
                                        actor,
                                    );
                                }
                            }
                        }
                        ProposalStage::CompactSearch => bad_econ_economy::market::search::compact(
                            &input.proposals,
                            &input.searches,
                            &input.successes,
                            &mut input.scratch,
                            &mut input.control,
                            &input.parameters,
                            id,
                        ),
                    }
                }
            }
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum ProposalDensity {
        Empty,
        Sparse,
        Dense,
    }

    struct ProposalCase {
        count: usize,
        rotation: usize,
        scan: ScanMode,
        density: ProposalDensity,
    }

    impl ProposalCase {
        fn check(&self, host: &EconomyHost<'_>) -> Result<()> {
            let device = host.device();
            let count = self.count;
            let queue = (0..count)
                .rev()
                .filter(|actor| match self.density {
                    ProposalDensity::Empty => false,
                    ProposalDensity::Sparse => actor % 13 == 0,
                    ProposalDensity::Dense => true,
                })
                .collect::<Vec<_>>();
            let mut proposals = vec![NO_ACTOR; count * ProposalLayout::WORDS];
            for &actor in &queue {
                let present = match self.density {
                    ProposalDensity::Sparse => actor % 3 != 0,
                    _ => true,
                };
                if present {
                    proposals[actor * ProposalLayout::WORDS] = (actor % 7) as u32;
                }
            }
            let expected = (0..count)
                .map(|position| (position + self.rotation) % count)
                .filter(|&actor| proposals[actor * ProposalLayout::WORDS] != NO_ACTOR)
                .map(|actor| SortItem {
                    key: proposals[actor * ProposalLayout::WORDS],
                    item: actor as u32,
                })
                .collect::<Vec<_>>();
            let mut searches = vec![0; count * 5];
            for (job, &actor) in queue.iter().enumerate() {
                searches[job] = actor as u32;
            }
            let searches = device.tensor(&searches);
            let successes = device.tensor(&vec![0; success_samples_offset(count)]);
            let proposals = device.tensor(&proposals);
            let scratch = device.tensor(&vec![NO_ACTOR; scratch_words(count)]);
            let control = device.tensor(&search_control([ControlWord {
                word: SEARCHES_WORD,
                value: queue.len() as u32,
            }]));
            let dispatches = SearchBuffers::dispatch_buffer(device);
            let parameters = EconomyParameters {
                settlement_rotation: self.rotation as u32,
                count: count as u32,
                ..EconomyParameters::new(self.scan, Phase::Opening, MarketFlag::Labor)
            };
            let launch = |stage| {
                let dispatch = match stage {
                    ProposalStage::RecordSearch | ProposalStage::CompactSearch => Tiling::whole(
                        ITEMS,
                        count.div_ceil(device.workgroup() as usize) * device.workgroup() as usize,
                        device.workgroup(),
                    )
                    .indirect(&dispatches, SEARCH_COMPACT_DISPATCH),
                    _ => Tiling::whole(ITEMS, count, device.workgroup()),
                };
                ProposalSystem::launch_tiled(device, dispatch, |_| ProposalInputLaunch {
                    proposals: proposals.buffer_arg(),
                    searches: searches.buffer_arg(),
                    successes: successes.buffer_arg(),
                    scratch: scratch.buffer_arg(),
                    control: control.buffer_arg(),
                    parameters: parameters.launch(),
                    stage,
                });
            };
            prepare_dispatch(device, &control, &dispatches, count);
            launch(ProposalStage::RecordSearch);
            bad_econ_economy::market::search::assemble_successes(
                host,
                &successes,
                count,
                count as u32,
            );
            parallel::scan(
                device,
                &successes,
                search_counts_offset(count),
                search_blocks(count),
            );
            launch(ProposalStage::CompactSearch);
            self.check_output(device, &scratch, &control, &expected)?;
            launch(ProposalStage::CountDirect);
            parallel::scan(
                device,
                &scratch,
                ScratchRegion::Totals.start(count),
                count.div_ceil(device.workgroup() as usize),
            );
            launch(ProposalStage::FillDirect);
            self.check_output(device, &scratch, &control, &expected)?;
            let statuses =
                device.read_range(&scratch, ScratchRegion::Statuses.start(count), count)?;
            assert_eq!(statuses, vec![EventStatus::Inactive as u32; count]);
            Ok(())
        }

        fn check_output(
            &self,
            device: &Device,
            scratch: &CubeTensor,
            control: &CubeTensor,
            expected: &[SortItem],
        ) -> Result<()> {
            let constructed = ControlWords::single(device, control, CONSTRUCTED_EVENTS_WORD)?;
            assert_eq!(constructed as usize, expected.len());
            let scratch = device.read(scratch)?;
            let actual = (0..expected.len())
                .map(|slot| SortItem {
                    key: scratch[slot],
                    item: scratch[self.count + slot],
                })
                .collect::<Vec<_>>();
            assert_eq!(
                actual,
                expected,
                "count {}, rotation {}, {:?}, {:?}, workgroup {}",
                self.count,
                self.rotation,
                self.scan,
                self.density,
                device.workgroup()
            );
            Ok(())
        }
    }

    #[test]
    fn proposal_compaction_preserves_rotated_order_and_sparse_partial_blocks_on_gpu() -> Result<()>
    {
        let simulation = crate::Simulation::new(
            bad_econ_domain::Scenario::baseline(97, 42, bad_econ_domain::Experiment::Baseline)?,
            bad_econ_compute::testing::device(64)?,
        )?;
        let host = simulation.world.hosted()?;
        for scan in [ScanMode::Shared, ScanMode::new(host.device())] {
            for count in [1, 31, 32, 33, 255, 256, 257, 1025, 65537] {
                let mut rotations = vec![0, 1 % count, count / 2, count - 1];
                rotations.sort_unstable();
                rotations.dedup();
                for rotation in rotations {
                    for density in [
                        ProposalDensity::Empty,
                        ProposalDensity::Sparse,
                        ProposalDensity::Dense,
                    ] {
                        ProposalCase {
                            count,
                            rotation,
                            scan,
                            density,
                        }
                        .check(&host)?;
                    }
                }
            }
        }
        Ok(())
    }

    #[derive(CubeType, CubeLaunch)]
    struct SuccessOffsetsInput {
        actors: Words,
        offsets: Words,
    }

    struct SuccessOffsets;

    #[cube]
    impl Kernel for SuccessOffsets {
        type Input = SuccessOffsetsInput;

        fn execute(input: SuccessOffsetsInput, space: &Partitioning) {
            let counts = input.actors;
            let mut offsets = input.offsets;
            for group in space {
                for unit in &group {
                    let item = Members::of(space, &unit).item;
                    if item < counts.len() {
                        let actors = counts.get(item);
                        let at = item * 4;
                        offsets.set(at, success_flag(actors, 0));
                        offsets.set(at + 1, success_samples(actors));
                        offsets.set(at + 2, success_filters(actors));
                        offsets.set(at + 3, filtered_count(actors, 0));
                    }
                }
            }
        }
    }

    #[test]
    fn success_offsets_match_the_host_layout_on_gpu() -> Result<()> {
        let device = bad_econ_compute::testing::device(64)?;
        let actors = [1u32, 31, 32, 255, 256, 257, 8191, 8192, 8193, 100_000];
        let counts = device.tensor(&actors);
        let offsets = device.empty(4 * actors.len());
        SuccessOffsets::launch_tiled(
            &device,
            Tiling::whole(ITEMS, actors.len(), device.workgroup()),
            |_| SuccessOffsetsInputLaunch {
                actors: counts.buffer_arg(),
                offsets: offsets.buffer_arg(),
            },
        );
        let expected = actors
            .iter()
            .flat_map(|&count| {
                let count = count as usize;
                [
                    success_regions_offset(count),
                    success_samples_offset(count),
                    success_filters_offset(count),
                    filtered_counts_offset(count),
                ]
                .map(|offset| offset as u32)
            })
            .collect::<Vec<_>>();
        assert_eq!(device.read(&offsets)?, expected);
        Ok(())
    }

    #[derive(Clone, Copy, Debug)]
    enum ActiveScanState {
        Ready,
        Faulted,
    }

    #[test]
    fn active_histogram_block_prefix_sums_preserve_sparse_tiles_wrapping_and_faults_on_gpu()
    -> Result<()> {
        for workgroup in [32, 256] {
            let device = bad_econ_compute::testing::device(workgroup)?;
            let boundary =
                workgroup as usize * workgroup as usize * ACTIVE_SCAN_ITEMS as usize / 16;
            let scalar_capacity = (workgroup as usize).pow(3) / 16;
            for capacity in [scalar_capacity, scalar_capacity + 1, 2_097_153] {
                let bound = 16 * capacity.div_ceil(workgroup as usize);
                for active in [0, 1, boundary - 1, boundary, boundary + 1, capacity] {
                    let count = 16 * active.div_ceil(workgroup as usize);
                    let input = (0..count)
                        .map(|index| match index % 5 {
                            0 => u32::MAX,
                            _ => (index % 7) as u32,
                        })
                        .collect::<Vec<_>>();
                    for state in [ActiveScanState::Ready, ActiveScanState::Faulted] {
                        let offset = 7;
                        let mut words = vec![u32::MAX; offset + bound * 2 + 256];
                        words[offset..offset + count].copy_from_slice(&input);
                        let mut control =
                            vec![0; bad_econ_compute::storage::flags::CONTROL_WORDS + 3];
                        control[bad_econ_compute::storage::flags::CONSTRUCTED_EVENTS_WORD] =
                            active as u32;
                        control[bad_econ_compute::storage::flags::FAULT_WORD] = match state {
                            ActiveScanState::Ready => 0,
                            ActiveScanState::Faulted => 1,
                        };
                        let buffer = device.tensor(&words);
                        let control = device.tensor(&control);
                        let dispatches =
                            bad_econ_economy::market::orders::SearchBuffers::dispatch_buffer(
                                &device,
                            );
                        bad_econ_economy::market::orders::prepare_dispatch(
                            &device,
                            &control,
                            &dispatches,
                            capacity,
                        );
                        scan_active(
                            &device,
                            &buffer,
                            offset,
                            bound,
                            &control,
                            HistogramDispatch {
                                buffer: &dispatches,
                                slot: bad_econ_economy::market::orders::HISTOGRAM_DISPATCH,
                            },
                        );
                        let actual = device.read(&buffer)?;
                        let span = workgroup as usize
                            * ActiveScanTile::new(&device, bound).items() as usize;
                        let expected = match state {
                            ActiveScanState::Ready => input
                                .chunks(span)
                                .flat_map(|block| {
                                    block
                                        .iter()
                                        .scan(0u32, |total, value| {
                                            *total = total.wrapping_add(*value);
                                            Some(*total)
                                        })
                                        .collect::<Vec<_>>()
                                })
                                .collect::<Vec<_>>(),
                            ActiveScanState::Faulted => input.clone(),
                        };
                        assert_eq!(
                            actual[offset..offset + count],
                            expected,
                            "workgroup {workgroup}, active {active}, {state:?}"
                        );
                        assert_eq!(actual[..offset], words[..offset]);
                        assert_eq!(actual[actual.len() - 16..], [u32::MAX; 16]);
                        match state {
                            ActiveScanState::Ready => (),
                            ActiveScanState::Faulted => assert_eq!(actual, words),
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
