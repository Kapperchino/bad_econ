use bad_econ_compute::parallel;
use bad_econ_compute::storage::flags::*;
use bad_econ_compute::system::{Config, dispatch};
use bad_econ_compute::{system, system::AsBufferArg};
use bad_econ_economy::flags::*;
use bad_econ_economy::layout::proposal_word;
use bad_econ_economy::market::orders::*;
use bad_econ_economy::prelude::*;
use bad_econ_economy::scratch::ScratchRegion;

pub(crate) mod tests {
    use super::*;
    use crate::Simulation;
    use anyhow::Result;
    use bad_econ_compute::gpu::control::ControlWords;
    use bad_econ_compute::parallel::{
        ACTIVE_SCAN_ITEMS, ActiveScanTile, HistogramDispatch, scan_active,
    };
    use bad_econ_compute::storage::tiles::Words;
    use bad_econ_compute::system::{ITEMS, Members, Tiling};
    use bad_econ_compute::{Device, parallel::ScanMode, storage::layout::NO_ACTOR};
    use bad_econ_domain::Phase;
    pub(crate) use bad_econ_economy::market::orders::testing::{
        ControlWord, SEARCH_CONTROL_WORDS, search_control,
    };
    use bad_econ_economy::market::search::{
        SearchInputLaunch, SearchStage, assemble_successes, mark_order,
    };
    use bad_econ_economy::scratch::scratch_words;
    use bad_econ_economy::{EconomyStage, layout::ProposalLayout};
    use burn_wgpu::CubeTensor;

    fn search_input(simulation: &Simulation, parameters: EconomyParameters) -> SearchInputLaunch {
        let market = &simulation.subsystems.economy.market;
        SearchInputLaunch {
            proposals: market.work.proposals.buffer_arg(),
            successes: market.searches.successes.buffer_arg(),
            scratch: market.work.scratch.buffer_arg(),
            parameters: parameters.launch(),
        }
    }

    #[derive(CubeType, CubeLaunch)]
    struct DispatchProbeInput {
        executed: Words,
    }

    #[system(threads)]
    fn dispatch_probe(input: Config<DispatchProbeInput>, members: Members) {
        let input = input.value;
        let mut executed = input.executed;
        if members.unit == 0 {
            executed.set(members.group, 1);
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
            dispatch::<_, DispatchProbeInput>(
                &device,
                dispatch_probe,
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
        use bad_econ_domain::{Experiment, Good, Market, Scenario};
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
        simulation.markets_ref().context().run_stage(
            EconomyStage::GroupRanges,
            count,
            &parameters,
            &simulation.subsystems.economy.market.work.proposals,
        );
        preserved()?;
        search_input(&simulation, parameters).launch(
            &simulation.world.hosted()?,
            Tiling::whole(ITEMS, count, simulation.world.device.workgroup()),
            SearchStage::Compact,
        );
        preserved()
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct SortItem {
        key: u32,
        item: u32,
    }

    #[derive(CubeType, CubeLaunch)]
    struct ProposalInput {
        proposals: Words,
        successes: Box<[u32]>,
        control: Box<[u32]>,
        parameters: EconomyParameters,
    }

    #[system(threads)]
    fn record_proposals(input: Config<ProposalInput>, members: Members) {
        let mut input = input.value;
        let actor = members.item;
        if actor < input.control[SEARCHES_WORD] {
            let peer = input.proposals.get(proposal_word(actor, 0usize));
            mark_order(
                input.parameters.count,
                &mut input.successes,
                &input.parameters,
                actor,
                u32::cast_from(peer != NO_ACTOR),
            );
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
        fn check(&self, simulation: &Simulation) -> Result<()> {
            let device = &simulation.world.device;
            let count = self.count;
            let queue = (0..count)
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
            let successes = device.tensor(&vec![0; success_regions_offset(count) + count]);
            let proposals = device.tensor(&proposals);
            let scratch = device.tensor(&vec![NO_ACTOR; scratch_words(count)]);
            let control = device.tensor(&search_control([ControlWord {
                word: SEARCHES_WORD,
                value: count as u32,
            }]));
            let dispatches = SearchBuffers::dispatch_buffer(device);
            let parameters = EconomyParameters {
                settlement_rotation: self.rotation as u32,
                count: count as u32,
                ..EconomyParameters::new(self.scan, Phase::Opening, MarketFlag::Labor)
            };
            let queued = || {
                Tiling::whole(
                    ITEMS,
                    count.next_multiple_of(device.workgroup() as usize),
                    device.workgroup(),
                )
                .indirect(&dispatches, SEARCH_COMPACT_DISPATCH)
            };
            prepare_dispatch(device, &control, &dispatches, count);
            dispatch::<_, ProposalInput>(device, record_proposals, queued(), |_| {
                ProposalInputLaunch {
                    proposals: proposals.buffer_arg(),
                    successes: successes.buffer_arg(),
                    control: control.buffer_arg(),
                    parameters: parameters.launch(),
                }
            });
            let host = simulation.world.gpu().hosted(&control, 0);
            assemble_successes(&host, &successes, count, count as u32);
            parallel::scan(
                device,
                &successes,
                search_counts_offset(count),
                search_blocks(count),
            );
            SearchInputLaunch {
                proposals: proposals.buffer_arg(),
                successes: successes.buffer_arg(),
                scratch: scratch.buffer_arg(),
                ..search_input(simulation, parameters)
            }
            .launch(&host, queued(), SearchStage::Compact);
            self.check_output(device, &scratch, &control, &expected)?;
            let statuses =
                device.read_range(&scratch, ScratchRegion::Statuses.start(count), count)?;
            let expected_statuses =
                expected
                    .iter()
                    .fold(vec![NO_ACTOR; count], |mut statuses, order| {
                        statuses[order.item as usize] = EventStatus::Inactive as u32;
                        statuses
                    });
            assert_eq!(statuses, expected_statuses);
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
        let simulation = Simulation::new(
            bad_econ_domain::Scenario::baseline(97, 42, bad_econ_domain::Experiment::Baseline)?,
            bad_econ_compute::testing::device(64)?,
        )?;
        for scan in [ScanMode::Shared, ScanMode::new(&simulation.world.device)] {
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
                        .check(&simulation)?;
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

    #[system(threads)]
    fn success_offsets(input: Config<SuccessOffsetsInput>, members: Members) {
        let input = input.value;
        let counts = input.actors;
        let mut offsets = input.offsets;
        let item = members.item;
        if item < counts.len() {
            let actors = counts.get(item);
            offsets.set(item, success_flag(actors, 0));
        }
    }

    #[test]
    fn success_offsets_match_the_host_layout_on_gpu() -> Result<()> {
        let device = bad_econ_compute::testing::device(64)?;
        let actors = [1u32, 31, 32, 255, 256, 257, 8191, 8192, 8193, 100_000];
        let counts = device.tensor(&actors);
        let offsets = device.empty(actors.len());
        dispatch::<_, SuccessOffsetsInput>(
            &device,
            success_offsets,
            Tiling::whole(ITEMS, actors.len(), device.workgroup()),
            |_| SuccessOffsetsInputLaunch {
                actors: counts.buffer_arg(),
                offsets: offsets.buffer_arg(),
            },
        );
        let expected = actors
            .iter()
            .map(|&count| success_regions_offset(count as usize) as u32)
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
