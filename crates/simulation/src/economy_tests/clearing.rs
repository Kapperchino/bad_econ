use bad_econ_economy::configuration::EconomyConfig;
use bad_econ_economy::configuration::MarketTables;
use bad_econ_economy::prelude::*;
use bad_econ_economy::settlement::clearing::*;

pub(crate) mod tests {
    use super::*;
    use crate::Simulation;
    use anyhow::Result;
    use bad_econ_compute::storage::flags::CONTROL_WORDS;
    use bad_econ_compute::storage::layout::encode;
    use bad_econ_compute::system::{Kernel, Partitioning, Tiling};
    use bad_econ_domain::{Experiment, Market, Scenario};
    use bad_econ_economy::flags;

    #[derive(CubeType, CubeLaunch)]
    struct BuyerProbeInput {
        state: Words,
        actors: ActorTable,
        config: EconomyConfig,
        tables: MarketTables,
        proposals: Words,
        control: Box<[u32]>,
        statuses: Words,
        parameters: EconomyParameters,
    }

    struct BuyerProbe;

    #[derive(Debug, PartialEq, Eq)]
    struct BuyerOutcome {
        state: Vec<u32>,
        control: Vec<u32>,
        statuses: Vec<u32>,
    }

    #[cube]
    impl Kernel for BuyerProbe {
        type Input = BuyerProbeInput;

        fn execute(mut input: BuyerProbeInput, space: &Partitioning) {
            for group in space {
                for unit in &group {
                    let members = Members::of(space, &unit);
                    let mut economy = EconomyView::new(&input.state, &input.actors, &input.config);
                    let actor = members.item;
                    if actor < input.parameters.count {
                        let other = input
                            .proposals
                            .get(proposal_word(actor, ProposalLayout::ACTOR));
                        buyer_settlement(
                            &mut input.tables,
                            &mut economy,
                            &mut input.proposals,
                            &mut input.control,
                            &input.parameters,
                            actor,
                            other,
                            comptime!(Posting::CheckActor),
                        )
                        .store(&mut input.statuses, actor);
                    }
                }
            }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    enum EmptySellerExecution {
        Direct,
        Peer,
    }

    #[derive(CubeType, CubeLaunch)]
    struct EmptySellerProbeInput {
        state: Words,
        actors: ActorTable,
        config: EconomyConfig,
        tables: MarketTables,
        proposals: Words,
        control: Box<[u32]>,
        statuses: Words,
        parameters: EconomyParameters,
        #[cube(comptime)]
        execution: EmptySellerExecution,
    }

    struct EmptySellerProbe;

    #[cube]
    impl Kernel for EmptySellerProbe {
        type Input = EmptySellerProbeInput;

        fn execute(mut input: EmptySellerProbeInput, space: &Partitioning) {
            for group in space {
                for unit in &group {
                    let members = Members::of(space, &unit);
                    let mut economy = EconomyView::new(&input.state, &input.actors, &input.config);
                    let actor = members.item;
                    if actor < input.parameters.count {
                        let peer = input
                            .proposals
                            .get(proposal_word(actor, ProposalLayout::ACTOR));
                        let prior = KernelEventStatus::load(&input.statuses, actor);
                        let status = match comptime!(input.execution) {
                            EmptySellerExecution::Direct => empty_seller_settlement(
                                &mut economy,
                                &input.proposals,
                                &mut input.control,
                                &input.parameters,
                                actor,
                                peer,
                                &prior,
                            ),
                            EmptySellerExecution::Peer => {
                                let mut balances = PeerBalances::new(
                                    &input.tables,
                                    &mut economy,
                                    &input.parameters,
                                    peer,
                                    &input.proposals,
                                    &mut input.control,
                                );
                                let status = balances.offer(
                                    &mut input.tables,
                                    &mut economy,
                                    &mut input.proposals,
                                    &mut input.control,
                                    &input.parameters,
                                    PeerOffer {
                                        actor,
                                        peer,
                                        status: prior,
                                    },
                                );
                                balances.store(&mut economy, &input.parameters, peer);
                                status
                            }
                        };
                        status.store(&mut input.statuses, actor);
                    }
                }
            }
        }
    }

    #[test]
    fn empty_consumer_seller_checks_preserve_unit_bulk_and_wide_faults_on_gpu() -> Result<()> {
        let device = bad_econ_compute::testing::device(64)?;
        let scenario = Scenario::industrial(513, 42, Experiment::Concentrated)?;
        let simulation = Simulation::new(scenario.clone(), device.clone())?;
        for good in [
            Good::Coal,
            Good::Wood,
            Good::LuxuryClothes,
            Good::LuxuryFurniture,
            Good::Linen,
            Good::Furniture,
        ] {
            let mut state = scenario.initial()?;
            let mut proposals = vec![0; scenario.actors() * ProposalLayout::WORDS];
            let mut priors = vec![0; 64];
            for (actor, prior) in priors.iter_mut().enumerate() {
                let peer = scenario.config().households as usize + actor;
                let case = actor % 10;
                let cash = match case {
                    1 | 8 | 9 => u64::MAX,
                    4 => u64::MAX - 2,
                    6 => u64::MAX - 7,
                    7 => 1,
                    _ => 0,
                };
                let sales = match case {
                    2 | 8 => u64::MAX,
                    4 => u64::MAX - 1,
                    6 => u64::MAX - 7,
                    7 => 1,
                    _ => 0,
                };
                let quote = match case {
                    2 | 7 | 8 | 9 => 0,
                    3 => u32::MAX,
                    4 | 6 => 1,
                    _ => 3,
                };
                let quantity = match case {
                    3 | 7 => u64::MAX,
                    0 | 1 | 6 => 7,
                    4 => 3,
                    5 => 5,
                    _ => 1,
                };
                *prior = u32::from(match case {
                    4 | 7 | 9 => EventStatus::Rejected,
                    5 | 8 => EventStatus::Faulted,
                    _ => EventStatus::Accepted,
                });
                state.set(Field::Cash, peer, cash);
                state.set(Field::Sales, peer, sales);
                state.set(Field::Price, peer, (1u64 << 40) + u64::from(quote));
                state.set(Field::EnterpriseModel, peer, 0);
                state.set(Field::inventory(good), peer, 0);
                proposals[actor * ProposalLayout::WORDS + ProposalLayout::ACTOR] = peer as u32;
                proposals[actor * ProposalLayout::WORDS + ProposalLayout::QUANTITY_LOW] =
                    quantity as u32;
                proposals[actor * ProposalLayout::WORDS + ProposalLayout::QUANTITY_HIGH] =
                    (quantity >> 32) as u32;
            }
            let parameters = simulation.markets_ref().context().first_round_parameters(
                Phase::ProvisionPurchase,
                Market::Consumer(good),
                64,
            )?;
            let mut outcomes = Vec::new();
            for execution in [EmptySellerExecution::Direct, EmptySellerExecution::Peer] {
                let mut requests = proposals.clone();
                if matches!(execution, EmptySellerExecution::Peer)
                    && !matches!(
                        good,
                        Good::Coal | Good::Wood | Good::LuxuryClothes | Good::LuxuryFurniture
                    )
                {
                    for actor in 0..64 {
                        requests[actor * ProposalLayout::WORDS + ProposalLayout::QUANTITY_LOW] = 1;
                        requests[actor * ProposalLayout::WORDS + ProposalLayout::QUANTITY_HIGH] = 0;
                    }
                }
                let state = device.tensor(bytemuck::cast_slice(&encode(&state.values)));
                let control = device.tensor(&[0; CONTROL_WORDS]);
                let statuses = device.tensor(&priors);
                let proposals = device.tensor(&requests);
                EmptySellerProbe::launch_tiled(
                    &device,
                    Tiling::whole(ITEMS, 64, device.workgroup()),
                    |_| EmptySellerProbeInputLaunch {
                        state: state.buffer_arg(),
                        actors: simulation.world.economy.actors.buffer_arg(),
                        config: simulation.world.economy.config.launch(),
                        tables: simulation.world.economy.config.tables(),
                        proposals: proposals.buffer_arg(),
                        control: control.buffer_arg(),
                        statuses: statuses.buffer_arg(),
                        parameters: parameters.launch(),
                        execution,
                    },
                );
                outcomes.push(BuyerOutcome {
                    state: device.read(&state)?,
                    control: device.read(&control)?,
                    statuses: device.read(&statuses)?,
                });
            }
            assert_eq!(outcomes[0], outcomes[1], "{good:?}");
        }
        Ok(())
    }

    struct CompactedBuyerCase {
        cash: u64,
        purchased: u64,
    }

    #[test]
    fn compacted_goods_buyers_match_direct_checks_rejections_and_faults_on_gpu() -> Result<()> {
        use bad_econ_economy::market::{orders, search};

        let device = bad_econ_compute::testing::device(64)?;
        let scenario = Scenario::industrial(97, 42, Experiment::Baseline)?;
        for market in [Market::Household, Market::Consumer(Good::Coal)] {
            let good = match market {
                Market::Consumer(good) => good,
                _ => Good::Bread,
            };
            for case in [
                CompactedBuyerCase {
                    cash: 5000,
                    purchased: 0,
                },
                CompactedBuyerCase {
                    cash: 0,
                    purchased: 0,
                },
                CompactedBuyerCase {
                    cash: 5000,
                    purchased: u64::MAX,
                },
            ] {
                let simulation = Simulation::new(scenario.clone(), device.clone())?;
                let mut state = scenario.initial()?;
                let count = state.actors.len();
                let peer = state
                    .actors
                    .firm_indices()
                    .find(|&actor| {
                        state.actors.kind(actor) == bad_econ_domain::ActorKind::Firm(good)
                    })
                    .expect("supplier");
                state.set(Field::Cash, 0, case.cash);
                state.set(Field::Purchased, 0, case.purchased);
                state.set(Field::Price, peer, 17);
                state.set(Field::inventory(good), peer, 100);
                let encoded = bytemuck::cast_slice(&encode(&state.values)).to_vec();
                device.write(&simulation.world.economy.state, &encoded);
                let expected_state = device.tensor(&encoded);
                let mut parameters = simulation.markets_ref().context().first_round_parameters(
                    Phase::ProvisionPurchase,
                    market,
                    count,
                )?;
                parameters.day = 23;
                parameters.settlement_rotation = 5;
                let mut proposals = vec![NO_ACTOR; count * ProposalLayout::WORDS];
                proposals[ProposalLayout::ACTOR] = peer as u32;
                proposals[ProposalLayout::QUANTITY_LOW] = 3;
                proposals[ProposalLayout::QUANTITY_HIGH] = 0;
                proposals[ProposalLayout::DISTANCE] = 0;
                device.write(
                    &simulation.subsystems.economy.market.work.proposals,
                    &proposals,
                );
                let mut control = vec![0; simulation.world.economy.control.meta.num_elements()];
                control[flags::SEARCHES_WORD] = 1;
                device.write(&simulation.world.economy.control, &control);
                let masks = count.div_ceil(32);
                let blocks = orders::search_blocks(count);
                let position = count - parameters.settlement_rotation as usize;
                let mut requests = vec![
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
                requests[search::BreadColumn::Priority as usize * count] = (position + 1) as u32;
                device.write(
                    &simulation.subsystems.economy.market.searches.requests,
                    &requests,
                );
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
                successes[position / 32] = 1 << (position % 32);
                for block in 0..blocks {
                    successes[masks + block] =
                        u32::from(block >= position / orders::COMPACTION_BLOCK as usize);
                }
                device.write(
                    &simulation.subsystems.economy.market.searches.successes,
                    &successes,
                );
                search::MarketSearch::launch_tiled(
                    &device,
                    Tiling::whole(ITEMS, 1, device.workgroup()),
                    |_| search::SearchInputLaunch {
                        state: simulation.world.economy.state.buffer_arg(),
                        actors: simulation.world.economy.actors.buffer_arg(),
                        config: simulation.world.economy.config.launch(),
                        tables: simulation.world.economy.config.tables(),
                        spatial: simulation.world.economy.spatial.buffer_arg(),
                        proposals: simulation
                            .subsystems
                            .economy
                            .market
                            .work
                            .proposals
                            .buffer_arg(),
                        searches: simulation
                            .subsystems
                            .economy
                            .market
                            .searches
                            .requests
                            .buffer_arg(),
                        successes: simulation
                            .subsystems
                            .economy
                            .market
                            .searches
                            .successes
                            .buffer_arg(),
                        scratch: simulation
                            .subsystems
                            .economy
                            .market
                            .work
                            .scratch
                            .buffer_arg(),
                        control: simulation.world.economy.control.buffer_arg(),
                        parameters: parameters.launch(),
                        status_reset: search::StatusReset::Active,
                        program: search::SearchStage::Compact
                            .program(&simulation.world.economy.config),
                    },
                );
                let expected_control = device.tensor(&[0; CONTROL_WORDS]);
                let expected_status = device.empty(1);
                BuyerProbe::launch_tiled(
                    &device,
                    Tiling::whole(ITEMS, 1, device.workgroup()),
                    |_| BuyerProbeInputLaunch {
                        state: expected_state.buffer_arg(),
                        actors: simulation.world.economy.actors.buffer_arg(),
                        config: simulation.world.economy.config.launch(),
                        tables: simulation.world.economy.config.tables(),
                        proposals: simulation
                            .subsystems
                            .economy
                            .market
                            .work
                            .proposals
                            .buffer_arg(),
                        control: expected_control.buffer_arg(),
                        statuses: expected_status.buffer_arg(),
                        parameters: EconomyParameters {
                            count: 1,
                            ..parameters
                        }
                        .launch(),
                    },
                );
                assert_eq!(
                    device.read(&simulation.world.economy.state)?,
                    device.read(&expected_state)?
                );
                assert_eq!(
                    device.read_range(
                        &simulation.subsystems.economy.market.work.scratch,
                        4 * count,
                        1
                    )?,
                    device.read(&expected_status)?,
                );
                let control = device.read(&simulation.world.economy.control)?;
                assert_eq!(
                    FaultFlags::read(&control)?,
                    FaultFlags::read(&device.read(&expected_control)?)?
                );
                assert_eq!(control[CONSTRUCTED_EVENTS_WORD], 1);
                assert_eq!(
                    device.read_range(&simulation.subsystems.economy.market.work.scratch, 0, 1)?,
                    [peer as u32]
                );
                assert_eq!(
                    device.read_range(
                        &simulation.subsystems.economy.market.work.scratch,
                        count,
                        1
                    )?,
                    [0]
                );
            }
        }
        Ok(())
    }
}
