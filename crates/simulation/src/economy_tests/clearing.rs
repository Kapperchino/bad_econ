use bad_econ_compute::system;
use bad_econ_economy::configuration::EconomyConfig;
use bad_econ_economy::configuration::MarketTables;
use bad_econ_economy::prelude::*;
use bad_econ_economy::settlement::clearing::*;

pub(crate) mod tests {
    use super::*;
    use crate::Simulation;
    use crate::economy_tests::search::tests::fixture::SearchLaunch;
    use anyhow::Result;
    use bad_econ_compute::storage::flags::CONTROL_WORDS;
    use bad_econ_compute::system::{Config, Tiling, dispatch};
    use bad_econ_domain::{Experiment, Market, Scenario};
    use bad_econ_economy::flags;
    use bad_econ_economy::scratch::ScratchRegion;
    use bad_econ_world::tables::{actor, firm};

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

    #[system(threads)]
    #[access(reads(
        Actor::basic_output_ticks,
        Actor::cash,
        Actor::enterprise_model,
        Actor::enterprise_status,
        Actor::food_need,
        Actor::grain_quote,
        Actor::grain_reserve,
        Actor::inventory,
        Actor::labor_minutes,
        Actor::output_ticks,
        Actor::price,
        Actor::purchased,
        Actor::replacement_cost,
        Actor::retail_open,
        Actor::sales,
        Actor::stock_coverage,
        Actor::wage,
        Firm::brokerage,
        Firm::retail_cost,
        Firm::retail_demand,
        Firm::retail_quote
    ))]
    fn buyer_probe(input: Config<BuyerProbeInput>, members: Members) {
        let mut input = input.value;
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
                let encoded = simulation.world.state_words(&state.values);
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
                requests[search::SearchColumn::Priority as usize * count] = (position + 1) as u32;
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
                SearchLaunch::new(&simulation)
                    .input(
                        search::SearchStage::Compact,
                        parameters,
                        search::StatusReset::Active,
                    )
                    .launch(
                        &simulation.world.hosted()?,
                        Tiling::whole(ITEMS, 1, device.workgroup()),
                    );
                let expected_control = device.tensor(&[0; CONTROL_WORDS]);
                let expected_status = device.empty(1);
                dispatch::<_, BuyerProbeInput>(
                    &device,
                    buyer_probe,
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
                        ScratchRegion::Statuses.start(count),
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
                    device.read_range(
                        &simulation.subsystems.economy.market.work.scratch,
                        ScratchRegion::Peers.start(count),
                        1
                    )?,
                    [peer as u32]
                );
                assert_eq!(
                    device.read_range(
                        &simulation.subsystems.economy.market.work.scratch,
                        ScratchRegion::Buyers.start(count),
                        1
                    )?,
                    [0]
                );
            }
        }
        Ok(())
    }
}
