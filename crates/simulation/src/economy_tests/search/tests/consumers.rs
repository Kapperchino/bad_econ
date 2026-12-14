use super::*;
use bad_econ_compute::system::Partitioning;
use bad_econ_economy::market::search::quotes::{
    FirmQuotes, QUOTE_MASK_WORDS, QuotePair, QuoteSamples, index_offer_prices, index_quote_masks,
};

const FUEL_ROTATION_WIDTH: usize = HOUSEHOLD_SEARCH_SAMPLES as usize;

#[derive(CubeType, CubeLaunch)]
struct FuelRotationInput {
    cases: Words,
    members: Words,
}

struct FuelRotationCheck;

#[cube]
impl Kernel for FuelRotationCheck {
    type Input = FuelRotationInput;

    fn execute(mut input: FuelRotationInput, space: &Partitioning) {
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let index = members.item;
                if index < input.cases.len() / 3 {
                    let length = input.cases.get(index * 3);
                    let day = input.cases.get(index * 3 + 1);
                    let household = input.cases.get(index * 3 + 2);
                    let rotation = QuoteSamples::new(length, day + household);
                    let samples = min(length, HOUSEHOLD_SEARCH_SAMPLES);
                    for sample in 0..samples {
                        let offset =
                            sample * (length / samples) + sample * (length % samples) / samples;
                        let original = (offset + day + household) % length;
                        let row = index * comptime!((2 * FUEL_ROTATION_WIDTH) as u32);
                        input.members.set(row + sample, original);
                        input.members.set(
                            row + comptime!(FUEL_ROTATION_WIDTH as u32) + sample,
                            rotation.member(sample),
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn fuel_sample_rotation_preserves_non_power_supplier_counts_and_wrapping_on_gpu() -> Result<()> {
    let mut cases = Vec::new();
    for length in [
        0,
        1,
        2,
        3,
        7,
        8,
        9,
        15,
        17,
        31,
        193,
        257,
        65_537,
        u32::MAX / 2,
        u32::MAX / 2 + 1,
        u32::MAX - 31,
        u32::MAX,
    ] {
        for day in [
            0,
            1,
            u32::MAX / 2,
            u32::MAX - 255,
            u32::MAX - 15,
            u32::MAX - 7,
            u32::MAX - 1,
            u32::MAX,
        ] {
            for household in [0, 1, 7, 31, 193, u32::MAX / 2, u32::MAX - 1, u32::MAX] {
                cases.extend([length, day, household]);
            }
        }
    }
    for workgroup in [32, 256] {
        let device = device(workgroup)?;
        let count = cases.len() / 3;
        let cases_buffer = device.tensor(&cases);
        let members = device.tensor(&vec![u32::MAX; count * 2 * FUEL_ROTATION_WIDTH]);
        FuelRotationCheck::launch_tiled(
            &device,
            Tiling::whole(ITEMS, count, device.workgroup()),
            |_| FuelRotationInputLaunch {
                cases: cases_buffer.buffer_arg(),
                members: members.buffer_arg(),
            },
        );
        let members = device.read(&members)?;
        for (case, members) in cases
            .chunks_exact(3)
            .zip(members.chunks_exact(2 * FUEL_ROTATION_WIDTH))
        {
            assert_eq!(
                members[..FUEL_ROTATION_WIDTH],
                members[FUEL_ROTATION_WIDTH..],
                "{case:?}, WG{workgroup}"
            );
        }
    }
    Ok(())
}

#[derive(CubeType, CubeLaunch)]
struct CompareFirmQuotesInput {
    state: Words,
    actors: ActorTable,
    config: EconomyConfig,
    tables: MarketTables,
    spatial: Words,
    prices: Words,
    parameters: EconomyParameters,
}

struct CompareFirmQuotes;

#[cube]
impl Kernel for CompareFirmQuotes {
    type Input = CompareFirmQuotesInput;

    fn execute(mut input: CompareFirmQuotesInput, space: &Partitioning) {
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let economy = EconomyView::new(&input.state, &input.actors, &input.config);
                index_offer_prices(
                    &input.tables,
                    &economy,
                    &mut input.spatial,
                    &input.parameters,
                    &members,
                );
                let firms = SpatialView::new(&input.spatial, &input.config);
                let member = members.item;
                if member < firms.firm_count() {
                    let actor = firms.firm(member);
                    let quote = comptime!(QuotePair::WORDS as u32) * member;
                    match comptime!(input.parameters.market) {
                        MarketFlag::Consumer(ConsumerMarket::Fuel) => {
                            input.prices.set(
                                offset_word(quote, QuotePair::PRIMARY),
                                pricing::offer_price(
                                    &input.tables,
                                    &economy,
                                    actor,
                                    good_word(Good::Coal),
                                ),
                            );
                            input.prices.set(
                                offset_word(quote, QuotePair::SECONDARY),
                                pricing::offer_price(
                                    &input.tables,
                                    &economy,
                                    actor,
                                    good_word(Good::Wood),
                                ),
                            );
                        }
                        _ => input.prices.set(
                            offset_word(quote, QuotePair::PRIMARY),
                            pricing::offer_price(
                                &input.tables,
                                &economy,
                                actor,
                                input.parameters.traded_good(),
                            ),
                        ),
                    }
                }
            }
        }
    }
}

#[test]
fn indexed_quotes_refresh_from_funded_suppliers_on_gpu() -> Result<()> {
    let scenario = Scenario::industrial(3000, 42, Experiment::Baseline)?;
    let device = device(64)?;
    let mut state = scenario.initial()?;
    let simulation = Simulation::new(scenario, device.clone())?;
    let firms = state.actors.firm_indices().collect::<Vec<_>>();
    assert!(state.actors.len() >= 3 * firms.len());
    let reference = device.empty(2 * firms.len());
    let cells = SpatialGrid::market(simulation.world.scenario.config()).cells() as usize;
    for good in [Good::Coal, Good::LuxuryClothes] {
        let parameters = simulation.markets_ref().context().first_round_parameters(
            Phase::ProvisionPurchase,
            Market::Consumer(good),
            state.actors.len(),
        )?;
        for stock in [100_000, 0] {
            for &firm in &firms {
                for output in [good, Good::Wood] {
                    state.set(Field::inventory(output), firm, stock);
                }
                state.set(Field::Price, firm, firm as u64 + 1);
                state.set(Field::RetailOpen, firm, stock);
                state.set(Field::Sales, firm, 0);
            }
            simulation.world.write_state(&state.values);
            CompareFirmQuotes::launch_tiled(
                &device,
                Tiling::whole(ITEMS, firms.len(), device.workgroup()),
                |_| CompareFirmQuotesInputLaunch {
                    state: simulation.world.economy.state.buffer_arg(),
                    actors: simulation.world.economy.actors.buffer_arg(),
                    config: simulation.world.economy.config.launch(),
                    tables: simulation.world.economy.config.tables(),
                    spatial: simulation.world.economy.spatial.buffer_arg(),
                    prices: reference.buffer_arg(),
                    parameters: parameters.launch(),
                },
            );
            let indexed = device.read_range(
                &simulation.world.economy.spatial,
                cells + 1 + firms.len(),
                2 * firms.len(),
            )?;
            let direct = device.read(&reference)?;
            let fields = match good {
                Good::Coal => 2,
                _ => 1,
            };
            let prices = |words: &[u32]| {
                words
                    .chunks_exact(2)
                    .flat_map(|pair| pair[..fields].iter().copied())
                    .collect::<Vec<_>>()
            };
            let direct = prices(&direct);
            assert_eq!(prices(&indexed), direct);
            assert_eq!(direct.iter().any(|&price| price > 0), stock > 0);
        }
    }
    Ok(())
}

#[derive(CubeType, CubeLaunch)]
struct BuildTestMasksInput {
    spatial: Words,
    firms: u32,
    #[cube(comptime)]
    market: MarketFlag,
}

struct BuildTestMasks;

#[cube]
impl Kernel for BuildTestMasks {
    type Input = BuildTestMasksInput;

    fn execute(mut input: BuildTestMasksInput, space: &Partitioning) {
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                index_quote_masks(
                    &mut input.spatial,
                    input.firms,
                    comptime!(input.market),
                    &members,
                );
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct SampledOffersInput {
    spatial: Words,
    results: Words,
    firms: u32,
    origin: u32,
    #[cube(comptime)]
    market: MarketFlag,
    #[cube(comptime)]
    source: QuoteSource,
}

struct SampledOffers;

#[cube]
impl Kernel for SampledOffers {
    type Input = SampledOffersInput;

    fn execute(mut input: SampledOffersInput, space: &Partitioning) {
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let start = members.item;
                if start < HOUSEHOLD_SEARCH_SAMPLES {
                    let rotation = QuoteSamples::new(input.firms, input.origin);
                    let samples = min(input.firms, HOUSEHOLD_SEARCH_SAMPLES);
                    let mut next = rotation.next(&input.spatial, start, comptime!(input.source));
                    let mut found = samples;
                    while next < samples && found == samples {
                        let slot = FirmQuotes::new(1, input.firms).offer(rotation.member(next));
                        let mut price = input.spatial.get(offset_word(slot, QuotePair::PRIMARY));
                        if comptime!(input.market == MarketFlag::Consumer(ConsumerMarket::Fuel)) {
                            price |= input.spatial.get(offset_word(slot, QuotePair::SECONDARY));
                        }
                        if price > 0 {
                            found = next;
                        }
                        next = rotation.next(&input.spatial, next + 1, comptime!(input.source));
                    }
                    input.results.set(start, found);
                }
            }
        }
    }
}

#[test]
fn quote_masks_preserve_each_next_funded_sample_and_wrapping_on_gpu() -> Result<()> {
    let device = device(64)?;
    let width = HOUSEHOLD_SEARCH_SAMPLES as usize;
    let masked = device.empty(width);
    let scanned = device.empty(width);
    for (firms, stride) in [
        (0usize, 1),
        (1, 1),
        (31, 257),
        (32, 19),
        (33, 19),
        (127, 19),
        (128, 1),
        (129, 19),
        (193, 19),
    ] {
        let quotes = 2 + firms;
        let mut words = vec![0; quotes + (2 + QUOTE_MASK_WORDS as usize) * firms];
        for market in [ConsumerMarket::Fuel, ConsumerMarket::Luxury] {
            let market = MarketFlag::Consumer(market);
            for member in 0..firms {
                words[quotes + member * 2] = u32::from((member + 1) % stride == 0);
                words[quotes + member * 2 + 1] = u32::from((member + 2) % stride == 0);
            }
            let spatial = device.tensor(&words);
            BuildTestMasks::launch_tiled(
                &device,
                Tiling::whole(ITEMS, firms.max(1), device.workgroup()),
                |_| BuildTestMasksInputLaunch {
                    spatial: spatial.buffer_arg(),
                    firms: firms as u32,
                    market,
                },
            );
            for origin in [0, firms.saturating_sub(1) as u32, u32::MAX] {
                for (source, output) in [
                    (QuoteSource::Masked, &masked),
                    (QuoteSource::Indexed, &scanned),
                ] {
                    SampledOffers::launch_tiled(
                        &device,
                        Tiling::whole(ITEMS, width, device.workgroup()),
                        |_| SampledOffersInputLaunch {
                            spatial: spatial.buffer_arg(),
                            results: output.buffer_arg(),
                            firms: firms as u32,
                            origin,
                            market,
                            source,
                        },
                    );
                }
                assert_eq!(
                    device.read(&masked)?,
                    device.read(&scanned)?,
                    "{firms} firms, {market:?}, stride {stride}, origin {origin}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn deferred_consumer_quantity_preserves_wide_budgets_and_empty_requests_on_gpu() -> Result<()> {
    for good in [Good::Coal, Good::Wood] {
        for case in [SupplyCase::HighCash, SupplyCase::Empty] {
            let mut probe = SearchProbe::new(case, 128, Market::Consumer(good))?;
            probe.state.set(Field::Cash, 0, u64::MAX / 1000);
            probe.state.set(Field::HeatingNeed, 0, u64::from(u32::MAX));
            for firm in 1..probe.state.actors.len() {
                let stock = match case {
                    SupplyCase::Empty => 0,
                    _ => u64::MAX / 1000,
                };
                probe.state.set(Field::inventory(good), firm, stock);
            }
            let outcome = probe.outcome(SearchExecution::SpatialRetail)?;
            assert_ne!(
                outcome.proposal[ProposalLayout::ACTOR],
                NO_ACTOR,
                "{good:?}, {case:?}"
            );
            assert!(
                outcome.proposal[ProposalLayout::QUANTITY_HIGH] > 0,
                "{good:?}, {case:?}"
            );
        }
    }
    Ok(())
}

#[test]
fn spatial_fuel_search_preserves_dispatch_buffers_across_workgroups_on_gpu() -> Result<()> {
    for good in [Good::Coal, Good::Wood] {
        for case in [
            SupplyCase::Capped,
            SupplyCase::Sparse,
            SupplyCase::Empty,
            SupplyCase::Unaffordable,
        ] {
            let mut probe = SearchProbe::new(case, 128, Market::Consumer(good))?;
            let expected = probe.outcome(SearchExecution::SpatialRetail)?;
            let expected_proposals = probe
                .simulation
                .world
                .device
                .read(&probe.simulation.subsystems.economy.market.work.proposals)?;
            let expected_successes = probe.simulation.world.device.read(
                &probe
                    .simulation
                    .subsystems
                    .economy
                    .market
                    .searches
                    .successes,
            )?;
            for workgroup in [32, 64, 128, 256] {
                probe.simulation.world.device.set_workgroup(workgroup)?;
                assert_eq!(
                    probe.actor_outcome(
                        SearchExecution::SpatialRetail,
                        workgroup,
                        CacheRefresh::Reset,
                        0
                    )?,
                    expected,
                    "{good:?}, {case:?}, workgroup {workgroup}",
                );
                assert_eq!(
                    probe
                        .simulation
                        .world
                        .device
                        .read(&probe.simulation.subsystems.economy.market.work.proposals)?,
                    expected_proposals,
                    "{good:?}, {case:?}, workgroup {workgroup}, proposals",
                );
                assert_eq!(
                    probe.simulation.world.device.read(
                        &probe
                            .simulation
                            .subsystems
                            .economy
                            .market
                            .searches
                            .successes
                    )?,
                    expected_successes,
                    "{good:?}, {case:?}, workgroup {workgroup}, successes",
                );
            }
        }
    }
    Ok(())
}
