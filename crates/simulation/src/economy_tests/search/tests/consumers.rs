use super::*;
use bad_econ_compute::{system, system::Tiling};
use bad_econ_economy::market::search::quotes::{
    FirmQuotes, QUOTE_BLOCK, QUOTE_MASK_WORDS, QuotePair, QuoteSamples,
};
use bad_econ_economy::spatial::{SpatialIndexLayout, SpatialSegment};
use bad_econ_world::tables::{actor, firm};

const FUEL_ROTATION_WIDTH: usize = HOUSEHOLD_SEARCH_SAMPLES as usize;

#[derive(CubeType, CubeLaunch)]
struct FuelRotationInput {
    cases: Words,
    members: Words,
}

#[system(threads)]
fn fuel_rotation_check(input: Config<FuelRotationInput>, members: Members) {
    let mut input = input.value;
    let index = members.item;
    if index < input.cases.len() / 3 {
        let length = input.cases.get(index * 3);
        let day = input.cases.get(index * 3 + 1);
        let household = input.cases.get(index * 3 + 2);
        let rotation = QuoteSamples::new(length, day + household);
        let samples = min(length, HOUSEHOLD_SEARCH_SAMPLES);
        for sample in 0..samples {
            let offset = sample * (length / samples) + sample * (length % samples) / samples;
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
        dispatch::<_, FuelRotationInput>(
            &device,
            fuel_rotation_check,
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
struct FirmOffersInput {
    state: Words,
    actors: ActorTable,
    config: EconomyConfig,
    tables: MarketTables,
    spatial: Words,
    prices: Words,
    parameters: EconomyParameters,
}

#[system(threads)]
#[access(reads(
    Actor::basic_output_ticks,
    Actor::enterprise_model,
    Actor::enterprise_status,
    Actor::food_need,
    Actor::grain_quote,
    Actor::grain_reserve,
    Actor::inventory,
    Actor::labor_minutes,
    Actor::living_members,
    Actor::output_ticks,
    Actor::pipeline,
    Actor::price,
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
fn firm_offers(input: Config<FirmOffersInput>, members: Members) {
    let mut input = input.value;
    let economy = EconomyView::new(&input.state, &input.actors, &input.config);
    let firms = SpatialView::new(&input.spatial, &input.config);
    let member = members.item;
    if member < firms.firm_count() {
        let actor = firms.firm(member);
        let quote = comptime!(QuotePair::WORDS as u32) * member;
        match comptime!(input.parameters.market) {
            MarketFlag::Consumer(ConsumerMarket::Fuel) => {
                input.prices.set(
                    offset_word(quote, QuotePair::PRIMARY),
                    pricing::offer_price(&input.tables, &economy, actor, good_word(Good::Coal)),
                );
                input.prices.set(
                    offset_word(quote, QuotePair::SECONDARY),
                    pricing::offer_price(&input.tables, &economy, actor, good_word(Good::Wood)),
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

#[test]
fn indexed_quotes_refresh_from_funded_suppliers_on_gpu() -> Result<()> {
    let scenario = Scenario::industrial(3000, 42, Experiment::Baseline)?;
    let device = device(64)?;
    let mut state = scenario.initial()?;
    let simulation = Simulation::new(scenario, device.clone())?;
    let firms = state.actors.firm_indices().collect::<Vec<_>>();
    assert!(state.actors.len() >= 3 * firms.len());
    let reference = device.empty(2 * firms.len());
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
            let index = SearchLaunch::new(&simulation).input(
                SearchStage::IndexQuotes,
                parameters,
                StatusReset::Active,
            );
            SearchInputLaunch {
                program: SearchProgram {
                    quotes: QuoteSource::Indexed,
                    ..index.program
                },
                ..index
            }
            .launch(
                &simulation.world.hosted()?,
                Tiling::whole(
                    ITEMS,
                    firms.len().div_ceil(QUOTE_BLOCK as usize) * device.workgroup() as usize,
                    device.workgroup(),
                ),
            );
            dispatch::<_, FirmOffersInput>(
                &device,
                firm_offers,
                Tiling::whole(ITEMS, firms.len(), device.workgroup()),
                |_| FirmOffersInputLaunch {
                    state: simulation.world.economy.state.buffer_arg(),
                    actors: simulation.world.economy.actors.buffer_arg(),
                    config: simulation.world.economy.config.launch(),
                    tables: simulation.world.economy.config.tables(),
                    spatial: simulation.world.economy.spatial.buffer_arg(),
                    prices: reference.buffer_arg(),
                    parameters: parameters.launch(),
                },
            );
            let indexed =
                device.read_range(&simulation.world.economy.spatial, 0, 2 * firms.len())?;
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

#[system(threads)]
fn sampled_offers(input: Config<SampledOffersInput>, members: Members) {
    let mut input = input.value;
    let start = members.item;
    if start < HOUSEHOLD_SEARCH_SAMPLES {
        let rotation = QuoteSamples::new(input.firms, input.origin);
        let samples = min(input.firms, HOUSEHOLD_SEARCH_SAMPLES);
        let mut next = rotation.next(&input.spatial, start, comptime!(input.source));
        let mut found = samples;
        while next < samples && found == samples {
            let slot = FirmQuotes::new(input.firms).offer(rotation.member(next));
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

#[test]
fn quote_masks_preserve_each_next_funded_sample_and_wrapping_on_gpu() -> Result<()> {
    let device = device(64)?;
    let mut config = Scenario::industrial(3000, 42, Experiment::Baseline)?
        .config()
        .clone();
    config.search_radius = config.map_size;
    let simulation = Simulation::new(Scenario::new(config)?, device.clone())?;
    let count = simulation.world.metadata.actors.len();
    let layout = SpatialIndexLayout::new(simulation.world.scenario.config(), count);
    assert_eq!(layout.cells(), 1);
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
        let mut words = vec![0; layout.words()];
        words[layout.segment(SpatialSegment::Firms) + layout.cells()] = firms as u32;
        assert!((QuotePair::WORDS + QUOTE_MASK_WORDS as usize) * firms <= layout.segment_words());
        for good in [Good::Coal, Good::LuxuryClothes] {
            let parameters = simulation.markets_ref().context().first_round_parameters(
                Phase::ProvisionPurchase,
                Market::Consumer(good),
                count,
            )?;
            let market = parameters.market;
            for member in 0..firms {
                words[member * 2] = u32::from((member + 1) % stride == 0);
                words[member * 2 + 1] = u32::from((member + 2) % stride == 0);
            }
            let spatial = device.tensor(&words);
            let masks = SearchLaunch::new(&simulation).input(
                SearchStage::MaskQuotes,
                parameters,
                StatusReset::Active,
            );
            SearchInputLaunch {
                spatial: spatial.buffer_arg(),
                program: SearchProgram {
                    quotes: QuoteSource::Masked,
                    ..masks.program
                },
                ..masks
            }
            .launch(
                &simulation.world.hosted()?,
                Tiling::whole(ITEMS, firms.max(1), device.workgroup()),
            );
            for origin in [0, firms.saturating_sub(1) as u32, u32::MAX] {
                for (source, output) in [
                    (QuoteSource::Masked, &masked),
                    (QuoteSource::Indexed, &scanned),
                ] {
                    dispatch::<_, SampledOffersInput>(
                        &device,
                        sampled_offers,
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
