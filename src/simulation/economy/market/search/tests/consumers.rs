use super::*;
use crate::simulation::storage::flags::{COMPLETED_WORD, FAULT_KINDS, FAULT_WORD};
use crate::simulation::system::Partitioning;

const FUEL_ROTATION_WIDTH: usize = HOUSEHOLD_SEARCH_SAMPLES as usize;

#[derive(CubeType, CubeLaunch)]
struct FuelRotationInput {
    cases: Box<[u32]>,
    members: Box<[u32]>,
}

#[derive(CubeType)]
struct FuelRotationTiles {
    cases: Words,
    members: Words,
}

#[cube]
impl FuelRotationTiles {
    fn of(input: FuelRotationInput) -> FuelRotationTiles {
        FuelRotationTiles {
            cases: Words::buffer(&input.cases),
            members: Words::buffer(&input.members),
        }
    }
}

struct FuelRotationCheck;

#[cube]
impl Kernel for FuelRotationCheck {
    type Input = FuelRotationInput;

    fn execute(input: FuelRotationInput, space: &Partitioning) {
        let mut input = FuelRotationTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let index = members.item;
                if index < input.cases.len() / 3 {
                    let length = input.cases.get(index * 3);
                    let day = input.cases.get(index * 3 + 1);
                    let household = input.cases.get(index * 3 + 2);
                    let rotation = pricing::QuoteSamples::new(length, day + household);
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
            Tiling::whole(ITEMS, count, device.workgroup),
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
    state: Box<[u32]>,
    actors: Box<[u32]>,
    config: EconomySettings,
    tables: MarketTables,
    spatial: Box<[u32]>,
    prices: Box<[u32]>,
    parameters: EconomyParameters,
}

#[derive(CubeType)]
struct CompareFirmQuotesTiles {
    state: Words,
    actors: ActorTable,
    config: EconomyConfig,
    tables: MarketTables,
    spatial: Words,
    prices: Words,
    parameters: EconomyParameters,
}

#[cube]
impl CompareFirmQuotesTiles {
    fn of(input: CompareFirmQuotesInput) -> CompareFirmQuotesTiles {
        CompareFirmQuotesTiles {
            state: Words::buffer(&input.state),
            actors: ActorTable::buffer(&input.actors),
            config: EconomyConfig::of(input.config),
            tables: input.tables,
            spatial: Words::buffer(&input.spatial),
            prices: Words::buffer(&input.prices),
            parameters: input.parameters,
        }
    }
}

struct CompareFirmQuotes;

#[cube]
impl Kernel for CompareFirmQuotes {
    type Input = CompareFirmQuotesInput;

    fn execute(input: CompareFirmQuotesInput, space: &Partitioning) {
        let mut input = CompareFirmQuotesTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let economy = EconomyView::new(&input.state, &input.actors, &input.config);
                pricing::index_offer_prices(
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
                    let quote = comptime!(pricing::QuotePair::WORDS as u32) * member;
                    match comptime!(input.parameters.market) {
                        MarketFlag::Consumer(ConsumerMarket::Fuel) => {
                            input.prices.set(
                                offset_word(quote, pricing::QuotePair::PRIMARY),
                                pricing::offer_price(
                                    &input.tables,
                                    &economy,
                                    actor,
                                    good_word(Good::Coal),
                                ),
                            );
                            input.prices.set(
                                offset_word(quote, pricing::QuotePair::SECONDARY),
                                pricing::offer_price(
                                    &input.tables,
                                    &economy,
                                    actor,
                                    good_word(Good::Wood),
                                ),
                            );
                        }
                        _ => input.prices.set(
                            offset_word(quote, pricing::QuotePair::PRIMARY),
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
    let cells = SpatialGrid::market(simulation.scenario.config()).cells() as usize;
    for good in [Good::Coal, Good::LuxuryClothes] {
        let parameters = simulation.parameters(
            Phase::ProvisionPurchase,
            Market::Consumer(good),
            0,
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
            device.write(
                &simulation.economy.state,
                bytemuck::cast_slice(&encode(&state.values)),
            );
            CompareFirmQuotes::launch_tiled(
                &device,
                Tiling::whole(ITEMS, firms.len(), device.workgroup),
                |_| CompareFirmQuotesInputLaunch {
                    state: simulation.economy.state.buffer_arg(),
                    actors: simulation.economy.actors.buffer_arg(),
                    config: simulation.economy.config.launch(),
                    tables: simulation.economy.config.tables(),
                    spatial: simulation.economy.spatial.buffer_arg(),
                    prices: reference.buffer_arg(),
                    parameters: parameters.launch(),
                },
            );
            let indexed = device.read_range(
                &simulation.economy.spatial,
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
    spatial: Box<[u32]>,
    firms: u32,
    #[cube(comptime)]
    market: MarketFlag,
}

#[derive(CubeType)]
struct BuildTestMasksTiles {
    spatial: Words,
    firms: u32,
    #[cube(comptime)]
    market: MarketFlag,
}

#[cube]
impl BuildTestMasksTiles {
    fn of(input: BuildTestMasksInput) -> BuildTestMasksTiles {
        BuildTestMasksTiles {
            spatial: Words::buffer(&input.spatial),
            firms: input.firms,
            market: comptime!(input.market),
        }
    }
}

struct BuildTestMasks;

#[cube]
impl Kernel for BuildTestMasks {
    type Input = BuildTestMasksInput;

    fn execute(input: BuildTestMasksInput, space: &Partitioning) {
        let mut input = BuildTestMasksTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                pricing::index_quote_masks(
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
    spatial: Box<[u32]>,
    results: Box<[u32]>,
    firms: u32,
    origin: u32,
    #[cube(comptime)]
    market: MarketFlag,
    #[cube(comptime)]
    source: QuoteSource,
}

#[derive(CubeType)]
struct SampledOffersTiles {
    spatial: Words,
    results: Words,
    firms: u32,
    origin: u32,
    #[cube(comptime)]
    market: MarketFlag,
    #[cube(comptime)]
    source: QuoteSource,
}

#[cube]
impl SampledOffersTiles {
    fn of(input: SampledOffersInput) -> SampledOffersTiles {
        SampledOffersTiles {
            spatial: Words::buffer(&input.spatial),
            results: Words::buffer(&input.results),
            firms: input.firms,
            origin: input.origin,
            market: comptime!(input.market),
            source: comptime!(input.source),
        }
    }
}

struct SampledOffers;

#[cube]
impl Kernel for SampledOffers {
    type Input = SampledOffersInput;

    fn execute(input: SampledOffersInput, space: &Partitioning) {
        let mut input = SampledOffersTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let start = members.item;
                if start < HOUSEHOLD_SEARCH_SAMPLES {
                    let rotation = pricing::QuoteSamples::new(input.firms, input.origin);
                    let samples = min(input.firms, HOUSEHOLD_SEARCH_SAMPLES);
                    let mut next = rotation.next(&input.spatial, start, comptime!(input.source));
                    let mut found = samples;
                    while next < samples && found == samples {
                        let slot =
                            pricing::FirmQuotes::new(1, input.firms).offer(rotation.member(next));
                        let mut price = input
                            .spatial
                            .get(offset_word(slot, pricing::QuotePair::PRIMARY));
                        if comptime!(input.market == MarketFlag::Consumer(ConsumerMarket::Fuel)) {
                            price |= input
                                .spatial
                                .get(offset_word(slot, pricing::QuotePair::SECONDARY));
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
                Tiling::whole(ITEMS, firms.max(1), device.workgroup),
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
                        Tiling::whole(ITEMS, width, device.workgroup),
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
fn bounded_household_search_rotates_samples_and_repeats_on_gpu() -> Result<()> {
    for day in [0, 1] {
        let mut probe = SearchProbe::new(SupplyCase::Empty, day, Market::Household)?;
        for firm in 1..=SUPPLIERS as usize {
            probe.state.set(Field::Price, firm, 0);
        }
        probe.state.set(Field::Bread, 10, 100);
        probe.state.set(Field::Price, 10, 1);
        let expected = match day {
            0 => NO_ACTOR,
            _ => 10,
        };
        for execution in [
            SearchExecution::Serial,
            SearchExecution::Shared,
            SearchExecution::Plane,
            SearchExecution::ScalarHousehold,
        ] {
            let first = probe.outcome(execution)?;
            assert_eq!(first.proposal[ProposalLayout::ACTOR], expected);
            assert_eq!(first, probe.outcome(execution)?);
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
            let expected = probe.outcome(SearchExecution::Serial)?;
            assert_ne!(expected.proposal[ProposalLayout::ACTOR], NO_ACTOR);
            assert!(expected.proposal[ProposalLayout::QUANTITY_HIGH] > 0);
            for execution in [
                SearchExecution::Shared,
                SearchExecution::Plane,
                SearchExecution::ScalarFuel,
                SearchExecution::SpatialFuel,
            ] {
                assert_eq!(
                    probe.outcome(execution)?,
                    expected,
                    "{good:?}, {case:?}, {execution:?}",
                );
            }
        }
    }
    Ok(())
}

#[test]
fn scalar_fuel_search_preserves_partial_dispatch_buffers_and_rotated_suppliers_on_gpu() -> Result<()>
{
    for good in [Good::Coal, Good::Wood] {
        for case in [
            SupplyCase::Capped,
            SupplyCase::Sparse,
            SupplyCase::Empty,
            SupplyCase::Unaffordable,
        ] {
            let mut probe = SearchProbe::new(case, 128, Market::Consumer(good))?;
            let expected = probe.outcome(SearchExecution::Shared)?;
            let expected_proposals = probe
                .simulation
                .device
                .read(&probe.simulation.market.work.proposals)?;
            let expected_successes = probe
                .simulation
                .device
                .read(&probe.simulation.market.searches.successes)?;
            for workgroup in [32, 64, 128, 256] {
                probe.simulation.device.workgroup = workgroup;
                assert_eq!(
                    probe.actor_outcome(
                        SearchExecution::ScalarFuel,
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
                        .device
                        .read(&probe.simulation.market.work.proposals)?,
                    expected_proposals,
                    "{good:?}, {case:?}, workgroup {workgroup}, proposals",
                );
                assert_eq!(
                    probe
                        .simulation
                        .device
                        .read(&probe.simulation.market.searches.successes)?,
                    expected_successes,
                    "{good:?}, {case:?}, workgroup {workgroup}, successes",
                );
            }
        }
        for case in [SupplyCase::Sparse, SupplyCase::Empty] {
            for day in [31, 1024, 2176] {
                let probe = SearchProbe::with_suppliers(case, day, Market::Consumer(good), 2177)?;
                let expected = probe.outcome(SearchExecution::Serial)?;
                for execution in [
                    SearchExecution::Shared,
                    SearchExecution::Plane,
                    SearchExecution::ScalarFuel,
                    SearchExecution::SpatialFuel,
                ] {
                    assert_eq!(
                        probe.outcome(execution)?,
                        expected,
                        "{good:?}, {case:?}, day {day}, {execution:?}",
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn filtered_empty_consumer_orders_preserve_state_feedback_and_diagnostics_on_gpu() -> Result<()> {
    #[derive(Clone, Copy, Debug)]
    enum Orders {
        Empty,
        Mixed,
        Wide,
        BuyerOverflow,
        SellerOverflow,
    }

    let households = 137usize;
    let scenario = Scenario::industrial(households as u32, 42, Experiment::Baseline)?;
    let device = device(64)?;
    for orders in [
        Orders::Empty,
        Orders::Mixed,
        Orders::Wide,
        Orders::BuyerOverflow,
        Orders::SellerOverflow,
    ] {
        let good = match orders {
            Orders::Wide => Good::Coal,
            _ => Good::Linen,
        };
        let mut state = scenario.initial()?;
        let cash = match orders {
            Orders::Wide => u64::MAX,
            _ => 1_000_000,
        };
        let heating = match orders {
            Orders::Wide => u64::from(u32::MAX),
            _ => 9,
        };
        let purchased = match orders {
            Orders::BuyerOverflow => u64::MAX,
            _ => 0,
        };
        for actor in 0..households {
            for (field, value) in [
                (Field::LivingMembers, 3),
                (Field::FoodNeed, 3),
                (Field::NutritionNeed, 3),
                (Field::FoodPrice, 1),
                (Field::Bread, 100_000),
                (Field::inventory(good), 0),
                (Field::Wood, 0),
                (Field::Cash, cash),
                (Field::HeatingNeed, heating),
                (Field::Purchased, purchased),
            ] {
                state.set(field, actor, value);
            }
        }
        let peers = state
            .actors
            .firm_indices()
            .filter(|&peer| {
                state.get(Field::EnterpriseModel, peer)
                    == crate::domain::enterprise::EnterpriseModel::Store as u64
            })
            .collect::<Vec<_>>();
        assert!(!peers.is_empty());
        let quote = match orders {
            Orders::SellerOverflow => 1_000,
            _ => 1,
        };
        let till = match orders {
            Orders::SellerOverflow => u64::MAX,
            _ => 1000,
        };
        let field = scenario.fields() - crate::domain::RetailAccount::FIELDS + good as usize - 1;
        for peer in households..state.actors.len() {
            state.set(Field::inventory(good), peer, 0);
            state.set(Field::Wood, peer, 0);
            state.values[field * scenario.actors() + peer] = quote;
            state.set(Field::RetailOpen, peer, 3);
            state.set(Field::Price, peer, quote);
            state.set(Field::Sales, peer, 0);
            state.set(Field::Cash, peer, till);
        }
        if let Orders::Mixed = orders {
            state.set(Field::inventory(good), peers[0], 3);
        }
        let initialize = || -> Result<Simulation> {
            let simulation = Simulation::new(scenario.clone(), device.clone())?;
            simulation.device.write(
                &simulation.economy.state,
                bytemuck::cast_slice(&encode(&state.values)),
            );
            Ok(simulation)
        };
        let mut full = initialize()?;
        let mut filtered = initialize()?;
        let mut removed = 0u32;
        for round in 0..4 {
            full.clock.matching_round = round;
            filtered.clock.matching_round = round;
            let mut full_evidence = crate::domain::PhaseEvidence::default();
            let mut filtered_evidence = crate::domain::PhaseEvidence::default();
            let reference = full
                .device_market(
                    Market::Consumer(good),
                    Phase::ProvisionPurchase,
                    Trace::Record,
                    &mut full_evidence,
                )
                .and_then(|_| full.fault_check());
            let actual = filtered
                .device_market(
                    Market::Consumer(good),
                    Phase::ProvisionPurchase,
                    Trace::Discard,
                    &mut filtered_evidence,
                )
                .and_then(|_| filtered.fault_check());
            assert_eq!(
                actual.is_err(),
                reference.is_err(),
                "{orders:?}, round {round}"
            );
            let expected = device.read_range(&full.economy.control, 0, CONTROL_WORDS)?;
            let observed = device.read_range(&filtered.economy.control, 0, CONTROL_WORDS)?;
            let faults = match orders {
                Orders::BuyerOverflow | Orders::SellerOverflow => {
                    FaultFlags::ARITHMETIC_OVERFLOW.bits()
                }
                _ => 0,
            };
            assert_eq!(
                FaultFlags::read(&expected)?.bits(),
                faults,
                "{orders:?}, round {round}"
            );
            assert_eq!(reference.is_err(), faults != 0, "{orders:?}, round {round}");
            assert_eq!(
                &observed[..=COMPLETED_WORD],
                &expected[..=COMPLETED_WORD],
                "{orders:?}, round {round}"
            );
            assert_eq!(
                device.read(&filtered.economy.state)?,
                device.read(&full.economy.state)?,
                "{orders:?}, round {round}"
            );
            let expected_feedback = device.read(&full.market.work.feedback)?;
            let actual_feedback = device.read(&filtered.market.work.feedback)?;
            assert_eq!(
                actual_feedback[FAULT_WORD..FAULT_WORD + FAULT_KINDS],
                expected_feedback[FAULT_WORD..FAULT_WORD + FAULT_KINDS]
            );
            assert_eq!(
                &actual_feedback[CONTROL_WORDS..],
                &expected_feedback[CONTROL_WORDS..],
                "{orders:?}, round {round}"
            );
            removed += expected[CONSTRUCTED_EVENTS_WORD] - observed[CONSTRUCTED_EVENTS_WORD];
            if let (Orders::Wide, 3) = (orders, round) {
                assert_eq!(
                    device.read_range(&filtered.economy.control, orders::WIDE_ORDERS_WORD, 1)?,
                    [1]
                );
                assert_eq!(
                    observed[CONSTRUCTED_EVENTS_WORD],
                    expected[CONSTRUCTED_EVENTS_WORD]
                );
            }
        }
        if let Orders::Empty | Orders::Mixed = orders {
            assert!(removed > 0, "{orders:?}");
        }
    }
    Ok(())
}
