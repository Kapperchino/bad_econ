use super::*;
use crate::simulation::system::{Partitioning, Tiling};

#[derive(CubeType, CubeLaunch)]
struct SelectSupplierStrideInput {
    lengths: Box<[u32]>,
    strides: Box<[u32]>,
}

#[derive(CubeType)]
struct SelectSupplierStrideTiles {
    lengths: Words,
    strides: Words,
}

#[cube]
impl SelectSupplierStrideTiles {
    fn of(input: SelectSupplierStrideInput) -> SelectSupplierStrideTiles {
        SelectSupplierStrideTiles {
            lengths: Words::buffer(&input.lengths),
            strides: Words::buffer(&input.strides),
        }
    }
}

struct SelectSupplierStride;

#[cube]
impl Kernel for SelectSupplierStride {
    type Input = SelectSupplierStrideInput;

    fn execute(input: SelectSupplierStrideInput, space: &Partitioning) {
        let mut input = SelectSupplierStrideTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let length = input.lengths.get(members.group);
                let offset = members.unit % max(length / 2, 1);
                input
                    .strides
                    .set(members.item, coprime_stride(length, offset));
            }
        }
    }
}

#[test]
fn supplier_strides_match_the_first_coprime_candidate_on_gpu() -> Result<()> {
    let workgroup = 128;
    let device = device(workgroup)?;
    let lengths = (2..=256)
        .chain([1024, 104_729, 1_000_000, 16_777_216, 1_000_000_000])
        .collect::<Vec<u32>>();
    let strides = device.empty(lengths.len() * workgroup as usize);
    let length_buffer = device.tensor(&lengths);
    SelectSupplierStride::launch_tiled(
        &device,
        Tiling::whole(ITEMS, lengths.len() * workgroup as usize, workgroup),
        |_| SelectSupplierStrideInputLaunch {
            lengths: length_buffer.buffer_arg(),
            strides: strides.buffer_arg(),
        },
    );
    let actual = device.read(&strides)?;
    for (length, strides) in lengths
        .into_iter()
        .zip(actual.chunks_exact(workgroup as usize))
    {
        for (lane, &stride) in strides.iter().enumerate() {
            let offset = lane as u32 % (length / 2);
            let expected = (length / 2 + offset..=length).find(|&candidate| {
                let mut divisor = candidate;
                let mut remainder = length;
                while remainder != 0 {
                    (divisor, remainder) = (remainder, divisor % remainder);
                }
                divisor == 1
            });
            assert_eq!(Some(stride), expected, "length {length}, offset {offset}");
        }
    }
    Ok(())
}

#[test]
fn grain_firm_index_preserves_rotated_full_partial_and_empty_offers_on_gpu() -> Result<()> {
    for case in [
        SupplyCase::Capped,
        SupplyCase::Sparse,
        SupplyCase::Empty,
        SupplyCase::Unaffordable,
        SupplyCase::RetailSold,
    ] {
        let mut probe = SearchProbe::with_suppliers(case, 0, Market::Input(Good::Grain), 257)?;
        probe.state.set(Field::FoodNeed, 1, 10);
        probe.state.set(Field::InputTicks, 1, 1000);
        for rotation in [0, 13, 128, 256] {
            probe.parameters.settlement_rotation = rotation;
            for buyer in [0, 1] {
                let result = |mode| probe.actor_outcome(mode, 32, CacheRefresh::Reset, buyer);
                assert_eq!(
                    result(SearchExecution::Grain)?,
                    result(SearchExecution::Plane)?,
                    "{case:?}, buyer {buyer}, rotation {rotation}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn sparse_grain_dealers_preserve_rotated_quota_partial_and_empty_offers_on_gpu() -> Result<()> {
    let mut probe =
        SearchProbe::with_suppliers(SupplyCase::Capped, 0, Market::Input(Good::Grain), 8193)?;
    let simulation = &probe.simulation;
    let mut spatial = simulation.device.read(&simulation.economy.spatial)?;
    spatial[2] = 0;
    simulation
        .device
        .write(&simulation.economy.spatial, &spatial);
    probe.state.set(Field::GrainQuote, 0, 4);
    probe.state.set(Field::EnterpriseModel, 1, 1);
    probe.state.set(Field::Cash, 1, 16);
    probe.state.set(Field::FoodNeed, 1, 20);
    for (stock, target) in [(20, 1), (2, 1000), (0, 1000)] {
        probe.state.set(Field::InputTicks, 1, target);
        for seller in 2..probe.state.actors.len() {
            probe.state.set(Field::Grain, seller, stock);
        }
        for rotation in [0, 510] {
            probe.parameters.settlement_rotation = rotation;
            let result = |mode| probe.actor_outcome(mode, 32, CacheRefresh::Reset, 1);
            assert_eq!(
                result(SearchExecution::Grain)?,
                result(SearchExecution::Plane)?,
                "stock {stock}, input {target}, rotation {rotation}"
            );
        }
    }
    Ok(())
}

#[test]
fn funded_stock_search_preserves_wide_price_division_and_overflow_fallback_on_gpu() -> Result<()> {
    for price in [5_001, u32::MAX - 1] {
        let mut probe = SearchProbe::new(SupplyCase::HighCash, 0, Market::Input(Good::Bread))?;
        probe.state.set(Field::Cash, 0, u64::MAX);
        probe.state.set(Field::FoodNeed, 0, u64::from(u32::MAX));
        for supplier in 1..=SUPPLIERS as usize {
            probe.state.set(Field::Bread, supplier, u64::MAX);
            probe.state.set(Field::Price, supplier, u64::from(price));
        }
        let coverage = 2 * probe.simulation.economy.config.coverage;
        let expected = (u64::from(u32::MAX) * u64::from(coverage)).min(u64::MAX / u64::from(price));
        for execution in [
            SearchExecution::Plane,
            SearchExecution::Shared,
            SearchExecution::Cached,
        ] {
            let outcome = probe.outcome(execution)?;
            assert_ne!(outcome.proposal[ProposalLayout::ACTOR], NO_ACTOR);
            let quantity = u64::from(outcome.proposal[ProposalLayout::QUANTITY_LOW])
                | (u64::from(outcome.proposal[ProposalLayout::QUANTITY_HIGH]) << 32);
            assert_eq!(quantity, expected, "price {price}, execution {execution:?}");
            assert_eq!(outcome.faults, 0);
        }
    }
    Ok(())
}

#[test]
fn indexed_bread_minimum_quotes_preserve_zero_targets_empty_offers_and_cash_boundaries_on_gpu()
-> Result<()> {
    #[derive(Clone, Copy, Debug)]
    enum SupplyStock {
        Stocked,
        Empty,
        Mixed,
    }

    struct CashBoundary {
        quote: u32,
        cash: u64,
    }

    for stock in [SupplyStock::Stocked, SupplyStock::Empty, SupplyStock::Mixed] {
        for boundary in [
            CashBoundary { quote: 8, cash: 0 },
            CashBoundary { quote: 8, cash: 7 },
            CashBoundary { quote: 8, cash: 8 },
            CashBoundary {
                quote: 8,
                cash: u64::from(u32::MAX) + 8,
            },
            CashBoundary {
                quote: u32::MAX,
                cash: u64::from(u32::MAX) - 1,
            },
            CashBoundary {
                quote: u32::MAX,
                cash: u64::from(u32::MAX),
            },
            CashBoundary {
                quote: u32::MAX,
                cash: u64::MAX,
            },
        ] {
            for wanted in [3, u32::MAX] {
                let mut probe =
                    SearchProbe::new(SupplyCase::Capped, 127, Market::Input(Good::Bread))?;
                probe.state.set(Field::InputTicks, 1, 0);
                probe.state.set(Field::FoodNeed, 1, u64::from(wanted));
                probe.state.set(Field::Cash, 1, boundary.cash);
                for supplier in 1..=SUPPLIERS as usize {
                    let amount = match (stock, supplier) {
                        (_, 1) | (SupplyStock::Empty, _) | (SupplyStock::Mixed, 2) => 0,
                        _ => 100,
                    };
                    let quote = match (stock, supplier) {
                        (_, 1 | 3) => 0,
                        (SupplyStock::Mixed, 2) => boundary.quote,
                        (SupplyStock::Mixed, _) => boundary.quote.saturating_add(9),
                        _ => boundary.quote,
                    };
                    probe.state.set(Field::Bread, supplier, amount);
                    probe.state.set(Field::Price, supplier, u64::from(quote));
                }
                let expected =
                    probe.actor_outcome(SearchExecution::Plane, 32, CacheRefresh::Reset, 1)?;
                for workgroup in [32, 256] {
                    let actual = probe.actor_outcome(
                        SearchExecution::Cached,
                        workgroup,
                        CacheRefresh::Reset,
                        1,
                    )?;
                    assert_eq!(
                        actual, expected,
                        "stock {stock:?}, quote {}, cash {}, wanted {wanted}, workgroup {workgroup}",
                        boundary.quote, boundary.cash
                    );
                    assert_eq!(
                        probe.simulation.device.read_range(
                            &probe.simulation.economy.control,
                            MINIMUM_QUOTE_WORD,
                            1
                        )?[0],
                        boundary.quote,
                    );
                    if boundary.cash < u64::from(boundary.quote) {
                        assert_eq!(actual.proposal[ProposalLayout::ACTOR], NO_ACTOR);
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn indexed_partial_input_search_preserves_quantities_ties_and_wide_targets_on_gpu() -> Result<()> {
    #[derive(Clone, Copy, Debug)]
    enum PartialInputOffers {
        Ranked,
        Tied,
    }

    for offers in [PartialInputOffers::Ranked, PartialInputOffers::Tied] {
        for rotation in [0, 31, 128, SUPPLIERS - 1] {
            for input_ticks in [1000, u32::MAX] {
                let mut probe =
                    SearchProbe::new(SupplyCase::Capped, rotation, Market::Input(Good::Bread))?;
                probe.state.set(Field::FoodNeed, 1, u64::from(input_ticks));
                probe
                    .state
                    .set(Field::InputTicks, 1, u64::from(input_ticks));
                probe
                    .state
                    .set(Field::Cash, 1, u64::from(u32::MAX) + 10_000);
                let capacity = match input_ticks {
                    u32::MAX => 2,
                    _ => 1,
                };
                let mut actor = probe.state.actors.at(1);
                actor.capacity = capacity;
                probe.state.actors.set(1, actor);
                let mut actors = probe
                    .simulation
                    .device
                    .read(&probe.simulation.economy.actors)?;
                actors[ActorLayout::CAPACITY * probe.state.actors.len() + 1] = capacity;
                probe
                    .simulation
                    .device
                    .write(&probe.simulation.economy.actors, &actors);
                for supplier in 1..=SUPPLIERS as usize {
                    let stock = match supplier {
                        8 | 97 | 257 => 200,
                        _ => (supplier % 7) as u64,
                    };
                    let quote = match offers {
                        PartialInputOffers::Ranked => (1 + supplier % 11) as u64,
                        PartialInputOffers::Tied => 1,
                    };
                    probe.state.set(Field::Bread, supplier, stock);
                    probe.state.set(Field::Price, supplier, quote);
                }
                let expected =
                    probe.actor_outcome(SearchExecution::Plane, 32, CacheRefresh::Reset, 1)?;
                let chosen = expected.proposal[ProposalLayout::ACTOR];
                match offers {
                    PartialInputOffers::Ranked => assert_eq!(chosen, 257),
                    PartialInputOffers::Tied => assert!([8, 97, 257].contains(&chosen)),
                }
                assert_eq!(expected.proposal[ProposalLayout::QUANTITY_LOW], 200);
                assert_eq!(expected.proposal[ProposalLayout::QUANTITY_HIGH], 0);
                for workgroup in [32, 64, 256] {
                    assert_eq!(
                        probe.actor_outcome(
                            SearchExecution::Cached,
                            workgroup,
                            CacheRefresh::Reset,
                            1
                        )?,
                        expected,
                        "offers {offers:?}, rotation {rotation}, input {input_ticks}, workgroup {workgroup}",
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn cached_bread_suppliers_preserve_rotations_stock_and_affordability_on_gpu() -> Result<()> {
    for (case, day) in [
        (SupplyCase::Retail, 0),
        (SupplyCase::Sparse, 1),
        (SupplyCase::DistantStock, 19),
        (SupplyCase::DistantEmpty, SUPPLIERS - 1),
    ] {
        let probe = SearchProbe::new(case, day, Market::Input(Good::Bread))?;
        assert_eq!(
            probe.outcome(SearchExecution::Cached)?,
            probe.outcome(SearchExecution::Plane)?,
            "{case:?} day {day}",
        );
    }
    Ok(())
}

#[test]
fn cooperative_market_search_preserves_serial_search_and_shared_fallback_on_gpu() -> Result<()> {
    let cases = [
        SupplyCase::Capped,
        SupplyCase::Sparse,
        SupplyCase::Empty,
        SupplyCase::Unaffordable,
        SupplyCase::MixedAffordability,
        SupplyCase::Retail,
        SupplyCase::RetailSold,
        SupplyCase::Free,
        SupplyCase::HighCash,
        SupplyCase::DistantStock,
        SupplyCase::DistantEmpty,
    ];
    for market in [
        Market::Household,
        Market::Input(Good::Grain),
        Market::Consumer(Good::Linen),
        Market::Consumer(Good::Glass),
        Market::Consumer(Good::Coal),
        Market::Consumer(Good::Wood),
    ] {
        for (index, case) in cases.into_iter().enumerate() {
            let suppliers = match (market, case) {
                (
                    Market::Household,
                    SupplyCase::Sparse | SupplyCase::Empty | SupplyCase::DistantEmpty,
                ) => 2177,
                _ => SUPPLIERS,
            };
            let day = [0, 128, suppliers - 1][index % 3];
            let mut probe = SearchProbe::with_suppliers(case, day, market, suppliers)?;
            if let (Market::Input(Good::Grain), SupplyCase::Capped) = (market, case) {
                for dealer in 1..=suppliers as usize {
                    probe.state.set(Field::EnterpriseModel, dealer, 1);
                    probe.state.set(Field::RetailOpen, dealer, 100);
                }
            }
            let expected = probe.outcome(SearchExecution::Serial)?;
            if let SupplyCase::Capped = case {
                assert_ne!(expected.proposal[ProposalLayout::ACTOR], NO_ACTOR);
                assert!(expected.proposal[ProposalLayout::QUANTITY_LOW] > 0);
            }
            for execution in [SearchExecution::Shared, SearchExecution::Plane] {
                assert_eq!(
                    probe.outcome(execution)?,
                    expected,
                    "{case:?}, {market:?}, day {day}, {execution:?}"
                );
            }
            if let Market::Consumer(Good::Coal | Good::Wood) = market {
                for execution in [SearchExecution::ScalarFuel, SearchExecution::SpatialFuel] {
                    assert_eq!(
                        probe.outcome(execution)?,
                        expected,
                        "{case:?}, {market:?}, day {day}, {execution:?}"
                    );
                }
            }
            if let Market::Household = market {
                use crate::domain::enterprise::FoodAccess;
                let access = match case {
                    SupplyCase::Capped => Some(FoodAccess::Satisfied),
                    SupplyCase::Empty => Some(FoodAccess::MissingSupply),
                    SupplyCase::Unaffordable => Some(FoodAccess::Unaffordable),
                    _ => None,
                };
                if let Some(access) = access {
                    let stride = probe.simulation.economy.config.state_stride as usize;
                    assert_eq!(
                        expected.state[Field::FoodAccess as usize * stride * TICK_WORDS],
                        access as u32,
                        "{case:?}"
                    );
                }
                assert_eq!(
                    probe.outcome(SearchExecution::ScalarHousehold)?,
                    expected,
                    "{case:?}, {market:?}, day {day}, scalar household"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn cooperative_market_search_only_reports_faults_from_the_visited_prefix_on_gpu() -> Result<()> {
    for available in [7, 6] {
        let probe = SearchProbe::new(SupplyCase::LaborPrefix(available), 0, Market::Labor)?;
        let expected = probe.outcome(SearchExecution::Serial)?;
        assert_eq!(expected.faults == 0, available == 7);
        for execution in [SearchExecution::Shared, SearchExecution::Plane] {
            assert_eq!(
                probe.outcome(execution)?,
                expected,
                "eligible prefix {available}, {execution:?}"
            );
        }
    }
    Ok(())
}

#[test]
fn plane_input_search_keeps_seller_quantity_and_distance_together_on_gpu() -> Result<()> {
    let mut probe = SearchProbe::new(SupplyCase::Capped, 121, Market::Input(Good::Flour))?;
    let simulation = &probe.simulation;
    let device = &simulation.device;
    let count = probe.state.actors.len();
    let map = simulation.economy.config.map_size;
    let mut actors = device.read(&simulation.economy.actors)?;
    for seller in 1..count {
        let index = seller as u32;
        actors[ActorLayout::X * count + seller] = index * 17 % map;
        actors[ActorLayout::Y * count + seller] = index * 97 % map;
        probe.state.set(Field::Flour, seller, 1 + seller as u64);
        probe
            .state
            .set(Field::Price, seller, 1 + (seller % 11) as u64);
    }
    device.write(&simulation.economy.actors, &actors);
    device.write(
        &simulation.economy.state,
        bytemuck::cast_slice(&encode(&probe.state.values)),
    );
    let buyers = 192;
    let mut control = vec![0; simulation.economy.control.meta.num_elements()];
    control[SEARCHES_WORD] = buyers as u32;
    device.write(&simulation.economy.control, &control);
    let mut requests = vec![0; simulation.market.searches.requests.meta.num_elements()];
    for buyer in 1..=buyers {
        requests[buyer - 1] = buyer as u32;
        requests[count + buyer] = count as u32;
        requests[3 * count + buyer] = 100_000;
    }
    device.write(&simulation.market.searches.requests, &requests);
    let empty = vec![NO_ACTOR; count * ProposalLayout::WORDS];
    let search = |groups, scan| -> Result<Vec<u32>> {
        device.write(&simulation.market.work.proposals, &empty);
        device.clear(&simulation.market.searches.successes);
        MarketSearch::launch_tiled(
            device,
            Tiling::whole(ITEMS, (buyers + groups as usize) * 32, 32),
            |_| {
                simulation.search_input(
                    simulation.economy.config.commercial_tables(),
                    EconomyParameters {
                        scan,
                        ..probe.parameters
                    },
                    StatusReset::Full,
                    SearchStage::Search.program(&simulation.economy.config),
                )
            },
        );
        device.read_range(
            &simulation.market.work.proposals,
            ProposalLayout::WORDS,
            buyers * ProposalLayout::WORDS,
        )
    };
    let expected = search(8, ScanMode::Shared)?;
    for (buyer, proposal) in (1..=buyers).zip(expected.chunks_exact(ProposalLayout::WORDS)) {
        let seller = proposal[ProposalLayout::ACTOR] as usize;
        assert!(seller < count && seller != buyer);
        let distance =
            |field: usize| actors[field * count + buyer].abs_diff(actors[field * count + seller]);
        assert_eq!(
            proposal[ProposalLayout::DISTANCE],
            distance(ActorLayout::X) + distance(ActorLayout::Y)
        );
        assert_eq!(proposal[ProposalLayout::QUANTITY_LOW], 1 + seller as u32);
        assert_eq!(proposal[ProposalLayout::QUANTITY_HIGH], 0);
    }
    for groups in [4, 8, 16, 32] {
        assert_eq!(
            search(groups, ScanMode::new(device))?,
            expected,
            "{groups} workgroups"
        );
    }
    Ok(())
}

#[test]
fn regional_wholesale_search_finds_unsampled_stock_at_delivered_prices_on_gpu() -> Result<()> {
    use crate::domain::enterprise::EnterpriseModel;
    let mut probe = SearchProbe::new(SupplyCase::DistantStock, 0, Market::Input(Good::Steel))?;
    let buyer = 300;
    let distant = 200;
    let local = 280;
    let alternate = 281;
    for firm in 1..=SUPPLIERS as usize {
        probe.state.set_code(firm, EnterpriseModel::Distributor);
        probe.state.set(Field::RetailOpen, firm, 100);
        probe.state.set(Field::Price, firm, 20);
    }
    probe.state.set(Field::Price, buyer, 100);
    probe.state.set(Field::Steel, buyer, 0);
    probe.state.set(Field::StockCoverage, buyer, 2);
    probe.state.set(Field::FoodNeed, buyer, 1);
    probe.state.set(Field::Price, distant, 1);
    probe.state.set(Field::Price, local, 2);
    probe.state.set(Field::Price, alternate, 2);
    probe.state.set(Field::Price, 1, 1);
    let sampled = probe.actor_outcome(SearchExecution::Plane, 32, CacheRefresh::Reset, buyer)?;
    let sampled_seller = sampled.proposal[ProposalLayout::ACTOR];
    assert_ne!(sampled_seller, NO_ACTOR);
    assert_eq!(probe.state.get(Field::Price, sampled_seller as usize), 20);
    wholesale::publish(probe.simulation.gpu());
    for seller in [local, alternate, distant] {
        for execution in [SearchExecution::Plane, SearchExecution::Shared] {
            let order = probe.actor_outcome(execution, 32, CacheRefresh::Reset, buyer)?;
            assert_eq!(order.faults, 0);
            assert_eq!(order.proposal[ProposalLayout::ACTOR], seller as u32);
            assert!(order.proposal[ProposalLayout::QUANTITY_LOW] > 0);
        }
        match seller {
            seller if seller == local => probe.state.set(Field::Steel, seller, 0),
            _ => probe.state.set(Field::Sales, seller, 100),
        }
    }
    probe.state.set(Field::Steel, local, 100);
    probe.state.set(Field::Sales, distant, 0);
    probe.simulation.device.write(
        &probe.simulation.economy.state,
        bytemuck::cast_slice(&encode(&probe.state.values)),
    );
    wholesale::publish(probe.simulation.gpu());
    let reopened = probe.actor_outcome(SearchExecution::Plane, 32, CacheRefresh::Reset, buyer)?;
    assert_eq!(reopened.proposal[ProposalLayout::ACTOR], local as u32);
    Ok(())
}

#[derive(CubeType, CubeLaunch)]
struct WholesaleSourcesInput {
    state: Box<[u32]>,
    actors: Box<[u32]>,
    config: EconomySettings,
    tables: MarketTables,
    quotes: Box<[u32]>,
    budget: u32,
    #[cube(comptime)]
    search: wholesale::RegionSearch,
}

#[derive(CubeType)]
struct WholesaleSourcesTiles {
    state: Words,
    actors: ActorTable,
    config: EconomyConfig,
    tables: MarketTables,
    quotes: Words,
    budget: u32,
    #[cube(comptime)]
    search: wholesale::RegionSearch,
}

#[cube]
impl WholesaleSourcesTiles {
    fn of(input: WholesaleSourcesInput) -> WholesaleSourcesTiles {
        WholesaleSourcesTiles {
            state: Words::buffer(&input.state),
            actors: ActorTable::buffer(&input.actors),
            config: EconomyConfig::of(input.config),
            tables: input.tables,
            quotes: Words::buffer(&input.quotes),
            budget: input.budget,
            search: comptime!(input.search),
        }
    }
}

struct WholesaleSources;

#[cube]
impl Kernel for WholesaleSources {
    type Input = WholesaleSourcesInput;

    fn execute(input: WholesaleSourcesInput, space: &Partitioning) {
        let mut input = WholesaleSourcesTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let slot = match comptime!(input.search) {
                    wholesale::RegionSearch::Buyer => members.item,
                    wholesale::RegionSearch::Workgroup => members.group,
                };
                if slot < input.quotes.len() / 2 {
                    let economy = EconomyView::new(&input.state, &input.actors, &input.config);
                    let quote = wholesale::source(
                        &mut input.tables,
                        &economy,
                        input.config.first_firm + slot as u32,
                        Good::Steel as u32,
                        ticks(input.budget, 0),
                        comptime!(input.search),
                        comptime!(ScanMode::Shared),
                        &members,
                    );
                    if comptime!(matches!(input.search, wholesale::RegionSearch::Buyer))
                        || members.unit == 0
                    {
                        input.quotes.set(2 * slot, quote.seller);
                        input.quotes.set(2 * slot + 1, quote.delivered);
                    }
                }
            }
        }
    }
}

#[test]
fn wholesale_freight_map_matches_all_reachable_warehouses_on_gpu() -> Result<()> {
    use crate::domain::enterprise::EnterpriseModel;
    use crate::domain::railway::CART_BILLABLE_MINUTES_PER_UNIT_DAY;
    let probe = SearchProbe::new(SupplyCase::DistantStock, 0, Market::Input(Good::Steel))?;
    let mut config = probe.simulation.scenario.config().clone();
    config.map_size = 997;
    config.search_radius = 225;
    config.shipment_speed = 35;
    config.wage = 1;
    for (slot, firm) in config
        .population
        .as_mut()
        .unwrap()
        .firms
        .iter_mut()
        .enumerate()
    {
        let slot = match slot % 32 {
            1 => slot - 1,
            _ => slot,
        } as u32;
        firm.position = Position {
            x: slot % 16 * 997 / 16 + slot / 256 * 32 + 1,
            y: slot / 16 % 16 * 997 / 16 + 1,
        };
    }
    let mut simulation = Simulation::new(Scenario::new(config)?, probe.simulation.device)?;
    let mut state = simulation.download()?;
    for firm in 1..state.actors.len() {
        state.set_code(firm, EnterpriseModel::Distributor);
        state.set(Field::RetailOpen, firm, 10);
        state.set(Field::Steel, firm, 10);
        state.set(Field::Wage, firm, 1);
        state.set(Field::BasicLaborMinutes, firm, 1);
        state.set(Field::BasicOutputTicks, firm, 1);
        state.set(Field::Price, firm, 10 + (firm % 7) as u64 * 19);
    }
    let device = &simulation.device;
    let opening = encode(&state.values);
    for firm in (1..state.actors.len()).step_by(3) {
        state.set(Field::Steel, firm, 0);
    }
    for firm in (1..state.actors.len()).step_by(5) {
        state.set(Field::Sales, firm, 10);
    }
    let live = encode(&state.values);
    let config = simulation.scenario.config();
    let quotes = device.empty(2 * (state.actors.len() - 1));
    for search in [
        wholesale::RegionSearch::Buyer,
        wholesale::RegionSearch::Workgroup,
    ] {
        device.write(&simulation.economy.state, bytemuck::cast_slice(&opening));
        wholesale::publish(simulation.gpu());
        device.write(&simulation.economy.state, bytemuck::cast_slice(&live));
        for budget in [30u32, 100, 15, 80] {
            let expected = (1..state.actors.len())
                .map(|buyer| {
                    let position = state.actors.at(buyer).position;
                    let limit = u64::from(budget).min(state.get(Field::Price, buyer) - 2);
                    (1..state.actors.len())
                        .filter(|&firm| {
                            firm != buyer
                                && state.get(Field::Steel, firm) > 0
                                && state.get(Field::Sales, firm) < 10
                        })
                        .filter_map(|firm| {
                            let distance = position.distance(state.actors.at(firm).position);
                            let fare = distance.div_ceil(config.shipment_speed)
                                * CART_BILLABLE_MINUTES_PER_UNIT_DAY
                                * config.wage;
                            let price = state.get(Field::Price, firm) + u64::from(fare);
                            (distance <= config.search_radius && price <= limit)
                                .then_some((price, firm as u32))
                        })
                        .min()
                        .map_or([NO_ACTOR, limit as u32], |(price, firm)| {
                            [firm, price as u32]
                        })
                })
                .collect::<Vec<_>>();
            assert!(expected.iter().any(|quote| quote[0] != NO_ACTOR));
            let tiling = match search {
                wholesale::RegionSearch::Buyer => {
                    Tiling::whole(ITEMS, expected.len(), device.workgroup)
                }
                wholesale::RegionSearch::Workgroup => Tiling::whole(
                    ITEMS,
                    expected.len() * device.workgroup as usize,
                    device.workgroup,
                ),
            };
            WholesaleSources::launch_tiled(&device, tiling, |_| WholesaleSourcesInputLaunch {
                state: simulation.economy.state.buffer_arg(),
                actors: simulation.economy.actors.buffer_arg(),
                config: simulation.economy.config.launch(),
                tables: simulation.economy.config.tables(),
                quotes: quotes.buffer_arg(),
                budget,
                search,
            });
            assert_eq!(
                device.read(&quotes)?,
                bytemuck::cast_slice::<[u32; 2], u32>(&expected),
                "{search:?} with budget {budget}"
            );
        }
    }
    Ok(())
}
