use super::*;
use bad_econ_compute::system::Partitioning;
use bad_econ_domain::Identity;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum DeliveryScoreCase {
    Tied,
    QuoteWrap,
    PenaltyWrap,
    AccessWrap,
    ScaledSpeedWrap,
}

#[derive(CubeType, CubeLaunch)]
struct DeliveryScoreFixtureInput {
    config: EconomyConfig,
    buyer: u32,
    seller: u32,
    #[cube(comptime)]
    case: DeliveryScoreCase,
}

struct DeliveryScoreFixture;

#[cube]
impl Kernel for DeliveryScoreFixture {
    type Input = DeliveryScoreFixtureInput;

    fn execute(mut input: DeliveryScoreFixtureInput, space: &Partitioning) {
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                if members.item == 0 {
                    match comptime!(input.case) {
                        DeliveryScoreCase::QuoteWrap | DeliveryScoreCase::AccessWrap => {
                            for index in 0..input.config.transport.rail.quotes.len() {
                                input.config.transport.rail.quotes.set(index, u32::MAX);
                            }
                        }
                        _ => (),
                    }
                    if comptime!(input.case == DeliveryScoreCase::AccessWrap) {
                        for actor in 0..input.config.actors {
                            input.config.transport.rail.access.set(actor * 2, 2);
                            input.config.transport.rail.access.set(actor * 2 + 1, 0);
                        }
                        input.config.transport.rail.access.set(input.buyer * 2, 0);
                        input.config.transport.rail.access.set(input.seller * 2, 1);
                        input
                            .config
                            .transport
                            .rail
                            .access
                            .set(input.seller * 2 + 1, u32::MAX - 3);
                        let nodes = input.config.transport.rail.nodes;
                        let base = nodes * comptime!(railway::layout::RAIL_ROUTE_WORDS as u32);
                        input.config.transport.rail.routes.set(base, 50);
                        input.config.transport.rail.routes.set(base + 2, 0);
                        input.config.transport.rail.routes.set(base + 3, 0);
                        input
                            .config
                            .transport
                            .rail
                            .quotes
                            .set(nodes * input.config.ring, 0);
                    }
                }
            }
        }
    }
}

fn delivery_score_probe(good: Good, rotation: u32, case: DeliveryScoreCase) -> Result<SearchProbe> {
    let mut config: bad_econ_domain::ScenarioConfig =
        serde_json::from_str(include_str!("../../../../../../scenarios/railway.json"))?;
    let population = config.population.as_mut().expect("railway population");
    let first = population.households.len() + population.firms.len();
    let template = population.firms[3].clone();
    for index in 0..9 {
        let mut inventories = PerGood::default();
        inventories[good] = u64::MAX / 1000;
        population.firms.push(FirmSeed {
            identity: Identity(100 + index),
            position: match index % 4 {
                0 => Position { x: 900, y: 200 },
                1 => Position { x: 0, y: 0 },
                2 => Position { x: 400, y: 50 },
                _ => Position { x: 900, y: 0 },
            },
            good,
            inventories,
            price: 10,
            ..template.clone()
        });
    }
    config.firms = population.firms.len() as u32;
    let scenario = Scenario::new(config)?;
    let mut state = scenario.initial()?;
    state.set(Field::Cash, 0, u64::MAX);
    state.set(Field::HeatingNeed, 0, u64::from(u32::MAX));
    for actor in [
        scenario.config().households as usize + 1,
        scenario.config().households as usize + 2,
    ] {
        state.set(Field::RailBuilt, actor, 1);
        state.set(Field::RailOperating, actor, 1);
    }
    match case {
        DeliveryScoreCase::QuoteWrap | DeliveryScoreCase::AccessWrap => {
            for actor in first..first + 9 {
                state.set(Field::Price, actor, 1000);
            }
            state.set(Field::Price, first, 1);
            state.set(
                Field::Price,
                first + 1,
                match case {
                    DeliveryScoreCase::QuoteWrap => u64::from(u32::MAX - 67),
                    _ => 5,
                },
            );
        }
        DeliveryScoreCase::PenaltyWrap => state.set(Field::Price, first, 1),
        _ => (),
    }
    let mut simulation = Simulation::new(scenario, device(64)?)?;
    simulation.world.device.write(
        &simulation.world.economy.state,
        bytemuck::cast_slice(&encode(&state.values)),
    );
    bad_econ_economy::transport::railway::refresh_quotes(&simulation.world);
    match case {
        DeliveryScoreCase::PenaltyWrap => {
            simulation.world.economy.config.delivery_penalty = u32::MAX
        }
        DeliveryScoreCase::AccessWrap => simulation.world.economy.config.shipment_speed = 1,
        DeliveryScoreCase::ScaledSpeedWrap => {
            simulation.world.economy.config.shipment_speed = u32::MAX
        }
        _ => (),
    }
    DeliveryScoreFixture::launch_tiled(
        &simulation.world.device,
        Tiling::whole(ITEMS, 1, 1),
        |_| DeliveryScoreFixtureInputLaunch {
            config: simulation.world.economy.config.launch(),
            buyer: 0,
            seller: first as u32 + 1,
            case,
        },
    );
    let count = state.actors.len();
    let layout = SpatialIndexLayout::new(simulation.world.scenario.config(), count);
    let sellers = layout.cells() + 1;
    let mut spatial = simulation
        .world
        .device
        .read(&simulation.world.economy.spatial)?;
    spatial.fill(0);
    spatial[1] = 9;
    spatial[sellers..sellers + 9]
        .copy_from_slice(&(first as u32..first as u32 + 9).collect::<Vec<_>>());
    let query = layout.query_members();
    spatial[query..query + count].copy_from_slice(&(0..count as u32).collect::<Vec<_>>());
    simulation
        .world
        .device
        .write(&simulation.world.economy.spatial, &spatial);
    let mut parameters = simulation.markets_ref().context().first_round_parameters(
        Phase::ProvisionPurchase,
        Market::Consumer(good),
        count,
    )?;
    parameters.settlement_rotation = rotation;
    Ok(SearchProbe {
        simulation,
        state,
        parameters,
    })
}

#[test]
fn consumer_score_bounds_preserve_eight_offer_quota_ties_wrapping_and_rail_access_on_gpu()
-> Result<()> {
    for good in [Good::Coal, Good::Wood] {
        let mut quota =
            SearchProbe::with_suppliers(SupplyCase::Capped, 0, Market::Consumer(good), 9)?;
        quota.state.set(Field::HeatingNeed, 0, u64::from(u32::MAX));
        quota.state.set(Field::Cash, 0, u64::MAX);
        for actor in 1..quota.state.actors.len() {
            quota
                .state
                .set(Field::inventory(good), actor, u64::MAX / 1000);
        }
        let expected =
            quota.actor_outcome(SearchExecution::SpatialFuel, 32, CacheRefresh::Reset, 0)?;
        assert_eq!(expected.proposal[ProposalLayout::ACTOR], 1);
        assert!(expected.proposal[ProposalLayout::QUANTITY_HIGH] > 0);
        for workgroup in [64, 256] {
            assert_eq!(
                quota.actor_outcome(
                    SearchExecution::SpatialFuel,
                    workgroup,
                    CacheRefresh::Reset,
                    0
                )?,
                expected
            );
        }
        for case in [
            DeliveryScoreCase::Tied,
            DeliveryScoreCase::QuoteWrap,
            DeliveryScoreCase::PenaltyWrap,
            DeliveryScoreCase::AccessWrap,
            DeliveryScoreCase::ScaledSpeedWrap,
        ] {
            for rotation in [0, 5] {
                let probe = delivery_score_probe(good, rotation, case)?;
                let expected = probe.actor_outcome(
                    SearchExecution::SpatialFuel,
                    32,
                    CacheRefresh::Reset,
                    0,
                )?;
                if rotation == 0
                    && matches!(
                        case,
                        DeliveryScoreCase::QuoteWrap | DeliveryScoreCase::AccessWrap
                    )
                {
                    assert_eq!(
                        expected.proposal[ProposalLayout::ACTOR],
                        probe.state.actors.len() as u32 - 9
                    );
                }
                for workgroup in [64, 256] {
                    assert_eq!(
                        probe.actor_outcome(
                            SearchExecution::SpatialFuel,
                            workgroup,
                            CacheRefresh::Reset,
                            0
                        )?,
                        expected,
                        "{good:?}, {case:?}, rotation {rotation}, workgroup {workgroup}",
                    );
                }
            }
        }
    }
    Ok(())
}

#[derive(CubeType, CubeLaunch)]
struct DeliveryFloorInput {
    actors: ActorTable,
    config: EconomyConfig,
    findings: Words,
}

struct DeliveryFloorCheck;

#[cube]
impl Kernel for DeliveryFloorCheck {
    type Input = DeliveryFloorInput;

    fn execute(mut input: DeliveryFloorInput, space: &Partitioning) {
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let actors = input.actors.clone();
                let index = members.item;
                let count = input.config.actors;
                if index < count * count {
                    let buyer = index / count;
                    let seller = index % count;
                    let trip = actors.distance(buyer, seller);
                    let mut access = 0u32;
                    if rail_network::has_routes(&input.config.transport.rail) {
                        access = input.config.transport.rail.access.get(buyer * 2 + 1);
                    }
                    let floor = minimum_delivery_days(&input.config, access, seller, trip);
                    let route = railway::FreightRequest::new(&actors, &input.config, buyer, seller)
                        .preferred(&input.config);
                    let days = railway::DeliveryRequest {
                        buyer,
                        seller,
                        trip,
                        buyer_access: access,
                    }
                    .quote(&input.config)
                    .days;
                    if route.days < max(ceildiv(trip, input.config.shipment_speed), 1) {
                        input.findings.set(3, 1);
                    }
                    if days != route.days {
                        input.findings.set(2, 1);
                    }
                    if floor > route.days {
                        input.findings.set(0, 1);
                    }
                    let previous = max(
                        ceildiv(
                            trip,
                            input.config.shipment_speed
                                * input.config.transport.rail.speed_multiplier,
                        ),
                        1,
                    );
                    if floor > previous {
                        input.findings.set(1, 1);
                    }
                }
            }
        }
    }
}

#[test]
fn station_access_floor_never_exceeds_selected_route_days_on_gpu() -> Result<()> {
    let mut rail: bad_econ_domain::ScenarioConfig =
        serde_json::from_str(include_str!("../../../../../../scenarios/railway.json"))?;
    let build = rail.railway.construction.quantities();
    let population = rail
        .population
        .as_mut()
        .expect("explicit railway population");
    for firm in population
        .firms
        .iter_mut()
        .filter(|firm| firm.good == Good::Railway)
    {
        for (good, amount) in [Good::Coal, Good::Steel, Good::Locomotives]
            .into_iter()
            .zip(build)
        {
            firm.inventories[good] = u64::from(amount);
        }
    }
    let device = device(64)?;
    let mut improved = 0;
    let mut faster_routes = 0;
    for scenario in [
        Scenario::industrial(193, 42, Experiment::Baseline)?,
        Scenario::industrial(193, 42, Experiment::Transport)?,
        Scenario::new(rail)?,
    ] {
        let mut simulation = Simulation::new(scenario, device.clone())?;
        simulation.advance()?;
        bad_econ_economy::transport::railway::refresh_quotes(&simulation.world);
        let findings = device.tensor(&[0; 4]);
        let count = simulation.world.metadata.actors.len();
        DeliveryFloorCheck::launch_tiled(
            &device,
            Tiling::whole(ITEMS, count * count, device.workgroup()),
            |_| DeliveryFloorInputLaunch {
                actors: simulation.world.economy.actors.buffer_arg(),
                config: simulation.world.economy.config.launch(),
                findings: findings.buffer_arg(),
            },
        );
        let findings = device.read(&findings)?;
        assert_eq!(findings[0], 0);
        assert_eq!(findings[2], 0);
        improved += findings[1];
        faster_routes += findings[3];
    }
    assert!(improved > 0);
    assert!(faster_routes > 0);
    Ok(())
}
