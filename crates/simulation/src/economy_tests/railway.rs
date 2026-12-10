use bad_econ_compute::Device;
use bad_econ_compute::system::Kernel;
use bad_econ_domain::railway::RouteStorage;
use bad_econ_economy::buffers::DeviceEconomy;
use bad_econ_economy::configuration::Configuration;
use bad_econ_economy::prelude::*;
use bad_econ_economy::*;
use bad_econ_freight::transport::railway::layout::*;
use bad_econ_freight::transport::railway::routing::FreightRequest;
use bad_econ_freight::transport::railway::routing::FreightRoute;
use bad_econ_freight::transport::railway::*;
use bad_econ_routing::TransportMode;

pub(crate) mod tests {
    use super::*;
    use crate::Simulation;
    use anyhow::{Context, Result};
    use bad_econ_compute::system::Partitioning;
    use bad_econ_domain::{Experiment, Scenario, company::Company};
    use bad_econ_domain::{Identity, Row};

    fn operators(scenario: &Scenario, state: &bad_econ_domain::State) -> Vec<usize> {
        scenario
            .config()
            .railway
            .companies
            .iter()
            .map(|company| {
                state
                    .actors
                    .firm_indices()
                    .find(|&index| state.actors.at(index).identity == company.firm)
                    .expect("railway operator")
            })
            .collect()
    }

    fn unify_operators(config: &mut bad_econ_domain::ScenarioConfig) -> Result<()> {
        let company = Company::new(Company {
            identity: config.railway.companies[0].firm,
            sites: config
                .railway
                .companies
                .iter()
                .map(|company| company.firm)
                .collect(),
        })?;
        for firm in &mut config
            .population
            .as_mut()
            .expect("explicit population")
            .firms
        {
            if company.sites.contains(&firm.identity) {
                firm.owner = Identity(2);
            }
        }
        config.companies.push(company);
        Ok(())
    }

    #[test]
    fn incident_routes_preserve_original_parallel_segment_ties_on_gpu() -> Result<()> {
        use bad_econ_domain::Checkpoint;

        for first in [0usize, 1] {
            let mut config: bad_econ_domain::ScenarioConfig =
                serde_json::from_str(include_str!("../../../../scenarios/railway.json"))?;
            let mut primary = config.railway.segments[1].clone();
            let mut secondary = primary.clone();
            primary.company = config.railway.companies[first].firm;
            secondary.company = config.railway.companies[1 - first].firm;
            let destination = primary.to;
            config.railway.segments.truncate(1);
            config.railway.segments.extend([primary, secondary]);
            unify_operators(&mut config)?;
            let scenario = Scenario::new(config)?;
            let mut initial = scenario.initial()?;
            for company in &scenario.config().railway.companies {
                let firm = initial
                    .actors
                    .firm_indices()
                    .find(|&index| initial.actors.at(index).identity == company.firm)
                    .expect("railway operator");
                let built = scenario
                    .config()
                    .railway
                    .segments
                    .iter()
                    .filter(|segment| segment.company == company.firm)
                    .count() as u64;
                initial.set(Field::RailBuilt, firm, built);
                initial.set(Field::RailOperating, firm, built);
            }
            let simulation = Simulation::from_checkpoint(
                Checkpoint::new(&scenario, &initial)?,
                bad_econ_compute::testing::device(64)?,
            )?;
            bad_econ_freight::transport::railway::run(&simulation.world, RailStage::Routes);
            let stations = scenario.config().railway.stations();
            let target = stations
                .iter()
                .position(|&position| position == destination)
                .expect("destination station");
            let route = target * RouteCell::WORDS;
            let routes = simulation.world.device.read(
                &simulation
                    .world
                    .economy
                    .config
                    .transport
                    .rail
                    .topology
                    .routes,
            )?;
            assert_eq!(routes[route], 900);
            assert_eq!(routes[route + 1], 1);
            assert_eq!(routes[route + 2], 0);
            assert_eq!(routes[route + 5], 0);
        }
        Ok(())
    }

    #[test]
    fn unchanged_railway_companies_reuse_buffers_and_refresh_remapped_sites_on_gpu() -> Result<()> {
        use bad_econ_domain::Actor;

        let scenario = Scenario::new(serde_json::from_str(include_str!(
            "../../../../scenarios/railway.json"
        ))?)?;
        let device = bad_econ_compute::testing::device(64)?;
        let mut state = scenario.initial()?;
        let original = build(&device, &scenario, &state);
        let retained =
            bad_econ_freight::transport::railway::updated(&original, &device, &scenario, &state);
        state.actors.extend([Actor {
            identity: state.next_identity.actor(),
            position: state.actors.at(0).position,
            kind: bad_econ_domain::ActorKind::Firm(Good::Bread),
            owner: Row(0),
            capacity: 1,
        }]);
        state.next_identity = state
            .next_identity
            .advanced(1)
            .context("identity capacity exhausted")?;
        let extended =
            bad_econ_freight::transport::railway::updated(&retained, &device, &scenario, &state);
        for cached in [&retained, &extended] {
            for (before, after) in [
                (&original.companies.companies, &cached.companies.companies),
                (
                    &original.companies.access_rights,
                    &cached.companies.access_rights,
                ),
            ] {
                assert!(bad_econ_compute::gpu::tensor::same_buffer(before, after));
            }
        }
        let operators = operators(&scenario, &state);
        let first = state.actors.at(operators[0]);
        let second = state.actors.at(operators[1]);
        state.actors.set(operators[0], second);
        state.actors.set(operators[1], first);
        let remapped =
            bad_econ_freight::transport::railway::updated(&extended, &device, &scenario, &state);
        let rebuilt = build(&device, &scenario, &state);
        assert!(!bad_econ_compute::gpu::tensor::same_buffer(
            &extended.companies.companies,
            &remapped.companies.companies
        ));
        assert!(!bad_econ_compute::gpu::tensor::same_buffer(
            &extended.companies.access_rights,
            &remapped.companies.access_rights
        ));
        assert_eq!(
            device.read(&remapped.companies.companies)?,
            device.read(&rebuilt.companies.companies)?
        );
        assert_eq!(
            device.read(&remapped.companies.access_rights)?,
            device.read(&rebuilt.companies.access_rights)?
        );
        Ok(())
    }

    #[derive(Debug, PartialEq, Eq)]
    struct RailTables {
        routes: Vec<u32>,
        quotes: Vec<u32>,
    }

    impl RailTables {
        fn read(device: &Device, network: &Network) -> Result<Self> {
            Ok(Self {
                routes: device.read(&network.topology.routes)?,
                quotes: device.read(&network.topology.quotes)?,
            })
        }

        fn rebuilt(simulation: &Simulation, state: &bad_econ_domain::State) -> Result<Self> {
            let config = Configuration::new(
                &simulation.world.device,
                &simulation.world.scenario,
                state,
                &bad_econ_routing::Transports,
            );
            for stage in [RailStage::Routes, RailStage::Quotes] {
                launch(
                    DeviceEconomy {
                        config: &config,
                        ..simulation.world.gpu()
                    },
                    &simulation.world.economy.control,
                    stage,
                    0,
                );
            }
            Self::read(&simulation.world.device, &config.transport.rail)
        }
    }

    fn route_cache_states(simulation: &Simulation) -> Result<Vec<u32>> {
        simulation.world.device.read_range(
            &simulation
                .world
                .economy
                .config
                .transport
                .rail
                .companies
                .companies,
            simulation
                .world
                .economy
                .config
                .transport
                .rail
                .topology
                .company_count as usize
                * CompanyRecord::WORDS,
            2,
        )
    }

    #[test]
    fn exact_route_cache_reuses_clean_tables_and_preserves_pending_quotes_on_gpu() -> Result<()> {
        use bad_econ_compute::storage::layout::encode;
        use bad_econ_domain::Checkpoint;

        let scenario = Scenario::new(serde_json::from_str(include_str!(
            "../../../../scenarios/railway.json"
        ))?)?;
        let mut state = scenario.initial()?;
        let operators = operators(&scenario, &state);
        for &firm in &operators {
            state.set(Field::RailBuilt, firm, 1);
            state.set(Field::RailOperating, firm, 1);
        }
        let simulation = Simulation::from_checkpoint(
            Checkpoint::new(&scenario, &state)?,
            bad_econ_compute::testing::device(64)?,
        )?;
        let unknown = u32::from(RouteCacheState::Unknown);
        let dirty = u32::from(RouteCacheState::Dirty);
        let clean = u32::from(RouteCacheState::Clean);
        assert_eq!(route_cache_states(&simulation)?, [unknown, unknown]);
        bad_econ_freight::transport::railway::run(&simulation.world, RailStage::Routes);
        assert_eq!(route_cache_states(&simulation)?, [dirty, dirty]);
        bad_econ_freight::transport::railway::run(&simulation.world, RailStage::Quotes);
        assert_eq!(route_cache_states(&simulation)?, [dirty, clean]);
        let original = RailTables::read(
            &simulation.world.device,
            &simulation.world.economy.config.transport.rail,
        )?;
        let mut marked = RailTables {
            routes: original.routes.clone(),
            quotes: original.quotes.clone(),
        };
        marked.routes[0] = 0x1234_5678;
        marked.quotes[0] = 0x8765_4321;
        simulation.world.device.write(
            &simulation
                .world
                .economy
                .config
                .transport
                .rail
                .topology
                .routes,
            &marked.routes,
        );
        simulation.world.device.write(
            &simulation
                .world
                .economy
                .config
                .transport
                .rail
                .topology
                .quotes,
            &marked.quotes,
        );
        for stage in [RailStage::Routes, RailStage::Routes, RailStage::Quotes] {
            bad_econ_freight::transport::railway::run(&simulation.world, stage);
        }
        assert_eq!(route_cache_states(&simulation)?, [clean, clean]);
        assert_eq!(
            RailTables::read(
                &simulation.world.device,
                &simulation.world.economy.config.transport.rail
            )?,
            marked
        );
        simulation.world.device.write(
            &simulation
                .world
                .economy
                .config
                .transport
                .rail
                .topology
                .routes,
            &original.routes,
        );
        simulation.world.device.write(
            &simulation
                .world
                .economy
                .config
                .transport
                .rail
                .topology
                .quotes,
            &original.quotes,
        );
        state.set(Field::RailOperating, operators[1], 0);
        simulation.world.device.write(
            &simulation.world.economy.state,
            bytemuck::cast_slice(&encode(&state.values)),
        );
        bad_econ_freight::transport::railway::run(&simulation.world, RailStage::Quotes);
        assert_eq!(
            RailTables::read(
                &simulation.world.device,
                &simulation.world.economy.config.transport.rail
            )?,
            original
        );
        bad_econ_freight::transport::railway::run(&simulation.world, RailStage::Routes);
        assert_eq!(route_cache_states(&simulation)?, [dirty, dirty]);
        bad_econ_freight::transport::railway::run(&simulation.world, RailStage::Routes);
        assert_eq!(route_cache_states(&simulation)?, [clean, dirty]);
        bad_econ_freight::transport::railway::run(&simulation.world, RailStage::Quotes);
        assert_eq!(route_cache_states(&simulation)?, [clean, clean]);
        let suspended = RailTables::read(
            &simulation.world.device,
            &simulation.world.economy.config.transport.rail,
        )?;
        assert_eq!(suspended, RailTables::rebuilt(&simulation, &state)?);
        assert_ne!(suspended, original);
        state.set(Field::RailOperating, operators[1], 1);
        simulation.world.device.write(
            &simulation.world.economy.state,
            bytemuck::cast_slice(&encode(&state.values)),
        );
        bad_econ_freight::transport::railway::run(&simulation.world, RailStage::Routes);
        bad_econ_freight::transport::railway::run(&simulation.world, RailStage::Quotes);
        assert_eq!(
            RailTables::read(
                &simulation.world.device,
                &simulation.world.economy.config.transport.rail
            )?,
            original
        );
        assert_eq!(
            RailTables::read(
                &simulation.world.device,
                &simulation.world.economy.config.transport.rail
            )?,
            RailTables::rebuilt(&simulation, &state)?
        );
        Ok(())
    }

    #[test]
    fn exact_route_cache_initializes_empty_service_and_invalidates_company_access_on_gpu()
    -> Result<()> {
        use bad_econ_compute::storage::layout::encode;
        use bad_econ_domain::{Checkpoint, railway::RailSharing};

        let mut config: bad_econ_domain::ScenarioConfig =
            serde_json::from_str(include_str!("../../../../scenarios/railway.json"))?;
        for company in &mut config.railway.companies {
            company.sharing = RailSharing::Private;
        }
        let scenario = Scenario::new(config)?;
        let mut state = scenario.initial()?;
        let mut simulation = Simulation::from_checkpoint(
            Checkpoint::new(&scenario, &state)?,
            bad_econ_compute::testing::device(64)?,
        )?;
        bad_econ_freight::transport::railway::run(&simulation.world, RailStage::Routes);
        bad_econ_freight::transport::railway::run(&simulation.world, RailStage::Quotes);
        assert_eq!(
            RailTables::read(
                &simulation.world.device,
                &simulation.world.economy.config.transport.rail
            )?,
            RailTables::rebuilt(&simulation, &state)?
        );
        for company in &scenario.config().railway.companies {
            let firm = state
                .actors
                .firm_indices()
                .find(|&index| state.actors.at(index).identity == company.firm)
                .expect("railway operator");
            state.set(Field::RailBuilt, firm, 1);
            state.set(Field::RailOperating, firm, 1);
        }
        simulation.world.device.write(
            &simulation.world.economy.state,
            bytemuck::cast_slice(&encode(&state.values)),
        );
        bad_econ_freight::transport::railway::run(&simulation.world, RailStage::Routes);
        bad_econ_freight::transport::railway::run(&simulation.world, RailStage::Quotes);
        bad_econ_freight::transport::railway::run(&simulation.world, RailStage::Routes);
        let private = RailTables::read(
            &simulation.world.device,
            &simulation.world.economy.config.transport.rail,
        )?;
        let previous = state.actors.clone();
        let company = Company::new(Company {
            identity: scenario.config().railway.companies[0].firm,
            sites: scenario
                .config()
                .railway
                .companies
                .iter()
                .map(|company| company.firm)
                .collect(),
        })?;
        company.initialize(&mut state)?;
        state.companies.push(company);
        let updated = simulation.world.economy.config.updated(
            &simulation.world.device,
            &scenario,
            &previous,
            &state,
        );
        let before = &simulation.world.economy.config.transport.rail;
        let after = &updated.transport.rail;
        for (original, retained) in [
            (&before.topology.stations, &after.topology.stations),
            (&before.access, &after.access),
            (
                &before.topology.station_companies,
                &after.topology.station_companies,
            ),
            (&before.topology.segments, &after.topology.segments),
            (&before.topology.materials, &after.topology.materials),
            (&before.topology.routes, &after.topology.routes),
            (&before.topology.quotes, &after.topology.quotes),
            (&before.topology.regions, &after.topology.regions),
            (
                &before.topology.segment_regions,
                &after.topology.segment_regions,
            ),
        ] {
            assert!(bad_econ_compute::gpu::tensor::same_buffer(
                original, retained
            ));
        }
        assert_eq!(RailTables::read(&simulation.world.device, after)?, private);
        simulation.world.economy.config = updated;
        assert_eq!(
            route_cache_states(&simulation)?,
            [u32::from(RouteCacheState::Unknown); 2]
        );
        let rebuilt = Configuration::new(
            &simulation.world.device,
            &scenario,
            &state,
            &bad_econ_routing::Transports,
        );
        assert_eq!(
            simulation.world.device.read(
                &simulation
                    .world
                    .economy
                    .config
                    .transport
                    .rail
                    .companies
                    .companies
            )?,
            simulation
                .world
                .device
                .read(&rebuilt.transport.rail.companies.companies)?
        );
        assert_eq!(
            simulation.world.device.read(
                &simulation
                    .world
                    .economy
                    .config
                    .transport
                    .rail
                    .companies
                    .access_rights
            )?,
            simulation
                .world
                .device
                .read(&rebuilt.transport.rail.companies.access_rights)?
        );
        bad_econ_freight::transport::railway::run(&simulation.world, RailStage::Routes);
        bad_econ_freight::transport::railway::run(&simulation.world, RailStage::Quotes);
        let shared = RailTables::read(
            &simulation.world.device,
            &simulation.world.economy.config.transport.rail,
        )?;
        assert_eq!(shared, RailTables::rebuilt(&simulation, &state)?);
        assert_ne!(shared, private);
        Ok(())
    }

    #[test]
    fn carrier_route_cache_preserves_unaffected_rows_and_access_dependencies_on_gpu() -> Result<()>
    {
        use bad_econ_compute::storage::layout::encode;
        use bad_econ_domain::{
            Checkpoint,
            railway::{RailAgreement, RailSharing},
        };

        #[derive(Clone, Copy, Debug)]
        enum Access {
            Private,
            Shared,
            Agreement,
            Unified,
        }

        let clean = u32::from(RouteCacheState::Clean);
        let dirty = u32::from(RouteCacheState::Dirty);
        for workgroup in [32, 256] {
            for access in [
                Access::Private,
                Access::Shared,
                Access::Agreement,
                Access::Unified,
            ] {
                let mut config: bad_econ_domain::ScenarioConfig =
                    serde_json::from_str(include_str!("../../../../scenarios/railway.json"))?;
                for company in &mut config.railway.companies {
                    company.sharing = match access {
                        Access::Shared => RailSharing::Shared,
                        _ => RailSharing::Private,
                    };
                }
                match access {
                    Access::Agreement => config.railway.sharing_agreements.push(RailAgreement {
                        owner: config.railway.companies[1].firm,
                        carrier: config.railway.companies[0].firm,
                    }),
                    Access::Unified => {
                        unify_operators(&mut config)?;
                    }
                    _ => (),
                }
                let scenario = Scenario::new(config)?;
                let mut state = scenario.initial()?;
                let operators = operators(&scenario, &state);
                for &firm in &operators {
                    state.set(Field::RailBuilt, firm, 1);
                    state.set(Field::RailOperating, firm, 1);
                }
                let simulation = Simulation::from_checkpoint(
                    Checkpoint::new(&scenario, &state)?,
                    bad_econ_compute::testing::device(workgroup)?,
                )?;
                for stage in [RailStage::Routes, RailStage::Quotes] {
                    bad_econ_freight::transport::railway::run(&simulation.world, stage);
                }
                let companies = operators.len();
                let cache = companies * CompanyRecord::WORDS + 2 + companies;
                assert_eq!(
                    simulation.world.device.read_range(
                        &simulation
                            .world
                            .economy
                            .config
                            .transport
                            .rail
                            .companies
                            .companies,
                        cache,
                        companies
                    )?,
                    [dirty, dirty],
                );
                let row_words = (simulation
                    .world
                    .economy
                    .config
                    .transport
                    .rail
                    .topology
                    .nodes as usize)
                    .pow(2)
                    * RouteCell::WORDS;
                for owner in [1usize, 0, 1] {
                    let mut marked = simulation.world.device.read(
                        &simulation
                            .world
                            .economy
                            .config
                            .transport
                            .rail
                            .topology
                            .routes,
                    )?;
                    for carrier in 0..companies {
                        marked[carrier * row_words] = 0x1234_5678 + carrier as u32;
                    }
                    simulation.world.device.write(
                        &simulation
                            .world
                            .economy
                            .config
                            .transport
                            .rail
                            .topology
                            .routes,
                        &marked,
                    );
                    let firm = operators[owner];
                    state.set(
                        Field::RailOperating,
                        firm,
                        1 - state.get(Field::RailOperating, firm),
                    );
                    simulation.world.device.write(
                        &simulation.world.economy.state,
                        bytemuck::cast_slice(&encode(&state.values)),
                    );
                    let expected = RailTables::rebuilt(&simulation, &state)?;
                    bad_econ_freight::transport::railway::run(&simulation.world, RailStage::Routes);
                    let flags = match access {
                        Access::Private => match owner {
                            0 => [dirty, clean],
                            _ => [clean, dirty],
                        },
                        Access::Agreement => match owner {
                            0 => [dirty, clean],
                            _ => [dirty, dirty],
                        },
                        Access::Shared | Access::Unified => [dirty, dirty],
                    };
                    assert_eq!(
                        simulation.world.device.read_range(
                            &simulation
                                .world
                                .economy
                                .config
                                .transport
                                .rail
                                .companies
                                .companies,
                            cache,
                            companies
                        )?,
                        flags,
                        "workgroup {workgroup}, access {access:?}, owner {owner}",
                    );
                    let mut actual = simulation.world.device.read(
                        &simulation
                            .world
                            .economy
                            .config
                            .transport
                            .rail
                            .topology
                            .routes,
                    )?;
                    for carrier in 0..companies {
                        let rows = carrier * row_words..(carrier + 1) * row_words;
                        let reference = match flags[carrier] == dirty {
                            true => &expected.routes,
                            false => &marked,
                        };
                        assert_eq!(actual[rows.clone()], reference[rows], "carrier {carrier}");
                        actual[carrier * row_words] = expected.routes[carrier * row_words];
                    }
                    simulation.world.device.write(
                        &simulation
                            .world
                            .economy
                            .config
                            .transport
                            .rail
                            .topology
                            .routes,
                        &actual,
                    );
                    bad_econ_freight::transport::railway::run(&simulation.world, RailStage::Quotes);
                    assert_eq!(
                        RailTables::read(
                            &simulation.world.device,
                            &simulation.world.economy.config.transport.rail
                        )?,
                        expected
                    );
                    bad_econ_freight::transport::railway::run(&simulation.world, RailStage::Routes);
                    assert_eq!(
                        simulation.world.device.read_range(
                            &simulation
                                .world
                                .economy
                                .config
                                .transport
                                .rail
                                .companies
                                .companies,
                            cache,
                            companies
                        )?,
                        [clean, clean],
                    );
                }
            }
        }
        Ok(())
    }

    #[derive(CubeType, CubeLaunch)]
    struct QuoteCheckInput {
        actors: ActorTable,
        config: EconomyConfig,
        mismatches: Words,
    }

    struct QuoteCheck;

    #[cube]
    impl Kernel for QuoteCheck {
        type Input = QuoteCheckInput;

        fn execute(mut input: QuoteCheckInput, space: &Partitioning) {
            for group in space {
                for unit in &group {
                    let members = Members::of(space, &unit);
                    let actors = input.actors.clone();
                    let index = members.item;
                    let count = input.config.actors;
                    if index < count * count {
                        let buyer = index / count;
                        let seller = index % count;
                        if actors.distance(buyer, seller) <= input.config.search_radius {
                            let mut expected =
                                FreightRoute::by_road(&actors, &input.config, buyer, seller);
                            for company in 0..input.config.transport.rail.company_count {
                                let path =
                                    FreightRequest::new(&actors, &input.config, buyer, seller)
                                        .candidate(&input.config, company);
                                if path.preferred_to(&expected) {
                                    expected.replace(&path);
                                }
                            }
                            let delivery = bad_econ_routing::Delivery::new(
                                buyer,
                                seller,
                                actors.distance(buyer, seller),
                            );
                            let actual = bad_econ_routing::route(&input.config, &delivery);
                            let doubled = bad_econ_routing::Both::<Railways, Railways>::offer(
                                &input.config,
                                &delivery,
                            );
                            let quoted = FreightRequest::new(&actors, &input.config, buyer, seller)
                                .quoted(&input.config);
                            let wanted = expected.route(&input.config.transport.rail);
                            let node = rail_network::nearest_station(
                                &input.config.transport.rail,
                                &actors,
                                buyer,
                            );
                            let access = rail_network::station_distance(
                                &input.config.transport.rail,
                                &actors,
                                buyer,
                                node,
                            );
                            let equal = actual.mode == wanted.mode
                                && doubled.mode == actual.mode
                                && doubled.days == actual.days
                                && doubled.fee == actual.fee
                                && doubled.operator == actual.operator
                                && actual.days == wanted.days
                                && actual.fee == wanted.fee
                                && actual.operator == wanted.operator
                                && (!wanted.networked()
                                    || quoted.foreign_distance == expected.foreign_distance)
                                && input.config.transport.rail.access.get(buyer * 2) == node
                                && input.config.transport.rail.access.get(buyer * 2 + 1) == access;
                            if !equal {
                                input.mismatches.set(0, 1);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn cached_quotes_match_exhaustive_carriers_on_gpu() -> Result<()> {
        let config = serde_json::from_str(include_str!("../../../../scenarios/railway.json"))?;
        let railway = Scenario::new(config)?;
        let mut slow = railway.config().clone();
        slow.shipment_speed = 16;
        slow.railway.speed_multiplier = 2;
        let scenarios = [
            railway,
            Scenario::new(slow)?,
            Scenario::industrial(17, 42, Experiment::Baseline)?,
            Scenario::industrial(17, 42, Experiment::Transport)?,
        ];
        for scenario in scenarios {
            let device = bad_econ_compute::testing::device(64)?;
            let simulation = Simulation::new(scenario, device.clone())?;
            for _ in 0..2 {
                for stage in [
                    RailStage::Infrastructure,
                    RailStage::Access,
                    RailStage::Routes,
                    RailStage::Quotes,
                ] {
                    bad_econ_freight::transport::railway::run(&simulation.world, stage);
                }
                simulation.world.faults().check()?;
                let mismatches = device.tensor(&[0]);
                let count = simulation.world.metadata.actors.len();
                QuoteCheck::launch_tiled(
                    &device,
                    Tiling::whole(ITEMS, count * count, device.workgroup()),
                    |_| QuoteCheckInputLaunch {
                        actors: simulation.world.economy.actors.buffer_arg(),
                        config: simulation.world.economy.config.launch(),
                        mismatches: mismatches.buffer_arg(),
                    },
                );
                assert_eq!(device.read(&mismatches)?, [0]);
            }
        }
        Ok(())
    }

    #[test]
    fn repeated_input_initialization_resets_prior_suppliers_and_preserves_faults_on_gpu()
    -> Result<()> {
        use bad_econ_compute::storage::{flags::FAULT_WORD, layout::encode};
        use bad_econ_domain::Market;

        #[derive(Clone, Copy, Debug)]
        enum ResetCase {
            Suppliers,
            Empty,
            Fault,
        }

        let workgroup = 64;
        let device = bad_econ_compute::testing::device(workgroup)?;
        for case in [ResetCase::Suppliers, ResetCase::Empty, ResetCase::Fault] {
            let scenario = Scenario::industrial(67, 42, Experiment::Transport)?;
            let mut initial = scenario.initial()?;
            initial.set(Field::Bread, 0, 0);
            let simulation = Simulation::new(scenario, device.clone())?;
            let count = initial.actors.len();
            let parameters = simulation.markets_ref().context().first_round_parameters(
                Phase::ProvisionPurchase,
                Market::Input(Good::Bread),
                count,
            )?;
            device.write(
                &simulation.world.economy.state,
                bytemuck::cast_slice(&encode(&initial.values)),
            );
            let mut control = vec![0; simulation.world.economy.control.meta.num_elements()];
            device.write(&simulation.world.economy.control, &control);
            simulation
                .markets_ref()
                .context()
                .market_buffers()
                .start(market::MarketStart::ResetCandidatesAndOrders, &parameters);
            let clean_statuses = device.read_range(
                &simulation.subsystems.economy.market.work.scratch,
                4 * count,
                count,
            )?;
            let cells = (simulation.world.economy.config.spatial_side
                * simulation.world.economy.config.spatial_side) as usize;
            let mut spatial = vec![0; simulation.world.economy.spatial.meta.num_elements()];
            match case {
                ResetCase::Suppliers | ResetCase::Fault => {
                    let suppliers = [0, 67, 68];
                    spatial[cells] = suppliers.len() as u32;
                    for (index, seller) in suppliers.into_iter().enumerate() {
                        spatial[cells + 1 + index] = seller as u32;
                    }
                }
                ResetCase::Empty => (),
            }
            control[FAULT_WORD] = match case {
                ResetCase::Fault => FaultFlags::ARITHMETIC_OVERFLOW.bits(),
                _ => 0,
            };
            let sentinel = 0x1234_5678;
            device.write(&simulation.world.economy.control, &control);
            device.write(&simulation.world.economy.spatial, &spatial);
            device.write(
                &simulation.subsystems.economy.market.work.scratch,
                &vec![
                    sentinel;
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
            simulation
                .markets_ref()
                .context()
                .market_buffers()
                .start(market::MarketStart::ResetOrders, &parameters);
            let expected_statuses = match case {
                ResetCase::Fault => vec![sentinel; count],
                _ => clean_statuses,
            };
            assert_eq!(
                device.read_range(
                    &simulation.subsystems.economy.market.work.scratch,
                    4 * count,
                    count
                )?,
                expected_statuses,
                "{case:?}, workgroup {workgroup}, statuses"
            );
            let actual_control = device.read(&simulation.world.economy.control)?;
            assert_eq!(actual_control[FAULT_WORD], control[FAULT_WORD]);
            assert_eq!(actual_control[LATCH_WORD], control[FAULT_WORD]);
        }
        Ok(())
    }

    #[test]
    fn indexed_routes_match_dense_routes_quotes_and_destination_access_on_gpu() -> Result<()> {
        let scenario = Scenario::new(serde_json::from_str(include_str!(
            "../../../../scenarios/railway.json"
        ))?)?;
        let mut state = scenario.initial()?;
        let network = &scenario.config().railway;
        for company in &network.companies {
            let Row(firm) = scenario.row_of(company.firm).unwrap();
            let built = network
                .segments
                .iter()
                .filter(|segment| segment.company == company.firm)
                .count() as u64;
            state.set(Field::RailBuilt, firm, built);
            state.set(Field::RailOperating, firm, built);
        }
        let device = bad_econ_compute::testing::device(64)?;
        let simulation = Simulation::from_state(scenario.clone(), state.clone(), device.clone())?;
        let stations = network.stations();
        let tables = |storage| {
            let mut config =
                Configuration::new(&device, &scenario, &state, &bad_econ_routing::Transports);
            config.state_stride = simulation.world.economy.config.state_stride;
            config.transport.rail =
                build_with_stations(&device, &scenario, &state, &stations, storage);
            for stage in [RailStage::Routes, RailStage::Quotes] {
                launch(
                    DeviceEconomy {
                        device: &device,
                        config: &config,
                        ..simulation.world.gpu()
                    },
                    &simulation.world.economy.control,
                    stage,
                    0,
                );
            }
            config.transport.rail
        };
        let dense = tables(RouteStorage::Dense);
        let indexed = tables(RouteStorage::Indexed);
        let lookup = device.read(&indexed.topology.station_companies)?;
        let expected = RailTables::read(&device, &dense)?;
        let actual = RailTables::read(&device, &indexed)?;
        let nodes = stations.len();
        let row = nodes * RouteCell::WORDS;
        let missing = [UNREACHABLE, u32::MAX, u32::MAX, 0, 0, UNREACHABLE].repeat(nodes);
        assert!(indexed.topology.route_rows < dense.topology.route_rows);
        for i in 0..dense.topology.route_rows as usize {
            let position = lookup[indexed.topology.route_index as usize + i] as usize;
            let expected_row = match position == indexed.topology.route_rows as usize {
                true => missing.as_slice(),
                false => &expected.routes[i * row..(i + 1) * row],
            };
            assert_eq!(
                &actual.routes[position * row..(position + 1) * row],
                expected_row
            );
        }
        let quote_cells = nodes * nodes * scenario.ring();
        let quote_terms = quote_cells + nodes;
        assert_eq!(
            &actual.quotes[..quote_cells],
            &expected.quotes[..quote_cells]
        );
        assert_eq!(
            &actual.quotes[quote_terms..],
            &expected.quotes[quote_terms..]
        );
        for destination in 0..nodes {
            let connected = (0..nodes).any(|origin| {
                expected.quotes[(origin * nodes + destination + 1) * scenario.ring() - 1]
                    < dense.topology.company_count
            });
            assert_eq!(
                actual.quotes[quote_cells + destination],
                u32::from(connected)
            );
        }
        Ok(())
    }
}
