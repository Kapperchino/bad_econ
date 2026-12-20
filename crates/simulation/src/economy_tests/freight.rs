use bad_econ_compute::{
    system,
    system::{Config, Members, Tiling},
};
use bad_econ_core::world::TableStore;
use bad_econ_domain::railway::RailCapacityField;
use bad_econ_economy::prelude::*;
use bad_econ_freight::transport::railway::{
    freight::{
        accounts::{Limit, LimitMirror, Limits},
        booking::{Booking, BookingMirror},
        capacity::CapacityRequest,
        ship,
    },
    layout::*,
    routing::{FreightRequest, FreightRoute, RouteWalk},
    *,
};
use bad_econ_world::{
    host::{Books, Control, EconomyHost},
    tables::CarrierMirror,
};

pub(crate) mod tests {
    use super::*;
    use crate::Simulation;
    use anyhow::Result;
    use bad_econ_domain::{Identity, Row, Scenario};

    #[test]
    fn freight_after_firm_entry_matches_rebuilt_markets_and_cash_on_gpu() -> Result<()> {
        use crate::registry;

        let mut config: bad_econ_domain::ScenarioConfig =
            serde_json::from_str(include_str!("../../../../scenarios/railway.json"))?;
        config.entrepreneurship.interested_per_mille = bad_econ_domain::PerMille::ZERO;
        let population = config.population.as_mut().expect("explicit population");
        population.households[0].cash = 50_000;
        population.households[0].inventories[Good::Tools] = 2;
        population.households[0].inventories[Good::Wood] = 20;
        for firm in &mut population.firms {
            if firm.good == Good::Railway {
                for good in [Good::Coal, Good::Steel, Good::Locomotives] {
                    firm.inventories[good] = 100;
                }
            }
        }
        let scenario = Scenario::new(config)?;
        let device = bad_econ_compute::testing::device(64)?;
        let mut reused = Simulation::new(scenario.clone(), device.clone())?;
        let mut rebuilt = Simulation::new(scenario.clone(), device.clone())?;
        reused.advance()?;
        rebuilt.advance()?;
        assert_eq!(reused.snapshot, rebuilt.snapshot);
        let count = reused.world.metadata.actors.len();
        let mut requests = vec![registry::request::RequestWord::NONE; count];
        requests[0] = registry::request::RequestWord::produce(Good::Bread);
        let pending = registry::records::from_dense(&requests, &vec![0; count])?;
        let growth = registry::entries::EntryGrowth::new(
            &scenario,
            &reused.world.metadata,
            &reused.migrations,
            &pending,
        )?
        .expect("firm entry");
        reused.entries().commit_entries(growth, &pending)?;
        reused
            .transfer()
            .copy_audited(bad_econ_economy::recovery::CopyDirection::Save)?;
        let mut expected = rebuilt.download()?;
        bad_econ_enterprise::enter(&mut expected, &scenario, &requests)?;
        rebuilt.replace(scenario.clone(), expected)?;
        assert_eq!(reused.download()?, rebuilt.download()?);
        assert_eq!(reused.snapshot, rebuilt.snapshot);
        for _ in 0..3 {
            reused.advance()?;
            rebuilt.advance()?;
            assert_eq!(reused.snapshot, rebuilt.snapshot);
            assert_eq!(reused.download()?, rebuilt.download()?);
        }
        Ok(())
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    enum FitMethod {
        Tracked,
        Exhaustive,
        Bounded,
    }

    #[derive(CubeType, CubeLaunch)]
    struct FitCheckInput {
        output: Words,
        quantity_low: u32,
        quantity_high: u32,
        workers: u32,
        #[cube(comptime)]
        method: FitMethod,
    }

    #[cube]
    fn grain_path(books: &Books, seller: u32, company: u32) -> FreightRoute {
        FreightRequest::new(
            &books.actors,
            &books.config,
            0,
            seller,
            good_word(Good::Grain),
        )
        .candidate(&books.config, company)
    }

    #[system(threads)]
    fn fit_check(
        books: Books,
        mut control: Control,
        limits: Limits,
        input: Config<FitCheckInput>,
        members: Members,
    ) {
        let mut input = input.value;
        let network = &books.config.transport.rail;
        let worker = members.item;
        if worker < input.workers {
            let seller = books.config.actors - 9;
            let path = grain_path(&books, seller, 0);
            let request = CapacityRequest::new(
                &books.config,
                &limits,
                &path,
                ticks(input.quantity_low, input.quantity_high),
                seller,
                zero(),
            );
            let allowed = match comptime!(input.method) {
                FitMethod::Tracked => request.fits_tracked(&mut control.words),
                FitMethod::Exhaustive => request.fits_exhaustive(&mut control.words),
                FitMethod::Bounded => request.fits(&mut control.words),
            };
            input.output.set(4 * worker, u32::cast_from(allowed));
            let mut walk = RouteWalk::new(&path);
            let mut record = walk.next_region(network);
            let mut count = 0u32;
            let mut multiplicity = 0u32;
            while record < network.region_count {
                count += 1;
                multiplicity = max(multiplicity, path.visits(network, record));
                record = walk.next_region(network);
            }
            input.output.set(4 * worker + 1, count);
            let nodes = network.nodes;
            let base = ((path.carrier * nodes + path.origin) * nodes + path.destination)
                * RouteCell::WORDS as u32;
            let visits = network.routes.get(base + 4);
            input.output.set(4 * worker + 2, visits);
            input.output.set(4 * worker + 3, multiplicity);
        }
    }

    #[derive(CubeType, CubeLaunch)]
    struct CandidateWalkInput {
        output: Words,
        company: u32,
    }

    #[system(threads)]
    fn candidate_walk(books: Books, input: Config<CandidateWalkInput>, members: Members) {
        let mut input = input.value;
        let network = &books.config.transport.rail;
        if members.item == 0 {
            let path = grain_path(&books, books.config.actors - 9, input.company);
            let mut walk = RouteWalk::new(&path);
            let mut record = walk.next_region(network);
            let mut count = 0u32;
            let mut owners = 0u32;
            while record < network.region_count {
                count += 1;
                owners |= 1u32 << rail_network::region(network, record, RegionRecord::COMPANY);
                record = walk.next_region(network);
            }
            input.output.set(0, path.carrier);
            input.output.set(1, count);
            input.output.set(2, path.fee);
            input.output.set(3, owners);
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum FitRoute {
        Short,
        Boundary,
        Repeated,
        ManyNodes,
        Property,
        Long,
    }

    impl FitRoute {
        fn scenario(self) -> Result<Scenario> {
            use bad_econ_domain::Position;
            let mut config: bad_econ_domain::ScenarioConfig =
                serde_json::from_str(include_str!("../../../../scenarios/railway.json"))?;
            config.railway.length_unit = match self {
                Self::Short => 1000,
                Self::Boundary => 500,
                Self::Repeated | Self::ManyNodes | Self::Property => 200,
                Self::Long => 20,
            };
            config.wage = 1000;
            if matches!(self, Self::Repeated | Self::ManyNodes | Self::Property) {
                config.railway.segments[0].to = Position { x: 400, y: 400 };
                config.railway.segments[1].company = config.railway.companies[0].firm;
                config.railway.segments[1].from = Position { x: 900, y: 0 };
                config.railway.segments[1].to = Position { x: 400, y: 400 };
            }
            if let Self::Property = self {
                let xs = [0, 150, 550, 1000];
                let ys = [0, 250, 600, 1000];
                config.property = Some(bad_econ_domain::property::PropertyConfig {
                    regions: (0..3)
                        .flat_map(|x| {
                            (0..3).map(move |y| bad_econ_domain::property::PropertyRegion {
                                lower: Position { x: xs[x], y: ys[y] },
                                upper: Position {
                                    x: xs[x + 1],
                                    y: ys[y + 1],
                                },
                                plots: 1_000_000,
                                landowner: Identity(1),
                            })
                        })
                        .collect(),
                    buildings: Vec::new(),
                    orders: Vec::new(),
                });
            }
            if let Self::ManyNodes = self {
                let company = config.railway.companies[1].firm;
                config.railway.segments.extend((0..32).map(|index| {
                    bad_econ_domain::railway::RailSegment {
                        company,
                        from: Position {
                            x: 100 + 2 * index,
                            y: 900,
                        },
                        to: Position {
                            x: 101 + 2 * index,
                            y: 900,
                        },
                    }
                }));
            }
            Scenario::new(config)
        }
    }

    #[derive(Clone, Copy, Debug)]
    struct FitBudget {
        quantity: u64,
        regional_budget: u64,
        sender_budget: u64,
    }

    struct FitFixture {
        simulation: Simulation,
        limits: TableStore,
        output: burn_wgpu::CubeTensor,
        workers: u32,
    }

    #[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
    enum GeometryCheck {
        Segments,
        Routes,
    }

    #[derive(CubeType, CubeLaunch)]
    struct GeometryInput {
        config: EconomyConfig,
        failures: Words,
        #[cube(comptime)]
        check: GeometryCheck,
    }

    #[system(threads)]
    fn route_geometry(input: Config<GeometryInput>, members: Members) {
        let mut input = input.value;
        let index = members.item;
        let config = &input.config;
        match comptime!(input.check) {
            GeometryCheck::Segments => {
                if index < config.transport.rail.segment_count {
                    let base = index * SegmentRecord::WORDS as u32;
                    let owner = config.transport.rail.segments.get(base + 2);
                    let start = config.transport.rail.segments.get(base + 5);
                    let count = config.transport.rail.segments.get(base + 6);
                    for position in 0..count {
                        let record = config.transport.rail.segment_regions.get(start + position);
                        if config
                            .transport
                            .rail
                            .regions
                            .get(record * RegionRecord::WORDS as u32)
                            != owner
                        {
                            input.failures.set(0, 1);
                        }
                        for earlier in 0..position {
                            if config.transport.rail.segment_regions.get(start + earlier) == record
                            {
                                input.failures.set(0, 1);
                            }
                        }
                    }
                }
            }
            GeometryCheck::Routes => {
                let nodes = config.transport.rail.nodes;
                if index < config.transport.rail.company_count * nodes * nodes {
                    let base = index * RouteCell::WORDS as u32;
                    if config.transport.rail.routes.get(base + 2)
                        < config.transport.rail.company_count
                    {
                        let path = FreightRoute {
                            days: 0,
                            fee: config.transport.rail.routes.get(base + 3),
                            origin: index / nodes % nodes,
                            destination: index % nodes,
                            carrier: index / (nodes * nodes),
                            foreign_distance: config.transport.rail.routes.get(base + 5),
                        };
                        let mut walk = RouteWalk::new(&path);
                        let mut record = walk.next_region(&config.transport.rail);
                        let mut count = 0u32;
                        let mut multiplicity = 0u32;
                        while record < config.transport.rail.region_count {
                            count += 1;
                            multiplicity =
                                max(multiplicity, path.visits(&config.transport.rail, record));
                            record = walk.next_region(&config.transport.rail);
                        }
                        let bound = config.transport.rail.routes.get(base + 4);
                        let traversal = path.traverse(&config.transport.rail);
                        if bound == 0
                            || bound < multiplicity
                            || bound > max(count, 1)
                            || traversal.visits != count
                            || traversal.segments < multiplicity
                        {
                            input.failures.set(0, 1);
                        }
                    }
                }
            }
        }
    }

    impl FitFixture {
        fn new(route: FitRoute, workgroup: u32, workers: u32) -> Result<Self> {
            let scenario = route.scenario()?;
            let device = bad_econ_compute::testing::device(workgroup)?;
            let simulation = Simulation::new(scenario.clone(), device.clone())?;
            let mut state = scenario.initial()?;
            for company in &scenario.config().railway.companies {
                let firm = state
                    .actors
                    .firm_indices()
                    .find(|&index| state.actors.at(index).identity == company.firm)
                    .expect("railway operator");
                let built = scenario
                    .config()
                    .railway
                    .segments
                    .iter()
                    .filter(|segment| segment.company == company.firm)
                    .count() as u64;
                state.set(Field::RailBuilt, firm, built);
                state.set(Field::RailOperating, firm, built);
            }
            simulation.world.write_state(&state.values);
            for stage in [RailStage::Access, RailStage::Routes, RailStage::Quotes] {
                bad_econ_freight::transport::railway::run(&simulation.world, stage)?;
            }
            let config = &simulation.world.economy.config;
            let rows = config.actors + config.transport.rail.topology.region_count;
            let limits = TableStore::vacant::<Limit>(&device).sized(&device, rows as usize);
            Ok(Self {
                simulation,
                limits,
                output: device.empty(workers as usize * 4),
                workers,
            })
        }

        fn budgets(&self, case: FitBudget) {
            let world = &self.simulation.world;
            let seller = world.economy.config.actors as usize - 9;
            let mut limits = LimitMirror::from(self.limits.mirror());
            (0..self.limits.rows).for_each(|row| {
                limits.set_available(
                    row,
                    match row == seller {
                        true => case.sender_budget,
                        false => case.regional_budget,
                    },
                )
            });
            world.device.write(&self.limits.buffer, &limits.cells.words);
            world.faults().clear();
        }

        fn host(&self) -> Result<EconomyHost<'_>> {
            Ok(self
                .simulation
                .world
                .hosted()?
                .adopting([self.limits.clone()]))
        }

        fn launch(&self, quantity: u64, method: FitMethod) -> Result<()> {
            self.host()?.dispatch(
                fit_check,
                Tiling::items(self.workers as usize),
                FitCheckInputLaunch {
                    output: self.output.buffer_arg(),
                    quantity_low: quantity as u32,
                    quantity_high: (quantity >> 32) as u32,
                    workers: self.workers,
                    method,
                },
            );
            Ok(())
        }

        fn walk_candidate(&self, company: u32) -> Result<Vec<u32>> {
            self.host()?.dispatch(candidate_walk, Tiling::items(1), {
                CandidateWalkInputLaunch {
                    output: self.output.buffer_arg(),
                    company,
                }
            });
            self.simulation.world.device.read_range(&self.output, 0, 4)
        }
    }

    fn check_fit_route(route: FitRoute) -> Result<()> {
        for workgroup in [32, 64, 256] {
            let fixture = FitFixture::new(route, workgroup, 1)?;
            for case in [
                FitBudget {
                    quantity: 0,
                    regional_budget: 0,
                    sender_budget: 0,
                },
                FitBudget {
                    quantity: 1,
                    regional_budget: u64::MAX,
                    sender_budget: u64::MAX,
                },
                FitBudget {
                    quantity: 1,
                    regional_budget: 1,
                    sender_budget: u64::MAX,
                },
                FitBudget {
                    quantity: 1,
                    regional_budget: 2,
                    sender_budget: u64::MAX,
                },
                FitBudget {
                    quantity: 2,
                    regional_budget: 1,
                    sender_budget: u64::MAX,
                },
                FitBudget {
                    quantity: 2,
                    regional_budget: 3,
                    sender_budget: u64::MAX,
                },
                FitBudget {
                    quantity: 2,
                    regional_budget: 6,
                    sender_budget: u64::MAX,
                },
                FitBudget {
                    quantity: 1,
                    regional_budget: 8,
                    sender_budget: u64::MAX,
                },
                FitBudget {
                    quantity: 2,
                    regional_budget: 16,
                    sender_budget: u64::MAX,
                },
                FitBudget {
                    quantity: u64::from(u32::MAX),
                    regional_budget: u64::MAX,
                    sender_budget: u64::MAX,
                },
                FitBudget {
                    quantity: 1u64 << 32,
                    regional_budget: u64::MAX,
                    sender_budget: u64::MAX,
                },
                FitBudget {
                    quantity: u64::MAX,
                    regional_budget: u64::MAX,
                    sender_budget: u64::MAX,
                },
                FitBudget {
                    quantity: u64::MAX,
                    regional_budget: 0,
                    sender_budget: 0,
                },
            ] {
                let mut observations = Vec::new();
                for method in [
                    FitMethod::Tracked,
                    FitMethod::Exhaustive,
                    FitMethod::Bounded,
                ] {
                    fixture.budgets(case);
                    fixture.launch(case.quantity, method)?;
                    let device = &fixture.simulation.world.device;
                    let mut values = device.read_range(&fixture.output, 0, 4)?;
                    match route {
                        FitRoute::Long => assert!(values[1] > 16),
                        FitRoute::Repeated | FitRoute::ManyNodes => assert_eq!(values[1], 9),
                        FitRoute::Property => assert_eq!(values[1], 5),
                        FitRoute::Boundary => assert_eq!(values[1], 3),
                        FitRoute::Short => assert_eq!(values[1], 2),
                    }
                    assert!(values[2] >= values[3]);
                    assert!(values[2] <= values[1].max(1));
                    assert_eq!(values[2], 2);
                    values.push(
                        FaultFlags::read(&device.read(&fixture.simulation.world.economy.control)?)?
                            .bits(),
                    );
                    observations.push(values);
                }
                assert_eq!(
                    observations[0], observations[1],
                    "{route:?}, workgroup {workgroup}, {case:?}"
                );
                assert_eq!(
                    observations[0], observations[2],
                    "bounded {route:?}, workgroup {workgroup}, {case:?}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn monotone_segment_regions_bound_every_route_resource_multiplicity_on_gpu() -> Result<()> {
        for route in [
            FitRoute::Short,
            FitRoute::Boundary,
            FitRoute::Repeated,
            FitRoute::ManyNodes,
            FitRoute::Property,
            FitRoute::Long,
        ] {
            let fixture = FitFixture::new(route, 64, 1)?;
            let simulation = &fixture.simulation;
            let device = &simulation.world.device;
            let failures = device.tensor(&[0]);
            for check in [GeometryCheck::Segments, GeometryCheck::Routes] {
                let count = match check {
                    GeometryCheck::Segments => {
                        simulation
                            .world
                            .economy
                            .config
                            .transport
                            .rail
                            .topology
                            .segment_count
                    }
                    GeometryCheck::Routes => {
                        simulation
                            .world
                            .economy
                            .config
                            .transport
                            .rail
                            .topology
                            .company_count
                            * simulation
                                .world
                                .economy
                                .config
                                .transport
                                .rail
                                .topology
                                .nodes
                                .pow(2)
                    }
                };
                bad_econ_compute::system::dispatch(
                    device,
                    route_geometry,
                    Tiling::items(count as usize),
                    GeometryInputLaunch {
                        config: simulation.world.economy.config.launch(),
                        failures: failures.buffer_arg(),
                        check,
                    },
                );
                assert_eq!(device.read(&failures)?, [0], "{route:?}, {check:?}");
            }
        }
        Ok(())
    }

    #[test]
    fn rail_walks_charge_every_region_and_owner_while_road_walks_none_on_gpu() -> Result<()> {
        let within = FitFixture::new(FitRoute::Short, 64, 1)?;
        assert_eq!(within.walk_candidate(0)?, [0, 2, 2 * 2 + 5, 0b11]);
        assert_eq!(within.walk_candidate(1)?, [u32::MAX, 0, 0, 0]);
        let across = FitFixture::new(FitRoute::Boundary, 64, 1)?;
        assert_eq!(across.walk_candidate(0)?, [0, 3, 3 * 2 + 2 * 5, 0b11]);
        Ok(())
    }

    #[test]
    fn freight_fit_methods_agree_across_routes_and_wide_faults_on_gpu() -> Result<()> {
        [
            FitRoute::Short,
            FitRoute::Boundary,
            FitRoute::Repeated,
            FitRoute::ManyNodes,
            FitRoute::Property,
            FitRoute::Long,
        ]
        .into_iter()
        .try_for_each(check_fit_route)
    }

    #[test]
    fn route_visit_bounds_follow_cached_service_and_preserve_zero_region_fits_on_gpu() -> Result<()>
    {
        let mut fixture = FitFixture::new(FitRoute::Repeated, 64, 1)?;
        let simulation = &fixture.simulation;
        let device = &simulation.world.device;
        let access = device.read(&simulation.world.economy.config.transport.rail.access)?;
        let seller = simulation.world.economy.config.actors as usize - 9;
        let nodes = simulation
            .world
            .economy
            .config
            .transport
            .rail
            .topology
            .nodes as usize;
        let origin = access[2 * seller] as usize;
        let destination = access[0] as usize;
        let base = (origin * nodes + destination) * RouteCell::WORDS;
        let original = device.read(
            &simulation
                .world
                .economy
                .config
                .transport
                .rail
                .topology
                .routes,
        )?;
        assert_eq!(original[base + 4], 2);
        for _ in 0..2 {
            bad_econ_freight::transport::railway::run(&simulation.world, RailStage::Routes)?;
            assert_eq!(
                device.read(
                    &simulation
                        .world
                        .economy
                        .config
                        .transport
                        .rail
                        .topology
                        .routes
                )?,
                original
            );
        }
        let companies = device.read(
            &simulation
                .world
                .economy
                .config
                .transport
                .rail
                .companies
                .companies,
        )?;
        let operator = companies[0] as usize;
        let operating = (Field::RailOperating as usize
            * simulation.world.economy.config.state_stride as usize
            + operator)
            * 2;
        let state = device.read(&simulation.world.economy.state)?;
        let mut suspended = state.clone();
        suspended[operating] = 0;
        suspended[operating + 1] = 0;
        device.write(&simulation.world.economy.state, &suspended);
        bad_econ_freight::transport::railway::run(&simulation.world, RailStage::Routes)?;
        let stopped = device.read(
            &simulation
                .world
                .economy
                .config
                .transport
                .rail
                .topology
                .routes,
        )?;
        assert_eq!(stopped[base + 2], u32::MAX);
        assert_eq!(stopped[base + 4], 0);
        device.write(&simulation.world.economy.state, &state);
        bad_econ_freight::transport::railway::run(&simulation.world, RailStage::Routes)?;
        bad_econ_freight::transport::railway::run(&simulation.world, RailStage::Quotes)?;
        assert_eq!(
            device.read(
                &simulation
                    .world
                    .economy
                    .config
                    .transport
                    .rail
                    .topology
                    .routes
            )?,
            original
        );
        fixture
            .simulation
            .world
            .economy
            .config
            .transport
            .rail
            .topology
            .region_count = 0;
        let simulation = &fixture.simulation;
        let device = &simulation.world.device;
        let store = &simulation
            .world
            .economy
            .config
            .transport
            .rail
            .companies
            .carriers;
        let mut carriers = CarrierMirror::from(store.download(device)?);
        (0..store.rows)
            .for_each(|row| carriers.set_routes(row, u32::from(RouteCacheState::Unknown)));
        device.write(&store.buffer, &carriers.cells.words);
        bad_econ_freight::transport::railway::run(&simulation.world, RailStage::Routes)?;
        bad_econ_freight::transport::railway::run(&simulation.world, RailStage::Quotes)?;
        assert_eq!(
            device.read(
                &simulation
                    .world
                    .economy
                    .config
                    .transport
                    .rail
                    .topology
                    .routes
            )?[base + 4],
            1
        );
        for quantity in [0, 1, u64::from(u32::MAX), 1u64 << 32, u64::MAX] {
            let mut observations = Vec::new();
            for method in [FitMethod::Tracked, FitMethod::Bounded] {
                fixture.budgets(FitBudget {
                    quantity,
                    regional_budget: 0,
                    sender_budget: u64::MAX,
                });
                fixture.launch(quantity, method)?;
                let mut values = device.read_range(&fixture.output, 0, 4)?;
                assert_eq!(values[1..], [0, 1, 0]);
                values.push(
                    FaultFlags::read(&device.read(&simulation.world.economy.control)?)?.bits(),
                );
                observations.push(values);
            }
            assert_eq!(observations[0], observations[1], "quantity {quantity}");
        }
        Ok(())
    }

    #[derive(Clone, Copy, Debug)]
    enum Seller {
        Firm(Good),
        Household,
    }

    #[derive(Clone, Copy, Debug)]
    enum FreightLoad {
        Available,
        Unavailable,
        Sparse,
        Constrained,
        SparseConstrained,
        CashConstrained,
        Cascading,
        Empty,
    }

    const ROUTE_RECORDS: u64 = 2;
    const ROUTE_FEE: u64 = ROUTE_RECORDS * 2 + 5;

    impl FreightLoad {
        fn accepts(self, buyer: usize) -> bool {
            match self {
                Self::Available
                | Self::Unavailable
                | Self::Constrained
                | Self::CashConstrained
                | Self::Cascading => true,
                Self::Sparse | Self::SparseConstrained => buyer.is_multiple_of(3),
                Self::Empty => false,
            }
        }

        fn capacity(self) -> u64 {
            match self {
                Self::Unavailable => 0,
                Self::Constrained | Self::SparseConstrained => 7,
                Self::Cascading => 5,
                _ => 1000,
            }
        }

        fn budget(self, charge: u64) -> u64 {
            match self {
                Self::CashConstrained => 7 * charge,
                Self::Cascading => charge,
                _ => 1000 * charge,
            }
        }

        fn sender(self, buyer: usize, first: usize) -> usize {
            first
                + match self {
                    Self::Cascading => match buyer / 5 {
                        0 => 0,
                        1 => 3,
                        _ => 4,
                    },
                    _ => 0,
                }
        }
    }

    struct FreightFixture {
        scenario: Scenario,
        device: bad_econ_compute::Device,
        simulation: Simulation,
        state: bad_econ_domain::State,
        good: Good,
        wagon: u64,
        road: u64,
        seller: usize,
        buyers: usize,
        shipments: usize,
        accepted: Vec<usize>,
        delivered_buyers: Vec<usize>,
        bookings: TableStore,
    }

    const FREIGHT_WAGE: u32 = 20;

    fn wagon_kilograms(good: Good) -> u64 {
        u64::from(bad_econ_domain::Vehicle::Wagon.freight_grams(good)).div_ceil(1000)
    }

    fn shipped(source: Seller) -> Good {
        match source {
            Seller::Firm(good) => good,
            Seller::Household => Good::Bread,
        }
    }

    impl FreightFixture {
        fn new(source: Seller, load: FreightLoad, buyers: usize, workgroup: u32) -> Result<Self> {
            use bad_econ_domain::{HouseholdSeed, Position, ScenarioConfig};
            let mut config: ScenarioConfig =
                serde_json::from_str(include_str!("../../../../scenarios/railway.json"))?;
            let wagon = wagon_kilograms(shipped(source));
            let room = load.capacity() * wagon;
            config.railway.units_per_level = room.max(1) as u32;
            config.wage = FREIGHT_WAGE;
            let population = config.population.as_mut().unwrap();
            let template = population.households[0].clone();
            population
                .households
                .extend(
                    (population.households.len()..buyers).map(|index| HouseholdSeed {
                        identity: Identity(100 + index as u64),
                        ..template.clone()
                    }),
                );
            if let FreightLoad::Cascading = load {
                population.households.truncate(15);
            }
            for household in &mut population.households {
                household.position = Position { x: 900, y: 0 };
            }
            config.households = population.households.len() as u32;
            let buyers = config.households as usize;
            let population = config.population.as_mut().unwrap();
            let good = match source {
                Seller::Firm(good) => {
                    population.firms[0].good = good;
                    good
                }
                Seller::Household => {
                    population.households[buyers - 1].position = population.firms[0].position;
                    Good::Bread
                }
            };
            let seller = match source {
                Seller::Firm(_) => buyers,
                Seller::Household => buyers - 1,
            };
            let shipments = buyers.min(seller);
            let charge = wagon * ROUTE_FEE;
            let road =
                bad_econ_domain::railway::Carting::of(config.shifts).fare(FREIGHT_WAGE, good, 9);
            let scenario = Scenario::new(config)?;
            let device = bad_econ_compute::testing::device(workgroup)?;
            let simulation = Simulation::new(scenario.clone(), device.clone())?;
            let mut state = scenario.initial()?;
            state.set(Field::Cash, seller, load.budget(charge));
            if let FreightLoad::Cascading = load {
                state.set(Field::Cash, seller + 3, load.budget(charge));
                state.set(Field::Cash, seller + 4, load.budget(charge));
            }
            let count = state.actors.len();
            let mut actors = device.read(&simulation.world.economy.actors)?;
            let kind = bad_econ_economy::layout::ActorLayout::KIND * count;
            actors[kind..kind + shipments].fill(Good::Flour as u32);
            device.write(&simulation.world.economy.actors, &actors);
            for firm in [buyers + 1, buyers + 2] {
                state.set(Field::RailBuilt, firm, 1);
                state.set(Field::RailOperating, firm, 1);
                state.set(Field::Railway, firm, room);
            }
            for region in 0..scenario.rail_geography().regions.len() {
                for (field, amount) in [
                    (RailCapacityField::Level, 1),
                    (RailCapacityField::Available, room),
                ] {
                    let coordinate = scenario
                        .rail_geography()
                        .coordinate(&scenario, &state, field, region);
                    state.values[coordinate] = amount;
                }
            }
            let accepted = (0..shipments)
                .filter(|&buyer| load.accepts(buyer))
                .collect::<Vec<_>>();
            let delivered_buyers = match load {
                FreightLoad::Cascading => vec![0, 5],
                _ => accepted
                    .iter()
                    .copied()
                    .take((load.capacity() as usize).min((load.budget(charge) / charge) as usize))
                    .collect(),
            };
            for buyer in 0..shipments {
                let delivery = state.cartage_coordinate(good, 9, scenario.layout(), buyer);
                let amount = u64::from(load.accepts(buyer));
                state.values[delivery.0 as usize] = amount;
                state.set(Field::RoadFreight, buyer, amount);
                state.set(Field::CartagePayable, buyer, amount * road);
            }
            let bookings = TableStore::filled::<Booking, BookingMirror, _>(
                &device,
                &accepted,
                |bookings, order, &buyer| {
                    bookings.set_buyer(order, buyer as u32);
                    bookings.set_seller(order, load.sender(buyer, seller) as u32);
                    bookings.set_good(order, good as u32);
                    bookings.set_bought(order, 1);
                    bookings.set_quantity(order, 1);
                    bookings.set_place(order, order as u32);
                },
            );
            simulation.world.write_state(&state.values);
            for stage in [RailStage::Access, RailStage::Routes, RailStage::Quotes] {
                bad_econ_freight::transport::railway::run(&simulation.world, stage)?;
            }
            Ok(Self {
                scenario,
                device,
                simulation,
                state,
                good,
                wagon,
                road,
                seller,
                buyers,
                shipments,
                accepted,
                delivered_buyers,
                bookings,
            })
        }

        fn ship(&self) -> Result<()> {
            ship(
                self.simulation
                    .world
                    .hosted()?
                    .adopting([self.bookings.clone()]),
            )
        }

        fn settled(&self) -> Result<bad_econ_domain::State> {
            Ok(bad_econ_domain::State {
                values: self.simulation.world.read_state()?,
                ..self.state.clone()
            })
        }
    }

    fn shipped_freight(
        source: Seller,
        load: FreightLoad,
        buyers: usize,
        workgroup: u32,
    ) -> Result<Vec<u64>> {
        let fixture = FreightFixture::new(source, load, buyers, workgroup)?;
        fixture.ship()?;
        fixture.simulation.world.faults().check()?;
        let state = &fixture.state;
        let actual = fixture.settled()?;
        let FreightFixture {
            scenario,
            good,
            wagon,
            road,
            seller,
            buyers,
            delivered_buyers,
            ..
        } = &fixture;
        let (good, seller) = (*good, *seller);
        assert_eq!(
            actual.get(Field::Cash, seller),
            state.get(Field::Cash, seller)
                - delivered_buyers
                    .iter()
                    .filter(|&&buyer| load.sender(buyer, seller) == seller)
                    .count() as u64
                    * wagon
                    * ROUTE_FEE
        );
        let carried = delivered_buyers.len() as u64 * wagon;
        assert_eq!(
            actual.get(Field::RailRevenue, buyers + 1),
            carried * ROUTE_RECORDS * 2
        );
        assert_eq!(actual.get(Field::RailRevenue, buyers + 2), carried * 5);
        for firm in [buyers + 1, buyers + 2] {
            assert_eq!(
                actual.get(Field::Railway, firm),
                load.capacity() * wagon - carried
            );
        }
        let wanted = fixture.accepted.len() as u64 * wagon;
        for region in 0..scenario.rail_geography().regions.len() {
            let read = |field| {
                actual.values[scenario
                    .rail_geography()
                    .coordinate(scenario, &actual, field, region)]
            };
            assert_eq!(
                read(RailCapacityField::Available),
                load.capacity() * wagon - carried
            );
            assert!(read(RailCapacityField::Demand) >= wanted);
        }
        for buyer in 0..fixture.shipments {
            let delivery = actual.shipment_coordinate(
                good,
                (fixture.simulation.world.clock.kernel_day()? as usize + 1) % scenario.ring(),
                scenario.layout(),
                buyer,
            );
            let delivered = delivered_buyers.contains(&buyer);
            assert_eq!(actual.values[delivery.0 as usize], u64::from(delivered));
            let animal = actual.cartage_coordinate(good, 9, scenario.layout(), buyer);
            let waiting = u64::from(load.accepts(buyer) && !delivered);
            assert_eq!(actual.get(Field::RoadFreight, buyer), waiting);
            assert_eq!(actual.get(Field::CartagePayable, buyer), waiting * road);
            assert_eq!(actual.values[animal.0 as usize], waiting);
        }
        Ok(actual.values)
    }

    #[test]
    fn rail_returns_the_unused_road_fare_a_household_reserved_on_gpu() -> Result<()> {
        let mut fixture =
            FreightFixture::new(Seller::Firm(Good::Bread), FreightLoad::Available, 8, 64)?;
        let road_fare = fixture.road;
        let world = &fixture.simulation.world;
        let kind = bad_econ_economy::layout::ActorLayout::KIND * fixture.state.actors.len();
        let mut actors = fixture.device.read(&world.economy.actors)?;
        actors[kind..kind + fixture.shipments].fill(bad_econ_domain::ActorKind::HOUSEHOLD_WORD);
        fixture.device.write(&world.economy.actors, &actors);
        for &buyer in &fixture.accepted {
            fixture.state.set(Field::CartagePayable, buyer, 0);
            fixture.state.set(Field::DeliveryEscrow, buyer, road_fare);
        }
        world.write_state(&fixture.state.values);
        fixture.ship()?;
        fixture.simulation.world.faults().check()?;
        let settled = fixture.settled()?;
        assert_eq!(fixture.delivered_buyers, fixture.accepted);
        for &buyer in &fixture.delivered_buyers {
            assert_eq!(settled.get(Field::RoadFreight, buyer), 0);
            assert_eq!(settled.get(Field::DeliveryEscrow, buyer), 0);
            assert_eq!(settled.get(Field::CartagePayable, buyer), 0);
            assert_eq!(
                settled.get(Field::Cash, buyer),
                fixture.state.get(Field::Cash, buyer) + road_fare - fixture.wagon * ROUTE_FEE
            );
        }
        assert_eq!(
            settled.get(Field::Cash, fixture.seller),
            fixture.state.get(Field::Cash, fixture.seller)
        );
        Ok(())
    }

    #[test]
    fn a_carrier_whose_revenue_overflows_its_cash_faults_on_gpu() -> Result<()> {
        let mut fixture =
            FreightFixture::new(Seller::Firm(Good::Bread), FreightLoad::Constrained, 389, 64)?;
        fixture.state.set(Field::Cash, fixture.buyers + 1, u64::MAX);
        fixture.simulation.world.write_state(&fixture.state.values);
        fixture.ship()?;
        let error = fixture
            .simulation
            .world
            .faults()
            .check()
            .expect_err("the carrier revenue overflow must fault");
        assert!(error.to_string().contains("ARITHMETIC_OVERFLOW"));
        Ok(())
    }

    #[test]
    fn crowded_tracks_and_empty_purses_turn_away_the_back_of_the_line_on_gpu() -> Result<()> {
        for load in [
            FreightLoad::Available,
            FreightLoad::Unavailable,
            FreightLoad::Sparse,
            FreightLoad::Constrained,
            FreightLoad::SparseConstrained,
            FreightLoad::CashConstrained,
            FreightLoad::Cascading,
            FreightLoad::Empty,
        ] {
            for (source, workgroup) in [
                (Seller::Firm(Good::Bread), 32),
                (Seller::Firm(Good::Tools), 64),
                (Seller::Household, 256),
            ] {
                assert_eq!(
                    shipped_freight(source, load, 389, workgroup)?,
                    shipped_freight(source, load, 389, 128)?,
                    "{source:?} {load:?} workgroup {workgroup}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn freight_keeps_its_line_at_workgroup_boundaries_on_gpu() -> Result<()> {
        for buyers in [63, 64, 65, 70, 71, 72] {
            shipped_freight(
                Seller::Firm(Good::Bread),
                FreightLoad::Constrained,
                buyers,
                64,
            )?;
        }
        Ok(())
    }

    #[test]
    fn buffered_days_book_the_same_freight_as_phases_through_registry_growth_on_gpu() -> Result<()>
    {
        buffered_freight(TrackRoom::Ample)?;
        buffered_freight(TrackRoom::Scarce)
    }

    #[derive(Clone, Copy)]
    enum TrackRoom {
        Ample,
        Scarce,
    }

    fn buffered_freight(room: TrackRoom) -> Result<()> {
        use crate::{Trace, registry};
        use bad_econ_domain::{HouseholdSeed, Position};
        use bad_econ_economy::recovery::CopyDirection;

        fn enter_bakery(simulation: &mut Simulation) -> Result<()> {
            let count = simulation.world.metadata.actors.len();
            let mut requests = vec![registry::request::RequestWord::NONE; count];
            requests[0] = registry::request::RequestWord::produce(Good::Bread);
            let pending = registry::records::from_dense(&requests, &vec![0; count])?;
            let growth = registry::entries::EntryGrowth::new(
                &simulation.world.scenario,
                &simulation.world.metadata,
                &simulation.migrations,
                &pending,
            )?
            .expect("funded bakery entry");
            simulation.entries().commit_entries(growth, &pending)?;
            simulation.transfer().copy_audited(CopyDirection::Save)
        }

        let mut config: bad_econ_domain::ScenarioConfig =
            serde_json::from_str(include_str!("../../../../scenarios/railway.json"))?;
        config.railway.units_per_level = match room {
            TrackRoom::Ample => 100_000,
            TrackRoom::Scarce => 12,
        };
        config.wage = FREIGHT_WAGE;
        config.entrepreneurship.interested_per_mille = bad_econ_domain::PerMille::ZERO;
        let population = config
            .population
            .as_mut()
            .expect("explicit railway population");
        let template = population.households[0].clone();
        population
            .households
            .extend((0..24).map(|index| HouseholdSeed {
                identity: Identity(100 + index),
                ..template.clone()
            }));
        for household in &mut population.households {
            household.cash = 50_000;
            household.position = Position { x: 900, y: 0 };
            household.inventories[Good::Bread] = 100;
        }
        population.households[0].inventories[Good::Tools] = 10;
        population.households[0].inventories[Good::Wood] = 100;
        for firm in &mut population.firms {
            firm.cash = 1_000_000;
            if firm.good == Good::Railway {
                for good in [Good::Coal, Good::Steel, Good::Locomotives] {
                    firm.inventories[good] = 100;
                }
            }
        }
        config.households = population.households.len() as u32;
        add_bread_shops(&mut config, 500..524, Position { x: 900, y: 0 }, 0)?;
        let scenario = Scenario::new(config)?;
        let device = bad_econ_compute::testing::device(64)?;
        let mut warmup = Simulation::new(scenario.clone(), device.clone())?;
        warmup.advance()?;
        let mut state = warmup.download()?;
        let Row(first_shop) = scenario.row_of(Identity(500)).unwrap();
        for shop in first_shop..first_shop + 24 {
            state.set(Field::Cash, shop, state.get(Field::Cash, shop) + 200);
            state.set(Field::Cash, 0, state.get(Field::Cash, 0) - 200);
        }
        let mut buffered = Simulation::from_state(scenario.clone(), state.clone(), device.clone())?;
        let mut synchronous = Simulation::from_state(scenario, state, device)?;
        buffered.advance()?;
        for phase in Phase::ALL {
            synchronous.phase(phase, Trace::Discard)?;
        }
        assert_eq!(buffered.download()?, synchronous.download()?);
        assert_eq!(buffered.snapshot, synchronous.snapshot);
        assert!(buffered.snapshot.used[Good::Railway] > 0);
        enter_bakery(&mut buffered)?;
        enter_bakery(&mut synchronous)?;
        assert_eq!(buffered.download()?, synchronous.download()?);
        for _ in 0..2 {
            buffered.advance()?;
            for phase in Phase::ALL {
                synchronous.phase(phase, Trace::Discard)?;
            }
            assert_eq!(buffered.download()?, synchronous.download()?);
            assert_eq!(buffered.snapshot, synchronous.snapshot);
        }
        assert_eq!(buffered.checkpoint()?, synchronous.checkpoint()?);
        Ok(())
    }

    fn add_bread_shops(
        config: &mut bad_econ_domain::ScenarioConfig,
        shops: std::ops::Range<u64>,
        position: bad_econ_domain::Position,
        cash: u64,
    ) -> Result<()> {
        use bad_econ_domain::{FirmSeed, PerGood, PerMille, Technique, enterprise::Distributor};
        let population = config.population.as_mut().unwrap();
        for identity in shops {
            population.firms.push(FirmSeed {
                identity: Identity(identity),
                owner: Identity(1),
                position,
                good: Good::Bread,
                cash,
                inventories: PerGood::default(),
                capacity: 1,
                technique: Technique::new(1, 1, 1)?,
                wage: 1,
                price: 20,
            });
            config.distributors.push(Distributor {
                firm: Identity(identity),
                good: Good::Bread,
                handling_minutes: 1,
                units_per_shift: 1,
                reserve_days: 1,
                margin_per_mille: PerMille::literal(250),
            });
        }
        config.firms = population.firms.len() as u32;
        Ok(())
    }
}
