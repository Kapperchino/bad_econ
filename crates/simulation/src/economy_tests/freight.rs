use bad_econ_core::{
    operator::Excerpt,
    parameters, system,
    system::System,
    table,
    table::{ColumnMarker, Ref, TableName},
    tally::{Fill, Sheet},
    world::{TableStore, Version, World as CoreWorld},
};
use bad_econ_domain::railway::RailCapacityField;
use bad_econ_economy::prelude::*;
use bad_econ_freight::transport::railway::{
    freight::{
        Rail,
        accounts::{Limit, LimitMirror, Limits},
        booking::{Booking, BookingMirror},
        capacity::CapacityRequest,
        ship,
    },
    layout::ROAD,
    rail_network::RailMap,
    routing::{FreightRequest, FreightRoute, RouteWalk},
    *,
};
use bad_econ_world::{
    host::Control,
    tables::{Actor, Profile, ProfileMirror, actor},
    transport::rail::{
        Carrier, CarrierMirror, Crossing, RailRegion, RailRoute, RailRouteRow, Segment, SegmentRow,
        Stop, Terminal,
    },
};

pub(crate) mod tests {
    use super::*;
    use crate::Simulation;
    use anyhow::Result;
    use bad_econ_core::world::Rewound;
    use bad_econ_domain::{Identity, Row, Scenario, StateValues};

    fn recast(simulation: &Simulation, rows: usize, kind: u32) -> Result<()> {
        let device = &simulation.world.device;
        let store = simulation.world.table(Profile::NAME);
        let mut profiles = ProfileMirror::from(store.download(device)?);
        (0..rows).for_each(|row| profiles.set_kind(row, kind));
        device.write(&store.buffer, &profiles.cells.words);
        Ok(())
    }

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
        reused.world.save()?;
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

    #[derive(Debug, PartialEq)]
    struct FitObservation {
        fits: bool,
        regions: u32,
        visits: u32,
        multiplicity: u32,
        faults: FaultFlags,
    }

    #[table]
    pub struct Parcel {
        quantity: Ticks,
        fits: bool,
        regions: u32,
        visits: u32,
        multiplicity: u32,
    }

    #[parameters]
    struct FitTerms {
        #[cube(comptime)]
        method: FitMethod,
    }

    #[cube]
    fn grain_path(
        config: &EconomyConfig,
        profiles: &Profiles<Reading>,
        rail: &Rail,
        seller: u32,
        carrier: u32,
    ) -> FreightRoute {
        let timetable = &rail.timetable;
        let request = FreightRequest::new(
            profiles,
            config,
            timetable,
            0,
            seller,
            good_word(Good::Grain),
        );
        let origin = timetable.terminal(seller).station().row();
        let mut called = u32::new(comptime!(i64::from(ROAD)));
        for stop in 0..rail.map.stops.count() {
            let call = rail.map.stops.at(Ref::<Stop>::new(stop));
            let serves = call.station().row() == origin && call.carrier().row() == carrier;
            called = select(serves, stop, called);
        }
        rail.candidate(config, &request, called)
    }

    #[derive(CubeType)]
    struct RouteSpan {
        regions: u32,
        multiplicity: u32,
    }

    #[cube]
    impl RouteSpan {
        fn of(path: &FreightRoute, map: &RailMap) -> RouteSpan {
            let mut walk = RouteWalk::new(path);
            let mut record = walk.next_region(map);
            let mut regions = 0u32;
            let mut multiplicity = 0u32;
            while record < map.regions.count() {
                regions += 1;
                multiplicity = max(multiplicity, path.visits(map, record));
                record = walk.next_region(map);
            }
            RouteSpan {
                regions,
                multiplicity,
            }
        }
    }

    #[system(over = Parcel)]
    fn fit_parcel(
        mut parcel: ParcelRow,
        config: EconomyConfig,
        profiles: Profiles<Reading>,
        rail: Rail,
        mut control: Control,
        limits: Limits,
        terms: FitTerms,
    ) {
        let map = &rail.map;
        let seller = config.actors - 9;
        let path = grain_path(&config, &profiles, &rail, seller, 0);
        let request = CapacityRequest::new(
            &config,
            map,
            &limits,
            &path,
            parcel.quantity(),
            seller,
            zero(),
        );
        let fits = match comptime!(terms.method) {
            FitMethod::Tracked => request.fits_tracked(&mut control.words),
            FitMethod::Exhaustive => request.fits_exhaustive(&mut control.words),
            FitMethod::Bounded => request.fits(&mut control.words),
        };
        let span = RouteSpan::of(&path, map);
        let route = path.stop * map.terms.stations + path.destination;
        parcel.set_fits(fits);
        parcel.set_regions(span.regions);
        parcel.set_visits(map.routes.at(Ref::<RailRoute>::new(route)).visits());
        parcel.set_multiplicity(span.multiplicity);
    }

    #[table]
    pub struct Haul {
        company: u32,
        carrier: u32,
        regions: u32,
        fee: u32,
        owners: u32,
    }

    #[system(over = Haul)]
    fn walk_haul(
        mut haul: HaulRow,
        config: EconomyConfig,
        profiles: Profiles<Reading>,
        rail: Rail,
    ) {
        let map = &rail.map;
        let path = grain_path(&config, &profiles, &rail, config.actors - 9, haul.company());
        let mut walk = RouteWalk::new(&path);
        let mut record = walk.next_region(map);
        let mut regions = 0u32;
        let mut owners = 0u32;
        while record < map.regions.count() {
            regions += 1;
            owners |= 1u32 << map.owner(record);
            record = walk.next_region(map);
        }
        haul.set_carrier(ROAD);
        if path.railed() {
            haul.set_carrier(map.stops.at(Ref::<Stop>::new(path.stop)).carrier().row());
        }
        haul.set_regions(regions);
        haul.set_fee(path.fee);
        haul.set_owners(owners);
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
    }

    struct Violations;

    impl Sheet for Violations {}

    #[system(over = Segment)]
    fn check_segment(segment: SegmentRow, map: RailMap, mut violations: Fill<Violations>) {
        let start = segment.first_crossing();
        let mut violated = false;
        for position in 0..segment.crossings() {
            let region = map
                .crossings
                .at(Ref::<Crossing>::new(start + position))
                .region();
            violated = violated || map.regions.at(region).owner().row() != segment.owner().row();
            for earlier in 0..position {
                let visited = map.crossings.at(Ref::<Crossing>::new(start + earlier));
                violated = violated || visited.region().row() == region.row();
            }
        }
        violations.fill(0u32, ticks(u32::cast_from(violated), 0));
    }

    #[system(over = RailRoute)]
    fn check_route(route: RailRouteRow, map: RailMap, mut violations: Fill<Violations>) {
        let row = route.id().row();
        let stop = row / map.terms.stations;
        let mut violated = false;
        if route.edge().is_some() {
            let path = FreightRoute {
                days: 0,
                fee: route.fee(),
                origin: map.stops.at(Ref::<Stop>::new(stop)).station().row(),
                destination: row % map.terms.stations,
                stop,
                foreign_distance: route.foreign(),
            };
            let span = RouteSpan::of(&path, &map);
            let bound = route.visits();
            let traversal = path.traverse(&map);
            violated = bound == 0
                || bound < span.multiplicity
                || bound > max(span.regions, 1)
                || traversal.visits != span.regions
                || traversal.segments < span.multiplicity;
        }
        violations.fill(0u32, ticks(u32::cast_from(violated), 0));
    }

    impl FitFixture {
        fn new(route: FitRoute, workgroup: u32) -> Result<Self> {
            let scenario = route.scenario()?;
            let device = bad_econ_compute::testing::device(workgroup)?;
            let mut simulation = Simulation::new(scenario.clone(), device.clone())?;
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
                bad_econ_freight::transport::railway::run(&simulation.world, stage);
            }
            let world = &simulation.world;
            let rows = world.config().actors as usize + world.rows::<RailRegion>();
            let limits = TableStore::cleared::<Limit>(&device, rows);
            Ok(Self { simulation, limits })
        }

        fn budgets(&self, case: FitBudget) {
            let world = &self.simulation.world;
            let seller = world.config().actors as usize - 9;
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
            world.clear_faults();
        }

        fn stage(&self, cases: TableStore) -> CoreWorld {
            let world = &self.simulation.world;
            world.beside([self.limits.clone(), cases])
        }

        fn observe(&self, quantity: u64, method: FitMethod) -> Result<FitObservation> {
            let world = &self.simulation.world;
            let parcels = TableStore::filled::<Parcel, ParcelMirror, _>(
                &world.device,
                [quantity],
                ParcelMirror::set_quantity,
            );
            self.stage(parcels.clone())
                .play()
                .tune(FitTerms { method })
                .run(fit_parcel);
            let parcels = ParcelMirror::from(parcels.download(&world.device)?);
            Ok(FitObservation {
                fits: parcels.fits(0),
                regions: parcels.regions(0),
                visits: parcels.visits(0),
                multiplicity: parcels.multiplicity(0),
                faults: FaultFlags::read(&world.device.read(&world.faults)?)?,
            })
        }

        fn walk_candidate(&self, company: u32) -> Result<[u32; 4]> {
            let device = &self.simulation.world.device;
            let hauls = TableStore::filled::<Haul, HaulMirror, _>(
                device,
                [company],
                HaulMirror::set_company,
            );
            self.stage(hauls.clone()).play().run(walk_haul);
            let hauls = HaulMirror::from(hauls.download(device)?);
            Ok([
                hauls.carrier(0),
                hauls.regions(0),
                hauls.fee(0),
                hauls.owners(0),
            ])
        }

        fn violations(&self, check: impl System) -> Result<Vec<u64>> {
            let world = &self.simulation.world;
            let totals = world.play().run(check).sheet::<Violations>();
            Ok(decode(&world.device.read(&totals)?))
        }
    }

    fn check_fit_route(route: FitRoute) -> Result<()> {
        for workgroup in [32, 64, 256] {
            let fixture = FitFixture::new(route, workgroup)?;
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
                    let observed = fixture.observe(case.quantity, method)?;
                    match route {
                        FitRoute::Long => assert!(observed.regions > 16),
                        FitRoute::Repeated | FitRoute::ManyNodes => {
                            assert_eq!(observed.regions, 9)
                        }
                        FitRoute::Property => assert_eq!(observed.regions, 5),
                        FitRoute::Boundary => assert_eq!(observed.regions, 3),
                        FitRoute::Short => assert_eq!(observed.regions, 2),
                    }
                    assert!(observed.visits >= observed.multiplicity);
                    assert!(observed.visits <= observed.regions.max(1));
                    assert_eq!(observed.visits, 2);
                    observations.push(observed);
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
            let fixture = FitFixture::new(route, 64)?;
            assert_eq!(fixture.violations(check_segment)?, [0], "{route:?}");
            assert_eq!(fixture.violations(check_route)?, [0], "{route:?}");
        }
        Ok(())
    }

    #[test]
    fn rail_walks_charge_every_region_and_owner_while_road_walks_none_on_gpu() -> Result<()> {
        let within = FitFixture::new(FitRoute::Short, 64)?;
        assert_eq!(within.walk_candidate(0)?, [0, 2, 2 * 2 + 5, 0b11]);
        assert_eq!(within.walk_candidate(1)?, [u32::MAX, 0, 0, 0]);
        let across = FitFixture::new(FitRoute::Boundary, 64)?;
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
        let mut fixture = FitFixture::new(FitRoute::Repeated, 64)?;
        let world = &fixture.simulation.world;
        let terminals = world.read::<Terminal>()?;
        let stops = world.read::<Stop>()?;
        let nodes = world
            .config()
            .transport
            .rail
            .as_ref()
            .unwrap()
            .layout
            .stations as usize;
        let origin = terminals.station(world.config().actors as usize - 9);
        let stop = (0..stops.cells.rows)
            .find(|&stop| stops.station(stop) == origin && stops.carrier(stop) == 0)
            .expect("the first carrier serves the seller");
        let target = stop * nodes + terminals.station(0) as usize;
        let simulation = &fixture.simulation;
        let device = &simulation.world.device;
        let original = simulation.world.read::<RailRoute>()?;
        assert_eq!(original.visits(target), 2);
        for _ in 0..2 {
            bad_econ_freight::transport::railway::run(&simulation.world, RailStage::Routes);
            assert_eq!(simulation.world.read::<RailRoute>()?, original);
        }
        let operator = simulation.world.read::<Carrier>()?.firm(0) as usize;
        let operating = simulation
            .world
            .excerpt(Actor::NAME, vec![operator as u32], |column| {
                column == actor::rail_operating::ID
            });
        let track = Excerpt::read(device, std::slice::from_ref(&operating))?.values();
        let world = &mut fixture.simulation.world;
        world.amend(&operating.written(&[0]).collect::<Vec<_>>())?;
        let simulation = &fixture.simulation;
        bad_econ_freight::transport::railway::run(&simulation.world, RailStage::Routes);
        let stopped = simulation.world.read::<RailRoute>()?;
        assert_eq!(stopped.edge(target), None);
        assert_eq!(stopped.visits(target), 0);
        let world = &mut fixture.simulation.world;
        world.amend(&operating.written(&track).collect::<Vec<_>>())?;
        let simulation = &fixture.simulation;
        bad_econ_freight::transport::railway::run(&simulation.world, RailStage::Routes);
        bad_econ_freight::transport::railway::run(&simulation.world, RailStage::Quotes);
        assert_eq!(simulation.world.read::<RailRoute>()?, original);
        let world = &mut fixture.simulation.world;
        let regions = world.table(RailRegion::NAME).with_rows(0);
        world.adopt([regions]);
        let simulation = &fixture.simulation;
        let device = &simulation.world.device;
        let store = simulation.world.table(Carrier::NAME);
        let mut carriers = CarrierMirror::from(store.download(device)?);
        (0..store.rows)
            .for_each(|row| carriers.set_routes(row, u32::from(RouteCacheState::Unknown)));
        device.write(&store.buffer, &carriers.cells.words);
        bad_econ_freight::transport::railway::run(&simulation.world, RailStage::Routes);
        bad_econ_freight::transport::railway::run(&simulation.world, RailStage::Quotes);
        assert_eq!(simulation.world.read::<RailRoute>()?.visits(target), 1);
        for quantity in [0, 1, u64::from(u32::MAX), 1u64 << 32, u64::MAX] {
            let mut observations = Vec::new();
            for method in [FitMethod::Tracked, FitMethod::Bounded] {
                fixture.budgets(FitBudget {
                    quantity,
                    regional_budget: 0,
                    sender_budget: u64::MAX,
                });
                let observed = fixture.observe(quantity, method)?;
                assert_eq!(
                    [observed.regions, observed.visits, observed.multiplicity],
                    [0, 1, 0]
                );
                observations.push(observed);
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
            let mut simulation = Simulation::new(scenario.clone(), device.clone())?;
            let mut state = scenario.initial()?;
            state.set(Field::Cash, seller, load.budget(charge));
            if let FreightLoad::Cascading = load {
                state.set(Field::Cash, seller + 3, load.budget(charge));
                state.set(Field::Cash, seller + 4, load.budget(charge));
            }
            recast(&simulation, shipments, Good::Flour as u32)?;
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
                    state.values.set(coordinate, amount);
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
                state.values.set(delivery.0 as usize, amount);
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
                bad_econ_freight::transport::railway::run(&simulation.world, stage);
            }
            Ok(Self {
                scenario,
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

        fn shipped(
            source: Seller,
            load: FreightLoad,
            buyers: usize,
            workgroup: u32,
        ) -> Result<Self> {
            let mut fixture = Self::new(source, load, buyers, workgroup)?;
            fixture.simulation.save()?;
            fixture.ship()?;
            match fixture.simulation.world.check() {
                Ok(()) => Ok(fixture),
                Err(_) => {
                    assert_eq!(fixture.simulation.rewind()?, Rewound::Roomier);
                    fixture.bookings = Self::new(source, load, buyers, workgroup)?.bookings;
                    fixture.ship()?;
                    fixture.simulation.world.check()?;
                    Ok(fixture)
                }
            }
        }

        fn ship(&self) -> Result<()> {
            let world = &self.simulation.world;
            ship(world, &world.beside([self.bookings.clone()]))
        }

        fn settled(&self) -> Result<bad_econ_domain::State> {
            Ok(bad_econ_domain::State {
                values: self.simulation.world.ledger(Version::Live)?,
                ..self.state.clone()
            })
        }
    }

    fn shipped_freight(
        source: Seller,
        load: FreightLoad,
        buyers: usize,
        workgroup: u32,
    ) -> Result<StateValues> {
        let fixture = FreightFixture::shipped(source, load, buyers, workgroup)?;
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
                actual.values.at(scenario
                    .rail_geography()
                    .coordinate(scenario, &actual, field, region))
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
                (fixture.simulation.world.moment.day as usize + 1) % scenario.ring(),
                scenario.layout(),
                buyer,
            );
            let delivered = delivered_buyers.contains(&buyer);
            assert_eq!(actual.values.at(delivery.0 as usize), u64::from(delivered));
            let animal = actual.cartage_coordinate(good, 9, scenario.layout(), buyer);
            let waiting = u64::from(load.accepts(buyer) && !delivered);
            assert_eq!(actual.get(Field::RoadFreight, buyer), waiting);
            assert_eq!(actual.get(Field::CartagePayable, buyer), waiting * road);
            assert_eq!(actual.values.at(animal.0 as usize), waiting);
        }
        Ok(actual.values)
    }

    #[test]
    fn rail_returns_the_unused_road_fare_a_household_reserved_on_gpu() -> Result<()> {
        let mut fixture =
            FreightFixture::new(Seller::Firm(Good::Bread), FreightLoad::Available, 8, 64)?;
        let road_fare = fixture.road;
        recast(
            &fixture.simulation,
            fixture.shipments,
            bad_econ_domain::ActorKind::HOUSEHOLD_WORD,
        )?;
        for &buyer in &fixture.accepted {
            fixture.state.set(Field::CartagePayable, buyer, 0);
            fixture.state.set(Field::DeliveryEscrow, buyer, road_fare);
        }
        fixture.simulation.world.write_state(&fixture.state.values);
        fixture.ship()?;
        fixture.simulation.world.check()?;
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
            .check()
            .expect_err("the carrier revenue overflow must fault");
        assert!(error.to_string().contains("ArithmeticOverflow"));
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
                shipped_freight(source, load, 389, workgroup)?;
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
            simulation.world.save()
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
