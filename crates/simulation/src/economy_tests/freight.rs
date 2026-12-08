use bad_econ_compute::system::Kernel;
use bad_econ_domain::railway::RailCapacityField;
use bad_econ_economy::buffers::DeviceEconomy;
use bad_econ_economy::prelude::*;
use bad_econ_freight::transport::railway::CompanyRecord;
use bad_econ_freight::transport::railway::freight::capacity::CapacityRequest;
use bad_econ_freight::transport::railway::freight::dispatch::ResourceSelection;
use bad_econ_freight::transport::railway::freight::dispatch::launch;
use bad_econ_freight::transport::railway::freight::dispatch::launch_buffered;
use bad_econ_freight::transport::railway::freight::storage::ClaimAllocation;
use bad_econ_freight::transport::railway::freight::storage::ClaimStorage;
use bad_econ_freight::transport::railway::freight::storage::ClaimWork;
use bad_econ_freight::transport::railway::freight::storage::claim_work;
use bad_econ_freight::transport::railway::freight::storage::prepare_market_claims;
use bad_econ_freight::transport::railway::freight::storage::reserve_claims_for_replay;
use bad_econ_freight::transport::railway::freight::*;
use bad_econ_freight::transport::railway::freight::{admission_terms, claim_tensors, share_start};
use bad_econ_freight::transport::railway::layout::RegionRecord;
use bad_econ_freight::transport::railway::layout::RouteCell;
use bad_econ_freight::transport::railway::layout::*;
use bad_econ_freight::transport::railway::routing::FreightRequest;
use bad_econ_freight::transport::railway::routing::FreightRoute;
use bad_econ_freight::transport::railway::*;

pub(crate) fn freight_launch<'a>(
    markets: bad_econ_economy::trade::MarketsRef<'a>,
    parameters: &'a bad_econ_economy::parameters::EconomyParameters,
) -> FreightLaunch<'a> {
    FreightLaunch {
        spatial: &markets.world.economy.spatial,
        proposals: &markets.runtime.market.work.proposals,
        scratch: &markets.runtime.market.work.scratch,
        control: &markets.world.economy.control,
        parameters,
    }
}

pub(crate) mod tests {
    use super::*;
    use bad_econ_compute::storage::flags::CONTROL_WORDS;
    use bad_econ_compute::storage::flags::{FAULT_KINDS, FAULT_WORD};
    use bad_econ_domain::{Identity, Row};
    use bad_econ_domain::{Market, Scenario};
    use bad_econ_economy::{flags, scratch};
    use bad_econ_freight::transport::railway::routing::RouteWalk;

    const FAULT_WORDS: std::ops::Range<usize> = FAULT_WORD..FAULT_WORD + FAULT_KINDS;
    use crate::Simulation;
    use anyhow::Result;
    use bad_econ_compute::system::Partitioning;

    #[test]
    fn freight_capacity_reuse_refreshes_claim_offsets_after_actor_growth_on_gpu() -> Result<()> {
        let device = bad_econ_compute::testing::device(64)?;
        let actors = 17;
        let regions = 3;
        let companies = 2;
        let mut buffers = freight_buffers(&device, actors, regions, companies);
        let capacity = buffers.accounts.meta.num_elements() / ACCOUNT_WORDS;
        assert_eq!(buffers.claim_capacity, 0);
        assert_eq!(buffers.claims.meta.num_elements(), capacity + regions + 1);
        buffers.claim_capacity = capacity * 16;
        let claim_words = buffers.claim_capacity * (FREIGHT_CLAIM_WORDS + FREIGHT_CLAIM_SORT_WORDS);
        buffers.claims = device.empty(claim_words + actors + regions + 1);
        let updated = updated_buffers(&buffers, &device, actors + 1, regions, companies);
        assert!(bad_econ_compute::gpu::tensor::same_buffer(
            &buffers.resources,
            &updated.resources
        ));
        assert!(bad_econ_compute::gpu::tensor::same_buffer(
            &buffers.accounts,
            &updated.accounts
        ));
        assert!(!bad_econ_compute::gpu::tensor::same_buffer(
            &buffers.claims,
            &updated.claims
        ));
        assert!(updated.claims.meta.num_elements() > claim_words + capacity + regions);
        let retained = updated_buffers(&updated, &device, capacity, regions, companies);
        assert!(bad_econ_compute::gpu::tensor::same_buffer(
            &updated.claims,
            &retained.claims
        ));
        let grown = updated_buffers(&retained, &device, capacity + 1, regions, companies);
        assert!(!bad_econ_compute::gpu::tensor::same_buffer(
            &retained.accounts,
            &grown.accounts
        ));
        assert!(grown.accounts.meta.num_elements() >= (capacity + 1) * ACCOUNT_WORDS);
        assert!(grown.claim_capacity >= buffers.claim_capacity);
        Ok(())
    }

    #[test]
    fn reused_freight_after_firm_entry_matches_rebuilt_markets_and_cash_on_gpu() -> Result<()> {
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
        let buffers =
            claim_tensors(&reused.world.economy.config.transport.rail.freight).map(Clone::clone);
        reused.entries().commit_entries(growth, &pending)?;
        for (before, after) in buffers.iter().zip(claim_tensors(
            &reused.world.economy.config.transport.rail.freight,
        )) {
            assert!(bad_econ_compute::gpu::tensor::same_buffer(before, after));
        }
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
        freight: FreightSettlementInput,
        quantity_low: u32,
        quantity_high: u32,
        workers: u32,
        #[cube(comptime)]
        method: FitMethod,
    }

    struct FitCheck;

    #[cube]
    impl Kernel for FitCheck {
        type Input = FitCheckInput;

        fn execute(input: FitCheckInput, space: &Partitioning) {
            let workers = input.workers;
            let quantity = ticks(input.quantity_low, input.quantity_high);
            let method = comptime!(input.method);
            let mut freight = input.freight;
            for group in space {
                for unit in &group {
                    let worker = Members::of(space, &unit).item;
                    if worker < workers {
                        let seller = freight.config.actors - 9;
                        let path = FreightRequest::new(&freight.actors, &freight.config, 0, seller)
                            .candidate(&freight.config, 0);
                        let allowed = match comptime!(method) {
                            FitMethod::Tracked => CapacityRequest::new(
                                &freight.config,
                                &freight.resources,
                                &path,
                                quantity,
                                seller,
                                zero(),
                            )
                            .fits_tracked(&mut freight.control),
                            FitMethod::Exhaustive => CapacityRequest::new(
                                &freight.config,
                                &freight.resources,
                                &path,
                                quantity,
                                seller,
                                zero(),
                            )
                            .fits_exhaustive(&mut freight.control),
                            FitMethod::Bounded => CapacityRequest::new(
                                &freight.config,
                                &freight.resources,
                                &path,
                                quantity,
                                seller,
                                zero(),
                            )
                            .fits(&mut freight.control),
                        };
                        freight.bookings.set(4 * worker, u32::cast_from(allowed));
                        let mut walk = RouteWalk::new(&path);
                        let mut record = walk.next_region(&freight.config.transport.rail);
                        let mut count = 0u32;
                        let mut multiplicity = 0u32;
                        while record < freight.config.transport.rail.region_count {
                            count += 1;
                            multiplicity = max(
                                multiplicity,
                                path.visits(&freight.config.transport.rail, record),
                            );
                            record = walk.next_region(&freight.config.transport.rail);
                        }
                        freight.bookings.set(4 * worker + 1, count);
                        let nodes = freight.config.transport.rail.nodes;
                        let base = ((path.carrier * nodes + path.origin) * nodes
                            + path.destination)
                            * RouteCell::WORDS as u32;
                        let visits = freight.config.transport.rail.routes.get(base + 4);
                        freight.bookings.set(4 * worker + 2, visits);
                        freight.bookings.set(4 * worker + 3, multiplicity);
                    }
                }
            }
        }
    }

    #[derive(CubeType, CubeLaunch)]
    struct CandidateWalkInput {
        freight: FreightSettlementInput,
        company: u32,
    }

    struct CandidateWalk;

    #[cube]
    impl Kernel for CandidateWalk {
        type Input = CandidateWalkInput;

        fn execute(input: CandidateWalkInput, space: &Partitioning) {
            let mut freight = input.freight;
            for group in space {
                for unit in &group {
                    if Members::of(space, &unit).item == 0 {
                        let seller = freight.config.actors - 9;
                        let path = FreightRequest::new(&freight.actors, &freight.config, 0, seller)
                            .candidate(&freight.config, input.company);
                        let mut walk = RouteWalk::new(&path);
                        let mut record = walk.next_region(&freight.config.transport.rail);
                        let mut count = 0u32;
                        let mut owners = 0u32;
                        while record < freight.config.transport.rail.region_count {
                            count += 1;
                            owners |= 1u32
                                << rail_network::region(
                                    &freight.config.transport.rail,
                                    record,
                                    RegionRecord::COMPANY,
                                );
                            record = walk.next_region(&freight.config.transport.rail);
                        }
                        freight.bookings.set(0, path.carrier);
                        freight.bookings.set(1, count);
                        freight.bookings.set(2, path.fee);
                        freight.bookings.set(3, owners);
                    }
                }
            }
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
            config.wage = 100;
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
        parameters: bad_econ_economy::parameters::EconomyParameters,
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

    struct RouteGeometry;

    #[cube]
    impl Kernel for RouteGeometry {
        type Input = GeometryInput;

        fn execute(mut input: GeometryInput, space: &Partitioning) {
            for group in space {
                for unit in &group {
                    let members = Members::of(space, &unit);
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
                                    let record =
                                        config.transport.rail.segment_regions.get(start + position);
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
                                        if config
                                            .transport
                                            .rail
                                            .segment_regions
                                            .get(start + earlier)
                                            == record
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
                                        foreign_distance: config
                                            .transport
                                            .rail
                                            .routes
                                            .get(base + 5),
                                    };
                                    let mut walk = RouteWalk::new(&path);
                                    let mut record = walk.next_region(&config.transport.rail);
                                    let mut count = 0u32;
                                    let mut multiplicity = 0u32;
                                    while record < config.transport.rail.region_count {
                                        count += 1;
                                        multiplicity = max(
                                            multiplicity,
                                            path.visits(&config.transport.rail, record),
                                        );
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
            }
        }
    }

    impl FitFixture {
        fn new(route: FitRoute, workgroup: u32, workers: u32) -> Result<Self> {
            use bad_econ_compute::storage::layout::encode;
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
            device.write(
                &simulation.world.economy.state,
                bytemuck::cast_slice(&encode(&state.values)),
            );
            for stage in [RailStage::Access, RailStage::Routes, RailStage::Quotes] {
                bad_econ_freight::transport::railway::run(&simulation.world, stage);
            }
            let parameters = simulation.markets_ref().context().first_round_parameters(
                Phase::ProvisionPurchase,
                Market::Input(Good::Bread),
                state.actors.len(),
            )?;
            Ok(Self {
                simulation,
                parameters,
                output: device.empty(workers as usize * 4),
                workers,
            })
        }

        fn budgets(&self, case: FitBudget) {
            let simulation = &self.simulation;
            let device = &simulation.world.device;
            let buffers = &simulation.world.economy.config.transport.rail.freight;
            let mut resources = vec![0; buffers.resources.meta.num_elements()];
            for resource in resources.chunks_exact_mut(RESOURCE_WORDS) {
                resource[0] = case.regional_budget as u32;
                resource[1] = (case.regional_budget >> 32) as u32;
            }
            let seller = simulation.world.economy.config.actors as usize - 9;
            resources[seller * RESOURCE_WORDS] = case.sender_budget as u32;
            resources[seller * RESOURCE_WORDS + 1] = (case.sender_budget >> 32) as u32;
            device.write(&buffers.resources, &resources);
            device.write(
                &simulation.world.economy.control,
                &vec![0; simulation.world.economy.control.meta.num_elements()],
            );
        }

        fn freight(&self) -> FreightSettlementInputLaunch {
            let simulation = &self.simulation;
            let device = &simulation.world.device;
            let buffers = &simulation.world.economy.config.transport.rail.freight;
            FreightSettlementInputLaunch {
                state: simulation.world.economy.state.buffer_arg(),
                actors: simulation.world.economy.actors.buffer_arg(),
                spatial: simulation.world.economy.spatial.buffer_arg(),
                config: simulation.world.economy.config.launch(),
                proposals: simulation
                    .subsystems
                    .economy
                    .market
                    .work
                    .proposals
                    .buffer_arg(),
                scratch: simulation
                    .subsystems
                    .economy
                    .market
                    .work
                    .scratch
                    .buffer_arg(),
                control: simulation.world.economy.control.buffer_arg(),
                resources: buffers.resources.buffer_arg(),
                accounts: buffers.accounts.buffer_arg(),
                bookings: self.output.buffer_arg(),
                queue: buffers.queue.buffer_arg(),
                claims: buffers.claims.buffer_arg(),
                claim_source: claims::settlement_source(buffers),
                claim_capacity: buffers.claim_capacity as u32,
                progress: buffers.progress.buffer_arg(),
                share_start: share_start(buffers) as u32,
                share_chunks: buffers.share_chunks as u32,
                terms: admission_terms(buffers, device),
                parameters: (&self.parameters).into(),
                stage: KernelStage::Propose,
                fusion: DispatchFusion::Deferred,
                resource_selection: ResourceSelection::AllFirms,
                execution: Execution::Immediate(Wave::Initial),
            }
        }

        fn launch(&self, quantity: u64, method: FitMethod) {
            let device = &self.simulation.world.device;
            FitCheck::launch_tiled(
                device,
                Tiling::whole(ITEMS, self.workers as usize, device.workgroup()),
                |_| FitCheckInputLaunch {
                    freight: self.freight(),
                    quantity_low: quantity as u32,
                    quantity_high: (quantity >> 32) as u32,
                    workers: self.workers,
                    method,
                },
            );
        }

        fn walk_candidate(&self, company: u32) -> Result<Vec<u32>> {
            let device = &self.simulation.world.device;
            CandidateWalk::launch_tiled(
                device,
                Tiling::whole(ITEMS, 1, device.workgroup()),
                |_| CandidateWalkInputLaunch {
                    freight: self.freight(),
                    company,
                },
            );
            device.read_range(&self.output, 0, 4)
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
                    fixture.launch(case.quantity, method);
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
                RouteGeometry::launch_tiled(
                    device,
                    Tiling::whole(ITEMS, count as usize, device.workgroup()),
                    |_| GeometryInputLaunch {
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
    fn road_candidates_between_stations_walk_no_rail_regions_on_gpu() -> Result<()> {
        let fixture = FitFixture::new(FitRoute::Short, 64, 1)?;
        assert_eq!(fixture.walk_candidate(0)?, [0, 2, 2 * 2 + 5, 0b11]);
        assert_eq!(fixture.walk_candidate(1)?, [u32::MAX, 0, 0, 0]);
        Ok(())
    }

    #[test]
    fn rail_routes_charge_every_region_they_occupy_on_gpu() -> Result<()> {
        let within = FitFixture::new(FitRoute::Short, 64, 1)?;
        assert_eq!(within.walk_candidate(0)?, [0, 2, 2 * 2 + 5, 0b11]);
        let across = FitFixture::new(FitRoute::Boundary, 64, 1)?;
        assert_eq!(across.walk_candidate(0)?, [0, 3, 3 * 2 + 2 * 5, 0b11]);
        Ok(())
    }

    #[test]
    fn rail_routes_charge_both_owners_where_track_changes_hands_inside_a_region_on_gpu()
    -> Result<()> {
        let walk = FitFixture::new(FitRoute::Short, 64, 1)?.walk_candidate(0)?;
        assert_eq!(walk[0], 0);
        assert_eq!(walk[3], 0b11);
        assert_eq!(walk[1], 2);
        assert_eq!(walk[2], walk[1] * 2 + 5);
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
            bad_econ_freight::transport::railway::run(&simulation.world, RailStage::Routes);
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
        bad_econ_freight::transport::railway::run(&simulation.world, RailStage::Routes);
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
        bad_econ_freight::transport::railway::run(&simulation.world, RailStage::Routes);
        bad_econ_freight::transport::railway::run(&simulation.world, RailStage::Quotes);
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
        let mut companies = device.read(
            &simulation
                .world
                .economy
                .config
                .transport
                .rail
                .companies
                .companies,
        )?;
        companies[simulation
            .world
            .economy
            .config
            .transport
            .rail
            .topology
            .company_count as usize
            * CompanyRecord::WORDS] = u32::from(RouteCacheState::Unknown);
        device.write(
            &simulation
                .world
                .economy
                .config
                .transport
                .rail
                .companies
                .companies,
            &companies,
        );
        bad_econ_freight::transport::railway::run(&simulation.world, RailStage::Routes);
        bad_econ_freight::transport::railway::run(&simulation.world, RailStage::Quotes);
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
                fixture.launch(quantity, method);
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

        fn budget(self) -> u64 {
            match self {
                Self::CashConstrained => 7 * ROUTE_FEE,
                Self::Cascading => ROUTE_FEE,
                _ => 10_000,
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
        parameters: EconomyParameters,
        good: Good,
        seller: usize,
        buyers: usize,
        shipments: usize,
        count: usize,
        accepted: Vec<usize>,
        delivered_buyers: Vec<usize>,
    }

    impl FreightFixture {
        fn new(source: Seller, load: FreightLoad, buyers: usize, workgroup: u32) -> Result<Self> {
            use bad_econ_compute::storage::layout::encode;
            use bad_econ_domain::Market;
            use bad_econ_domain::{HouseholdSeed, Position, ScenarioConfig};
            let mut config: ScenarioConfig =
                serde_json::from_str(include_str!("../../../../scenarios/railway.json"))?;
            config.railway.units_per_level = load.capacity().max(1) as u32;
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
            let scenario = Scenario::new(config)?;
            let device = bad_econ_compute::testing::device(workgroup)?;
            let mut simulation = Simulation::new(scenario.clone(), device.clone())?;
            let capacity = simulation
                .world
                .economy
                .config
                .transport
                .rail
                .freight
                .accounts
                .meta
                .num_elements()
                / ACCOUNT_WORDS;
            claim_work(
                &device,
                &mut simulation.world.economy.config,
                (2 * capacity) as u64,
            )?;
            let mut state = scenario.initial()?;
            state.set(Field::Cash, seller, load.budget());
            if let FreightLoad::Cascading = load {
                state.set(Field::Cash, seller + 3, load.budget());
                state.set(Field::Cash, seller + 4, load.budget());
            }
            let count = state.actors.len();
            let mut actors = device.read(&simulation.world.economy.actors)?;
            let kind = bad_econ_economy::layout::ActorLayout::KIND * count;
            actors[kind..kind + shipments].fill(Good::Flour as u32);
            device.write(&simulation.world.economy.actors, &actors);
            for firm in [buyers + 1, buyers + 2] {
                state.set(Field::RailBuilt, firm, 1);
                state.set(Field::RailOperating, firm, 1);
                state.set(Field::Railway, firm, load.capacity());
            }
            for region in 0..scenario.rail_geography().regions.len() {
                for (field, amount) in [
                    (RailCapacityField::Level, 1),
                    (RailCapacityField::Available, load.capacity()),
                ] {
                    let coordinate = scenario
                        .rail_geography()
                        .coordinate(&scenario, &state, field, region);
                    state.values[coordinate] = amount;
                }
            }
            let mut parameters = simulation.markets_ref().context().first_round_parameters(
                Phase::ProvisionPurchase,
                Market::Input(good),
                count,
            )?;
            parameters.sort_count = shipments as u32;
            let mut proposals = vec![NO_ACTOR; count * ProposalLayout::WORDS];
            let mut scratch = vec![0; scratch::scratch_words(count)];
            let mut control = vec![0; CONTROL_WORDS + 4];
            control[CONSTRUCTED_EVENTS_WORD] = shipments as u32;
            let accepted = (0..shipments)
                .filter(|&buyer| load.accepts(buyer))
                .collect::<Vec<_>>();
            let delivered_buyers = match load {
                FreightLoad::Cascading => vec![0, 5],
                _ => accepted
                    .iter()
                    .copied()
                    .take((load.capacity() as usize).min((load.budget() / ROUTE_FEE) as usize))
                    .collect(),
            };
            for buyer in 0..shipments {
                let delivery = state.cartage_coordinate(good, 9, scenario.layout(), buyer);
                let amount = u64::from(load.accepts(buyer));
                state.values[delivery.0 as usize] = amount;
                state.set(Field::RoadFreight, buyer, amount);
                state.set(Field::CartagePayable, buyer, amount * 27);
                let sender = load.sender(buyer, seller);
                proposals[buyer * ProposalLayout::WORDS + ProposalLayout::ACTOR] = sender as u32;
                proposals[buyer * ProposalLayout::WORDS + ProposalLayout::QUANTITY_LOW] = 1;
                proposals[buyer * ProposalLayout::WORDS + ProposalLayout::QUANTITY_HIGH] = 0;
                scratch[buyer] = sender as u32;
                scratch[count + buyer] = buyer as u32;
                scratch[4 * count + buyer] = match load.accepts(buyer) {
                    true => EventStatus::Accepted as u32,
                    false => EventStatus::Rejected as u32,
                };
            }
            device.write(
                &simulation.world.economy.state,
                bytemuck::cast_slice(&encode(&state.values)),
            );
            device.write(
                &simulation.subsystems.economy.market.work.proposals,
                &proposals,
            );
            device.write(&simulation.subsystems.economy.market.work.scratch, &scratch);
            device.write(&simulation.world.economy.control, &control);
            for stage in [RailStage::Access, RailStage::Routes, RailStage::Quotes] {
                bad_econ_freight::transport::railway::run(&simulation.world, stage);
            }
            device.write(
                &simulation
                    .world
                    .economy
                    .config
                    .transport
                    .rail
                    .freight
                    .resources,
                &vec![
                    0;
                    simulation
                        .world
                        .economy
                        .config
                        .transport
                        .rail
                        .freight
                        .resources
                        .meta
                        .num_elements()
                ],
            );
            Ok(Self {
                scenario,
                device,
                simulation,
                state,
                parameters,
                good,
                seller,
                buyers,
                shipments,
                count,
                accepted,
                delivered_buyers,
            })
        }

        fn advance(&self, stage: Stage, execution: Execution) {
            launch_buffered(
                DeviceEconomy {
                    device: &self.device,
                    ..self.simulation.world.gpu()
                },
                crate::economy_tests::freight::freight_launch(
                    self.simulation.markets_ref(),
                    &self.parameters,
                ),
                stage,
                execution,
                ResourceSelection::AllFirms,
            );
        }
    }

    fn freight_execution(
        source: Seller,
        load: FreightLoad,
        buyers: usize,
        workgroup: u32,
        execution: Execution,
    ) -> Result<Vec<u32>> {
        let FreightFixture {
            scenario,
            device,
            simulation,
            state,
            parameters,
            good,
            seller,
            buyers,
            shipments,
            count,
            accepted,
            delivered_buyers,
        } = FreightFixture::new(source, load, buyers, workgroup)?;
        use bad_econ_compute::storage::layout::decode;
        let delivered = delivered_buyers.len();
        let wave = std::cell::Cell::new(execution);
        let advance = |stage| {
            launch_buffered(
                DeviceEconomy {
                    device: &device,
                    ..simulation.world.gpu()
                },
                crate::economy_tests::freight::freight_launch(
                    simulation.markets_ref(),
                    &parameters,
                ),
                stage,
                wave.get(),
                ResourceSelection::AllFirms,
            );
        };
        advance(Stage::Snapshot);
        advance(Stage::Initialize);
        let buffers = &simulation.world.economy.config.transport.rail.freight;
        assert_eq!(
            device.read(&buffers.counters)?[Wave::Initial as usize] as usize,
            accepted.len()
        );
        let mut pending = 1;
        let mut waves = 0;
        while pending > 0 {
            wave.set(match (execution, waves) {
                (Execution::Immediate(_), 0) => Execution::Immediate(Wave::Initial),
                (Execution::Immediate(_), _) => Execution::Immediate(Wave::Retry),
                (_, 0) => Execution::Buffered(Wave::Initial),
                _ => Execution::Buffered(Wave::Retry),
            });
            advance(Stage::Queue);
            let bookings = device.read(&buffers.bookings)?;
            let resources = device.read(&buffers.resources)?;
            let previous_control = device.read(&simulation.world.economy.control)?;
            advance(Stage::Propose);
            let expected_bookings = device.read(&buffers.bookings)?;
            let expected_resources = device.read(&buffers.resources)?;
            let expected_control = device.read(&simulation.world.economy.control)?;
            let mut fresh = bookings;
            for booking in fresh
                .chunks_exact_mut(FREIGHT_BOOKING_WORDS)
                .take(shipments)
            {
                if booking[0] == BookingState::Retrying as u32 {
                    booking[0] = BookingState::Pending as u32;
                }
            }
            device.write(&buffers.bookings, &fresh);
            device.write(&buffers.resources, &resources);
            device.write(&simulation.world.economy.control, &previous_control);
            advance(Stage::Propose);
            assert_eq!(device.read(&buffers.bookings)?, expected_bookings);
            assert_eq!(device.read(&buffers.resources)?, expected_resources);
            assert_eq!(
                device.read(&simulation.world.economy.control)?,
                expected_control
            );
            if waves == 0 {
                let active =
                    device.read_range(&buffers.counters, Wave::Initial as usize, 1)?[0] as usize;
                let queued = device.read_range(&buffers.queue, 0, active)?;
                let buyers = device.read_range(
                    &simulation.subsystems.economy.market.work.scratch,
                    parameters.sort_source as usize + count,
                    count,
                )?;
                for priority in queued {
                    let buyer = buyers[priority as usize] as usize;
                    let booking = buyer * FREIGHT_BOOKING_WORDS;
                    assert_eq!(fresh[booking], BookingState::Pending as u32);
                    fresh[booking] = BookingState::Ready as u32;
                }
                device.write(&buffers.bookings, &fresh);
                device.write(&buffers.resources, &resources);
                device.write(&simulation.world.economy.control, &previous_control);
                advance(Stage::Propose);
                assert_eq!(device.read(&buffers.bookings)?, expected_bookings);
                assert_eq!(device.read(&buffers.resources)?, expected_resources);
                assert_eq!(
                    device.read(&simulation.world.economy.control)?,
                    expected_control
                );
            }
            for stage in [
                Stage::CountClaims,
                Stage::AdmitClaims,
                Stage::EmitClaims,
                Stage::SortClaims,
                Stage::Resolve,
            ] {
                advance(stage);
            }
            assert_eq!(device.read(&buffers.resources)?, expected_resources);
            let counts = device.read(&buffers.counters)?;
            let claims = counts[CLAIM_COUNT];
            assert_eq!(counts[CLAIM_CURSOR], claims);
            match load {
                FreightLoad::Available
                | FreightLoad::Unavailable
                | FreightLoad::Sparse
                | FreightLoad::Empty => {
                    assert_eq!(claims, 0)
                }
                _ => (),
            }
            advance(Stage::Commit);
            let committed = device.read(&buffers.resources)?;
            for (resource_id, resource) in committed
                .chunks_exact(RESOURCE_WORDS)
                .take(count + scenario.rail_geography().regions.len())
                .enumerate()
            {
                let ticks =
                    |offset| u64::from(resource[offset]) | (u64::from(resource[offset + 1]) << 32);
                assert!(
                    ticks(ResourceWords::CONSUMED) <= ticks(0),
                    "source {source:?}, load {load:?}, execution {execution:?}, wave {waves}, resource {resource_id}, consumed {}, budget {}, claims {claims}",
                    ticks(ResourceWords::CONSUMED),
                    ticks(0),
                );
            }
            advance(Stage::Release);
            pending = match wave.get().wave() {
                Wave::Initial => device.read(&buffers.counters)?[Wave::Retry as usize],
                Wave::Retry => 0,
            };
            let bookings = device.read(&buffers.bookings)?;
            if waves == 0 {
                let first_wave = match load {
                    FreightLoad::Cascading => 1,
                    FreightLoad::Unavailable => accepted.len(),
                    _ => delivered,
                };
                assert_eq!(pending as usize, accepted.len() - first_wave);
            }
            let mut queued = device.read_range(&buffers.queue, count, pending as usize)?;
            queued.sort_unstable();
            let unresolved = (0..shipments)
                .filter(|&buyer| {
                    bookings[buyer * FREIGHT_BOOKING_WORDS] == BookingState::Retrying as u32
                })
                .map(|buyer| buyer as u32)
                .collect::<Vec<_>>();
            assert_eq!(queued, unresolved);
            waves += 1;
            assert!(waves <= 2);
        }
        let settled = device.read(&simulation.world.economy.state)?;
        let accounts = device.read(&buffers.accounts)?;
        for _ in 0..8 {
            for stage in [
                Stage::Queue,
                Stage::Propose,
                Stage::CountClaims,
                Stage::AdmitClaims,
                Stage::EmitClaims,
                Stage::SortClaims,
                Stage::Resolve,
                Stage::Commit,
                Stage::Release,
            ] {
                advance(stage);
            }
        }
        assert_eq!(device.read(&simulation.world.economy.state)?, settled);
        assert_eq!(device.read(&buffers.accounts)?, accounts);
        assert_eq!(
            device.read(&buffers.counters)?[Wave::Initial as usize] as usize,
            accepted.len()
        );
        wave.set(execution);
        advance(Stage::Accounts);
        match load {
            FreightLoad::Constrained
            | FreightLoad::SparseConstrained
            | FreightLoad::CashConstrained
            | FreightLoad::Cascading => assert_eq!(waves, 2),
            _ => assert_eq!(waves, 1),
        }
        assert_eq!(
            FaultFlags::read(&device.read(&simulation.world.economy.control)?)?,
            FaultFlags::empty()
        );
        let mut actual = state.clone();
        actual.values = decode(&device.read(&simulation.world.economy.state)?);
        assert_eq!(
            actual.get(Field::Cash, seller),
            state.get(Field::Cash, seller)
                - delivered_buyers
                    .iter()
                    .filter(|&&buyer| load.sender(buyer, seller) == seller)
                    .count() as u64
                    * ROUTE_FEE
        );
        assert_eq!(
            actual.get(Field::RailRevenue, buyers + 1),
            delivered as u64 * ROUTE_RECORDS * 2
        );
        assert_eq!(
            actual.get(Field::RailRevenue, buyers + 2),
            delivered as u64 * 5
        );
        for firm in [buyers + 1, buyers + 2] {
            assert_eq!(
                actual.get(Field::Railway, firm),
                load.capacity() - delivered as u64
            );
        }
        for buyer in 0..shipments {
            let delivery = actual.shipment_coordinate(
                good,
                (parameters.day as usize + 1) % scenario.ring(),
                scenario.layout(),
                buyer,
            );
            assert_eq!(
                actual.values[delivery.0 as usize],
                u64::from(delivered_buyers.contains(&buyer))
            );
            let animal = actual.cartage_coordinate(good, 9, scenario.layout(), buyer);
            let waiting = u64::from(load.accepts(buyer) && !delivered_buyers.contains(&buyer));
            assert_eq!(actual.get(Field::RoadFreight, buyer), waiting);
            assert_eq!(actual.get(Field::CartagePayable, buyer), waiting * 27);
            assert_eq!(actual.values[animal.0 as usize], waiting);
        }
        device.read(&simulation.world.economy.state)
    }

    #[test]
    fn carrier_revenue_overflow_disables_the_retry_wave_on_gpu() -> Result<()> {
        let fixture =
            FreightFixture::new(Seller::Firm(Good::Bread), FreightLoad::Constrained, 389, 64)?;
        let device = fixture.device.clone();
        let freight = &fixture
            .simulation
            .world
            .economy
            .config
            .transport
            .rail
            .freight;
        let [progress, dispatches, accounts] = [
            freight.counters.clone(),
            freight.dispatches.clone(),
            freight.accounts.clone(),
        ];
        let initial = Execution::Buffered(Wave::Initial);
        let retry = Execution::Buffered(Wave::Retry);
        let fusion = DispatchFusion::of(
            initial,
            ClaimStorage::new(&fixture.simulation.world.economy.config),
        );
        fixture.advance(Stage::Snapshot, initial);
        ClaimStorage::booking_stages(fusion)
            .iter()
            .chain(ClaimStorage::Allocated.stages(fusion))
            .for_each(|&stage| fixture.advance(stage, initial));
        assert_eq!(device.read(&progress)?, [389, 0, 2 * 389, 0, 2 * 389]);
        let mut words = device.read(&accounts)?;
        for firm in [fixture.buyers + 1, fixture.buyers + 2] {
            let revenue = firm * ACCOUNT_WORDS + AccountWords::REVENUE;
            words[revenue..revenue + 2].fill(u32::MAX);
        }
        device.write(&accounts, &words);
        fixture.advance(Stage::Commit, initial);
        fixture.advance(Stage::Release, initial);
        let committed = device.read(&fixture.simulation.world.economy.state)?;
        ClaimStorage::retry_stages(fusion)
            .iter()
            .chain(ClaimStorage::Allocated.stages(fusion))
            .chain(&[Stage::Commit, Stage::Release])
            .for_each(|&stage| fixture.advance(stage, retry));
        fixture.advance(Stage::Accounts, initial);
        let control = device.read(&fixture.simulation.world.economy.control)?;
        assert_eq!(FaultFlags::read(&control)?, FaultFlags::ARITHMETIC_OVERFLOW);
        assert_eq!(
            control[bad_econ_economy::flags::CLAIM_CAPACITY_LOW_WORD
                ..=bad_econ_economy::flags::CLAIM_CAPACITY_HIGH_WORD],
            [0, 0]
        );
        assert_eq!(device.read(&progress)?, [389, 382, 2 * 389, 0, 2 * 389]);
        assert_eq!(
            device.read(&dispatches)?[..DispatchSlot::ClaimTotal.word()],
            [
                7, 1, 1, 7, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1
            ]
        );
        assert_eq!(
            device.read(&fixture.simulation.world.economy.state)?,
            committed
        );
        let error = fixture
            .simulation
            .world
            .faults()
            .check()
            .expect_err("the carrier revenue overflow must fault");
        assert!(error.to_string().contains("ARITHMETIC_OVERFLOW"));
        assert!(
            error
                .downcast_ref::<bad_econ_economy::faults::ClaimCapacityDemand>()
                .is_none()
        );
        Ok(())
    }

    #[test]
    fn buffered_freight_matches_immediate_settlement_and_retries_on_gpu() -> Result<()> {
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
                (Seller::Firm(Good::Steel), 64),
                (Seller::Household, 256),
            ] {
                assert_eq!(
                    freight_execution(
                        source,
                        load,
                        389,
                        workgroup,
                        Execution::Buffered(Wave::Initial)
                    )?,
                    freight_execution(
                        source,
                        load,
                        389,
                        workgroup,
                        Execution::Immediate(Wave::Initial)
                    )?,
                    "{source:?} {load:?} workgroup {workgroup}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn retry_queue_preserves_booking_priority_at_cube_boundaries_on_gpu() -> Result<()> {
        for buyers in [63, 64, 65, 70, 71, 72] {
            freight_execution(
                Seller::Firm(Good::Bread),
                FreightLoad::Constrained,
                buyers,
                64,
                Execution::Buffered(Wave::Initial),
            )?;
        }
        Ok(())
    }

    #[test]
    fn market_claim_preparation_reads_gpu_searches_and_propagates_prior_faults() -> Result<()> {
        let scenario = Scenario::new(serde_json::from_str(include_str!(
            "../../../../scenarios/railway.json"
        ))?)?;
        let device = bad_econ_compute::testing::device(64)?;
        let mut simulation = Simulation::new(scenario, device.clone())?;
        let mut control = vec![0; CONTROL_WORDS + 4];
        control[flags::SEARCHES_WORD] = 17;
        device.write(&simulation.world.economy.control, &control);
        let preparation = prepare_market_claims(
            &device,
            &mut simulation.world.economy.config,
            &simulation.world.economy.control,
        )?;
        assert!(matches!(preparation.claims, ClaimWork::Empty));
        assert_eq!(preparation.searches, 17);
        device.write(
            &simulation
                .world
                .economy
                .config
                .transport
                .rail
                .freight
                .counters,
            &[0, 0, 1, 0, 0],
        );
        control[flags::SEARCHES_WORD] = 0;
        device.write(&simulation.world.economy.control, &control);
        let preparation = prepare_market_claims(
            &device,
            &mut simulation.world.economy.config,
            &simulation.world.economy.control,
        )?;
        assert!(matches!(preparation.claims, ClaimWork::Ready));
        assert_eq!(preparation.searches, 0);
        control[bad_econ_compute::storage::flags::FAULT_WORD] =
            FaultFlags::ARITHMETIC_OVERFLOW.bits();
        device.write(&simulation.world.economy.control, &control);
        let error = prepare_market_claims(
            &device,
            &mut simulation.world.economy.config,
            &simulation.world.economy.control,
        )
        .err()
        .expect("the prior GPU fault must propagate");
        assert!(error.to_string().contains("ARITHMETIC_OVERFLOW"));
        Ok(())
    }

    #[test]
    fn buffered_claim_admission_preserves_zero_wide_counts_and_prior_faults_on_gpu() -> Result<()> {
        #[derive(Clone, Copy)]
        enum AdmissionDispatch {
            Empty,
            Active,
        }

        struct AdmissionCase {
            count: u64,
            faults: FaultFlags,
            dispatch: AdmissionDispatch,
        }

        let scenario = Scenario::new(serde_json::from_str(include_str!(
            "../../../../scenarios/railway.json"
        ))?)?;
        let device = bad_econ_compute::testing::device(64)?;
        let mut simulation = Simulation::new(scenario, device.clone())?;
        claim_work(&device, &mut simulation.world.economy.config, 17)?;
        let buffers = &simulation.world.economy.config.transport.rail.freight;
        let capacity = buffers.claim_capacity as u64;
        let parameters = simulation.markets_ref().context().first_round_parameters(
            Phase::ProvisionPurchase,
            Market::Input(Good::Bread),
            simulation.world.economy.config.actors as usize,
        )?;
        for case in [
            AdmissionCase {
                count: 0,
                faults: FaultFlags::empty(),
                dispatch: AdmissionDispatch::Empty,
            },
            AdmissionCase {
                count: capacity,
                faults: FaultFlags::empty(),
                dispatch: AdmissionDispatch::Active,
            },
            AdmissionCase {
                count: capacity + 1,
                faults: FaultFlags::empty(),
                dispatch: AdmissionDispatch::Empty,
            },
            AdmissionCase {
                count: u64::from(u32::MAX) + 17,
                faults: FaultFlags::empty(),
                dispatch: AdmissionDispatch::Empty,
            },
            AdmissionCase {
                count: capacity + 1,
                faults: FaultFlags::ARITHMETIC_OVERFLOW,
                dispatch: AdmissionDispatch::Empty,
            },
            AdmissionCase {
                count: capacity + 1,
                faults: FaultFlags::ARITHMETIC_OVERFLOW | FaultFlags::CLAIM_CAPACITY,
                dispatch: AdmissionDispatch::Empty,
            },
        ] {
            let mut control = vec![0; bad_econ_economy::flags::CLAIM_CAPACITY_HIGH_WORD + 1];
            control[FAULT_WORDS].copy_from_slice(&case.faults.words());
            let progress = [7, 11, case.count as u32, (case.count >> 32) as u32, 13];
            let mut dispatches = vec![37; DISPATCH_WORDS];
            dispatches[..3].copy_from_slice(&[3, 2, 1]);
            dispatches[DispatchSlot::Booking.word()..DispatchSlot::Booking.word() + 3]
                .copy_from_slice(&[5, 7, 1]);
            device.write(&simulation.world.economy.control, &control);
            device.write(&buffers.counters, &progress);
            device.write(&buffers.dispatches, &dispatches);
            launch_buffered(
                DeviceEconomy {
                    device: &device,
                    ..simulation.world.gpu()
                },
                crate::economy_tests::freight::freight_launch(
                    simulation.markets_ref(),
                    &parameters,
                ),
                Stage::AdmitClaims,
                Execution::Buffered(Wave::Initial),
                ResourceSelection::AllFirms,
            );
            let actual_control = device.read(&simulation.world.economy.control)?;
            let actual_progress = device.read(&buffers.counters)?;
            let mut expected_progress = progress;
            if case.faults.is_empty() && case.count > capacity {
                control[FAULT_WORDS].copy_from_slice(&FaultFlags::CLAIM_CAPACITY.words());
                control[bad_econ_economy::flags::CLAIM_CAPACITY_LOW_WORD] = case.count as u32;
                control[bad_econ_economy::flags::CLAIM_CAPACITY_HIGH_WORD] =
                    (case.count >> 32) as u32;
                expected_progress[CLAIM_COUNT] = 0;
                expected_progress[CLAIM_COUNT + 1] = 0;
            }
            assert_eq!(actual_control[..control.len()], control);
            assert_eq!(actual_progress, expected_progress);
            let active = match case.dispatch {
                AdmissionDispatch::Empty => [0, 1, 1],
                AdmissionDispatch::Active => [5, 7, 1],
            };
            let resources = match case.dispatch {
                AdmissionDispatch::Empty => [0, 1, 1],
                AdmissionDispatch::Active => [3, 2, 1],
            };
            dispatches[DispatchSlot::ClaimActive.word()..DispatchSlot::ClaimActive.word() + 3]
                .copy_from_slice(&active);
            dispatches[DispatchSlot::ClaimResource.word()..DispatchSlot::ClaimResource.word() + 3]
                .copy_from_slice(&resources);
            let count = match case.dispatch {
                AdmissionDispatch::Active => case.count as usize,
                AdmissionDispatch::Empty => 0,
            };
            for (offset, width) in [
                (DispatchSlot::BlockSort.word(), buffers.sorting.tile()),
                (DispatchSlot::MergeSort.word(), device.workgroup() as usize),
            ] {
                dispatches[offset..offset + 3].copy_from_slice(&[
                    count.div_ceil(width) as u32,
                    1,
                    1,
                ]);
            }
            assert_eq!(device.read(&buffers.dispatches)?, dispatches);
        }
        let error = simulation
            .world
            .faults()
            .check()
            .expect_err("the genuine compute fault must prevail");
        assert!(error.to_string().contains("ARITHMETIC_OVERFLOW"));
        assert!(
            error
                .downcast_ref::<bad_econ_economy::faults::ClaimCapacityDemand>()
                .is_none()
        );
        Ok(())
    }

    #[test]
    fn inactive_freight_work_clears_dispatches_and_preserves_buffers_on_gpu() -> Result<()> {
        let scenario = Scenario::new(serde_json::from_str(include_str!(
            "../../../../scenarios/railway.json"
        ))?)?;
        let device = bad_econ_compute::testing::device(64)?;
        let mut simulation = Simulation::new(scenario, device.clone())?;
        claim_work(&device, &mut simulation.world.economy.config, 17)?;
        let buffers = &simulation.world.economy.config.transport.rail.freight;
        device.write(&buffers.dispatches, &[0; DISPATCH_WORDS]);
        let parameters = simulation.markets_ref().context().first_round_parameters(
            Phase::ProvisionPurchase,
            Market::Input(Good::Bread),
            simulation.world.economy.config.actors as usize,
        )?;
        launch(
            DeviceEconomy {
                device: &device,
                ..simulation.world.gpu()
            },
            crate::economy_tests::freight::freight_launch(simulation.markets_ref(), &parameters),
            Stage::Snapshot,
        );
        let initial_dispatches = device.read(&buffers.dispatches)?;
        let tensors = [
            simulation.world.economy.state.clone(),
            simulation.subsystems.economy.market.work.scratch.clone(),
            simulation.subsystems.economy.market.work.proposals.clone(),
            buffers.resources.clone(),
            buffers.accounts.clone(),
            buffers.bookings.clone(),
            buffers.queue.clone(),
            buffers.claims.clone(),
        ];
        for (retry_bookings, faults) in [
            (0, FaultFlags::empty()),
            (1, FaultFlags::ARITHMETIC_OVERFLOW),
        ] {
            let mut control = vec![0; bad_econ_economy::flags::CLAIM_CAPACITY_HIGH_WORD + 1];
            control[FAULT_WORDS].copy_from_slice(&faults.words());
            let progress = [7, retry_bookings, 17, 0, 13];
            let mut stale_dispatches = initial_dispatches.clone();
            stale_dispatches
                [DispatchSlot::ClaimActive.word()..DispatchSlot::ClaimActive.word() + 3]
                .copy_from_slice(&[11, 13, 1]);
            stale_dispatches
                [DispatchSlot::ClaimResource.word()..DispatchSlot::ClaimResource.word() + 3]
                .copy_from_slice(&[17, 19, 1]);
            device.write(&simulation.world.economy.control, &control);
            device.write(&buffers.counters, &progress);
            device.write(&buffers.dispatches, &stale_dispatches);
            let expected = tensors
                .iter()
                .map(|tensor| device.read(tensor))
                .collect::<Result<Vec<_>>>()?;
            for stage in [
                Stage::Queue,
                Stage::Propose,
                Stage::CountClaims,
                Stage::AdmitClaims,
                Stage::EmitClaims,
                Stage::SortClaims,
                Stage::Resolve,
                Stage::Commit,
                Stage::Release,
                Stage::Accounts,
            ] {
                launch_buffered(
                    DeviceEconomy {
                        device: &device,
                        ..simulation.world.gpu()
                    },
                    crate::economy_tests::freight::freight_launch(
                        simulation.markets_ref(),
                        &parameters,
                    ),
                    stage,
                    Execution::Buffered(Wave::Retry),
                    ResourceSelection::AllFirms,
                );
            }
            for (tensor, expected) in tensors.iter().zip(expected) {
                assert_eq!(device.read(tensor)?, expected);
            }
            assert_eq!(device.read(&buffers.counters)?, progress);
            assert_eq!(
                device.read(&simulation.world.economy.control)?[..control.len()],
                control
            );
            let dispatches = device.read(&buffers.dispatches)?;
            assert_eq!(dispatches[DispatchSlot::Booking.word()], 0);
            assert_eq!(dispatches[DispatchSlot::BlockSort.word()], 0);
            assert_eq!(
                dispatches[..DispatchSlot::Booking.word()],
                initial_dispatches[..DispatchSlot::Booking.word()]
            );
            assert_eq!(
                dispatches
                    [DispatchSlot::RetryResource.word()..DispatchSlot::RetryResource.word() + 3],
                [0, 1, 1],
            );
            assert_eq!(
                dispatches[DispatchSlot::ClaimActive.word()..DispatchSlot::ClaimActive.word() + 3],
                [0, 1, 1],
            );
            assert_eq!(
                dispatches
                    [DispatchSlot::ClaimResource.word()..DispatchSlot::ClaimResource.word() + 3],
                [0, 1, 1],
            );
        }
        let mut dispatches = initial_dispatches;
        dispatches[..3].copy_from_slice(&[2, 3, 1]);
        device.write(&buffers.dispatches, &dispatches);
        device.write(
            &simulation.world.economy.control,
            &vec![0; simulation.world.economy.control.meta.num_elements()],
        );
        device.write(&buffers.counters, &[7, 11, 17, 0, 13]);
        launch_buffered(
            DeviceEconomy {
                device: &device,
                ..simulation.world.gpu()
            },
            crate::economy_tests::freight::freight_launch(simulation.markets_ref(), &parameters),
            Stage::Queue,
            Execution::Buffered(Wave::Retry),
            ResourceSelection::AllFirms,
        );
        let actual = device.read(&buffers.dispatches)?;
        assert_eq!(
            actual[..DispatchSlot::Booking.word()],
            dispatches[..DispatchSlot::Booking.word()]
        );
        assert_eq!(
            actual[DispatchSlot::RetryResource.word()..DispatchSlot::RetryResource.word() + 3],
            dispatches[..3],
        );
        assert_eq!(device.read(&buffers.counters)?, [7, 11, 0, 0, 0]);
        let mut control = vec![0; simulation.world.economy.control.meta.num_elements()];
        let routed = bad_econ_economy::flags::NETWORK_BOOKING_WORD;
        for rail in [1, 0] {
            control[routed] = rail;
            device.write(&simulation.world.economy.control, &control);
            device.write(&buffers.counters, &[7, 3]);
            launch_buffered(
                simulation.world.gpu(),
                crate::economy_tests::freight::freight_launch(
                    simulation.markets_ref(),
                    &parameters,
                ),
                Stage::Snapshot,
                Execution::Buffered(Wave::Initial),
                ResourceSelection::RoutedInputs,
            );
            let dispatches = device.read(&buffers.dispatches)?;
            assert_eq!(dispatches[DispatchSlot::Resource.word()] > 0, rail > 0);
            assert_eq!(dispatches[DispatchSlot::Initialize.word()] > 0, rail > 0);
            if rail == 0 {
                assert_eq!(device.read_range(&buffers.counters, 0, 2)?, [0, 0]);
            }
        }
        Ok(())
    }

    #[test]
    fn buffered_advance_recovers_claim_capacity_and_preserves_registry_growth_on_gpu() -> Result<()>
    {
        buffered_capacity_recovery(0, ClaimContention::Absent)?;
        buffered_capacity_recovery(0, ClaimContention::Present)?;
        buffered_capacity_recovery(1, ClaimContention::Present)
    }

    #[derive(Clone, Copy)]
    enum ClaimContention {
        Absent,
        Present,
    }

    fn buffered_capacity_recovery(
        initial_capacity: usize,
        contention: ClaimContention,
    ) -> Result<()> {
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
        config.railway.units_per_level = match contention {
            ClaimContention::Absent => 100_000,
            ClaimContention::Present => 12,
        };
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
        let Row(seller) = scenario.row_of(Identity(10)).unwrap();
        let Row(first_shop) = scenario.row_of(Identity(500)).unwrap();
        for shop in first_shop..first_shop + 24 {
            state.set(Field::Cash, shop, state.get(Field::Cash, shop) + 200);
            state.set(Field::Cash, 0, state.get(Field::Cash, 0) - 200);
        }
        let mut buffered = Simulation::from_state(scenario.clone(), state.clone(), device.clone())?;
        let mut synchronous = Simulation::from_state(scenario, state, device.clone())?;
        let mut limited = device.clone();
        let requested =
            ClaimAllocation::new(initial_capacity as u64, &buffered.world.economy.config)?;
        limited.memory_budget = bad_econ_compute::MemoryBudget::Dedicated {
            available_bytes: device.memory_usage().reserved_bytes + requested.bytes(),
        };
        reserve_claims_for_replay(
            &limited,
            &mut buffered.world.economy.config,
            initial_capacity as u64,
        )?;
        assert_eq!(
            buffered
                .world
                .economy
                .config
                .transport
                .rail
                .freight
                .claim_capacity,
            initial_capacity
        );
        buffered.advance()?;
        for phase in Phase::ALL {
            synchronous.phase(phase, Trace::Discard)?;
        }
        assert_eq!(buffered.download()?, synchronous.download()?);
        assert_eq!(buffered.snapshot, synchronous.snapshot);
        let grown_capacity = buffered
            .world
            .economy
            .config
            .transport
            .rail
            .freight
            .claim_capacity;
        let recovered = buffered.download()?;
        match contention {
            ClaimContention::Absent => {
                assert_eq!(grown_capacity, 0);
                assert!(buffered.snapshot.used[Good::Railway] > 0);
            }
            ClaimContention::Present => {
                assert!(
                    grown_capacity
                        >= buffered
                            .world
                            .economy
                            .config
                            .transport
                            .rail
                            .freight
                            .sorting
                            .tile()
                            .max(2),
                    "claim capacity {grown_capacity}, day {}, activity {:?}, purchased {}, rail used {}, rail operating {:?}, rail stocks {:?}",
                    recovered.day,
                    buffered.subsystems.economy.modes.network_activity,
                    (0..seller)
                        .map(|actor| recovered.get(Field::Purchased, actor))
                        .sum::<u64>(),
                    buffered.snapshot.used[Good::Railway],
                    [
                        recovered.get(Field::RailOperating, seller + 1),
                        recovered.get(Field::RailOperating, seller + 2)
                    ],
                    [
                        recovered.get(Field::Railway, seller + 1),
                        recovered.get(Field::Railway, seller + 2)
                    ],
                );
            }
        }
        enter_bakery(&mut buffered)?;
        enter_bakery(&mut synchronous)?;
        assert!(
            buffered
                .world
                .economy
                .config
                .transport
                .rail
                .freight
                .claim_capacity
                >= grown_capacity
        );
        assert_eq!(buffered.download()?, synchronous.download()?);
        for _ in 0..2 {
            buffered.advance()?;
            for phase in Phase::ALL {
                synchronous.phase(phase, Trace::Discard)?;
            }
            assert_eq!(buffered.download()?, synchronous.download()?);
            assert_eq!(buffered.snapshot, synchronous.snapshot);
            assert!(
                buffered
                    .world
                    .economy
                    .config
                    .transport
                    .rail
                    .freight
                    .claim_capacity
                    >= grown_capacity
            );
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
                price: 10,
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
