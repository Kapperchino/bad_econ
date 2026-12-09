use super::market::MarketStart;
use super::*;
use bad_econ_compute::storage::flags::FaultFlags;
use bad_econ_compute::system::Tiling;
use bad_econ_domain::Identity;
use bad_econ_economy::{flags, scratch};
use std::fmt::Arguments;

pub(super) const SUPPLIERS: u32 = 385;

#[derive(Clone, Copy, Debug)]
pub(super) enum SupplyCase {
    Capped,
    Sparse,
    Empty,
    Unaffordable,
    MixedAffordability,
    Retail,
    RetailSold,
    Free,
    HighCash,
    DistantStock,
    DistantEmpty,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum SearchExecution {
    Prepare,
    Shared,
    Plane,
    Cached,
    Grain,
    SpatialRetail,
}

#[derive(Clone, Copy)]
pub(super) enum CacheRefresh {
    Reset,
    Retain,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct SearchOutcome {
    pub(super) proposal: Vec<u32>,
    pub(super) state: Vec<u32>,
    pub(super) faults: u32,
}

pub(super) struct SearchProbe {
    pub(super) simulation: Simulation,
    pub(super) state: State,
    pub(super) parameters: EconomyParameters,
}

impl SearchProbe {
    pub(super) fn new(case: SupplyCase, day: u32, market: Market) -> Result<Self> {
        Self::with_suppliers(case, day, market, SUPPLIERS)
    }

    pub(super) fn with_suppliers(
        case: SupplyCase,
        day: u32,
        market: Market,
        suppliers: u32,
    ) -> Result<Self> {
        Self::configured(case, day, market, suppliers, |_| ())
    }

    pub(super) fn configured(
        case: SupplyCase,
        day: u32,
        market: Market,
        suppliers: u32,
        adjust: impl FnOnce(&mut bad_econ_domain::ScenarioConfig),
    ) -> Result<Self> {
        let good = match market {
            Market::Input(good) | Market::Consumer(good) => good,
            _ => Good::Bread,
        };
        let mut config = Scenario::baseline(1, 42, Experiment::Concentrated)?
            .config()
            .clone();
        config.firms = suppliers;
        config.search_radius = config.map_size;
        config.household_production = HouseholdProduction::industrial();
        adjust(&mut config);
        let position = match case {
            SupplyCase::DistantStock | SupplyCase::DistantEmpty => Position { x: 0, y: 0 },
            _ => Position {
                x: config.map_size / 2,
                y: config.map_size / 2,
            },
        };
        let input_ticks = u32::from(good.inputs()[0].is_some());
        config.population = Some(Population {
            households: vec![HouseholdSeed {
                identity: Identity(1),
                position,
                cash: 5000,
                inventories: Good::food([0, 0, 100]),
                fatigue: 0,
            }],
            firms: (2..=u64::from(suppliers) + 1)
                .map(|identity| FirmSeed {
                    identity: Identity(identity),
                    position: match case {
                        SupplyCase::DistantStock | SupplyCase::DistantEmpty => match identity {
                            2..=129 => Position {
                                x: config.map_size - 1,
                                y: config.map_size - 1,
                            },
                            130..=257 => Position {
                                x: config.map_size * 3 / 4,
                                y: 0,
                            },
                            _ => Position { x: 0, y: 1 },
                        },
                        _ => position,
                    },
                    owner: Identity(1),
                    good,
                    cash: 5000,
                    inventories: PerGood::default(),
                    capacity: 1,
                    technique: Technique::new(1, input_ticks, 1).expect("one-minute packet"),
                    wage: 1,
                    price: 1,
                })
                .collect(),
        });
        let scenario = Scenario::new(config)?;
        let mut state = scenario.initial()?;
        state.set(Field::FoodNeed, 0, 3);
        state.set(Field::LivingMembers, 0, 3);
        if let (
            Market::Input(Good::Grain),
            HouseholdProduction::Available {
                annual_yield_per_plot,
                ..
            },
        ) = (market, scenario.config().household_production)
        {
            state.set(Field::LandPlots, 0, 1);
            let seed =
                annual_yield_per_plot.div_ceil(bad_econ_domain::food::WheatHusbandry::GROSS_PARTS);
            state.set(Field::GrainReserve, 0, u64::from(seed));
        }
        if let Market::Consumer(Good::Coal | Good::Wood) = market {
            state.set(Field::HeatingNeed, 0, 9);
        }
        let bread = match market {
            Market::Consumer(_) => {
                state.get(Field::FoodNeed, 0) * 2 * u64::from(scenario.config().coverage)
            }
            _ => 0,
        };
        state.set(Field::Bread, 0, bread);
        if let Market::Consumer(_) = market {
            state.set(Field::Price, 0, 1);
            state.set(Field::FoodPrice, 0, 1);
        }
        state.set(Field::Time, 0, u64::from(u32::MAX));
        if let SupplyCase::HighCash = case {
            state.set(Field::Cash, 0, u64::from(u32::MAX) + 5000);
        }
        for firm in 1..=suppliers as usize {
            let supply = match case {
                SupplyCase::Capped
                | SupplyCase::Unaffordable
                | SupplyCase::Retail
                | SupplyCase::RetailSold
                | SupplyCase::Free
                | SupplyCase::HighCash
                | SupplyCase::DistantStock => 100,
                SupplyCase::MixedAffordability => u64::from(firm > 1) * 100,
                SupplyCase::Sparse => u64::from(firm % 129 == 0) * 100,
                _ => 0,
            };
            let price = match case {
                SupplyCase::Capped => 1 + u64::from(firm <= 8) * 9,
                SupplyCase::Sparse | SupplyCase::Empty => 1 + (firm % 3) as u64,
                SupplyCase::Unaffordable => 5001,
                SupplyCase::MixedAffordability => u64::from(firm > 1) * 5001,
                SupplyCase::Retail | SupplyCase::RetailSold => 1 + (firm % 3) as u64,
                SupplyCase::Free => 0,
                SupplyCase::HighCash => 5001,
                SupplyCase::DistantStock | SupplyCase::DistantEmpty => 1,
            };
            state.set(Field::inventory(good), firm, supply);
            state.set(Field::Price, firm, price);
            state.set(Field::LaborMinutes, firm, 1);
            state.set(Field::InputTicks, firm, 0);
            state.set(Field::EquipmentCondition, firm, 1000);
            if let SupplyCase::Retail | SupplyCase::RetailSold = case {
                state.set(Field::EnterpriseModel, firm, 1);
                state.set(Field::RetailOpen, firm, u64::from(u32::MAX) + 10);
                let sales = match case {
                    SupplyCase::Retail => u64::from(u32::MAX) + firm as u64 % 10,
                    _ => u64::from(u32::MAX) + 11,
                };
                state.set(Field::Sales, firm, sales);
            }
        }
        let simulation = Simulation::new(scenario, device(64)?)?;
        let mut parameters = simulation.markets_ref().context().first_round_parameters(
            Phase::ProvisionPurchase,
            market,
            state.actors.len(),
        )?;
        parameters.day = match market {
            Market::Consumer(_) => 0,
            _ => day,
        };
        parameters.settlement_rotation = day;
        let mut spatial = simulation
            .world
            .device
            .read(&simulation.world.economy.spatial)?;
        let prices = 3 * (2 + state.actors.len());
        let query = prices + state.actors.len().div_ceil(DISCOVERY_BLOCK as usize) + 1;
        spatial[..query].fill(0);
        spatial[1] = suppliers;
        spatial[2..suppliers as usize + 2].copy_from_slice(&(1..=suppliers).collect::<Vec<u32>>());
        spatial[prices] = (1..=suppliers as usize)
            .map(|firm| state.get(Field::Price, firm) as u32)
            .min()
            .expect("suppliers");
        if let Market::Consumer(_) = market {
            spatial[query..query + state.actors.len()]
                .copy_from_slice(&(0..state.actors.len() as u32).rev().collect::<Vec<_>>());
        }
        simulation
            .world
            .device
            .write(&simulation.world.economy.spatial, &spatial);
        Ok(Self {
            simulation,
            state,
            parameters,
        })
    }

    pub(super) fn outcome(&self, execution: SearchExecution) -> Result<SearchOutcome> {
        let workgroup = match execution {
            SearchExecution::Cached => 256,
            _ => 32,
        };
        self.actor_outcome(execution, workgroup, CacheRefresh::Reset, 0)
    }

    pub(super) fn actor_outcome(
        &self,
        execution: SearchExecution,
        workgroup: u32,
        cache: CacheRefresh,
        buyer: usize,
    ) -> Result<SearchOutcome> {
        let simulation = &self.simulation;
        let device = &simulation.world.device;
        let config = &simulation.world.economy.config;
        let count = self.state.actors.len();
        let mut parameters = self.parameters;
        parameters.scan = match execution {
            SearchExecution::Shared => ScanMode::Shared,
            _ => ScanMode::new(device),
        };
        device.write(
            &simulation.world.economy.state,
            bytemuck::cast_slice(&encode(&self.state.values)),
        );
        let mut control = vec![0; simulation.world.economy.control.meta.num_elements()];
        control[MINIMUM_QUOTE_WORD] = u32::MAX;
        control[SEARCHES_WORD] = 1;
        device.write(&simulation.world.economy.control, &control);
        device.write(
            &simulation.subsystems.economy.market.work.proposals,
            &vec![NO_ACTOR; count * ProposalLayout::WORDS],
        );
        let mut searches = match cache {
            CacheRefresh::Reset => vec![
                0;
                simulation
                    .subsystems
                    .economy
                    .market
                    .searches
                    .requests
                    .meta
                    .num_elements()
            ],
            CacheRefresh::Retain => {
                device.read(&simulation.subsystems.economy.market.searches.requests)?
            }
        };
        searches[..count * 6].fill(0);
        searches[0] = buyer as u32;
        if parameters.market == MarketFlag::Household {
            searches[BreadColumn::Priority as usize * count + buyer] = buyer as u32 + 1;
        }
        let coverage = match parameters.market {
            MarketFlag::Input(_) if parameters.good == Good::Grain as u32 => {
                simulation.world.economy.config.coverage + simulation.world.economy.config.ring
            }
            _ => 2 * simulation.world.economy.config.coverage,
        };
        let wanted = match parameters.market {
            MarketFlag::Input(InputMarket::Grain)
                if self.state.actors.kind(buyer).is_household() =>
            {
                self.state.get(Field::GrainReserve, buyer)
            }
            MarketFlag::Consumer(_) if parameters.good == Good::Coal as u32 => {
                (self.state.get(Field::HeatingNeed, buyer) * u64::from(coverage)).div_ceil(2)
            }
            MarketFlag::Consumer(_) if parameters.good == Good::Wood as u32 => {
                self.state.get(Field::HeatingNeed, buyer) * u64::from(coverage)
            }
            MarketFlag::Consumer(_) => 1,
            _ => self.state.get(Field::FoodNeed, buyer) * u64::from(coverage),
        };
        searches[count + buyer] = wanted as u32;
        searches[2 * count + buyer] = (wanted >> 32) as u32;
        searches[3 * count + buyer] = self.state.get(Field::Cash, buyer) as u32;
        searches[4 * count + buyer] = (self.state.get(Field::Cash, buyer) >> u32::BITS) as u32;
        device.write(
            &simulation.subsystems.economy.market.searches.requests,
            &searches,
        );
        device.write(
            &simulation.subsystems.economy.market.searches.successes,
            &vec![0; orders::search_counts_offset(count) + 2 * orders::search_blocks(count) + 512],
        );
        if matches!(
            (parameters.market, execution),
            (MarketFlag::Consumer(_) | MarketFlag::Household, _) | (_, SearchExecution::Cached)
        ) {
            MarketSearch::launch_tiled(
                device,
                Tiling::whole(
                    ITEMS,
                    count.div_ceil(DISCOVERY_BLOCK as usize) * device.workgroup() as usize,
                    device.workgroup(),
                ),
                |_| {
                    SearchLaunch::new(&simulation).search_input(
                        config.tables(),
                        parameters,
                        StatusReset::Full,
                        SearchStage::Index(IndexStep::Records(SupplyRecords::Indexed))
                            .program(config),
                    )
                },
            );
            SearchLaunch::new(&simulation).search_followups(
                parameters,
                StatusReset::Full,
                SearchStage::Index(IndexStep::Records(SupplyRecords::Indexed)).program(config),
            );
            if matches!(parameters.market, MarketFlag::Consumer(_)) {
                for stage in [
                    SearchStage::Index(IndexStep::Order(MemberOrder::Location)),
                    SearchStage::Index(IndexStep::EmptyBounds),
                ] {
                    let invocations = match stage {
                        SearchStage::Index(IndexStep::EmptyBounds) => {
                            empty_bounds_invocations(count, parameters.scan)
                        }
                        _ => count,
                    };
                    MarketSearch::launch_tiled(
                        device,
                        Tiling::whole(ITEMS, invocations, device.workgroup()),
                        |_| {
                            SearchLaunch::new(&simulation).search_input(
                                config.tables(),
                                parameters,
                                StatusReset::Full,
                                stage.program(config),
                            )
                        },
                    );
                }
            }
        }
        if let SearchExecution::Grain = execution {
            MarketSearch::launch_tiled(
                device,
                Tiling::whole(ITEMS, count, device.workgroup()),
                |_| {
                    SearchLaunch::new(&simulation).search_input(
                        config.tables(),
                        parameters,
                        StatusReset::Full,
                        SearchStage::Index(IndexStep::Records(SupplyRecords::Grain(
                            FirmList::Collect,
                        )))
                        .program(config),
                    )
                },
            );
            SearchLaunch::new(&simulation).search_followups(
                parameters,
                StatusReset::Full,
                SearchStage::Index(IndexStep::Records(SupplyRecords::Grain(FirmList::Collect)))
                    .program(config),
            );
        }
        let stage = match execution {
            SearchExecution::Prepare => SearchStage::Prepare(PreparationRound::First),
            SearchExecution::SpatialRetail => SearchStage::Retail(OfferList::Spatial),
            SearchExecution::Cached => SearchStage::Match(MatchPlan {
                source: SupplySource::Index,
                queue: JobQueue::Searches,
            }),
            SearchExecution::Grain => SearchStage::Match(MatchPlan {
                source: SupplySource::Grain,
                queue: JobQueue::Searches,
            }),
            _ => SearchStage::Match(MatchPlan {
                source: SupplySource::State,
                queue: JobQueue::Searches,
            }),
        };
        MarketSearch::launch_tiled(
            device,
            match execution {
                SearchExecution::SpatialRetail => Tiling::whole(
                    ITEMS,
                    count.div_ceil(workgroup as usize) * workgroup as usize,
                    workgroup,
                ),
                _ => Tiling::whole(ITEMS, workgroup as usize, workgroup),
            },
            |_| {
                SearchLaunch::new(&simulation).search_input(
                    config.commercial_tables(),
                    parameters,
                    StatusReset::Full,
                    stage.program(config),
                )
            },
        );
        SearchLaunch::new(&simulation).search_followups(
            parameters,
            StatusReset::Full,
            stage.program(config),
        );
        let proposals = device.read(&simulation.subsystems.economy.market.work.proposals)?;
        let mut proposal =
            proposals[buyer * ProposalLayout::WORDS..(buyer + 1) * ProposalLayout::WORDS].to_vec();
        if proposal[ProposalLayout::ACTOR] == NO_ACTOR {
            proposal[ProposalLayout::QUANTITY_LOW..].fill(0);
        }
        Ok(SearchOutcome {
            proposal,
            state: device.read(&simulation.world.economy.state)?,
            faults: FaultFlags::read(&device.read(&simulation.world.economy.control)?)?.bits(),
        })
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct PreparedInputs {
    pub(super) queue: Vec<u32>,
    pub(super) payload: Vec<u32>,
    pub(super) statuses: Vec<u32>,
    pub(super) faults: u32,
}

impl SearchProbe {
    pub(super) fn clear_preparation(&self) {
        let simulation = &self.simulation;
        for buffer in [
            &simulation.world.economy.control,
            &simulation.subsystems.economy.market.searches.requests,
            &simulation.subsystems.economy.market.searches.successes,
        ] {
            simulation
                .world
                .device
                .write(buffer, &vec![0; buffer.meta.num_elements()]);
        }
        simulation.world.device.write(
            &simulation.subsystems.economy.market.work.scratch,
            &vec![
                u32::MAX;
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
    }

    pub(super) fn prepared_inputs(
        &self,
        initialization: market::MarketStart,
        stage: SearchStage,
    ) -> Result<PreparedInputs> {
        let simulation = &self.simulation;
        let device = &simulation.world.device;
        let count = self.state.actors.len();
        device.write(
            &simulation.world.economy.state,
            bytemuck::cast_slice(&encode(&self.state.values)),
        );
        simulation
            .markets_ref()
            .context()
            .market_buffers()
            .start(initialization, &self.parameters);
        let dispatch = match stage {
            SearchStage::Prepare(PreparationRound::Selected) => Tiling::whole(
                ITEMS,
                count.div_ceil(device.workgroup() as usize) * device.workgroup() as usize,
                device.workgroup(),
            )
            .indirect(
                &simulation.subsystems.economy.market.searches.dispatches,
                orders::PREPARATION_DISPATCH,
            ),
            _ => Tiling::whole(ITEMS, count, device.workgroup()),
        };
        MarketSearch::launch_tiled(device, dispatch, |_| {
            SearchLaunch::new(&simulation).search_input(
                simulation.world.economy.config.tables(),
                self.parameters,
                StatusReset::Active,
                stage.program(&simulation.world.economy.config),
            )
        });
        SearchLaunch::new(&simulation).search_followups(
            self.parameters,
            StatusReset::Active,
            stage.program(&simulation.world.economy.config),
        );
        orders::prepare_dispatch(
            device,
            &simulation.world.economy.control,
            &simulation.subsystems.economy.market.searches.dispatches,
            count,
        );
        let control = device.read(&simulation.world.economy.control)?;
        let requests = device.read(&simulation.subsystems.economy.market.searches.requests)?;
        let mut queue = requests[..control[SEARCHES_WORD] as usize].to_vec();
        queue.sort_unstable();
        Ok(PreparedInputs {
            queue,
            payload: requests[count..5 * count].to_vec(),
            statuses: device.read_range(
                &simulation.subsystems.economy.market.work.scratch,
                4 * count,
                count,
            )?,
            faults: FaultFlags::read(&control)?.bits(),
        })
    }

    pub(super) fn first_round(
        &self,
        sparse: &SearchProbe,
        context: Arguments,
    ) -> Result<PreparedInputs> {
        let start = MarketStart::ResetCandidatesAndOrders;
        self.matches(
            sparse,
            start,
            SearchStage::Prepare(PreparationRound::Capture),
            context,
        )
    }

    pub(super) fn next_round(
        &self,
        sparse: &SearchProbe,
        context: Arguments,
    ) -> Result<PreparedInputs> {
        let start = MarketStart::ResetOrders;
        self.matches(
            sparse,
            start,
            SearchStage::Prepare(PreparationRound::Selected),
            context,
        )
    }

    pub(super) fn matches(
        &self,
        sparse: &SearchProbe,
        start: MarketStart,
        stage: SearchStage,
        context: Arguments,
    ) -> Result<PreparedInputs> {
        let expected =
            self.prepared_inputs(start, SearchStage::Prepare(PreparationRound::First))?;
        assert_eq!(sparse.prepared_inputs(start, stage)?, expected, "{context}");
        Ok(expected)
    }

    pub(super) fn candidates(&self) -> Result<Vec<u32>> {
        let simulation = &self.simulation;
        let count = self.state.actors.len();
        let control = simulation
            .world
            .device
            .read(&simulation.world.economy.control)?;
        let requests = simulation
            .world
            .device
            .read(&simulation.subsystems.economy.market.searches.requests)?;
        let mut candidates = requests
            [5 * count..5 * count + control[flags::PREPARATION_ACTORS_WORD] as usize]
            .to_vec();
        candidates.sort_unstable();
        Ok(candidates)
    }

    pub(super) fn place(
        &mut self,
        actors: std::ops::Range<usize>,
        at: impl Fn(usize) -> Position,
    ) -> Result<()> {
        let device = &self.simulation.world.device;
        let count = self.state.actors.len();
        let mut table = device.read(&self.simulation.world.economy.actors)?;
        for actor in actors {
            let mut record = self.state.actors.at(actor);
            record.position = at(actor);
            table[ActorLayout::X * count + actor] = record.position.x;
            table[ActorLayout::Y * count + actor] = record.position.y;
            self.state.actors.set(actor, record);
        }
        device.write(&self.simulation.world.economy.actors, &table);
        Ok(())
    }

    pub(super) fn sorted_shops(&self, directory: ShopDirectory) -> Result<Vec<u32>> {
        let simulation = &self.simulation;
        let device = &simulation.world.device;
        let config = &simulation.world.economy.config;
        let count = self.state.actors.len();
        let stage = SearchStage::Index(IndexStep::Order(MemberOrder::Location));
        MarketSearch::launch_tiled(
            device,
            Tiling::whole(ITEMS, count, device.workgroup()),
            |_| {
                SearchLaunch::new(&simulation).search_input(
                    config.tables(),
                    self.parameters,
                    StatusReset::Full,
                    stage.configured(
                        config,
                        ProgramOptions {
                            directory,
                            ..ProgramOptions::default()
                        },
                        BrokerLanes::Serial,
                    ),
                )
            },
        );
        device.read_range(
            &simulation.subsystems.economy.market.work.scratch,
            scratch::ScratchRegion::SORTED_MEMBERS.start(count),
            SUPPLIERS as usize,
        )
    }
}

pub(crate) struct SearchLaunch<'a> {
    simulation: &'a Simulation,
}

impl<'a> SearchLaunch<'a> {
    pub(crate) fn new(simulation: &'a Simulation) -> Self {
        Self { simulation }
    }

    pub(crate) fn search_followups(
        &self,
        parameters: EconomyParameters,
        status_reset: StatusReset,
        program: SearchProgram,
    ) {
        let device = &self.simulation.world.device;
        let config = &self.simulation.world.economy.config;
        program
            .stage
            .followups(program.options.collection, program.options.buyers)
            .into_iter()
            .chain(match program.stage {
                SearchStage::Index(IndexStep::Records(SupplyRecords::Indexed)) => {
                    vec![SearchStage::Index(IndexStep::MinimumQuotes)]
                }
                _ => Vec::new(),
            })
            .for_each(|stage| {
                let tiling = match stage {
                    SearchStage::Index(IndexStep::MinimumQuotes) => {
                        Tiling::whole(ITEMS, device.workgroup() as usize, device.workgroup())
                    }
                    _ => Tiling::whole(ITEMS, config.actors as usize, device.workgroup()),
                };
                MarketSearch::launch_tiled(device, tiling, |_| {
                    self.search_input(
                        config.tables(),
                        parameters,
                        status_reset,
                        stage.configured(
                            config,
                            ProgramOptions {
                                collection: program.options.collection,
                                buyers: program.options.buyers,
                                ..ProgramOptions::default()
                            },
                            BrokerLanes::Serial,
                        ),
                    )
                });
            });
    }

    pub(crate) fn search_input(
        &self,
        tables: bad_econ_economy::configuration::MarketTablesLaunch,
        parameters: EconomyParameters,
        status_reset: StatusReset,
        program: SearchProgram,
    ) -> SearchInputLaunch {
        SearchInputLaunch {
            state: self.simulation.world.economy.state.buffer_arg(),
            actors: self.simulation.world.economy.actors.buffer_arg(),
            config: self.simulation.world.economy.config.launch(),
            tables,
            spatial: self.simulation.world.economy.spatial.buffer_arg(),
            proposals: self
                .simulation
                .subsystems
                .economy
                .market
                .work
                .proposals
                .buffer_arg(),
            searches: self
                .simulation
                .subsystems
                .economy
                .market
                .searches
                .requests
                .buffer_arg(),
            successes: self
                .simulation
                .subsystems
                .economy
                .market
                .searches
                .successes
                .buffer_arg(),
            scratch: self
                .simulation
                .subsystems
                .economy
                .market
                .work
                .scratch
                .buffer_arg(),
            control: self.simulation.world.economy.control.buffer_arg(),
            parameters: parameters.launch(),
            status_reset,
            program,
        }
    }
}
