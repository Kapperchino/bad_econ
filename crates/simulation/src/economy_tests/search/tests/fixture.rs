use super::market::MarketStart;
use super::*;
use bad_econ_compute::gpu::device::MAX_WORKGROUP_SIZE;
use bad_econ_compute::storage::flags::FaultFlags;
use bad_econ_compute::system::Tiling;
use bad_econ_domain::Identity;
use bad_econ_economy::flags;
use bad_econ_economy::scratch::ScratchRegion;
use std::fmt::Arguments;
use std::ops::Range;

pub(super) struct SearchProbe {
    pub(super) simulation: Simulation,
    pub(super) state: State,
    pub(super) parameters: EconomyParameters,
}

impl SearchProbe {
    pub(super) fn new(market: Market, suppliers: u32) -> Result<Self> {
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
        let position = Position {
            x: config.map_size / 2,
            y: config.map_size / 2,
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
                    position,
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
        for firm in 1..=suppliers as usize {
            state.set(Field::inventory(good), firm, 100);
            state.set(Field::Price, firm, 1 + u64::from(firm <= 8) * 9);
            state.set(Field::LaborMinutes, firm, 1);
            state.set(Field::InputTicks, firm, 0);
            state.set(Field::EquipmentCondition, firm, 1000);
        }
        let simulation = Simulation::new(scenario, device(64)?)?;
        let mut parameters = simulation.markets_ref().context().first_round_parameters(
            Phase::ProvisionPurchase,
            market,
            state.actors.len(),
        )?;
        parameters.day = 0;
        parameters.settlement_rotation = 0;
        Ok(Self {
            simulation,
            state,
            parameters,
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
        initialization: MarketStart,
        round: PreparationRound,
    ) -> Result<PreparedInputs> {
        let simulation = &self.simulation;
        let device = &simulation.world.device;
        let count = self.state.actors.len();
        simulation.world.write_state(&self.state.values);
        simulation
            .markets_ref()
            .context()
            .market_buffers()
            .start(initialization, &self.parameters);
        SearchLaunch::new(simulation).prepare(
            round,
            ConsumerReserves::Ledger,
            self.parameters,
            StatusReset::Active,
        );
        let control = device.read(&simulation.world.economy.control)?;
        let requests = device.read(&simulation.subsystems.economy.market.searches.requests)?;
        Ok(PreparedInputs {
            queue: sorted(&requests[..control[SEARCHES_WORD] as usize]),
            payload: requests[demand_columns(count)].to_vec(),
            statuses: device.read_range(
                &simulation.subsystems.economy.market.work.scratch,
                ScratchRegion::Statuses.start(count),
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
        self.matches(
            sparse,
            MarketStart::ResetCandidatesAndOrders,
            PreparationRound::Capture,
            context,
        )
    }

    pub(super) fn next_round(
        &self,
        sparse: &SearchProbe,
        context: Arguments,
    ) -> Result<PreparedInputs> {
        self.matches(
            sparse,
            MarketStart::ResetOrders,
            PreparationRound::Selected,
            context,
        )
    }

    fn matches(
        &self,
        sparse: &SearchProbe,
        start: MarketStart,
        round: PreparationRound,
        context: Arguments,
    ) -> Result<PreparedInputs> {
        let expected = self.prepared_inputs(start, PreparationRound::First)?;
        assert_eq!(sparse.prepared_inputs(start, round)?, expected, "{context}");
        Ok(expected)
    }

    pub(super) fn candidates(&self) -> Result<Vec<u32>> {
        let simulation = &self.simulation;
        let control = simulation
            .world
            .device
            .read(&simulation.world.economy.control)?;
        let requests = simulation
            .world
            .device
            .read(&simulation.subsystems.economy.market.searches.requests)?;
        Ok(captured_buyers(
            &requests,
            &control,
            self.state.actors.len(),
        ))
    }
}

pub(super) fn demand_columns(count: usize) -> Range<usize> {
    SearchColumn::WantedLow as usize * count..SearchColumn::Prepared as usize * count
}

pub(super) fn captured_buyers(requests: &[u32], control: &[u32], count: usize) -> Vec<u32> {
    let start = SearchColumn::Prepared as usize * count;
    sorted(&requests[start..start + control[flags::PREPARATION_ACTORS_WORD] as usize])
}

pub(super) fn sorted(rows: &[u32]) -> Vec<u32> {
    let mut rows = rows.to_vec();
    rows.sort_unstable();
    rows
}

pub(crate) struct SearchLaunch<'a> {
    simulation: &'a Simulation,
}

impl<'a> SearchLaunch<'a> {
    pub(crate) fn new(simulation: &'a Simulation) -> Self {
        Self { simulation }
    }

    pub(super) fn prepare(
        &self,
        round: PreparationRound,
        reserves: ConsumerReserves,
        parameters: EconomyParameters,
        status_reset: StatusReset,
    ) {
        let world = &self.simulation.world;
        let searches = &self.simulation.subsystems.economy.market.searches;
        let device = &world.device;
        let count = parameters.count as usize;
        let workgroup = device.workgroup();
        let host = world.gpu().hosted(&world.economy.control, parameters.day);
        let input = self.input(SearchStage::Prepare(round), parameters, status_reset);
        SearchInputLaunch {
            program: SearchProgram {
                reserves,
                ..input.program
            },
            ..input
        }
        .launch(
            &host,
            match round {
                PreparationRound::Selected => {
                    Tiling::whole(ITEMS, count.next_multiple_of(workgroup as usize), workgroup)
                        .indirect(&searches.dispatches, orders::PREPARATION_DISPATCH)
                }
                _ => Tiling::whole(ITEMS, count, workgroup),
            },
        );
        host.dispatch::<_, BoundaryInput>(
            gather_prepared_buyers,
            Tiling::whole(
                ITEMS,
                count.div_ceil(APPEND_RUN as usize),
                MAX_WORKGROUP_SIZE,
            ),
            |_| BoundaryInputLaunch {
                scratch: self
                    .simulation
                    .subsystems
                    .economy
                    .market
                    .work
                    .scratch
                    .buffer_arg(),
                searches: searches.requests.buffer_arg(),
                dispatches: searches.dispatches.buffer_arg(),
                actors: world.economy.config.actors,
                preparation_resets: orders::preparation_resets(count),
                round,
                scan: parameters.scan,
                shape: orders::DispatchShape::new(device, count),
            },
        );
    }

    pub(crate) fn input(
        &self,
        stage: SearchStage,
        parameters: EconomyParameters,
        status_reset: StatusReset,
    ) -> SearchInputLaunch {
        let market = &self.simulation.subsystems.economy.market;
        SearchInputLaunch {
            tables: self.simulation.world.economy.config.tables(),
            spatial: self.simulation.world.economy.spatial.buffer_arg(),
            proposals: market.work.proposals.buffer_arg(),
            searches: market.searches.requests.buffer_arg(),
            successes: market.searches.successes.buffer_arg(),
            scratch: market.work.scratch.buffer_arg(),
            parameters: parameters.launch(),
            status_reset,
            program: SearchProgram {
                stage,
                quotes: QuoteSource::FromLedger,
                reserves: ConsumerReserves::Ledger,
            },
        }
    }
}
