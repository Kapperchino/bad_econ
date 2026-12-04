use super::{InputOrders, MarketRound};
use crate::simulation::capabilities::{Backend, PlaneWidth};
use crate::{
    domain::{Good, Market},
    simulation::{
        Simulation,
        economy::{
            EconomyStage,
            configuration::Feature,
            market::{
                orders,
                sorting::{self, INPUT_TILE, SortKeys},
            },
            parameters::{Discovery, EconomyParameters, MarketClock},
            settlement::batch::{
                labor::{LaborExecution, LaborInputLaunch, LaborSettlement},
                payroll::{PayrollInputLaunch, PayrollSettlement},
                quantity::{QuantityInputLaunch, QuantitySettlement},
            },
            transport::railway::{RouteAvailability, settlement::Stage as FreightStage},
        },
        runtime::profiling::MarketProfile,
        system::{AsBufferArg, LaunchShape, System},
    },
};
use anyhow::Result;
use cubecl::CubeDim;

#[derive(Clone, Copy)]
enum BatchSettlement {
    Payroll,
    Labor(LaborExecution),
    Quantity,
}

#[derive(Clone, Copy)]
enum MarketBatch {
    Batched(BatchSettlement),
    Grouped,
}

pub(super) enum SettlementOrders {
    FullMarket,
    InputQueue(InputOrders),
    Observed(InputOrders),
    Continuation(InputOrders),
}

impl MarketRound<'_> {
    pub(super) fn settle_orders(
        mut self,
        simulation: &mut Simulation,
        orders: SettlementOrders,
    ) -> Result<u32> {
        use EconomyStage::*;
        let observed = match orders {
            SettlementOrders::FullMarket => None,
            SettlementOrders::Observed(input)
            | SettlementOrders::Continuation(input)
            | SettlementOrders::InputQueue(input) => Some(input),
        };
        let freight = self.freight_settlement(simulation, observed.as_ref());
        let observed = observed.map(|orders| orders.count);
        let limit = match self.market {
            Market::Household => self.parameters.sort_count as usize,
            _ => observed.unwrap_or(self.count),
        };
        self.parameters.sort_source = match orders {
            SettlementOrders::InputQueue(input) => self.sort_input_queue(simulation, input.count),
            _ => self.sort_orders(simulation, observed, limit),
        };
        if let Some(execution) = freight {
            self.launch_freight(simulation, FreightStage::Snapshot, execution);
        }
        match orders {
            SettlementOrders::InputQueue(_) => {
                self.launch_stage(simulation, MarketBoundary, 1);
                self.launch_stage(simulation, GroupPrepare, limit);
            }
            _ => self.prepare_ranges(simulation, observed, limit),
        }
        let batch = self.settlement_batch(simulation);
        match (
            self.pools_checkout(simulation),
            simulation.device.capabilities.backend,
            simulation.device.capabilities.plane_width(),
        ) {
            (true, Backend::Metal, PlaneWidth::Fixed(32)) => self.fill_checkout(simulation),
            _ => self.execute_orders(simulation, batch, limit),
        }
        if let (Market::Household, _) | (Market::Input(Good::Flour), Discovery::Indexed) =
            (self.market, self.parameters.discovery)
        {
            self.launch_stage(simulation, GroupRemainder, limit);
        }
        self.finalize_orders(simulation, batch, limit);
        match (orders, freight) {
            (
                SettlementOrders::Continuation(InputOrders {
                    routing: RouteAvailability::Dormant,
                    ..
                }),
                None,
            ) => (),
            _ => self.launch_stage(simulation, MarketBoundary, 1),
        }
        if let Some(execution) = freight {
            self.book_freight(simulation, execution)?;
        }
        Ok(self.parameters.sort_source)
    }

    fn sort_orders(&self, simulation: &Simulation, observed: Option<usize>, limit: usize) -> u32 {
        self.profile
            .measure(&simulation.device, "SORT", EconomyStage::GroupSort, || {
                self.sort_keys(simulation, observed, limit)
            })
    }

    fn sort_keys(&self, simulation: &Simulation, observed: Option<usize>, limit: usize) -> u32 {
        let sort_keys = SortKeys::for_market(
            self.market,
            simulation.scenario.population_rows() as u32,
            simulation.economy.config.home_mode,
        );
        match (
            self.pools_checkout(simulation),
            self.index,
            limit,
            simulation.device.capabilities.backend,
            observed,
            self.parameters.clock,
            self.profile,
        ) {
            (true, 1.., 0..=sorting::CHECKOUT_TILE, Backend::Metal, _, _, _) => {
                sorting::sort_checkout(
                    &simulation.device,
                    &simulation.market.work.scratch,
                    &simulation.economy.control,
                    self.count as u32,
                );
                orders::ScratchRegion::AlternatePeers.start(self.count) as u32
            }
            (_, _, _, _, Some(1..=INPUT_TILE), _, _) => {
                self.sort_input_tile(simulation);
                0
            }
            (.., MarketClock::Device, _) | (.., MarketProfile::Enabled(_)) => sorting::sort_keys(
                &simulation.device,
                &simulation.market.work.scratch,
                &simulation.economy.control,
                &simulation.market.searches.dispatches,
                &EconomyParameters {
                    sort_count: limit as u32,
                    ..self.parameters
                },
                sort_keys,
            ),
            (.., MarketClock::Scalars, _) => sorting::sort_keys(
                &simulation.device,
                &simulation.market.work.scratch,
                &simulation.economy.control,
                &simulation.market.searches.dispatches,
                &self.parameters,
                sort_keys,
            ),
        }
    }

    pub(super) fn sort_input_tile(&self, simulation: &Simulation) {
        sorting::sort_input_tile(
            &simulation.device,
            &simulation.market.searches.requests,
            &simulation.market.work.proposals,
            &simulation.market.work.scratch,
            &simulation.economy.control,
            &simulation.economy.config.market_table,
            self.parameters.count,
        );
    }

    fn prepare_ranges(&self, simulation: &Simulation, observed: Option<usize>, limit: usize) {
        use EconomyStage::*;
        match (self.market, observed) {
            (_, Some(1..=INPUT_TILE)) => (),
            (Market::Consumer(good), _) if !matches!(good, Good::Bread | Good::Grain) => {
                self.launch_stage(
                    simulation,
                    SupplierRanges,
                    simulation.metadata.actors.firms(),
                );
            }
            _ => self.launch_stage(simulation, GroupRanges, limit),
        }
        self.launch_stage(simulation, MarketBoundary, 1);
        if let Market::Labor | Market::Input(_) = self.market {
            self.launch_stage(simulation, GroupPrepare, limit);
        }
    }

    fn settlement_batch(&self, simulation: &Simulation) -> MarketBatch {
        let config = simulation.scenario.config();
        match (self.market, config.bargaining.as_ref()) {
            (Market::Payroll, _) => MarketBatch::Batched(BatchSettlement::Payroll),
            (Market::Labor, None) => MarketBatch::Batched(BatchSettlement::Labor(
                match (simulation.economy.config.cohorts, self.count) {
                    (Feature::Enabled, 4096..) => LaborExecution::Deferred,
                    _ => LaborExecution::Complete,
                },
            )),
            (Market::Consumer(_), _) => MarketBatch::Batched(BatchSettlement::Quantity),
            _ => MarketBatch::Grouped,
        }
    }

    fn execute_orders(&self, simulation: &Simulation, batch: MarketBatch, limit: usize) {
        match batch {
            MarketBatch::Grouped => {
                self.launch_stage(simulation, EconomyStage::GroupExecute, limit)
            }
            MarketBatch::Batched(settlement) => self.profile.measure(
                &simulation.device,
                "BATCH",
                EconomyStage::GroupExecute,
                || self.settle_batch(simulation, settlement),
            ),
        }
    }

    fn settle_batch(&self, simulation: &Simulation, settlement: BatchSettlement) {
        let device = &simulation.device;
        let groups = || {
            orders::job_dispatch(
                &simulation.market.searches.dispatches,
                orders::QUEUE_DISPATCH,
                self.count,
            )
        };
        let workgroup = CubeDim::new_1d(device.workgroup);
        match settlement {
            BatchSettlement::Payroll => PayrollSettlement::launch(
                device,
                LaunchShape::new(groups(), workgroup),
                PayrollInputLaunch {
                    state: simulation.economy.state.buffer_arg(),
                    actors: simulation.economy.actors.buffer_arg(),
                    config: simulation.economy.config.launch(),
                    proposals: simulation.market.work.proposals.buffer_arg(),
                    scratch: simulation.market.work.scratch.buffer_arg(),
                    control: simulation.economy.control.buffer_arg(),
                    parameters: self.parameters.launch(),
                },
            ),
            BatchSettlement::Labor(execution) => LaborSettlement::launch(
                device,
                LaunchShape::new(groups(), workgroup),
                LaborInputLaunch {
                    proposals: simulation.market.work.proposals.buffer_arg(),
                    state: simulation.economy.state.buffer_arg(),
                    config: simulation.economy.config.launch(),
                    scratch: simulation.market.work.scratch.buffer_arg(),
                    control: simulation.economy.control.buffer_arg(),
                    parameters: self.parameters.launch(),
                    execution,
                },
            ),
            BatchSettlement::Quantity => {
                QuantitySettlement::launch(
                    device,
                    LaunchShape::new(groups(), workgroup),
                    QuantityInputLaunch {
                        state: simulation.economy.state.buffer_arg(),
                        actors: simulation.economy.actors.buffer_arg(),
                        config: simulation.economy.config.launch(),
                        proposals: simulation.market.work.proposals.buffer_arg(),
                        scratch: simulation.market.work.scratch.buffer_arg(),
                        control: simulation.economy.control.buffer_arg(),
                        parameters: self.parameters.launch(),
                    },
                );
                self.launch_stage(simulation, EconomyStage::GroupRemainder, self.count);
            }
        }
    }

    fn finalize_orders(&self, simulation: &Simulation, batch: MarketBatch, limit: usize) {
        if let Market::Labor | Market::Input(_) | Market::Consumer(_) | Market::Household =
            self.market
        {
            let stage = match batch {
                MarketBatch::Batched(BatchSettlement::Labor(LaborExecution::Deferred)) => {
                    EconomyStage::FinalizeFixedWages
                }
                _ => EconomyStage::GroupFinalize,
            };
            self.launch_stage(simulation, EconomyStage::MarketBoundary, 1);
            self.launch_stage(simulation, stage, limit);
        }
    }
}
