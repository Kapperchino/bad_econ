use super::{CheckoutPool, InputOrders, MarketRound, MarketScale};
use crate::simulation::capabilities::{Backend, Platform};
use crate::simulation::economy::scratch;
use crate::simulation::system::ITEMS;
use crate::{
    domain::{Good, Market},
    simulation::{
        Simulation,
        economy::{
            EconomyStage,
            configuration::HouseholdMembers,
            market::{
                orders,
                sorting::{self, INPUT_TILE, SortKeys},
            },
            parameters::{EconomyParameters, MarketClock},
            settlement::batch::{
                SettlementInputLaunch,
                labor::{LaborExecution, LaborInputLaunch, LaborSettlement},
                payroll::PayrollSettlement,
                quantity::QuantitySettlement,
            },
            transport::railway::{RouteAvailability, freight::Stage as FreightStage},
        },
        system::{AsBufferArg, System, Tiling},
    },
};
use anyhow::Result;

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

#[derive(Clone, Copy)]
enum SupplierJoin {
    Fused,
    Separate,
}

impl SupplierJoin {
    fn new(simulation: &Simulation, firms: usize) -> Self {
        match (
            simulation.economy.config.lanes.mode,
            firms <= orders::RANGE_JOIN_LIMIT,
        ) {
            (crate::simulation::economy::market::lanes::LaneMode::Single, true) => Self::Fused,
            _ => Self::Separate,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum RangeEvidence {
    Pending,
    Folded,
}

pub(super) enum SettlementOrders {
    FullMarket,
    InputQueue(InputOrders),
    Observed(InputOrders),
    Continuation(InputOrders),
}

impl MarketRound {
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
                self.launch_market_boundary(simulation);
                self.launch_stage(simulation, GroupPrepare, limit);
            }
            _ => self.prepare_ranges(simulation, observed, limit),
        }
        let batch = self.settlement_batch(simulation);
        match (self.checkout, simulation.device.capabilities.platform) {
            (CheckoutPool::Pooled, Platform::MetalSimdgroups) => self.fill_checkout(simulation),
            _ => self.execute_orders(simulation, batch, limit),
        }
        if let Market::Household | Market::Input(Good::Flour) = self.market {
            self.launch_stage(simulation, GroupRemainder, limit);
        }
        let evidence = self.finalize_orders(simulation, batch, limit, RangeEvidence::Pending);
        match (orders, freight, evidence) {
            (
                SettlementOrders::Continuation(InputOrders {
                    routing: RouteAvailability::Dormant,
                    ..
                }),
                None,
                RangeEvidence::Folded,
            ) => (),
            (_, _, evidence) => {
                self.launch_boundary(simulation, evidence);
            }
        }
        if let Some(execution) = freight {
            self.book_freight(simulation, execution)?;
        }
        Ok(self.parameters.sort_source)
    }

    fn sort_orders(&self, simulation: &Simulation, observed: Option<usize>, limit: usize) -> u32 {
        let sort_keys = SortKeys::for_market(
            self.market,
            simulation.scenario.population_rows() as u32,
            simulation.economy.config.home_production,
        );
        match (
            self.checkout,
            self.round.index(),
            limit,
            simulation.device.capabilities.backend,
            observed,
        ) {
            (CheckoutPool::Pooled, 1.., 0..=sorting::CHECKOUT_TILE, Backend::Metal, _) => {
                sorting::sort_checkout(
                    &simulation.device,
                    &simulation.market.work.scratch,
                    &simulation.economy.control,
                    self.count as u32,
                );
                scratch::ScratchRegion::AlternatePeers.start(self.count) as u32
            }
            (.., Some(1..=INPUT_TILE)) => {
                self.sort_input_tile(simulation);
                0
            }
            _ => sorting::sort_keys(
                &simulation.device,
                &simulation.market.work.scratch,
                &simulation.economy.control,
                &simulation.market.searches.dispatches,
                &EconomyParameters {
                    sort_count: match self.parameters.clock {
                        MarketClock::Device => limit as u32,
                        MarketClock::Scalars => self.parameters.sort_count,
                    },
                    ..self.parameters
                },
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

    fn launch_supplier_ranges(&self, simulation: &Simulation, firms: usize) {
        match SupplierJoin::new(simulation, firms) {
            SupplierJoin::Fused => {
                self.dispatch_stage(simulation, EconomyStage::SupplierRanges, firms);
                self.dispatch_range_boundary(simulation, firms);
            }
            SupplierJoin::Separate => {
                self.launch_stage(simulation, EconomyStage::SupplierRanges, firms);
                self.launch_market_boundary(simulation);
            }
        }
    }

    fn dispatch_range_boundary(&self, simulation: &Simulation, firms: usize) {
        use crate::simulation::system::{AsBufferArg, System, Tiling};
        let device = &simulation.device;
        orders::RangeBoundary::launch_tiled(
            device,
            Tiling::whole(ITEMS, firms, device.workgroup()),
            |_| orders::RangeBoundaryInputLaunch {
                config: simulation.economy.config.launch(),
                spatial: simulation.economy.spatial.buffer_arg(),
                scratch: simulation.market.work.scratch.buffer_arg(),
                control: simulation.economy.control.buffer_arg(),
                dispatches: simulation.market.searches.dispatches.buffer_arg(),
                parameters: self.parameters.launch(),
                preparation_resets: orders::preparation_resets(self.count),
                shape: orders::DispatchShape::new(device, self.count),
            },
        );
    }

    fn prepare_ranges(&self, simulation: &Simulation, observed: Option<usize>, limit: usize) {
        use EconomyStage::*;
        match (self.market, observed) {
            (_, Some(1..=INPUT_TILE)) => self.launch_market_boundary(simulation),
            (Market::Consumer(good), _) if !matches!(good, Good::Bread | Good::Grain) => {
                self.launch_supplier_ranges(simulation, simulation.metadata.actors.firms())
            }
            _ => {
                self.launch_stage(simulation, GroupRanges, limit);
                self.launch_market_boundary(simulation);
            }
        }
        if let Market::Labor | Market::Input(_) = self.market {
            self.launch_stage(simulation, GroupPrepare, limit);
        }
    }

    fn settlement_batch(&self, simulation: &Simulation) -> MarketBatch {
        let config = simulation.scenario.config();
        match (self.market, config.bargaining.as_ref()) {
            (Market::Payroll, _) => MarketBatch::Batched(BatchSettlement::Payroll),
            (Market::Labor, None) => MarketBatch::Batched(BatchSettlement::Labor(
                match (simulation.economy.config.household_members, self.scale) {
                    (HouseholdMembers::Multiple, MarketScale::Large(_)) => LaborExecution::Deferred,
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
            MarketBatch::Batched(settlement) => self.settle_batch(simulation, settlement),
        }
    }

    fn settle_batch(&self, simulation: &Simulation, settlement: BatchSettlement) {
        let device = &simulation.device;
        let tiling = Tiling::whole(
            ITEMS,
            self.count * device.workgroup() as usize,
            device.workgroup(),
        );
        let shape = match device.capabilities.backend {
            Backend::Metal => tiling.persistent(device),
            _ => tiling.indirect(
                &simulation.market.searches.dispatches,
                orders::QUEUE_DISPATCH,
            ),
        };
        match settlement {
            BatchSettlement::Payroll => PayrollSettlement::launch_tiled(device, shape, |_| {
                SettlementInputLaunch::for_market(simulation, &self.parameters)
            }),
            BatchSettlement::Labor(execution) => {
                LaborSettlement::launch_tiled(device, shape, |_| LaborInputLaunch {
                    proposals: simulation.market.work.proposals.buffer_arg(),
                    state: simulation.economy.state.buffer_arg(),
                    config: simulation.economy.config.launch(),
                    scratch: simulation.market.work.scratch.buffer_arg(),
                    control: simulation.economy.control.buffer_arg(),
                    parameters: self.parameters.launch(),
                    execution,
                })
            }
            BatchSettlement::Quantity => {
                QuantitySettlement::launch_tiled(device, shape, |_| {
                    SettlementInputLaunch::for_market(simulation, &self.parameters)
                });
                self.launch_stage(simulation, EconomyStage::GroupRemainder, self.count);
            }
        }
    }

    fn finalize_orders(
        &self,
        simulation: &Simulation,
        batch: MarketBatch,
        limit: usize,
        evidence: RangeEvidence,
    ) -> RangeEvidence {
        match self.market {
            Market::Labor | Market::Input(_) | Market::Consumer(_) | Market::Household => {
                let stage = match batch {
                    MarketBatch::Batched(BatchSettlement::Labor(LaborExecution::Deferred)) => {
                        EconomyStage::FinalizeFixedWages
                    }
                    _ => EconomyStage::GroupFinalize,
                };
                let folded = self.launch_boundary(simulation, evidence);
                self.launch_stage(simulation, stage, limit);
                folded
            }
            _ => evidence,
        }
    }
}
