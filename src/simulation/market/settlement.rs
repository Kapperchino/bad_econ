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
    fn new(firms: usize) -> Self {
        match firms {
            ..=orders::RANGE_JOIN_LIMIT => Self::Fused,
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

#[derive(Clone, Copy)]
pub(super) struct OrderSettlement {
    pub(super) round: MarketRound,
}

impl OrderSettlement {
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
        let freight = self
            .round
            .booking()
            .freight_settlement(simulation, observed.as_ref());
        let observed = observed.map(|orders| orders.count);
        let limit = match self.round.market {
            Market::Household => self.round.parameters.sort_count as usize,
            _ => observed.unwrap_or(self.round.count),
        };
        self.round.parameters.sort_source = match orders {
            SettlementOrders::InputQueue(input) => self
                .round
                .preparation()
                .sort_input_queue(simulation, input.count),
            _ => self.sort_orders(simulation, observed, limit),
        };
        if let Some(execution) = freight {
            self.round
                .booking()
                .launch_freight(simulation, FreightStage::Snapshot, execution);
        }
        match orders {
            SettlementOrders::InputQueue(_) => {
                self.round.launch_market_boundary(simulation);
                self.round.launch_stage(simulation, GroupPrepare, limit);
            }
            _ => self.prepare_ranges(simulation, observed, limit),
        }
        let batch = self.settlement_batch(simulation);
        match (self.round.checkout, simulation.device.capabilities.platform) {
            (CheckoutPool::Pooled, Platform::MetalSimdgroups) => {
                self.round.preparation().fill_checkout(simulation)
            }
            _ => self.execute_orders(simulation, batch, limit),
        }
        if let Market::Household | Market::Input(Good::Flour) = self.round.market {
            self.round.launch_stage(simulation, GroupRemainder, limit);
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
                self.round.launch_boundary(simulation, evidence);
            }
        }
        if let Some(execution) = freight {
            self.round.booking().book_freight(simulation, execution)?;
        }
        Ok(self.round.parameters.sort_source)
    }

    fn sort_orders(&self, simulation: &Simulation, observed: Option<usize>, limit: usize) -> u32 {
        let sort_keys = SortKeys::for_market(
            self.round.market,
            simulation.scenario.population_rows() as u32,
            simulation.economy.config.home_production,
        );
        match (
            self.round.checkout,
            self.round.round.index(),
            limit,
            simulation.device.capabilities.backend,
            observed,
        ) {
            (CheckoutPool::Pooled, 1.., 0..=sorting::CHECKOUT_TILE, Backend::Metal, _) => {
                sorting::sort_checkout(
                    &simulation.device,
                    &simulation.market.work.scratch,
                    &simulation.economy.control,
                    self.round.count as u32,
                );
                scratch::ScratchRegion::AlternatePeers.start(self.round.count) as u32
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
                    sort_count: match self.round.parameters.clock {
                        MarketClock::Device => limit as u32,
                        MarketClock::Scalars => self.round.parameters.sort_count,
                    },
                    ..self.round.parameters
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
            self.round.parameters.count,
        );
    }

    fn launch_supplier_ranges(&self, simulation: &Simulation, firms: usize) {
        match SupplierJoin::new(firms) {
            SupplierJoin::Fused => {
                self.round
                    .dispatch_stage(simulation, EconomyStage::SupplierRanges, firms);
                self.dispatch_range_boundary(simulation, firms);
            }
            SupplierJoin::Separate => {
                self.round
                    .launch_stage(simulation, EconomyStage::SupplierRanges, firms);
                self.round.launch_market_boundary(simulation);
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
                parameters: self.round.parameters.launch(),
                preparation_resets: orders::preparation_resets(self.round.count),
                shape: orders::DispatchShape::new(device, self.round.count),
            },
        );
    }

    fn prepare_ranges(&self, simulation: &Simulation, observed: Option<usize>, limit: usize) {
        use EconomyStage::*;
        match (self.round.market, observed) {
            (_, Some(1..=INPUT_TILE)) => self.round.launch_market_boundary(simulation),
            (Market::Consumer(good), _) if !matches!(good, Good::Bread | Good::Grain) => {
                self.launch_supplier_ranges(simulation, simulation.metadata.actors.firms())
            }
            _ => {
                self.round.launch_stage(simulation, GroupRanges, limit);
                self.round.launch_market_boundary(simulation);
            }
        }
        if let Market::Labor | Market::Input(_) = self.round.market {
            self.round.launch_stage(simulation, GroupPrepare, limit);
        }
    }

    fn settlement_batch(&self, simulation: &Simulation) -> MarketBatch {
        let config = simulation.scenario.config();
        match (self.round.market, config.bargaining.as_ref()) {
            (Market::Payroll, _) => MarketBatch::Batched(BatchSettlement::Payroll),
            (Market::Labor, None) => MarketBatch::Batched(BatchSettlement::Labor(
                match (
                    simulation.economy.config.household_members,
                    self.round.scale,
                ) {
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
                self.round
                    .launch_stage(simulation, EconomyStage::GroupExecute, limit)
            }
            MarketBatch::Batched(settlement) => self.settle_batch(simulation, settlement),
        }
    }

    fn settle_batch(&self, simulation: &Simulation, settlement: BatchSettlement) {
        let device = &simulation.device;
        let tiling = Tiling::whole(
            ITEMS,
            self.round.count * device.workgroup() as usize,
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
                SettlementInputLaunch::for_market(simulation, &self.round.parameters)
            }),
            BatchSettlement::Labor(execution) => {
                LaborSettlement::launch_tiled(device, shape, |_| LaborInputLaunch {
                    proposals: simulation.market.work.proposals.buffer_arg(),
                    state: simulation.economy.state.buffer_arg(),
                    config: simulation.economy.config.launch(),
                    scratch: simulation.market.work.scratch.buffer_arg(),
                    control: simulation.economy.control.buffer_arg(),
                    parameters: self.round.parameters.launch(),
                    execution,
                })
            }
            BatchSettlement::Quantity => {
                QuantitySettlement::launch_tiled(device, shape, |_| {
                    SettlementInputLaunch::for_market(simulation, &self.round.parameters)
                });
                self.round
                    .launch_stage(simulation, EconomyStage::GroupRemainder, self.round.count);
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
        match self.round.market {
            Market::Labor | Market::Input(_) | Market::Consumer(_) | Market::Household => {
                let stage = match batch {
                    MarketBatch::Batched(BatchSettlement::Labor(LaborExecution::Deferred)) => {
                        EconomyStage::FinalizeFixedWages
                    }
                    _ => EconomyStage::GroupFinalize,
                };
                let folded = self.round.launch_boundary(simulation, evidence);
                self.round.launch_stage(simulation, stage, limit);
                folded
            }
            _ => evidence,
        }
    }
}
