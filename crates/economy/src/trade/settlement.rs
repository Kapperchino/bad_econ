use super::{CheckoutPool, InputOrders, MarketRound, MarketScale};
use crate::scratch;
use crate::{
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
    world::World,
};
use anyhow::Result;
use bad_econ_compute::capabilities::{Backend, Platform};
use bad_econ_compute::system::ITEMS;
use bad_econ_compute::system::{AsBufferArg, System, Tiling};
use bad_econ_domain::{Good, Market};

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
        world: &mut World,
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
            .freight_settlement(world, observed.as_ref());
        let observed = observed.map(|orders| orders.count);
        let limit = match self.round.market {
            Market::Household => self.round.parameters.sort_count as usize,
            _ => observed.unwrap_or(self.round.count),
        };
        self.round.parameters.sort_source = match orders {
            SettlementOrders::InputQueue(input) => self
                .round
                .preparation()
                .sort_input_queue(world, input.count),
            _ => self.sort_orders(world, observed, limit),
        };
        if let Some(execution) = freight {
            self.round
                .booking()
                .launch_freight(world, FreightStage::Snapshot, execution);
        }
        match orders {
            SettlementOrders::InputQueue(_) => {
                self.round.launch_market_boundary(world);
                self.round.launch_stage(world, GroupPrepare, limit);
            }
            _ => self.prepare_ranges(world, observed, limit),
        }
        let batch = self.settlement_batch(world);
        match (self.round.checkout, world.device.capabilities.platform) {
            (CheckoutPool::Pooled, Platform::MetalSimdgroups) => {
                self.round.preparation().fill_checkout(world)
            }
            _ => self.execute_orders(world, batch, limit),
        }
        if let Market::Household | Market::Input(Good::Flour) = self.round.market {
            self.round.launch_stage(world, GroupRemainder, limit);
        }
        let evidence = self.finalize_orders(world, batch, limit, RangeEvidence::Pending);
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
                self.round.launch_boundary(world, evidence);
            }
        }
        if let Some(execution) = freight {
            self.round.booking().book_freight(world, execution)?;
        }
        Ok(self.round.parameters.sort_source)
    }

    fn sort_orders(&self, world: &World, observed: Option<usize>, limit: usize) -> u32 {
        let sort_keys = SortKeys::for_market(
            self.round.market,
            world.scenario.population_rows() as u32,
            world.economy.config.home_production,
        );
        match (
            self.round.checkout,
            self.round.round.index(),
            limit,
            world.device.capabilities.backend,
            observed,
        ) {
            (CheckoutPool::Pooled, 1.., 0..=sorting::CHECKOUT_TILE, Backend::Metal, _) => {
                sorting::sort_checkout(
                    &world.device,
                    &world.market.work.scratch,
                    &world.economy.control,
                    self.round.count as u32,
                );
                scratch::ScratchRegion::AlternatePeers.start(self.round.count) as u32
            }
            (.., Some(1..=INPUT_TILE)) => {
                self.sort_input_tile(world);
                0
            }
            _ => sorting::sort_keys(
                &world.device,
                &world.market.work.scratch,
                &world.economy.control,
                &world.market.searches.dispatches,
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

    pub(super) fn sort_input_tile(&self, world: &World) {
        sorting::sort_input_tile(
            &world.device,
            &world.market.searches.requests,
            &world.market.work.proposals,
            &world.market.work.scratch,
            &world.economy.control,
            &world.economy.config.market_table,
            self.round.parameters.count,
        );
    }

    fn launch_supplier_ranges(&self, world: &World, firms: usize) {
        match SupplierJoin::new(firms) {
            SupplierJoin::Fused => {
                self.round
                    .dispatch_stage(world, EconomyStage::SupplierRanges, firms);
                self.dispatch_range_boundary(world, firms);
            }
            SupplierJoin::Separate => {
                self.round
                    .launch_stage(world, EconomyStage::SupplierRanges, firms);
                self.round.launch_market_boundary(world);
            }
        }
    }

    fn dispatch_range_boundary(&self, world: &World, firms: usize) {
        use bad_econ_compute::system::{AsBufferArg, System, Tiling};
        let device = &world.device;
        orders::RangeBoundary::launch_tiled(
            device,
            Tiling::whole(ITEMS, firms, device.workgroup()),
            |_| orders::RangeBoundaryInputLaunch {
                config: world.economy.config.launch(),
                spatial: world.economy.spatial.buffer_arg(),
                scratch: world.market.work.scratch.buffer_arg(),
                control: world.economy.control.buffer_arg(),
                dispatches: world.market.searches.dispatches.buffer_arg(),
                parameters: self.round.parameters.launch(),
                preparation_resets: orders::preparation_resets(self.round.count),
                shape: orders::DispatchShape::new(device, self.round.count),
            },
        );
    }

    fn prepare_ranges(&self, world: &World, observed: Option<usize>, limit: usize) {
        use EconomyStage::*;
        match (self.round.market, observed) {
            (_, Some(1..=INPUT_TILE)) => self.round.launch_market_boundary(world),
            (Market::Consumer(good), _) if !matches!(good, Good::Bread | Good::Grain) => {
                self.launch_supplier_ranges(world, world.metadata.actors.firms())
            }
            _ => {
                self.round.launch_stage(world, GroupRanges, limit);
                self.round.launch_market_boundary(world);
            }
        }
        if let Market::Labor | Market::Input(_) = self.round.market {
            self.round.launch_stage(world, GroupPrepare, limit);
        }
    }

    fn settlement_batch(&self, world: &World) -> MarketBatch {
        let config = world.scenario.config();
        match (self.round.market, config.bargaining.as_ref()) {
            (Market::Payroll, _) => MarketBatch::Batched(BatchSettlement::Payroll),
            (Market::Labor, None) => MarketBatch::Batched(BatchSettlement::Labor(
                match (world.economy.config.household_members, self.round.scale) {
                    (HouseholdMembers::Multiple, MarketScale::Large(_)) => LaborExecution::Deferred,
                    _ => LaborExecution::Complete,
                },
            )),
            (Market::Consumer(_), _) => MarketBatch::Batched(BatchSettlement::Quantity),
            _ => MarketBatch::Grouped,
        }
    }

    fn execute_orders(&self, world: &World, batch: MarketBatch, limit: usize) {
        match batch {
            MarketBatch::Grouped => {
                self.round
                    .launch_stage(world, EconomyStage::GroupExecute, limit)
            }
            MarketBatch::Batched(settlement) => self.settle_batch(world, settlement),
        }
    }

    fn settle_batch(&self, world: &World, settlement: BatchSettlement) {
        let device = &world.device;
        let tiling = Tiling::whole(
            ITEMS,
            self.round.count * device.workgroup() as usize,
            device.workgroup(),
        );
        let shape = match device.capabilities.backend {
            Backend::Metal => tiling.persistent(device),
            _ => tiling.indirect(&world.market.searches.dispatches, orders::QUEUE_DISPATCH),
        };
        match settlement {
            BatchSettlement::Payroll => PayrollSettlement::launch_tiled(device, shape, |_| {
                SettlementInputLaunch::for_market(world, &self.round.parameters)
            }),
            BatchSettlement::Labor(execution) => {
                LaborSettlement::launch_tiled(device, shape, |_| LaborInputLaunch {
                    proposals: world.market.work.proposals.buffer_arg(),
                    state: world.economy.state.buffer_arg(),
                    config: world.economy.config.launch(),
                    scratch: world.market.work.scratch.buffer_arg(),
                    control: world.economy.control.buffer_arg(),
                    parameters: self.round.parameters.launch(),
                    execution,
                })
            }
            BatchSettlement::Quantity => {
                QuantitySettlement::launch_tiled(device, shape, |_| {
                    SettlementInputLaunch::for_market(world, &self.round.parameters)
                });
                self.round
                    .launch_stage(world, EconomyStage::GroupRemainder, self.round.count);
            }
        }
    }

    fn finalize_orders(
        &self,
        world: &World,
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
                let folded = self.round.launch_boundary(world, evidence);
                self.round.launch_stage(world, stage, limit);
                folded
            }
            _ => evidence,
        }
    }
}
