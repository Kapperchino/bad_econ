use super::{CheckoutPool, InputOrders, MarketRound, MarketScale};
use super::{Markets, MarketsRef};
use crate::scratch;
use crate::{
    EconomyStage,
    configuration::HouseholdMembers,
    market::{
        orders,
        sorting::{self, INPUT_TILE, SortKeys},
    },
    parameters::{EconomyParameters, MarketClock},
    routing::Modes,
    settlement::batch::{
        SettlementInputLaunch,
        labor::{LaborExecution, LaborInputLaunch, LaborSettlement},
        payroll::PayrollSettlement,
        quantity::QuantitySettlement,
    },
    transport::{BookingPlan, RouteAvailability, TransportRuntime},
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
        markets: &mut Markets<'_>,
        orders: SettlementOrders,
    ) -> Result<u32> {
        use EconomyStage::*;
        let observed = match orders {
            SettlementOrders::FullMarket => None,
            SettlementOrders::Observed(input)
            | SettlementOrders::Continuation(input)
            | SettlementOrders::InputQueue(input) => Some(input),
        };
        let routes = observed.as_ref().map(|orders| orders.routing);
        let plan = match self.round.booking {
            BookingPlan::Skipped => BookingPlan::Skipped,
            BookingPlan::Booked => {
                Modes::plan(markets.world, &self.round.trade(markets.runtime, routes))
            }
        };
        let observed = observed.map(|orders| orders.count);
        let limit = match self.round.market {
            Market::Household => self.round.parameters.sort_count as usize,
            _ => observed.unwrap_or(self.round.count),
        };
        self.round.parameters.sort_source = match orders {
            SettlementOrders::InputQueue(input) => self
                .round
                .preparation()
                .sort_input_queue(markets.shared(), input.count),
            _ => self.sort_orders(markets.shared(), observed, limit),
        };
        if let BookingPlan::Booked = plan {
            Modes::snapshot(markets.world, &self.round.trade(markets.runtime, routes));
        }
        match orders {
            SettlementOrders::InputQueue(_) => {
                self.round.launch_market_boundary(markets.shared());
                self.round
                    .launch_stage(markets.shared(), GroupPrepare, limit);
            }
            _ => self.prepare_ranges(markets.shared(), observed, limit),
        }
        let batch = self.settlement_batch(markets.shared());
        match (
            self.round.checkout,
            markets.world.device.capabilities.platform,
        ) {
            (CheckoutPool::Pooled, Platform::MetalSimdgroups) => {
                self.round.preparation().fill_checkout(markets.shared())
            }
            _ => self.execute_orders(markets.shared(), batch, limit),
        }
        if let Market::Household | Market::Input(Good::Flour) = self.round.market {
            self.round
                .launch_stage(markets.shared(), GroupRemainder, limit);
        }
        let evidence = self.finalize_orders(markets.shared(), batch, limit, RangeEvidence::Pending);
        match (orders, plan, evidence) {
            (
                SettlementOrders::Continuation(InputOrders {
                    routing: RouteAvailability::Dormant,
                    ..
                }),
                BookingPlan::Skipped,
                RangeEvidence::Folded,
            ) => (),
            (_, _, evidence) => {
                self.round.launch_boundary(markets.shared(), evidence);
            }
        }
        if let BookingPlan::Booked = plan {
            Modes::book(markets.world, &self.round.trade(markets.runtime, routes))?;
        }
        Ok(self.round.parameters.sort_source)
    }

    fn sort_orders(&self, markets: MarketsRef<'_>, observed: Option<usize>, limit: usize) -> u32 {
        let sort_keys = SortKeys::for_market(
            self.round.market,
            markets.world.scenario.population_rows() as u32,
            markets.world.economy.config.home_production,
        );
        match (
            self.round.checkout,
            self.round.round.index(),
            limit,
            markets.world.device.capabilities.backend,
            observed,
        ) {
            (CheckoutPool::Pooled, 1.., 0..=sorting::CHECKOUT_TILE, Backend::Metal, _) => {
                sorting::sort_checkout(
                    &markets.world.device,
                    &markets.runtime.market.work.scratch,
                    &markets.world.economy.control,
                    self.round.count as u32,
                );
                scratch::ScratchRegion::AlternatePeers.start(self.round.count) as u32
            }
            (.., Some(1..=INPUT_TILE)) => {
                self.sort_input_tile(markets);
                0
            }
            _ => sorting::sort_keys(
                &markets.world.device,
                &markets.runtime.market.work.scratch,
                &markets.world.economy.control,
                &markets.runtime.market.searches.dispatches,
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

    pub(super) fn sort_input_tile(&self, markets: MarketsRef<'_>) {
        sorting::sort_input_tile(
            &markets.world.device,
            &markets.runtime.market.searches.requests,
            &markets.runtime.market.work.proposals,
            &markets.runtime.market.work.scratch,
            &markets.world.economy.control,
            &markets.world.economy.config.market_table,
            self.round.parameters.count,
        );
    }

    fn launch_supplier_ranges(&self, markets: MarketsRef<'_>, firms: usize) {
        match SupplierJoin::new(firms) {
            SupplierJoin::Fused => {
                self.round
                    .dispatch_stage(markets, EconomyStage::SupplierRanges, firms);
                self.dispatch_range_boundary(markets, firms);
            }
            SupplierJoin::Separate => {
                self.round
                    .launch_stage(markets, EconomyStage::SupplierRanges, firms);
                self.round.launch_market_boundary(markets);
            }
        }
    }

    fn dispatch_range_boundary(&self, markets: MarketsRef<'_>, firms: usize) {
        use bad_econ_compute::system::{AsBufferArg, System, Tiling};
        let device = &markets.world.device;
        orders::RangeBoundary::launch_tiled(
            device,
            Tiling::whole(ITEMS, firms, device.workgroup()),
            |_| orders::RangeBoundaryInputLaunch {
                config: markets.world.economy.config.launch(),
                spatial: markets.world.economy.spatial.buffer_arg(),
                scratch: markets.runtime.market.work.scratch.buffer_arg(),
                control: markets.world.economy.control.buffer_arg(),
                dispatches: markets.runtime.market.searches.dispatches.buffer_arg(),
                parameters: self.round.parameters.launch(),
                preparation_resets: orders::preparation_resets(self.round.count),
                shape: orders::DispatchShape::new(device, self.round.count),
            },
        );
    }

    fn prepare_ranges(&self, markets: MarketsRef<'_>, observed: Option<usize>, limit: usize) {
        use EconomyStage::*;
        match (self.round.market, observed) {
            (_, Some(1..=INPUT_TILE)) => self.round.launch_market_boundary(markets),
            (Market::Consumer(good), _) if !matches!(good, Good::Bread | Good::Grain) => {
                self.launch_supplier_ranges(markets, markets.world.metadata.actors.firms())
            }
            _ => {
                self.round.launch_stage(markets, GroupRanges, limit);
                self.round.launch_market_boundary(markets);
            }
        }
        if let Market::Labor | Market::Input(_) = self.round.market {
            self.round.launch_stage(markets, GroupPrepare, limit);
        }
    }

    fn settlement_batch(&self, markets: MarketsRef<'_>) -> MarketBatch {
        let config = markets.world.scenario.config();
        match (self.round.market, config.bargaining.as_ref()) {
            (Market::Payroll, _) => MarketBatch::Batched(BatchSettlement::Payroll),
            (Market::Labor, None) => MarketBatch::Batched(BatchSettlement::Labor(
                match (
                    markets.world.economy.config.household_members,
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

    fn execute_orders(&self, markets: MarketsRef<'_>, batch: MarketBatch, limit: usize) {
        match batch {
            MarketBatch::Grouped => {
                self.round
                    .launch_stage(markets, EconomyStage::GroupExecute, limit)
            }
            MarketBatch::Batched(settlement) => self.settle_batch(markets, settlement),
        }
    }

    fn settle_batch(&self, markets: MarketsRef<'_>, settlement: BatchSettlement) {
        let device = &markets.world.device;
        let tiling = Tiling::whole(
            ITEMS,
            self.round.count * device.workgroup() as usize,
            device.workgroup(),
        );
        let shape = match device.capabilities.backend {
            Backend::Metal => tiling.persistent(device),
            _ => tiling.indirect(
                &markets.runtime.market.searches.dispatches,
                orders::QUEUE_DISPATCH,
            ),
        };
        match settlement {
            BatchSettlement::Payroll => PayrollSettlement::launch_tiled(device, shape, |_| {
                SettlementInputLaunch::for_market(
                    markets.world,
                    &markets.runtime.market,
                    &self.round.parameters,
                )
            }),
            BatchSettlement::Labor(execution) => {
                LaborSettlement::launch_tiled(device, shape, |_| LaborInputLaunch {
                    proposals: markets.runtime.market.work.proposals.buffer_arg(),
                    state: markets.world.economy.state.buffer_arg(),
                    config: markets.world.economy.config.launch(),
                    scratch: markets.runtime.market.work.scratch.buffer_arg(),
                    control: markets.world.economy.control.buffer_arg(),
                    parameters: self.round.parameters.launch(),
                    execution,
                })
            }
            BatchSettlement::Quantity => {
                QuantitySettlement::launch_tiled(device, shape, |_| {
                    SettlementInputLaunch::for_market(
                        markets.world,
                        &markets.runtime.market,
                        &self.round.parameters,
                    )
                });
                self.round
                    .launch_stage(markets, EconomyStage::GroupRemainder, self.round.count);
            }
        }
    }

    fn finalize_orders(
        &self,
        markets: MarketsRef<'_>,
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
                let folded = self.round.launch_boundary(markets, evidence);
                self.round.launch_stage(markets, stage, limit);
                folded
            }
            _ => evidence,
        }
    }
}
