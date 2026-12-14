use super::MarketRound;
use super::{Markets, MarketsRef};
use crate::{
    EconomyStage,
    market::{
        orders,
        sorting::{self, OrderBound, SortKeys},
    },
    parameters::{EconomyParameters, MarketClock},
    routing::Modes,
    settlement::batch::{
        SettlementInput, SettlementInputLaunch, labor::settle_labor_orders,
        payroll::settle_payroll_orders, quantity::settle_consumer_quantities,
    },
    transport::{BookingPlan, TransportRuntime},
};
use anyhow::Result;
use bad_econ_compute::capabilities::Backend;
use bad_econ_compute::system::ITEMS;
use bad_econ_compute::system::Tiling;
use bad_econ_domain::{Good, Market};

#[derive(Clone, Copy)]
enum MarketBatch {
    Payroll,
    Labor,
    Quantity,
    Grouped,
}

#[derive(Clone, Copy)]
pub(super) struct OrderSettlement {
    pub(super) round: MarketRound,
}

impl OrderSettlement {
    pub(super) fn settle_orders(
        mut self,
        markets: &mut Markets<'_>,
        bound: OrderBound,
    ) -> Result<u32> {
        let plan = match self.round.booking {
            BookingPlan::Skipped => BookingPlan::Skipped,
            BookingPlan::Booked => Modes::plan(markets.world, &self.round.trade(markets.runtime)),
        };
        self.round.parameters.sort_source = self.sort_orders(markets.shared(), bound);
        if let BookingPlan::Booked = plan {
            Modes::snapshot(markets.world, &self.round.trade(markets.runtime))?;
        }
        self.prepare_ranges(markets.shared());
        let batch = self.settlement_batch(markets.shared());
        self.execute_orders(markets.shared(), batch);
        if let Market::Household | Market::Input(Good::Flour) = self.round.market {
            self.launch_stage(markets.shared(), EconomyStage::GroupRemainder);
        }
        self.finalize_orders(markets.shared(), batch);
        if let BookingPlan::Booked = plan {
            Modes::book(markets.world, &self.round.trade(markets.runtime))?;
        }
        Ok(self.round.parameters.sort_source)
    }

    fn launch_stage(&self, markets: MarketsRef<'_>, stage: EconomyStage) {
        self.round.launch_stage(markets, stage, self.round.count);
    }

    fn sort_orders(&self, markets: MarketsRef<'_>, bound: OrderBound) -> u32 {
        sorting::sort_keys(
            &markets.world.device,
            &markets.runtime.market.work.scratch,
            &markets.world.economy.control,
            &markets.runtime.market.searches.dispatches,
            &EconomyParameters {
                sort_count: match self.round.parameters.clock {
                    MarketClock::Device => self.round.count as u32,
                    MarketClock::Scalars => self.round.parameters.sort_count,
                },
                ..self.round.parameters
            },
            SortKeys::for_market(
                self.round.market,
                markets.world.scenario.population_rows() as u32,
                markets.world.economy.config.home_production,
            ),
            bound,
        )
    }

    fn prepare_ranges(&self, markets: MarketsRef<'_>) {
        self.launch_stage(markets, EconomyStage::GroupRanges);
        self.round.launch_market_boundary(markets);
        if let Market::Labor | Market::Input(_) = self.round.market {
            self.launch_stage(markets, EconomyStage::GroupPrepare);
        }
    }

    fn settlement_batch(&self, markets: MarketsRef<'_>) -> MarketBatch {
        let config = markets.world.scenario.config();
        match (self.round.market, config.bargaining.as_ref()) {
            (Market::Payroll, _) => MarketBatch::Payroll,
            (Market::Labor, None) => MarketBatch::Labor,
            (Market::Consumer(_), _) => MarketBatch::Quantity,
            _ => MarketBatch::Grouped,
        }
    }

    fn execute_orders(&self, markets: MarketsRef<'_>, batch: MarketBatch) {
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
        let host = markets
            .context()
            .market_buffers()
            .hosted(&self.round.parameters);
        let input = || {
            SettlementInputLaunch::for_market(
                host.config(),
                &markets.runtime.market,
                &self.round.parameters,
            )
        };
        match batch {
            MarketBatch::Grouped => self.launch_stage(markets, EconomyStage::GroupExecute),
            MarketBatch::Payroll => {
                host.dispatch::<_, SettlementInput>(settle_payroll_orders, shape, |_| input())
            }
            MarketBatch::Labor => {
                host.dispatch::<_, SettlementInput>(settle_labor_orders, shape, |_| input())
            }
            MarketBatch::Quantity => {
                host.dispatch::<_, SettlementInput>(settle_consumer_quantities, shape, |_| input());
                self.launch_stage(markets, EconomyStage::GroupRemainder);
            }
        }
    }

    fn finalize_orders(&self, markets: MarketsRef<'_>, batch: MarketBatch) {
        self.round.launch_folded_boundary(markets);
        match batch {
            MarketBatch::Payroll => (),
            _ => {
                self.launch_stage(markets, EconomyStage::GroupFinalize);
                self.round.launch_market_boundary(markets);
            }
        }
    }
}
