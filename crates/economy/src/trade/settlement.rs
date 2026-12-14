use super::{MarketRound, MarketsRef};
use crate::{
    EconomyStage,
    market::{
        orders,
        sorting::{self, SortKeys},
    },
    parameters::{EconomyParameters, MarketClock},
    settlement::batch::{
        SettlementInput, SettlementInputLaunch, labor::settle_labor_orders,
        payroll::settle_payroll_orders,
    },
};
use bad_econ_compute::capabilities::Backend;
use bad_econ_compute::system::ITEMS;
use bad_econ_compute::system::Tiling;
use bad_econ_domain::Market;

#[derive(Clone, Copy)]
enum MarketBatch {
    Payroll,
    Labor,
    Bargained,
}

#[derive(Clone, Copy)]
pub(super) struct OrderSettlement {
    pub(super) round: MarketRound,
}

impl OrderSettlement {
    pub(super) fn settle_orders(mut self, markets: MarketsRef<'_>) {
        self.round.parameters.sort_source = self.sort_orders(markets);
        self.prepare_ranges(markets);
        let batch = self.settlement_batch(markets);
        self.execute_orders(markets, batch);
        self.finalize_orders(markets, batch);
    }

    fn launch_stage(&self, markets: MarketsRef<'_>, stage: EconomyStage) {
        self.round.launch_stage(markets, stage, self.round.count);
    }

    fn sort_orders(&self, markets: MarketsRef<'_>) -> u32 {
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
            ),
        )
    }

    fn prepare_ranges(&self, markets: MarketsRef<'_>) {
        self.launch_stage(markets, EconomyStage::GroupRanges);
        self.round.launch_market_boundary(markets);
        if let Market::Labor = self.round.market {
            self.launch_stage(markets, EconomyStage::GroupPrepare);
        }
    }

    fn settlement_batch(&self, markets: MarketsRef<'_>) -> MarketBatch {
        let config = markets.world.scenario.config();
        match (self.round.market, config.bargaining.as_ref()) {
            (Market::Payroll, _) => MarketBatch::Payroll,
            (_, None) => MarketBatch::Labor,
            (_, Some(_)) => MarketBatch::Bargained,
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
        let input =
            || SettlementInputLaunch::for_market(&markets.runtime.market, &self.round.parameters);
        match batch {
            MarketBatch::Bargained => self.launch_stage(markets, EconomyStage::GroupExecute),
            MarketBatch::Payroll => {
                host.dispatch::<_, SettlementInput>(settle_payroll_orders, shape, |_| input())
            }
            MarketBatch::Labor => {
                host.dispatch::<_, SettlementInput>(settle_labor_orders, shape, |_| input())
            }
        }
    }

    fn finalize_orders(&self, markets: MarketsRef<'_>, batch: MarketBatch) {
        self.round.launch_folded_boundary(markets);
        match batch {
            MarketBatch::Payroll => (),
            MarketBatch::Labor | MarketBatch::Bargained => {
                self.launch_stage(markets, EconomyStage::GroupFinalize);
                self.round.launch_market_boundary(markets);
            }
        }
    }
}
