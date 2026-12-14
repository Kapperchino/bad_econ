use super::{MarketRound, MarketsRef};
use crate::{
    market::{
        hiring, orders,
        search::{self, SearchInputLaunch, SearchStage},
    },
    policy::RETAINED_LABOR_ROUND,
};
use anyhow::Result;
use bad_econ_compute::{
    parallel,
    system::{AsBufferArg, ITEMS, Tiling},
};
use bad_econ_domain::Market;

#[derive(Clone, Copy)]
pub(super) struct OrderPreparation {
    pub(super) round: MarketRound,
}

impl OrderPreparation {
    pub(super) fn propose_orders(self, markets: MarketsRef<'_>) -> Result<()> {
        match (self.round.market, self.round.round.index()) {
            (Market::Labor, round) if round != RETAINED_LABOR_ROUND => {
                hiring::offer_jobs(
                    &self.round.host(markets),
                    &markets.runtime.market,
                    &self.round.parameters,
                )?;
            }
            _ => self.launch(markets, SearchStage::Propose),
        }
        self.submit_orders(markets);
        Ok(())
    }

    fn submit_orders(self, markets: MarketsRef<'_>) {
        self.round.launch_market_boundary(markets);
        search::assemble_successes(
            &self.round.host(markets),
            &markets.runtime.market.searches.successes,
            self.round.count,
            markets.world.economy.config.actors,
        );
        parallel::scan(
            &markets.world.device,
            &markets.runtime.market.searches.successes,
            orders::search_counts_offset(self.round.count),
            orders::search_blocks(self.round.count),
        );
        self.launch(markets, SearchStage::Compact);
        self.round.launch_market_boundary(markets);
    }

    fn launch(&self, markets: MarketsRef<'_>, stage: SearchStage) {
        SearchInputLaunch {
            proposals: markets.runtime.market.work.proposals.buffer_arg(),
            successes: markets.runtime.market.searches.successes.buffer_arg(),
            scratch: markets.runtime.market.work.scratch.buffer_arg(),
            parameters: self.round.parameters.launch(),
        }
        .launch(
            &self.round.host(markets),
            self.tiling(markets, stage),
            stage,
        );
    }

    fn tiling(&self, markets: MarketsRef<'_>, stage: SearchStage) -> Tiling {
        let workgroup = markets.world.device.workgroup();
        let count = self.round.count;
        match stage {
            SearchStage::Propose => Tiling::whole(ITEMS, count, workgroup),
            SearchStage::Compact => {
                Tiling::whole(ITEMS, count.next_multiple_of(workgroup as usize), workgroup)
                    .indirect(
                        &markets.runtime.market.searches.dispatches,
                        orders::SEARCH_COMPACT_DISPATCH,
                    )
            }
        }
    }
}
