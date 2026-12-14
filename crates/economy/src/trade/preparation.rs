use super::{MarketRound, MarketScale, MatchingRound};
use super::{MarketsRef, Trace};
use crate::{
    configuration::HomeProduction,
    market::{
        assignment::SellerRows,
        demand::ConsumerReserves,
        exchange, hiring, orders,
        search::{
            self, APPEND_RUN, PreparationRound, SearchInputLaunch, SearchProgram, SearchStage,
            StatusReset,
            quotes::{QUOTE_BLOCK, QUOTE_MASK_WORDS, QuoteSource},
        },
    },
    policy::RETAINED_LABOR_ROUND,
};
use anyhow::Result;
use bad_econ_compute::{
    capabilities::Backend,
    gpu::device::MAX_WORKGROUP_SIZE,
    parallel,
    system::{AsBufferArg, ITEMS, Tiling},
};
use bad_econ_domain::{Good, Market};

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
            _ => self.launch(markets, SearchStage::Propose, QuoteSource::FromLedger),
        }
        self.submit_orders(markets);
        Ok(())
    }

    pub(super) fn prepare_buyers(self, markets: MarketsRef<'_>) {
        let quotes = self.quote_source(markets);
        self.index_quotes(markets, quotes);
        let round = self.preparation();
        self.launch(markets, SearchStage::Prepare(round), quotes);
        self.gather_buyers(markets, round);
    }

    pub(super) fn open_exchange(self, markets: MarketsRef<'_>) {
        if exchange::applies(
            markets.world.economy.config.commercial_networks,
            self.round.market,
        ) {
            exchange::age_flows(&self.round.host(markets), &self.round.parameters);
        }
    }

    pub(super) fn submit_orders(self, markets: MarketsRef<'_>) {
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
        self.launch(markets, SearchStage::Compact, QuoteSource::FromLedger);
        self.round.launch_market_boundary(markets);
    }

    pub(super) fn sellers(self, markets: MarketsRef<'_>) -> SellerRows {
        let first = match self.sells_from_every_row(markets) {
            true => 0,
            false => markets.world.economy.config.first_firm as usize,
        };
        SellerRows {
            first,
            count: self.round.count - first,
        }
    }

    fn sells_from_every_row(&self, markets: MarketsRef<'_>) -> bool {
        matches!(
            (
                self.round.market,
                markets.world.economy.config.home_production,
            ),
            (
                Market::Household | Market::Consumer(Good::Bread) | Market::Input(Good::Bread),
                HomeProduction::Unavailable,
            )
        )
    }

    fn members(&self, markets: MarketsRef<'_>) -> usize {
        match self.sells_from_every_row(markets) {
            true => self.round.count,
            false => markets.world.metadata.actors.firms(),
        }
    }

    fn index_quotes(&self, markets: MarketsRef<'_>, quotes: QuoteSource) {
        let stages: &[SearchStage] = match quotes {
            QuoteSource::FromLedger => &[],
            QuoteSource::Indexed => &[SearchStage::IndexQuotes],
            QuoteSource::Masked => &[SearchStage::IndexQuotes, SearchStage::MaskQuotes],
        };
        stages
            .iter()
            .for_each(|&stage| self.launch(markets, stage, quotes));
    }

    fn quote_source(&self, markets: MarketsRef<'_>) -> QuoteSource {
        let words = self.round.count / self.members(markets).max(1);
        match (
            self.round.market,
            self.round.scale,
            markets.world.economy.config.spatial_side,
        ) {
            (
                Market::Consumer(
                    Good::Wood | Good::Coal | Good::LuxuryClothes | Good::LuxuryFurniture,
                ),
                MarketScale::Large,
                side,
            ) => match (side, words) {
                (1, words) if words >= 2 + QUOTE_MASK_WORDS as usize => QuoteSource::Masked,
                (_, 2..) => QuoteSource::Indexed,
                _ => QuoteSource::FromLedger,
            },
            _ => QuoteSource::FromLedger,
        }
    }

    fn preparation(&self) -> PreparationRound {
        match (self.round.market, self.round.round) {
            (Market::Household, MatchingRound::FIRST) => PreparationRound::First,
            (Market::Household, _) => PreparationRound::Continue,
            (Market::Input(_) | Market::Consumer(_), MatchingRound::FIRST) => {
                PreparationRound::Capture
            }
            (Market::Input(_) | Market::Consumer(_), _) => PreparationRound::Selected,
            _ => PreparationRound::First,
        }
    }

    fn gather_buyers(&self, markets: MarketsRef<'_>, round: PreparationRound) {
        let device = &markets.world.device;
        let count = self.round.count;
        self.round
            .host(markets)
            .dispatch::<_, search::BoundaryInput>(
                search::gather_prepared_buyers,
                Tiling::whole(
                    ITEMS,
                    count.div_ceil(APPEND_RUN as usize),
                    MAX_WORKGROUP_SIZE,
                ),
                |_| search::BoundaryInputLaunch {
                    scratch: markets.runtime.market.work.scratch.buffer_arg(),
                    searches: markets.runtime.market.searches.requests.buffer_arg(),
                    dispatches: markets.runtime.market.searches.dispatches.buffer_arg(),
                    actors: markets.world.economy.config.actors,
                    preparation_resets: orders::preparation_resets(count),
                    round,
                    scan: self.round.parameters.scan,
                    shape: orders::DispatchShape::new(device, count),
                },
            );
    }

    fn launch(&self, markets: MarketsRef<'_>, stage: SearchStage, quotes: QuoteSource) {
        let status_reset = match (self.round.market, self.round.trace) {
            (Market::Input(_) | Market::Consumer(Good::Coal | Good::Wood), _)
            | (_, Trace::Discard) => StatusReset::Active,
            (_, Trace::Record) => StatusReset::Full,
        };
        SearchInputLaunch {
            tables: markets.world.economy.config.commercial_tables(),
            spatial: markets.world.economy.spatial.buffer_arg(),
            proposals: markets.runtime.market.work.proposals.buffer_arg(),
            searches: markets.runtime.market.searches.requests.buffer_arg(),
            successes: markets.runtime.market.searches.successes.buffer_arg(),
            scratch: markets.runtime.market.work.scratch.buffer_arg(),
            parameters: self.round.parameters.launch(),
            program: SearchProgram {
                stage,
                quotes,
                reserves: ConsumerReserves::Ledger,
            },
            status_reset,
        }
        .launch(&self.round.host(markets), self.tiling(markets, stage));
    }

    fn tiling(&self, markets: MarketsRef<'_>, stage: SearchStage) -> Tiling {
        let device = &markets.world.device;
        let workgroup = device.workgroup();
        let count = self.round.count;
        let queued = |slot| {
            Tiling::whole(ITEMS, count.next_multiple_of(workgroup as usize), workgroup)
                .indirect(&markets.runtime.market.searches.dispatches, slot)
        };
        match (stage, device.capabilities.backend) {
            (SearchStage::Propose, _) => Tiling::whole(ITEMS, count, workgroup),
            (SearchStage::IndexQuotes, _) => Tiling::whole(
                ITEMS,
                self.members(markets).div_ceil(QUOTE_BLOCK as usize) * workgroup as usize,
                workgroup,
            ),
            (SearchStage::MaskQuotes, _) => Tiling::whole(ITEMS, self.members(markets), workgroup),
            (SearchStage::Prepare(PreparationRound::Selected), Backend::Metal) => {
                Tiling::whole(ITEMS, count, MAX_WORKGROUP_SIZE).persistent(device)
            }
            (SearchStage::Prepare(PreparationRound::Selected), _) => {
                queued(orders::PREPARATION_DISPATCH)
            }
            (SearchStage::Prepare(PreparationRound::Continue), _) => {
                Tiling::whole(ITEMS, count, workgroup)
            }
            (SearchStage::Prepare(PreparationRound::First | PreparationRound::Capture), _) => {
                Tiling::whole(ITEMS, count, MAX_WORKGROUP_SIZE)
            }
            (SearchStage::Compact, _) => queued(orders::SEARCH_COMPACT_DISPATCH),
        }
    }
}
