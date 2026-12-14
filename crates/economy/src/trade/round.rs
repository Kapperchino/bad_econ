use super::preparation::OrderPreparation;
use super::settlement::OrderSettlement;
use super::{MarketScale, MarketTurn, MatchingRound, Provisioning};
use super::{Markets, MarketsRef};
use crate::{
    EconomyStage, StageExtent,
    market::{MarketStart, demand::ConsumerReserves, exchange, feedback::FeedbackSource, orders},
    parameters::{EconomyParameters, MarketClock},
    routing::Modes,
    runtime::EconomyRuntime,
    scratch::ScratchRegion,
    subsystem::Trace,
    transport::{
        BookingExecution, BookingPlan, BookingStorage, NetworkActivity, TradeBooking, TradeSession,
        TransportRuntime,
    },
};
use anyhow::Result;
use bad_econ_compute::system::{ITEMS, Tiling};
use bad_econ_domain::Market;
use bad_econ_world::host::EconomyHost;

#[derive(Clone, Copy)]
pub struct MarketRound {
    pub(super) market: Market,
    pub(super) trace: Trace,
    pub(super) count: usize,
    pub(super) scale: MarketScale,
    pub(super) booking: BookingPlan,
    pub(super) round: MatchingRound,
    pub(super) provisioning: Provisioning,
    pub(super) parameters: EconomyParameters,
}

impl MarketRound {
    pub(super) fn open(markets: MarketsRef<'_>, turn: MarketTurn) -> Result<Self> {
        let round = Self::new(markets, turn)?;
        round.initialize(markets);
        Ok(Self {
            parameters: EconomyParameters {
                clock: round.clock(markets),
                ..round.parameters
            },
            ..round
        })
    }

    fn new(markets: MarketsRef<'_>, turn: MarketTurn) -> Result<Self> {
        let MarketTurn {
            market,
            trace,
            round,
            provisioning,
            ..
        } = turn;
        let count = markets.world.metadata.actors.len();
        let parameters = markets.context().turn_parameters(turn)?;
        Ok(Self {
            market,
            trace,
            count,
            scale: MarketScale::of(count),
            booking: markets.context().market_booking(market),
            round,
            provisioning,
            parameters: EconomyParameters {
                sort_count: match market {
                    Market::Household => count as u32,
                    _ => parameters.sort_count,
                },
                ..parameters
            },
        })
    }

    fn initialize(&self, markets: MarketsRef<'_>) {
        let start = match (self.market, self.round, self.trace) {
            (Market::Input(_) | Market::Consumer(_), MatchingRound::FIRST, Trace::Discard) => {
                MarketStart::PrepareCandidates
            }
            (Market::Input(_) | Market::Consumer(_), MatchingRound::FIRST, Trace::Record) => {
                MarketStart::ResetCandidatesAndOrders
            }
            (Market::Input(_) | Market::Consumer(_), _, Trace::Record) => MarketStart::ResetOrders,
            _ => MarketStart::Standard,
        };
        markets
            .context()
            .market_buffers()
            .start(start, &self.parameters);
    }

    fn clock(&self, markets: MarketsRef<'_>) -> MarketClock {
        match (
            self.trace,
            self.scale,
            self.booking,
            markets.runtime.modes.network_activity,
            markets.runtime.modes.booking_execution,
            Modes::storage(&markets.world.economy.config),
        ) {
            (
                Trace::Discard,
                MarketScale::Large,
                BookingPlan::Booked,
                NetworkActivity::Active,
                BookingExecution::Buffered,
                BookingStorage::Unallocated,
            )
            | (Trace::Record, ..)
            | (_, MarketScale::Small, ..) => MarketClock::Scalars,
            _ => markets.runtime.modes.market_replay.clock(self.market),
        }
    }

    pub(super) fn consumer_reserves(&self) -> ConsumerReserves {
        match (self.provisioning, self.trace, self.round) {
            (Provisioning::Nonfuel { reserves }, Trace::Discard, MatchingRound::FIRST) => reserves,
            (Provisioning::Nonfuel { .. }, Trace::Discard, _) => ConsumerReserves::Cached,
            _ => ConsumerReserves::Ledger,
        }
    }

    pub(super) fn launch_stage(
        &self,
        markets: MarketsRef<'_>,
        stage: EconomyStage,
        invocations: usize,
    ) {
        self.dispatch_stage(markets, stage, invocations);
        stage.followups(invocations).iter().for_each(|&followup| {
            self.dispatch_stage(
                markets,
                followup,
                match followup.extent() {
                    StageExtent::Invocations => invocations,
                    StageExtent::Workgroup => markets.world.device.workgroup() as usize,
                },
            )
        });
    }

    pub(super) fn launch_folded_boundary(&self, markets: MarketsRef<'_>) {
        orders::prepare_folded_dispatch(
            &markets.context().market_buffers().hosted(&self.parameters),
            &markets.runtime.market.searches.dispatches,
            self.count,
            &markets.runtime.market.work.scratch,
            self.parameters.count,
        );
    }

    pub(super) fn launch_market_boundary(&self, markets: MarketsRef<'_>) {
        orders::prepare_dispatch(
            &markets.world.device,
            &markets.world.economy.control,
            &markets.runtime.market.searches.dispatches,
            self.count,
        );
    }

    pub(super) fn dispatch_stage(
        &self,
        markets: MarketsRef<'_>,
        stage: EconomyStage,
        invocations: usize,
    ) {
        use EconomyStage::*;
        let workgroup = markets.world.device.workgroup();
        let offset = match stage {
            GroupExecute => orders::RANGE_DISPATCH,
            _ => orders::SORT_DISPATCH,
        };
        let dispatch = match stage {
            GroupExecute | GroupPrepare | GroupFinalize | GroupRemainder | GroupRanges
            | GroupRangesFill | GroupRangesJoin => Tiling::whole(
                ITEMS,
                invocations.next_multiple_of(workgroup as usize),
                workgroup,
            )
            .indirect(&markets.runtime.market.searches.dispatches, offset),
            _ => Tiling::whole(ITEMS, invocations, workgroup),
        };
        markets
            .context()
            .market_buffers()
            .launch(stage, dispatch, &self.parameters);
    }

    pub(super) fn finish_booking(&self, markets: &mut Markets<'_>) -> Result<()> {
        match (
            self.booking,
            self.trace,
            markets.runtime.modes.booking_execution,
        ) {
            (BookingPlan::Booked, Trace::Record, _)
            | (BookingPlan::Booked, _, BookingExecution::Synchronous) => {
                Modes::finish(markets.world, &self.trade(markets.runtime))
            }
            _ => Ok(()),
        }
    }

    pub(super) fn finish_commercial(&self, markets: MarketsRef<'_>) {
        if exchange::applies(
            markets.world.economy.config.commercial_networks,
            self.market,
        ) {
            exchange::finish(
                &self.host(markets),
                &markets.runtime.market,
                &self.parameters,
            );
        }
    }

    pub(super) fn record_feedback(
        &self,
        markets: &mut Markets<'_>,
        source: FeedbackSource,
    ) -> Result<()> {
        markets.journal().record_feedback(
            self.count,
            &EconomyParameters {
                status_start: ScratchRegion::Statuses.start(self.count) as u32,
                ..self.parameters
            },
            source,
        )
    }

    pub(super) fn host<'m>(&self, markets: MarketsRef<'m>) -> EconomyHost<'m> {
        markets
            .world
            .gpu()
            .hosted(&markets.world.economy.control, self.parameters.day)
    }

    pub(super) fn trade<'a>(&self, runtime: &'a EconomyRuntime) -> TradeBooking<'a> {
        TradeBooking {
            proposals: &runtime.market.work.proposals,
            scratch: &runtime.market.work.scratch,
            parameters: self.parameters,
            session: TradeSession {
                execution: runtime.modes.booking_execution,
                trace: self.trace,
            },
        }
    }

    pub(super) fn settlement(self) -> OrderSettlement {
        OrderSettlement { round: self }
    }

    pub(super) fn preparation(self) -> OrderPreparation {
        OrderPreparation { round: self }
    }
}
