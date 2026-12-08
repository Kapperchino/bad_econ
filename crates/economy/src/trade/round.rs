use super::feedback::{FeedbackTiming, MarketFeedback};
use super::preparation::OrderPreparation;
use super::settlement::{OrderSettlement, RangeEvidence};
use super::submission::{InputActivity, OrderSubmission, rounded_capacity};
use super::{
    BreadIndex, CheckoutBatch, CheckoutPool, CheckoutQueue, MarketScale, MarketTurn, MatchingRound,
    MatchingState, Provisioning,
};
use super::{Markets, MarketsRef};
use crate::{
    EconomyStage, EconomySystem, StageExtent, flags,
    market::{
        MarketStart,
        demand::ConsumerReserves,
        feedback::StapleRequests,
        orders::{self, FeedbackOrigin, FeedbackSource},
        search,
    },
    parameters::{EconomyParameters, EmptyOrderMode, MarketClock},
    routing::Modes,
    runtime::EconomyRuntime,
    scratch::ScratchRegion,
    subsystem::Trace,
    transport::{
        BookingExecution, BookingPlan, BookingStorage, NetworkActivity, ResourceSelection,
        RouteAvailability, TradeBooking, TradeSession, TransportRuntime,
    },
};
use anyhow::Result;
use bad_econ_compute::{
    capabilities::Backend,
    gpu::control::ControlWords,
    storage::flags::CONSTRUCTED_EVENTS_WORD,
    system::{ITEMS, System, Tiling},
};
use bad_econ_domain::{Good, Market, Phase, StoreNetwork};

#[derive(Clone, Copy)]
pub struct MarketRound {
    pub(super) market: Market,
    pub(super) trace: Trace,
    pub(super) count: usize,
    pub(super) scale: MarketScale,
    pub(super) booking: BookingPlan,
    pub(super) checkout: CheckoutPool,
    pub(super) round: MatchingRound,
    pub(super) provisioning: Provisioning,
    pub(super) resources: ResourceSelection,
    pub(super) parameters: EconomyParameters,
}

impl MarketRound {
    pub(super) fn consumer_reserves(&self) -> ConsumerReserves {
        match (self.provisioning, self.trace, self.round.index()) {
            (Provisioning::Nonfuel { reserves }, Trace::Discard, 0) => reserves,
            (Provisioning::Nonfuel { .. }, Trace::Discard, _) => ConsumerReserves::Cached,
            _ => ConsumerReserves::Ledger,
        }
    }

    pub(super) fn new(markets: MarketsRef<'_>, turn: MarketTurn) -> Result<Self> {
        let MarketTurn {
            market,
            trace,
            round,
            provisioning,
            ..
        } = turn;
        let count = markets.world.metadata.actors.len();
        let scale = MarketScale::of(count);
        let mut parameters = markets.context().turn_parameters(turn)?;
        if market == Market::Household {
            parameters.sort_count = count as u32;
        }
        parameters.empty_orders = match (market, trace) {
            (Market::Consumer(good), Trace::Discard) if good != Good::Bread => {
                EmptyOrderMode::FeedbackOnly
            }
            _ => EmptyOrderMode::Settle,
        };
        Ok(Self {
            market,
            trace,
            count,
            scale,
            booking: markets.context().market_booking(market),
            checkout: match (
                scale,
                market,
                trace,
                provisioning,
                markets.world.economy.config.store_network,
            ) {
                (
                    MarketScale::Large(_),
                    Market::Household,
                    Trace::Discard,
                    Provisioning::Minimum | Provisioning::Choice,
                    StoreNetwork::Separate,
                ) => CheckoutPool::Pooled,
                _ => CheckoutPool::Separate,
            },
            round,
            provisioning,
            resources: ResourceSelection::MarketSuppliers,
            parameters,
        })
    }

    pub(super) fn open(markets: MarketsRef<'_>, turn: MarketTurn) -> Result<Self> {
        let mut round = Self::new(markets, turn)?;
        round.initialize(markets);
        round.parameters.clock = round.clock(markets);
        Ok(round)
    }

    pub(super) fn reopen_input(markets: MarketsRef<'_>, turn: MarketTurn) -> Result<Self> {
        let round = Self::new(
            markets,
            MarketTurn {
                phase: Phase::ProvisionPurchase,
                trace: Trace::Discard,
                ..turn
            },
        )?;
        markets
            .context()
            .market_buffers()
            .start(MarketStart::ContinueInput, &round.parameters);
        Ok(Self {
            parameters: EconomyParameters {
                clock: MarketClock::Device,
                ..round.parameters
            },
            ..round
        }
        .routed())
    }

    pub(super) fn routed(self) -> Self {
        Self {
            resources: ResourceSelection::RoutedInputs,
            ..self
        }
    }

    pub(super) fn initialize(&self, markets: MarketsRef<'_>) {
        let start = match (self.market, self.round.index(), self.trace, self.checkout) {
            (Market::Household, 0, _, CheckoutPool::Pooled)
            | (Market::Input(_) | Market::Consumer(_), 0, Trace::Discard, _) => {
                MarketStart::PrepareCandidates
            }
            (Market::Input(_) | Market::Consumer(_), 0, Trace::Record, _) => {
                MarketStart::ResetCandidatesAndOrders
            }
            (Market::Input(_) | Market::Consumer(_), _, Trace::Record, _) => {
                MarketStart::ResetOrders
            }
            _ => MarketStart::Standard,
        };
        markets
            .context()
            .market_buffers()
            .start(start, &self.parameters);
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

    pub(super) fn launch_boundary(
        &self,
        markets: MarketsRef<'_>,
        evidence: RangeEvidence,
    ) -> RangeEvidence {
        match evidence {
            RangeEvidence::Pending => orders::prepare_folded_dispatch(
                &markets.world.device,
                &markets.world.economy.control,
                &markets.runtime.market.searches.dispatches,
                self.count,
                &markets.runtime.market.work.scratch,
                self.parameters.count,
            ),
            RangeEvidence::Folded => self.launch_market_boundary(markets),
        }
        RangeEvidence::Folded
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
        let device = &markets.world.device;
        let groups = invocations.div_ceil(device.workgroup() as usize);
        let offset = match stage {
            GroupExecute => orders::RANGE_DISPATCH,
            _ => orders::SORT_DISPATCH,
        };
        let dispatch = match stage {
            GroupExecute | GroupPrepare | GroupFinalize | FinalizeFixedWages | GroupRemainder
            | GroupRanges | GroupRangesFill | GroupRangesJoin => Tiling::whole(
                ITEMS,
                groups * device.workgroup() as usize,
                device.workgroup(),
            )
            .indirect(&markets.runtime.market.searches.dispatches, offset),
            _ => Tiling::whole(ITEMS, invocations, device.workgroup()),
        };
        EconomySystem::launch_tiled(device, dispatch, |_| {
            markets
                .context()
                .market_buffers()
                .launch_input(stage, &self.parameters)
        });
    }

    pub(super) fn complete_matching(
        self,
        markets: &mut Markets<'_>,
        activity: Option<InputActivity>,
    ) -> Result<MatchingState> {
        let matching = match (
            self.booking,
            self.trace,
            markets.runtime.modes.booking_execution,
        ) {
            (BookingPlan::Booked, Trace::Record, _)
            | (BookingPlan::Booked, _, BookingExecution::Synchronous) => MatchingState::from(
                Modes::finish(markets.world, &self.trade(markets.runtime, None))?,
            ),
            _ => MatchingState::Searching,
        };
        match (
            self.trace,
            self.market,
            self.round.next().index() < markets.context().matching_rounds(self.market),
        ) {
            (_, Market::Household, _) => self.checkout_matching(markets.shared()),
            (Trace::Discard, Market::Input(_), true) => {
                self.input_matching(markets.shared(), activity, matching)
            }
            _ => Ok(matching),
        }
    }

    pub(super) fn checkout_matching(&self, markets: MarketsRef<'_>) -> Result<MatchingState> {
        let batch = match (self.checkout, self.parameters.clock) {
            (CheckoutPool::Pooled, MarketClock::Device) => CheckoutBatch::Pooled,
            _ => CheckoutBatch::Single,
        };
        let words = ControlWords::read(
            &markets.world.device,
            &markets.world.economy.control,
            batch.first_word()..=flags::BREAD_FILLED_WORD,
        )?;
        Ok(match (words.word(flags::BREAD_FILLED_WORD)?, batch) {
            (0, _) => MatchingState::Exhausted,
            (_, CheckoutBatch::Pooled) => {
                let orders = words.word(flags::SEARCHES_WORD)? as usize;
                MatchingState::BreadOrders {
                    queue: match (
                        markets.world.economy.config.spatial_side,
                        markets.world.device.capabilities.backend,
                        BreadIndex::read(&words)?,
                        orders,
                    ) {
                        (
                            1,
                            Backend::Metal,
                            BreadIndex::Complete,
                            1..=search::MAX_CHECKOUT_ORDERS,
                        ) => CheckoutQueue::Tile,
                        _ => CheckoutQueue::Bitmap,
                    },
                    capacity: rounded_capacity(orders, self.count),
                }
            }
            _ => MatchingState::Searching,
        })
    }

    pub(super) fn input_matching(
        &self,
        markets: MarketsRef<'_>,
        activity: Option<InputActivity>,
        matching: MatchingState,
    ) -> Result<MatchingState> {
        let count = match &activity {
            Some(activity) => activity.orders.count,
            None => ControlWords::single(
                &markets.world.device,
                &markets.world.economy.control,
                CONSTRUCTED_EVENTS_WORD,
            )? as usize,
        };
        Ok(match (count, activity) {
            (0, _) => MatchingState::Exhausted,
            (_, Some(activity)) if self.parameters.clock == MarketClock::Device => {
                MatchingState::DeviceInput {
                    capacity: rounded_capacity(activity.candidates, self.count),
                }
            }
            _ => matching,
        })
    }

    pub(super) fn finish_commercial(self, markets: MarketsRef<'_>) {
        use crate::market::search::exchange;
        if exchange::applies(
            markets.world.economy.config.commercial_networks,
            self.market,
        ) {
            let recovery = match (self.round.index(), self.provisioning) {
                (0, Provisioning::Standard) => exchange::SellerRecovery::for_market(
                    markets.world.economy.config.commercial_networks,
                    self.market,
                    markets.context().matching_rounds(self.market),
                ),
                _ => exchange::SellerRecovery::Scheduled,
            };
            exchange::finish(
                markets.world,
                &markets.runtime.market,
                &self.parameters,
                recovery,
            );
        }
    }

    pub(super) fn clock(&self, markets: MarketsRef<'_>) -> MarketClock {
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
                MarketScale::Large(_),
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

    pub(super) fn market_feedback(&self, markets: MarketsRef<'_>) -> MarketFeedback {
        match (self.market, self.provisioning) {
            (Market::Labor | Market::Payroll, _) | (_, Provisioning::Minimum) => {
                MarketFeedback::Skipped
            }
            (Market::Household, _) | (_, Provisioning::Choice) => MarketFeedback::Recorded,
            _ if self.round.next().index() >= markets.context().matching_rounds(self.market) => {
                MarketFeedback::Recorded
            }
            _ => MarketFeedback::Skipped,
        }
    }

    pub(super) fn record_feedback(
        self,
        markets: &mut Markets<'_>,
        timing: FeedbackTiming,
    ) -> Result<()> {
        let source = match (
            timing,
            self.market_feedback(markets.shared()),
            markets.feedback().staple_requests(self.market),
        ) {
            (FeedbackTiming::Terminal, MarketFeedback::Recorded, _) => {
                Some(match self.parameters.empty_orders {
                    EmptyOrderMode::Settle => FeedbackSource::Constructed,
                    EmptyOrderMode::FeedbackOnly => FeedbackSource::Searches,
                })
            }
            (_, _, StapleRequests::Observed) => Some(FeedbackSource::ObserveStaples),
            _ => None,
        };
        source.map_or(Ok(()), |source| self.record_feedback_from(markets, source))
    }

    pub(super) fn record_feedback_from(
        mut self,
        markets: &mut Markets<'_>,
        source: FeedbackSource,
    ) -> Result<()> {
        self.parameters.status_start = ScratchRegion::Statuses.start(self.count) as u32;
        markets.journal().record_feedback(
            self.count,
            &self.parameters,
            FeedbackOrigin::Boundary(source),
        )
    }

    pub(super) fn trade<'a>(
        &self,
        runtime: &'a EconomyRuntime,
        routes: Option<RouteAvailability>,
    ) -> TradeBooking<'a> {
        TradeBooking {
            proposals: &runtime.market.work.proposals,
            scratch: &runtime.market.work.scratch,
            parameters: self.parameters,
            session: TradeSession {
                execution: runtime.modes.booking_execution,
                trace: self.trace,
            },
            resources: self.resources,
            routes,
        }
    }

    pub(super) fn settlement(self) -> OrderSettlement {
        OrderSettlement { round: self }
    }

    pub(super) fn submission(self) -> OrderSubmission {
        OrderSubmission { round: self }
    }

    pub(super) fn preparation(self) -> OrderPreparation {
        OrderPreparation { round: self }
    }
}
