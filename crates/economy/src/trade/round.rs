use super::feedback::{FeedbackTiming, MarketFeedback};
use super::freight::FreightBooking;
use super::preparation::OrderPreparation;
use super::settlement::{OrderSettlement, RangeEvidence};
use super::submission::{InputActivity, OrderSubmission, rounded_capacity};
use super::{
    BreadIndex, CheckoutBatch, CheckoutPool, CheckoutQueue, FreightActivity, FreightExecution,
    MarketFreight, MarketScale, MarketTurn, MatchingRound, MatchingState, Provisioning,
};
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
    scratch::ScratchRegion,
    subsystem::Trace,
    transport::railway::freight::{ClaimStorage, ResourceSelection},
    world::World,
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
    pub(super) freight: MarketFreight,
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

    pub(super) fn new(world: &World, turn: MarketTurn) -> Result<Self> {
        let MarketTurn {
            market,
            trace,
            round,
            provisioning,
            ..
        } = turn;
        let count = world.metadata.actors.len();
        let scale = MarketScale::of(count);
        let mut parameters = world.markets().turn_parameters(turn)?;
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
            freight: world.markets().market_freight(market),
            checkout: match (
                scale,
                market,
                trace,
                provisioning,
                world.economy.config.store_network,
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

    pub(super) fn open(world: &World, turn: MarketTurn) -> Result<Self> {
        let mut round = Self::new(world, turn)?;
        round.initialize(world);
        round.parameters.clock = round.clock(world);
        Ok(round)
    }

    pub(super) fn reopen_input(world: &World, turn: MarketTurn) -> Result<Self> {
        let round = Self::new(
            world,
            MarketTurn {
                phase: Phase::ProvisionPurchase,
                trace: Trace::Discard,
                ..turn
            },
        )?;
        MarketStart::ContinueInput.launch(world.markets().market_buffers(), &round.parameters);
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

    pub(super) fn initialize(&self, world: &World) {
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
        start.launch(world.markets().market_buffers(), &self.parameters);
    }

    pub(super) fn launch_stage(&self, world: &World, stage: EconomyStage, invocations: usize) {
        self.dispatch_stage(world, stage, invocations);
        stage.followups(invocations).iter().for_each(|&followup| {
            self.dispatch_stage(
                world,
                followup,
                match followup.extent() {
                    StageExtent::Invocations => invocations,
                    StageExtent::Workgroup => world.device.workgroup() as usize,
                },
            )
        });
    }

    pub(super) fn launch_boundary(&self, world: &World, evidence: RangeEvidence) -> RangeEvidence {
        match evidence {
            RangeEvidence::Pending => orders::prepare_folded_dispatch(
                &world.device,
                &world.economy.control,
                &world.market.searches.dispatches,
                self.count,
                &world.market.work.scratch,
                self.parameters.count,
            ),
            RangeEvidence::Folded => self.launch_market_boundary(world),
        }
        RangeEvidence::Folded
    }

    pub(super) fn launch_market_boundary(&self, world: &World) {
        orders::prepare_dispatch(
            &world.device,
            &world.economy.control,
            &world.market.searches.dispatches,
            self.count,
        );
    }

    pub(super) fn dispatch_stage(&self, world: &World, stage: EconomyStage, invocations: usize) {
        use EconomyStage::*;
        let device = &world.device;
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
            .indirect(&world.market.searches.dispatches, offset),
            _ => Tiling::whole(ITEMS, invocations, device.workgroup()),
        };
        EconomySystem::launch_tiled(device, dispatch, |_| {
            world
                .markets()
                .market_buffers()
                .launch_input(stage, &self.parameters)
        });
    }

    pub(super) fn complete_matching(
        self,
        world: &mut World,
        activity: Option<InputActivity>,
    ) -> Result<MatchingState> {
        let matching = match (self.freight, self.trace, world.modes.freight_execution) {
            (MarketFreight::Railed, Trace::Record, _)
            | (MarketFreight::Railed, _, FreightExecution::Synchronous) => {
                self.booking().finish_freight(world)?
            }
            _ => MatchingState::Searching,
        };
        match (
            self.trace,
            self.market,
            self.round.next().index() < world.markets().matching_rounds(self.market),
        ) {
            (_, Market::Household, _) => self.checkout_matching(world),
            (Trace::Discard, Market::Input(_), true) => {
                self.input_matching(world, activity, matching)
            }
            _ => Ok(matching),
        }
    }

    pub(super) fn checkout_matching(&self, world: &World) -> Result<MatchingState> {
        let batch = match (self.checkout, self.parameters.clock) {
            (CheckoutPool::Pooled, MarketClock::Device) => CheckoutBatch::Pooled,
            _ => CheckoutBatch::Single,
        };
        let words = ControlWords::read(
            &world.device,
            &world.economy.control,
            batch.first_word()..=flags::BREAD_FILLED_WORD,
        )?;
        Ok(match (words.word(flags::BREAD_FILLED_WORD)?, batch) {
            (0, _) => MatchingState::Exhausted,
            (_, CheckoutBatch::Pooled) => {
                let orders = words.word(flags::SEARCHES_WORD)? as usize;
                MatchingState::BreadOrders {
                    queue: match (
                        world.economy.config.spatial_side,
                        world.device.capabilities.backend,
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
        world: &World,
        activity: Option<InputActivity>,
        matching: MatchingState,
    ) -> Result<MatchingState> {
        let count = match &activity {
            Some(activity) => activity.orders.count,
            None => ControlWords::single(
                &world.device,
                &world.economy.control,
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

    pub(super) fn finish_commercial(self, world: &World) {
        use crate::market::search::exchange;
        if exchange::applies(world.economy.config.commercial_networks, self.market) {
            let recovery = match (self.round.index(), self.provisioning) {
                (0, Provisioning::Standard) => exchange::SellerRecovery::for_market(
                    world.economy.config.commercial_networks,
                    self.market,
                    world.markets().matching_rounds(self.market),
                ),
                _ => exchange::SellerRecovery::Scheduled,
            };
            exchange::finish(world, &self.parameters, recovery);
        }
    }

    pub(super) fn clock(&self, world: &World) -> MarketClock {
        match (
            self.trace,
            self.scale,
            self.freight,
            world.modes.freight_activity,
            world.modes.freight_execution,
            ClaimStorage::new(&world.economy.config),
        ) {
            (
                Trace::Discard,
                MarketScale::Large(_),
                MarketFreight::Railed,
                FreightActivity::Active,
                FreightExecution::Buffered,
                ClaimStorage::Unallocated,
            )
            | (Trace::Record, ..)
            | (_, MarketScale::Small, ..) => MarketClock::Scalars,
            _ => world.modes.market_replay.clock(self.market),
        }
    }

    pub(super) fn market_feedback(&self, world: &World) -> MarketFeedback {
        match (self.market, self.provisioning) {
            (Market::Labor | Market::Payroll, _) | (_, Provisioning::Minimum) => {
                MarketFeedback::Skipped
            }
            (Market::Household, _) | (_, Provisioning::Choice) => MarketFeedback::Recorded,
            _ if self.round.next().index() >= world.markets().matching_rounds(self.market) => {
                MarketFeedback::Recorded
            }
            _ => MarketFeedback::Skipped,
        }
    }

    pub(super) fn record_feedback(self, world: &mut World, timing: FeedbackTiming) -> Result<()> {
        let source = match (
            timing,
            self.market_feedback(world),
            world.feedback().staple_requests(self.market),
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
        source.map_or(Ok(()), |source| self.record_feedback_from(world, source))
    }

    pub(super) fn record_feedback_from(
        mut self,
        world: &mut World,
        source: FeedbackSource,
    ) -> Result<()> {
        self.parameters.status_start = ScratchRegion::Statuses.start(self.count) as u32;
        world.journal().record_feedback(
            self.count,
            &self.parameters,
            FeedbackOrigin::Boundary(source),
        )
    }

    pub(super) fn booking(self) -> FreightBooking {
        FreightBooking { round: self }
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
