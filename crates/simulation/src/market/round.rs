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
    Simulation, Trace,
    economy::{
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
        transport::railway::freight::{ClaimStorage, ResourceSelection},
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
pub(super) struct MarketRound {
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

    pub(super) fn new(simulation: &Simulation, turn: MarketTurn) -> Result<Self> {
        let MarketTurn {
            market,
            trace,
            round,
            provisioning,
            ..
        } = turn;
        let count = simulation.metadata.actors.len();
        let scale = MarketScale::of(count);
        let mut parameters = simulation.markets().turn_parameters(turn)?;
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
            freight: simulation.markets().market_freight(market),
            checkout: match (
                scale,
                market,
                trace,
                provisioning,
                simulation.economy.config.store_network,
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

    pub(super) fn open(simulation: &Simulation, turn: MarketTurn) -> Result<Self> {
        let mut round = Self::new(simulation, turn)?;
        round.initialize(simulation);
        round.parameters.clock = round.clock(simulation);
        Ok(round)
    }

    pub(super) fn reopen_input(simulation: &Simulation, turn: MarketTurn) -> Result<Self> {
        let round = Self::new(
            simulation,
            MarketTurn {
                phase: Phase::ProvisionPurchase,
                trace: Trace::Discard,
                ..turn
            },
        )?;
        MarketStart::ContinueInput.launch(simulation.markets().market_buffers(), &round.parameters);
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

    pub(super) fn initialize(&self, simulation: &Simulation) {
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
        start.launch(simulation.markets().market_buffers(), &self.parameters);
    }

    pub(super) fn launch_stage(
        &self,
        simulation: &Simulation,
        stage: EconomyStage,
        invocations: usize,
    ) {
        self.dispatch_stage(simulation, stage, invocations);
        stage.followups(invocations).iter().for_each(|&followup| {
            self.dispatch_stage(
                simulation,
                followup,
                match followup.extent() {
                    StageExtent::Invocations => invocations,
                    StageExtent::Workgroup => simulation.device.workgroup() as usize,
                },
            )
        });
    }

    pub(super) fn launch_boundary(
        &self,
        simulation: &Simulation,
        evidence: RangeEvidence,
    ) -> RangeEvidence {
        match evidence {
            RangeEvidence::Pending => orders::prepare_folded_dispatch(
                &simulation.device,
                &simulation.economy.control,
                &simulation.market.searches.dispatches,
                self.count,
                &simulation.market.work.scratch,
                self.parameters.count,
            ),
            RangeEvidence::Folded => self.launch_market_boundary(simulation),
        }
        RangeEvidence::Folded
    }

    pub(super) fn launch_market_boundary(&self, simulation: &Simulation) {
        orders::prepare_dispatch(
            &simulation.device,
            &simulation.economy.control,
            &simulation.market.searches.dispatches,
            self.count,
        );
    }

    pub(super) fn dispatch_stage(
        &self,
        simulation: &Simulation,
        stage: EconomyStage,
        invocations: usize,
    ) {
        use EconomyStage::*;
        let device = &simulation.device;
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
            .indirect(&simulation.market.searches.dispatches, offset),
            _ => Tiling::whole(ITEMS, invocations, device.workgroup()),
        };
        EconomySystem::launch_tiled(device, dispatch, |_| {
            simulation
                .markets()
                .market_buffers()
                .launch_input(stage, &self.parameters)
        });
    }

    pub(super) fn complete_matching(
        self,
        simulation: &mut Simulation,
        activity: Option<InputActivity>,
    ) -> Result<MatchingState> {
        let matching = match (self.freight, self.trace, simulation.modes.freight_execution) {
            (MarketFreight::Railed, Trace::Record, _)
            | (MarketFreight::Railed, _, FreightExecution::Synchronous) => {
                self.booking().finish_freight(simulation)?
            }
            _ => MatchingState::Searching,
        };
        match (
            self.trace,
            self.market,
            self.round.next().index() < simulation.markets().matching_rounds(self.market),
        ) {
            (_, Market::Household, _) => self.checkout_matching(simulation),
            (Trace::Discard, Market::Input(_), true) => {
                self.input_matching(simulation, activity, matching)
            }
            _ => Ok(matching),
        }
    }

    pub(super) fn checkout_matching(&self, simulation: &Simulation) -> Result<MatchingState> {
        let batch = match (self.checkout, self.parameters.clock) {
            (CheckoutPool::Pooled, MarketClock::Device) => CheckoutBatch::Pooled,
            _ => CheckoutBatch::Single,
        };
        let words = ControlWords::read(
            &simulation.device,
            &simulation.economy.control,
            batch.first_word()..=flags::BREAD_FILLED_WORD,
        )?;
        Ok(match (words.word(flags::BREAD_FILLED_WORD)?, batch) {
            (0, _) => MatchingState::Exhausted,
            (_, CheckoutBatch::Pooled) => {
                let orders = words.word(flags::SEARCHES_WORD)? as usize;
                MatchingState::BreadOrders {
                    queue: match (
                        simulation.economy.config.spatial_side,
                        simulation.device.capabilities.backend,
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
        simulation: &Simulation,
        activity: Option<InputActivity>,
        matching: MatchingState,
    ) -> Result<MatchingState> {
        let count = match &activity {
            Some(activity) => activity.orders.count,
            None => ControlWords::single(
                &simulation.device,
                &simulation.economy.control,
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

    pub(super) fn finish_commercial(self, simulation: &Simulation) {
        use crate::economy::market::search::exchange;
        if exchange::applies(simulation.economy.config.commercial_networks, self.market) {
            let recovery = match (self.round.index(), self.provisioning) {
                (0, Provisioning::Standard) => exchange::SellerRecovery::for_market(
                    simulation.economy.config.commercial_networks,
                    self.market,
                    simulation.markets().matching_rounds(self.market),
                ),
                _ => exchange::SellerRecovery::Scheduled,
            };
            exchange::finish(simulation, &self.parameters, recovery);
        }
    }

    pub(super) fn clock(&self, simulation: &Simulation) -> MarketClock {
        match (
            self.trace,
            self.scale,
            self.freight,
            simulation.modes.freight_activity,
            simulation.modes.freight_execution,
            ClaimStorage::new(&simulation.economy.config),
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
            _ => simulation.modes.market_replay.clock(self.market),
        }
    }

    pub(super) fn market_feedback(&self, simulation: &Simulation) -> MarketFeedback {
        match (self.market, self.provisioning) {
            (Market::Labor | Market::Payroll, _) | (_, Provisioning::Minimum) => {
                MarketFeedback::Skipped
            }
            (Market::Household, _) | (_, Provisioning::Choice) => MarketFeedback::Recorded,
            _ if self.round.next().index() >= simulation.markets().matching_rounds(self.market) => {
                MarketFeedback::Recorded
            }
            _ => MarketFeedback::Skipped,
        }
    }

    pub(super) fn record_feedback(
        self,
        simulation: &mut Simulation,
        timing: FeedbackTiming,
    ) -> Result<()> {
        let source = match (
            timing,
            self.market_feedback(simulation),
            simulation.feedback().staple_requests(self.market),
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
        source.map_or(Ok(()), |source| {
            self.record_feedback_from(simulation, source)
        })
    }

    pub(super) fn record_feedback_from(
        mut self,
        simulation: &mut Simulation,
        source: FeedbackSource,
    ) -> Result<()> {
        self.parameters.status_start = ScratchRegion::Statuses.start(self.count) as u32;
        simulation.journal().record_feedback(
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
