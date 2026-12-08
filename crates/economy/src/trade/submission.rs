use super::feedback::MarketFeedback;
use super::settlement::SettlementOrders;
use super::{
    BidRequest, CheckoutQueue, FreightExecution, InputOrders, LargeTier, MarketRound, MarketScale,
};
use super::{Markets, MarketsRef};
use crate::{
    EconomyStage,
    configuration::CHECKOUT_BATCH_ROUNDS,
    flags,
    market::{
        MarketStart, feedback::StapleRequests, orders::FeedbackSource, search::OrderCollection,
        sorting::INPUT_TILE,
    },
    parameters::MarketClock,
    subsystem::Trace,
    transport::railway::RouteAvailability,
};
use anyhow::Result;
use bad_econ_compute::capabilities::Backend;
use bad_econ_compute::{gpu::control::ControlWords, storage::flags::CONSTRUCTED_EVENTS_WORD};
use bad_econ_domain::Market;

const DIRECT_INPUT_TILE: usize = 256;
const TILED_INPUT_FLOOR: usize = DIRECT_INPUT_TILE + 1;
const QUEUED_INPUT_FLOOR: usize = INPUT_TILE + 1;
const QUEUED_INPUT_CEILING: usize = 32_768;

#[derive(Clone, Copy, PartialEq, Eq)]
enum SubmissionScope {
    SingleInput,
    SellerRecovery { capacity: usize },
    PrepareOrders,
    FullMarket,
}

pub enum MarketBuyers {
    All,
    SellerRetries(usize),
}

pub(super) fn rounded_capacity(orders: usize, actors: usize) -> usize {
    orders.next_power_of_two().min(actors)
}

pub(super) fn input_capacity(orders: usize, actors: usize) -> usize {
    match orders {
        1..=DIRECT_INPUT_TILE => DIRECT_INPUT_TILE,
        TILED_INPUT_FLOOR..=INPUT_TILE => INPUT_TILE,
        _ => rounded_capacity(orders, actors),
    }
}

pub(super) struct MarketSubmission {
    pub(super) sort_source: u32,
    pub(super) activity: Option<InputActivity>,
}

impl MarketSubmission {
    pub(super) fn settled(sort_source: u32) -> Self {
        Self {
            sort_source,
            activity: None,
        }
    }
}

pub(super) struct InputActivity {
    pub(super) orders: InputOrders,
    pub(super) candidates: usize,
}

impl InputActivity {
    fn observe(markets: MarketsRef<'_>) -> Result<Self> {
        let words = ControlWords::read(
            &markets.world.device,
            &markets.world.economy.control,
            CONSTRUCTED_EVENTS_WORD..=flags::INPUT_RAIL_WORD,
        )?;
        Ok(Self {
            candidates: words.word(flags::PREPARATION_ACTORS_WORD)? as usize,
            orders: InputOrders {
                count: words.word(CONSTRUCTED_EVENTS_WORD)? as usize,
                routing: match words.word(flags::INPUT_RAIL_WORD)? {
                    0 => RouteAvailability::Dormant,
                    _ => RouteAvailability::Available,
                },
            },
        })
    }
}

#[derive(Clone, Copy)]
pub(super) struct OrderSubmission {
    pub(super) round: MarketRound,
}

impl OrderSubmission {
    fn scope(&self, markets: MarketsRef<'_>) -> SubmissionScope {
        match (
            self.round.market,
            self.round.trace,
            markets.runtime.modes.freight_execution,
            markets.world.device.capabilities.backend,
            self.round.scale,
        ) {
            (
                Market::Input(_),
                Trace::Discard,
                FreightExecution::Buffered,
                Backend::Metal,
                MarketScale::Large(_),
            ) => match (
                markets.context().matching_rounds(self.round.market),
                self.round.parameters.clock,
            ) {
                (1, MarketClock::Device) => SubmissionScope::SingleInput,
                _ => SubmissionScope::PrepareOrders,
            },
            _ => SubmissionScope::FullMarket,
        }
    }

    pub(super) fn submit(
        self,
        markets: &mut Markets<'_>,
        buyers: MarketBuyers,
    ) -> Result<MarketSubmission> {
        let routing = markets
            .world
            .economy
            .config
            .transport
            .rail
            .route_availability();
        let scope = match (self.scope(markets.shared()), buyers, routing) {
            (SubmissionScope::SingleInput, MarketBuyers::SellerRetries(count), _) => {
                SubmissionScope::SellerRecovery {
                    capacity: input_capacity(count, self.round.count),
                }
            }
            (SubmissionScope::SingleInput, MarketBuyers::All, RouteAvailability::Available) => {
                SubmissionScope::PrepareOrders
            }
            (scope, _, _) => scope,
        };
        match scope {
            SubmissionScope::SingleInput => {
                let round = self.round.routed();
                match round.scale {
                    MarketScale::Large(LargeTier::Batchable) => {
                        round
                            .preparation()
                            .prepare_orders(markets, OrderCollection::InputQueue)?;
                        round.settlement().settle_orders(
                            markets,
                            SettlementOrders::InputQueue(InputOrders {
                                count: self.round.count,
                                routing,
                            }),
                        )
                    }
                    _ => round.submission().prepare_and_settle(markets),
                }
                .map(MarketSubmission::settled)
            }
            SubmissionScope::SellerRecovery { capacity } => self
                .round
                .routed()
                .submission()
                .prepare_bounded_input(markets, capacity, routing)
                .map(MarketSubmission::settled),
            SubmissionScope::PrepareOrders => {
                self.round
                    .preparation()
                    .prepare_orders(markets, OrderCollection::InputTile)?;
                self.settle_observed_input(markets)
            }
            SubmissionScope::FullMarket => self
                .round
                .submission()
                .prepare_and_settle(markets)
                .map(MarketSubmission::settled),
        }
    }

    pub(super) fn submit_checkout_continuation(
        self,
        markets: &mut Markets<'_>,
        queue: CheckoutQueue,
    ) -> Result<()> {
        let mut round = self.round;
        for _ in 0..CHECKOUT_BATCH_ROUNDS {
            markets
                .context()
                .market_buffers()
                .start(MarketStart::ContinueCheckout, &round.parameters);
            round.parameters.sort_source = match queue {
                CheckoutQueue::Bitmap => self.prepare_and_settle(markets)?,
                CheckoutQueue::Tile => self.round.preparation().checkout_tile(markets.shared()),
            };
            let source = match (
                self.round.market_feedback(markets.shared()),
                markets.feedback().staple_requests(self.round.market),
            ) {
                (MarketFeedback::Recorded, _) => Some(FeedbackSource::UnfilledCheckout),
                (MarketFeedback::Skipped, StapleRequests::Observed) => {
                    Some(FeedbackSource::ObserveStaples)
                }
                (MarketFeedback::Skipped, StapleRequests::Unobserved) => None,
            };
            if let Some(source) = source {
                round.record_feedback_from(markets, source)?;
            }
        }
        Ok(())
    }

    pub(super) fn submit_input_continuation(
        self,
        markets: &mut Markets<'_>,
        capacity: usize,
    ) -> Result<u32> {
        markets.context().collect_producer_bids(
            self.round.market,
            BidRequest::Continue(self.round.parameters),
        )?;
        self.prepare_bounded_input(
            markets,
            capacity,
            markets
                .world
                .economy
                .config
                .transport
                .rail
                .route_availability(),
        )
    }

    fn prepare_bounded_input(
        self,
        markets: &mut Markets<'_>,
        capacity: usize,
        routing: RouteAvailability,
    ) -> Result<u32> {
        self.round
            .preparation()
            .prepare_orders(markets, bounded_collection(capacity))?;
        self.settle_bounded_input(markets, capacity, routing)
    }

    pub(super) fn settle_bounded_input(
        self,
        markets: &mut Markets<'_>,
        capacity: usize,
        routing: RouteAvailability,
    ) -> Result<u32> {
        let input = InputOrders {
            count: capacity,
            routing,
        };
        match (bounded_collection(capacity), capacity, routing) {
            (OrderCollection::InputTile, 1..=DIRECT_INPUT_TILE, RouteAvailability::Dormant) => {
                self.settle_sparse_input(markets, input)
            }
            (OrderCollection::InputQueue, _, _) => self
                .round
                .settlement()
                .settle_orders(markets, SettlementOrders::InputQueue(input)),
            _ => self
                .round
                .settlement()
                .settle_orders(markets, SettlementOrders::Continuation(input)),
        }
    }

    fn prepare_and_settle(self, markets: &mut Markets<'_>) -> Result<u32> {
        self.round.preparation().prepare_orders(
            markets,
            self.round.preparation().order_collection(markets.shared()),
        )?;
        self.round
            .settlement()
            .settle_orders(markets, SettlementOrders::FullMarket)
    }

    pub(super) fn settle_observed_input(
        self,
        markets: &mut Markets<'_>,
    ) -> Result<MarketSubmission> {
        let activity = InputActivity::observe(markets.shared())?;
        let orders = activity.orders;
        let sort_source = match orders.count {
            0 => 0,
            count => self.settle_sparse_input(
                markets,
                match self.round.parameters.clock {
                    MarketClock::Device => InputOrders {
                        count: input_capacity(count, self.round.count),
                        routing: orders.routing,
                    },
                    MarketClock::Scalars => orders,
                },
            )?,
        };
        Ok(MarketSubmission {
            sort_source,
            activity: Some(activity),
        })
    }

    fn settle_sparse_input(
        mut self,
        markets: &mut Markets<'_>,
        orders: InputOrders,
    ) -> Result<u32> {
        match (orders.count, orders.routing) {
            (1..=DIRECT_INPUT_TILE, RouteAvailability::Dormant) => {
                self.round.settlement().sort_input_tile(markets.shared());
                self.round.parameters.sort_source = 0;
                self.round.launch_stage(
                    markets.shared(),
                    EconomyStage::SettleInputTile,
                    markets.world.device.workgroup() as usize,
                );
                Ok(0)
            }
            _ => {
                if orders.count > INPUT_TILE {
                    self.round
                        .preparation()
                        .compact_sparse_input(markets.shared());
                }
                self.round
                    .settlement()
                    .settle_orders(markets, SettlementOrders::Observed(orders))
            }
        }
    }
}
pub(super) fn bounded_collection(capacity: usize) -> OrderCollection {
    match capacity {
        1..=INPUT_TILE => OrderCollection::InputTile,
        QUEUED_INPUT_FLOOR..=QUEUED_INPUT_CEILING => OrderCollection::InputQueue,
        _ => OrderCollection::Bitmap,
    }
}
