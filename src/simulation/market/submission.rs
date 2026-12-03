use super::scope::SubmissionScope;
use super::settlement::SettlementOrders;
use super::{FreightExecution, InputOrders, MarketRound, StageTiming};
use crate::runtime::ProfileChannel;
use crate::simulation::capabilities::Backend;
use crate::{
    domain::Market,
    simulation::{
        Simulation, Trace,
        economy::{
            EconomyStage,
            market::{
                search::{INPUT_RAIL_WORD, OrderCollection},
                sorting::INPUT_TILE,
            },
            parameters::MarketClock,
            transport::railway::RouteAvailability,
        },
        runtime::profiling::MarketProfile,
        storage::{flags, layout::WORD_BYTES},
    },
};
use anyhow::Result;

const DIRECT_INPUT_TILE: usize = 256;

pub(super) enum MarketBuyers {
    All,
    SellerRetries(usize),
}

pub(super) fn input_capacity(orders: usize, actors: usize) -> usize {
    match orders {
        1..=DIRECT_INPUT_TILE => DIRECT_INPUT_TILE,
        1..=INPUT_TILE => INPUT_TILE,
        _ => orders.next_power_of_two().min(actors),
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

impl MarketRound<'_> {
    pub(super) fn clock(
        &self,
        simulation: &Simulation,
        replay: super::MarketReplay,
    ) -> MarketClock {
        match (
            self.trace,
            self.count,
            self.profile,
            self.timing,
            simulation.device.capabilities.backend,
        ) {
            (
                Trace::Discard,
                4096..,
                MarketProfile::Disabled | MarketProfile::Frozen | MarketProfile::Commercial(_),
                StageTiming::Disabled,
                Backend::Wgpu | Backend::Metal,
            ) if !self.has_unallocated_freight(simulation) && !ProfileChannel::Supply.enabled() => {
                replay.clock(self.market)
            }
            _ => MarketClock::Scalars,
        }
    }

    fn scope(&self, simulation: &Simulation) -> SubmissionScope {
        match (
            self.market,
            self.trace,
            simulation.freight_execution,
            simulation.device.capabilities.backend,
            self.count,
        ) {
            (
                Market::Input(_),
                Trace::Discard,
                FreightExecution::Buffered,
                Backend::Metal,
                4096..,
            ) => match (
                simulation.matching_rounds(self.market),
                self.parameters.clock,
            ) {
                (1, MarketClock::Device) => SubmissionScope::SingleInput,
                _ => SubmissionScope::PrepareOrders,
            },
            _ => SubmissionScope::FullMarket,
        }
    }

    pub(super) fn submit(
        self,
        simulation: &mut Simulation,
        buyers: MarketBuyers,
    ) -> Result<MarketSubmission> {
        let routing = simulation.config.railway.route_availability();
        let scope = match (self.scope(simulation), buyers, routing) {
            (SubmissionScope::SingleInput, MarketBuyers::SellerRetries(count), _) => {
                SubmissionScope::SellerRecovery {
                    capacity: input_capacity(count, self.count),
                }
            }
            (SubmissionScope::SingleInput, MarketBuyers::All, RouteAvailability::Available) => {
                SubmissionScope::PrepareOrders
            }
            (scope, _, _) => scope,
        };
        match scope {
            SubmissionScope::SingleInput => {
                let round = Self {
                    resources: crate::simulation::settlement::ResourceSelection::RoutedInputs,
                    ..self
                };
                match round.count {
                    4096..=262_144 => {
                        round.prepare_orders(simulation, OrderCollection::InputQueue)?;
                        round.settle_orders(
                            simulation,
                            SettlementOrders::InputQueue(InputOrders {
                                count: self.count,
                                routing,
                            }),
                        )
                    }
                    _ => round.prepare_and_settle(simulation),
                }
                .map(MarketSubmission::settled)
            }
            SubmissionScope::SellerRecovery { capacity } => Self {
                resources: crate::simulation::settlement::ResourceSelection::RoutedInputs,
                ..self
            }
            .prepare_bounded_input(simulation, capacity, routing)
            .map(MarketSubmission::settled),
            SubmissionScope::PrepareOrders => self.submit_sparse_input(simulation),
            SubmissionScope::FullMarket => self
                .prepare_and_settle(simulation)
                .map(MarketSubmission::settled),
        }
    }

    pub(super) fn submit_checkout_continuation(
        self,
        simulation: &mut Simulation,
        queue: super::CheckoutQueue,
    ) -> Result<()> {
        let mut round = self;
        for _ in 0..crate::simulation::economy::configuration::CHECKOUT_BATCH_ROUNDS {
            crate::simulation::economy::market::MarketStart::ContinueCheckout
                .launch(simulation.market_buffers(), &round.parameters);
            round.parameters.sort_source = match queue {
                super::CheckoutQueue::Bitmap => self.prepare_and_settle(simulation)?,
                super::CheckoutQueue::Tile => self.checkout_tile(simulation),
            };
            use crate::simulation::economy::market::orders::FeedbackSource;
            let source = match (
                simulation.records_market_feedback(self.market),
                simulation.observes_staple_requests(self.market),
            ) {
                (true, _) => Some(FeedbackSource::UnfilledCheckout),
                (false, true) => Some(FeedbackSource::ObserveStaples),
                (false, false) => None,
            };
            if let Some(source) = source {
                round.record_feedback_from(simulation, source);
            }
        }
        Ok(())
    }

    pub(super) fn submit_input_continuation(
        self,
        simulation: &mut Simulation,
        capacity: usize,
    ) -> Result<u32> {
        if let Some(sellers) = super::SellerDirectory::for_market(
            simulation.config.commercial_networks,
            self.market,
            simulation.config.home_mode,
        ) {
            let window = self.profile.start(&simulation.device);
            simulation.config.producer_orders.collect(
                simulation.gpu(),
                &simulation.spatial,
                &simulation.control,
                &self.parameters,
                super::BidRound::Continue,
                sellers,
            );
            self.profile
                .end(&simulation.device, window, "COMMERCIAL", "ProducerOrders");
        }
        self.prepare_bounded_input(
            simulation,
            capacity,
            simulation.config.railway.route_availability(),
        )
    }

    fn prepare_bounded_input(
        self,
        simulation: &mut Simulation,
        capacity: usize,
        routing: RouteAvailability,
    ) -> Result<u32> {
        self.prepare_orders(simulation, bounded_collection(capacity))?;
        self.settle_bounded_input(simulation, capacity, routing)
    }

    pub(super) fn settle_bounded_input(
        self,
        simulation: &mut Simulation,
        capacity: usize,
        routing: RouteAvailability,
    ) -> Result<u32> {
        let input = InputOrders {
            count: capacity,
            routing,
        };
        match (bounded_collection(capacity), capacity, routing) {
            (OrderCollection::InputTile, 1..=DIRECT_INPUT_TILE, RouteAvailability::Dormant) => {
                self.settle_sparse_input(simulation, input)
            }
            (OrderCollection::InputQueue, _, _) => {
                self.settle_orders(simulation, SettlementOrders::InputQueue(input))
            }
            _ => self.settle_orders(simulation, SettlementOrders::Continuation(input)),
        }
    }

    fn prepare_and_settle(self, simulation: &mut Simulation) -> Result<u32> {
        self.prepare_orders(simulation, self.order_collection(simulation))?;
        self.settle_orders(simulation, SettlementOrders::FullMarket)
    }

    fn submit_sparse_input(self, simulation: &mut Simulation) -> Result<MarketSubmission> {
        self.prepare_orders(simulation, OrderCollection::InputTile)?;
        self.settle_observed_input(simulation)
    }

    pub(super) fn settle_observed_input(
        self,
        simulation: &mut Simulation,
    ) -> Result<MarketSubmission> {
        let activity = simulation.observe_input_orders()?;
        let orders = activity.orders;
        let sort_source = match (orders.count, self.parameters.clock) {
            (0, _) => 0,
            (count, MarketClock::Device) => self.settle_sparse_input(
                simulation,
                InputOrders {
                    count: input_capacity(count, self.count),
                    routing: orders.routing,
                },
            )?,
            (_, MarketClock::Scalars) => self.settle_sparse_input(simulation, orders)?,
        };
        Ok(MarketSubmission {
            sort_source,
            activity: Some(activity),
        })
    }

    fn settle_sparse_input(
        mut self,
        simulation: &mut Simulation,
        orders: InputOrders,
    ) -> Result<u32> {
        match (orders.count, orders.routing) {
            (1..=DIRECT_INPUT_TILE, RouteAvailability::Dormant) => {
                let window = self.profile.start(&simulation.device);
                self.sort_input_tile(simulation);
                self.profile
                    .end(&simulation.device, window, "SORT", "InputTile");
                self.parameters.sort_source = 0;
                self.launch_stage(
                    simulation,
                    EconomyStage::SettleInputTile,
                    simulation.device.workgroup as usize,
                );
                Ok(0)
            }
            _ => {
                if orders.count > INPUT_TILE {
                    self.compact_sparse_input(simulation);
                }
                self.settle_orders(simulation, SettlementOrders::Observed(orders))
            }
        }
    }
}

impl Simulation {
    fn observe_input_orders(&mut self) -> Result<InputActivity> {
        let start = flags::CONSTRUCTED_EVENTS_WORD;
        let rail = INPUT_RAIL_WORD - start;
        let words = self.device.read_range(&self.control, start, rail + 1)?;
        self.readback_bytes += (words.len() * WORD_BYTES) as u64;
        Ok(InputActivity {
            candidates: words
                [crate::simulation::economy::market::orders::PREPARATION_ACTORS_WORD - start]
                as usize,
            orders: InputOrders {
                count: words[0] as usize,
                routing: match words[rail] {
                    0 => RouteAvailability::Dormant,
                    _ => RouteAvailability::Available,
                },
            },
        })
    }
}

pub(super) fn bounded_collection(capacity: usize) -> OrderCollection {
    match capacity {
        1..=INPUT_TILE => OrderCollection::InputTile,
        2049..=32768 => OrderCollection::InputQueue,
        _ => OrderCollection::Bitmap,
    }
}
