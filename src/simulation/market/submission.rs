use super::graphs::{GraphScope, MarketKey, Preparation};
use super::settlement::SettlementOrders;
use super::{FreightExecution, InputOrders, MarketRound, StageTiming};
use crate::{
    domain::Market,
    simulation::{
        Simulation, Trace,
        economy::{
            EconomyStage,
            market::{
                search::{INPUT_RAIL_WORD, OrderCollection},
                sorting::{INPUT_TILE, MarketSort},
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

fn input_capacity(orders: usize, actors: usize) -> usize {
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
            &simulation.market_sort,
            &simulation.device.cube,
        ) {
            (
                Trace::Discard,
                4096..,
                MarketProfile::Disabled | MarketProfile::Frozen | MarketProfile::Commercial(_),
                StageTiming::Disabled,
                MarketSort::Profiled,
                _,
            ) => MarketClock::Scalars,
            (
                Trace::Discard,
                4096..,
                MarketProfile::Disabled | MarketProfile::Frozen | MarketProfile::Commercial(_),
                StageTiming::Disabled,
                _,
                cubecl::Device::Wgpu(_) | cubecl::Device::Metal(_),
            ) if !self.has_unallocated_freight(simulation)
                && std::env::var_os("BAD_ECON_PROFILE_SUPPLY").is_none() =>
            {
                replay.clock(self.market.into())
            }
            _ => MarketClock::Scalars,
        }
    }

    fn graph_key(&self, simulation: &Simulation) -> MarketKey {
        let scope = match (
            self.market,
            self.trace,
            simulation.freight_execution,
            &simulation.device.cube,
            self.count,
        ) {
            (
                Market::Input(_),
                Trace::Discard,
                FreightExecution::Buffered,
                cubecl::Device::Metal(_),
                4096..,
            ) => match (
                simulation.matching_rounds(self.market),
                self.parameters.clock,
            ) {
                (1, MarketClock::Device) => GraphScope::SingleInput,
                _ => GraphScope::PrepareOrders,
            },
            (Market::Household, _, _, _, _) if self.pools_checkout(simulation) => {
                GraphScope::PooledCheckout
            }
            _ => GraphScope::FullMarket,
        };
        MarketKey {
            scope,
            market: self.market.into(),
            phase: self.parameters.phase,
            routing: simulation.config.railway.route_availability(),
            freight: simulation.freight_execution,
            preparation: Preparation::new(self.market, self.index),
            consumer_reserves: self.consumer_reserves(simulation),
            commercial_metrics: self.parameters.commercial_metrics,
        }
    }

    pub(super) fn submit(
        self,
        simulation: &mut Simulation,
        buyers: MarketBuyers,
    ) -> Result<MarketSubmission> {
        let mut key = self.graph_key(simulation);
        key.scope = match (key.scope, buyers, key.routing) {
            (GraphScope::SingleInput, MarketBuyers::SellerRetries(count), _) => {
                GraphScope::SellerRecovery {
                    capacity: input_capacity(count, self.count),
                }
            }
            (GraphScope::SingleInput, MarketBuyers::All, RouteAvailability::Available) => {
                GraphScope::PrepareSingleInput
            }
            (scope, _, _) => scope,
        };
        match key.scope {
            GraphScope::SingleInput => {
                let round = Self {
                    resources: crate::simulation::settlement::ResourceSelection::RoutedInputs,
                    ..self
                };
                let sort_source =
                    round.run_graph(simulation, key, |simulation| match round.count {
                        4096..=262_144 => {
                            round.prepare_orders(simulation, OrderCollection::InputQueue)?;
                            round.settle_orders(
                                simulation,
                                SettlementOrders::InputQueue(InputOrders {
                                    count: self.count,
                                    routing: key.routing,
                                }),
                            )
                        }
                        _ => round.prepare_and_settle(simulation),
                    })?;
                Ok(MarketSubmission {
                    sort_source,
                    activity: None,
                })
            }
            GraphScope::SellerRecovery { capacity } => {
                let round = Self {
                    resources: crate::simulation::settlement::ResourceSelection::RoutedInputs,
                    ..self
                };
                let sort_source = round.run_graph(simulation, key, |simulation| {
                    round.prepare_bounded_input(simulation, capacity, key.routing)
                })?;
                Ok(MarketSubmission {
                    sort_source,
                    activity: None,
                })
            }
            GraphScope::PrepareOrders | GraphScope::PrepareSingleInput => {
                self.submit_sparse_input(simulation, key)
            }
            _ => {
                let sort_source = match self.parameters.clock {
                    MarketClock::Scalars => self.prepare_and_settle(simulation)?,
                    MarketClock::Device => self.run_graph(simulation, key, |simulation| {
                        self.prepare_and_settle(simulation)
                    })?,
                };
                Ok(MarketSubmission {
                    sort_source,
                    activity: None,
                })
            }
        }
    }

    pub(super) fn submit_checkout_continuation(
        self,
        simulation: &mut Simulation,
        queue: super::CheckoutQueue,
    ) -> Result<()> {
        let key = MarketKey {
            scope: GraphScope::CheckoutContinuation {
                queue,
                capacity: self.parameters.sort_count as usize,
                provisioning: simulation.provisioning,
            },
            ..self.graph_key(simulation)
        };
        self.run_graph(simulation, key, |simulation| {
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
            Ok(round.parameters.sort_source)
        })?;
        Ok(())
    }

    pub(super) fn submit_input_continuation(
        self,
        simulation: &mut Simulation,
        capacity: usize,
    ) -> Result<u32> {
        let key = MarketKey {
            scope: GraphScope::InputContinuation { capacity },
            ..self.graph_key(simulation)
        };
        self.run_graph(simulation, key, |simulation| {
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
            self.prepare_bounded_input(simulation, capacity, key.routing)
        })
    }

    fn prepare_bounded_input(
        self,
        simulation: &mut Simulation,
        capacity: usize,
        routing: RouteAvailability,
    ) -> Result<u32> {
        let input = InputOrders {
            count: capacity,
            routing,
        };
        match capacity {
            1..=INPUT_TILE => {
                self.prepare_orders(simulation, OrderCollection::InputTile)?;
                match (capacity, routing) {
                    (1..=DIRECT_INPUT_TILE, RouteAvailability::Dormant) => {
                        self.settle_sparse_input(simulation, input)
                    }
                    _ => self.settle_orders(simulation, SettlementOrders::Continuation(input)),
                }
            }
            2049..=32768 => {
                self.prepare_orders(simulation, OrderCollection::InputQueue)?;
                self.settle_orders(simulation, SettlementOrders::InputQueue(input))
            }
            _ => {
                self.prepare_orders(simulation, OrderCollection::Bitmap)?;
                self.settle_orders(simulation, SettlementOrders::Continuation(input))
            }
        }
    }

    fn run_graph(
        self,
        simulation: &mut Simulation,
        key: MarketKey,
        mut encode: impl FnMut(&mut Simulation) -> Result<u32>,
    ) -> Result<u32> {
        match self.profile {
            MarketProfile::Disabled => {
                let mut graphs = std::mem::take(&mut simulation.market_graphs);
                let result = graphs.run(simulation, key, encode);
                if let (Ok(source), GraphScope::FullMarket, RouteAvailability::Dormant, true) = (
                    &result,
                    key.scope,
                    key.routing,
                    simulation.market_has_freight(self.market),
                ) {
                    graphs.prepare(
                        MarketKey {
                            routing: RouteAvailability::Available,
                            ..key
                        },
                        *source,
                    );
                }
                simulation.market_graphs = graphs;
                result
            }
            _ => encode(simulation),
        }
    }

    fn prepare_and_settle(self, simulation: &mut Simulation) -> Result<u32> {
        self.prepare_orders(simulation, self.order_collection(simulation))?;
        self.settle_orders(simulation, SettlementOrders::FullMarket)
    }

    fn submit_sparse_input(
        self,
        simulation: &mut Simulation,
        key: MarketKey,
    ) -> Result<MarketSubmission> {
        match self.parameters.clock {
            MarketClock::Scalars => self.prepare_orders(simulation, OrderCollection::InputTile)?,
            MarketClock::Device => {
                self.run_graph(simulation, key, |simulation| {
                    self.prepare_orders(simulation, OrderCollection::InputTile)?;
                    Ok(0)
                })?;
            }
        }
        let activity = simulation.observe_input_orders()?;
        let orders = activity.orders;
        let count = orders.count;
        let sort_source = match (count, self.parameters.clock) {
            (0, _) => 0,
            (_, MarketClock::Device) => {
                let capacity = input_capacity(count, self.count);
                let routing = orders.routing;
                self.run_graph(
                    simulation,
                    MarketKey {
                        scope: GraphScope::SettleInput { routing, capacity },
                        ..key
                    },
                    |simulation| {
                        self.settle_sparse_input(
                            simulation,
                            InputOrders {
                                count: capacity,
                                routing,
                            },
                        )
                    },
                )?
            }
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
