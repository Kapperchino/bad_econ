mod batch;
pub(in crate::simulation) use batch::LaneStore;
mod freight;
mod preparation;
mod provision;
#[cfg(test)]
mod reference;
pub(super) mod scope;
mod settlement;
mod submission;

use crate::runtime::{ProfileChannel, StageTimer};
use crate::simulation::capabilities::Backend;
use crate::simulation::economy::market::farm_offers::{BidRound, SellerDirectory};
use crate::{
    domain::{ActorRows, Good, Market, Phase, PhaseEvidence, Scenario, food::FoodIncome},
    simulation::{
        Device, Simulation, Trace,
        economy::{
            EconomyStage, EconomySystem,
            configuration::Feature,
            market::{
                orders,
                search::{self, ConsumerReserves},
            },
            parameters::{Discovery, EconomyParameters, EmptyOrderMode, MarketClock},
            policy::MATCHING_ROUNDS,
            transport::railway::RouteAvailability,
        },
        gpu::control::ControlWords,
        runtime::profiling::MarketProfile,
        storage::{
            buffers::PhaseBuffers,
            flags::{self, ControlLayout, EventStatus},
        },
        system::{LaunchShape, System},
    },
};
use anyhow::Result;
use std::time::Instant;

pub(super) use freight::{FreightActivity, FreightExecution};

pub(in crate::simulation) struct MarketWork {
    pub(in crate::simulation) work: PhaseBuffers,
    pub(in crate::simulation) searches: orders::SearchBuffers,
    pub(in crate::simulation) lanes: LaneStore,
    pub(in crate::simulation) procurement_profile: Option<search::diagnostics::Procurement>,
}

impl MarketWork {
    pub(in crate::simulation) fn new(work: PhaseBuffers, searches: orders::SearchBuffers) -> Self {
        Self {
            work,
            searches,
            lanes: LaneStore::default(),
            procurement_profile: None,
        }
    }

    pub(in crate::simulation) fn resized(
        &mut self,
        device: &Device,
        rows: &ActorRows,
        actors: usize,
        batch_limit: u32,
        stores: Feature,
    ) -> Self {
        let searches = self.searches.resized(device, rows);
        Self {
            work: self.work.resized(device, actors, batch_limit, stores),
            searches,
            lanes: std::mem::take(&mut self.lanes),
            procurement_profile: None,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum MarketExecution {
    Grouped,
    #[cfg(test)]
    Original,
    #[cfg(test)]
    Reference,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum MarketReplay {
    Reusable,
    RegistryGrowth,
}

impl MarketReplay {
    fn clock(self, market: Market) -> MarketClock {
        match (self, market) {
            (Self::Reusable, _) => MarketClock::Device,
            (
                Self::RegistryGrowth,
                Market::Consumer(
                    Good::Bread
                    | Good::Coal
                    | Good::Wood
                    | Good::LuxuryClothes
                    | Good::LuxuryFurniture,
                )
                | Market::Input(Good::Grain | Good::Flour | Good::Bread | Good::Construction),
            ) => MarketClock::Scalars,
            (Self::RegistryGrowth, Market::Consumer(_) | Market::Input(_)) => MarketClock::Device,
            (Self::RegistryGrowth, _) => MarketClock::Scalars,
        }
    }
}

pub(super) enum MatchingState {
    Searching,
    DeviceInput {
        capacity: usize,
    },
    BreadOrders {
        capacity: usize,
        queue: CheckoutQueue,
    },
    Exhausted,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum CheckoutQueue {
    Bitmap,
    Tile,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Provisioning {
    Standard,
    Minimum,
    Choice,
    Nonfuel { reserves: ConsumerReserves },
}

impl Provisioning {
    pub(super) fn rounds(self, standard: usize) -> usize {
        match self {
            Self::Standard | Self::Nonfuel { .. } => standard,
            Self::Minimum => MATCHING_ROUNDS - 1,
            Self::Choice => 1,
        }
    }
}

pub(super) struct ProvisionMarket {
    pub(super) market: Market,
    pub(super) provisioning: Provisioning,
}

impl ProvisionMarket {
    pub(super) fn sequence(scenario: &Scenario) -> Vec<Self> {
        let markets = scenario.goods_markets();
        let standard = |market| Self {
            market,
            provisioning: Provisioning::Standard,
        };
        match scenario.config().food.map(|food| food.income) {
            Some(FoodIncome::PurchasingPower) => {
                let inputs = markets
                    .iter()
                    .copied()
                    .filter(|market| matches!(market, Market::Input(_)))
                    .map(standard);
                let necessities = [Provisioning::Minimum, Provisioning::Choice]
                    .into_iter()
                    .flat_map(|provisioning| {
                        [
                            Market::Household,
                            Market::Consumer(Good::Coal),
                            Market::Consumer(Good::Wood),
                        ]
                        .into_iter()
                        .map(move |market| Self {
                            market,
                            provisioning,
                        })
                    });
                let consumers = markets.iter().copied()
                    .filter(|market| matches!(market, Market::Consumer(good) if !matches!(good, Good::Coal | Good::Wood)))
                    .enumerate()
                    .map(|(index, market)| Self {
                        market,
                        provisioning: Provisioning::Nonfuel {
                            reserves: match index {
                                0 => ConsumerReserves::Capture,
                                _ => ConsumerReserves::Cached,
                            },
                        },
                    });
                inputs.chain(necessities).chain(consumers).collect()
            }
            _ => markets.into_iter().map(standard).collect(),
        }
    }
}

enum FeedbackTiming {
    During,
    Terminal,
}

#[derive(Clone, Copy)]
struct MarketRound<'a> {
    market: Market,
    trace: Trace,
    count: usize,
    index: usize,
    resources: crate::simulation::settlement::ResourceSelection,
    timing: StageTiming,
    parameters: EconomyParameters,
    profile: &'a MarketProfile,
}

#[derive(Clone, Copy)]
enum StageTiming {
    Disabled,
    Synchronized,
}

impl StageTiming {
    fn of(timer: StageTimer) -> Self {
        match timer {
            StageTimer::Running { .. } => Self::Synchronized,
            StageTimer::Silent => Self::Disabled,
        }
    }

    fn since(self, started: Instant) -> StageTimer {
        match self {
            Self::Synchronized => StageTimer::Running { started },
            Self::Disabled => StageTimer::Silent,
        }
    }
}

#[derive(Clone, Copy)]
enum CheckoutBatch {
    Pooled,
    Single,
}

impl CheckoutBatch {
    fn first_word(self) -> usize {
        match self {
            Self::Pooled => flags::SEARCHES_WORD,
            Self::Single => flags::BREAD_FILLED_WORD,
        }
    }
}

#[derive(Clone, Copy)]
struct InputOrders {
    count: usize,
    routing: RouteAvailability,
}

#[derive(Clone, Copy)]
pub(super) struct RoundContext {
    pub(super) provisioning: Provisioning,
    pub(super) round: usize,
}

impl RoundContext {
    pub(super) fn enter(self, simulation: &mut Simulation) {
        simulation.modes.provisioning = self.provisioning;
        simulation.clock.matching_round = self.round;
    }
}

#[derive(Clone, Copy)]
pub(super) enum BidRequest {
    Open(Phase),
    Continue(EconomyParameters),
}

#[derive(Clone, Copy)]
pub(super) enum BidTiming<'p> {
    Untimed,
    Daily,
    Round(&'p MarketProfile),
}

impl Simulation {
    pub(super) fn provision_parameters(&self, market: Market) -> Result<EconomyParameters> {
        self.parameters(
            Phase::ProvisionPurchase,
            market,
            0,
            self.metadata.actors.len(),
        )
    }

    pub(super) fn retail_feedback(&self, market: Market) -> Result<()> {
        let parameters = self.provision_parameters(market)?;
        self.feedback_operation(
            EconomyStage::RetailOrders,
            self.metadata.actors.len() - self.economy.config.first_firm as usize,
            &parameters,
        );
        Ok(())
    }

    pub(super) fn collect_producer_bids(
        &self,
        market: Market,
        request: BidRequest,
        timing: BidTiming<'_>,
    ) -> Result<()> {
        SellerDirectory::for_market(
            self.economy.config.commercial_networks,
            market,
            self.economy.config.home_mode,
        )
        .map_or(Ok(()), |sellers| {
            let (parameters, round) = match request {
                BidRequest::Open(phase) => (
                    self.parameters(phase, market, 0, self.metadata.actors.len())?,
                    BidRound::Open,
                ),
                BidRequest::Continue(parameters) => (parameters, BidRound::Continue),
            };
            let collect = || {
                self.economy.config.producer_orders.collect(
                    self.gpu(),
                    &self.economy.spatial,
                    &self.economy.control,
                    &parameters,
                    round,
                    sellers,
                );
            };
            match timing {
                BidTiming::Untimed => collect(),
                BidTiming::Daily => crate::simulation::runtime::profiling::commercial_stage(
                    self,
                    "ProducerOrders",
                    collect,
                ),
                BidTiming::Round(profile) => {
                    profile.measure(&self.device, "COMMERCIAL", "ProducerOrders", collect)
                }
            }
            Ok(())
        })
    }

    pub(super) fn market_result(&mut self, evidence: &mut PhaseEvidence) -> Result<()> {
        let counters = self.read_market_control()?;
        self.record_market_result(counters, evidence)
    }

    fn record_market_result(
        &mut self,
        counters: ControlLayout,
        evidence: &mut PhaseEvidence,
    ) -> Result<()> {
        self.fault_result(counters.faults)?;
        let execution = match self.clock.next_phase {
            Phase::ProvisionPurchase => MarketExecution::Grouped,
            _ => self.modes.market_execution,
        };
        match execution {
            MarketExecution::Grouped => {
                evidence.frontier_depth = evidence.frontier_depth.max(counters.progress as usize);
                evidence.events += counters.completed as usize;
            }
            #[cfg(test)]
            _ => (),
        }
        Ok(())
    }

    pub(super) fn run_market(
        &mut self,
        market: Market,
        phase: Phase,
        trace: Trace,
        evidence: &mut PhaseEvidence,
    ) -> Result<MatchingState> {
        self.collect_producer_bids(market, BidRequest::Open(phase), BidTiming::Daily)?;
        match self.modes.market_execution {
            _ if self.market_has_freight(market) => {
                self.device_market(market, phase, trace, evidence)
            }
            MarketExecution::Grouped => self.device_market(market, phase, trace, evidence),
            #[cfg(test)]
            _ => self
                .original_market(market, phase, trace, evidence)
                .map(|_| MatchingState::Searching),
        }
    }

    pub(super) fn device_market(
        &mut self,
        market: Market,
        phase: Phase,
        trace: Trace,
        evidence: &mut PhaseEvidence,
    ) -> Result<MatchingState> {
        self.clear_device_market(
            market,
            phase,
            trace,
            evidence,
            submission::MarketBuyers::All,
        )
    }

    fn clear_device_market(
        &mut self,
        market: Market,
        phase: Phase,
        trace: Trace,
        evidence: &mut PhaseEvidence,
        buyers: submission::MarketBuyers,
    ) -> Result<MatchingState> {
        let timer = self.stage_timer(ProfileChannel::Submission);
        let profile = MarketProfile::new(&self.device, self.clock.day + 1, market);
        let mut round = MarketRound::open(self, market, phase, trace, &profile)?;
        let submission = round.submit(self, buyers)?;
        round.parameters.sort_source = submission.sort_source;
        let matching = round.complete_matching(self, submission.activity)?;
        round.finish_commercial(self)?;
        let feedback = match (market, &matching) {
            (Market::Household, MatchingState::Exhausted) => FeedbackTiming::Terminal,
            (Market::Household, _) => FeedbackTiming::During,
            _ => FeedbackTiming::Terminal,
        };
        round.record_feedback(self, feedback);
        if let Trace::Record = trace {
            self.fault_check()?;
            self.record_market_decisions(round.count, evidence)?;
        }
        timer.report(format_args!("SUBMISSION {market:?} {}", round.index));
        profile.resolve(
            market,
            self.clock.matching_round,
            &self.economy.config,
            &self.economy.control,
        )?;
        Ok(matching)
    }

    fn continue_input(&mut self, market: Market, capacity: usize) -> Result<MatchingState> {
        let profile = MarketProfile::new(&self.device, self.clock.day + 1, market);
        let mut round = MarketRound::reopen_input(self, market, &profile)?;
        round.parameters.sort_source = round.submit_input_continuation(self, capacity)?;
        round.finish_commercial(self)?;
        round.record_feedback(self, FeedbackTiming::Terminal);
        profile.resolve(
            market,
            self.clock.matching_round,
            &self.economy.config,
            &self.economy.control,
        )?;
        Ok(MatchingState::DeviceInput { capacity })
    }

    fn matching_rounds(&self, market: Market) -> usize {
        match market {
            Market::Input(Good::Grain) => self.economy.config.grain_rounds as usize,
            Market::Input(good) | Market::Consumer(good)
                if self.economy.config.food_income == FoodIncome::PurchasingPower
                    && !matches!(
                        good,
                        Good::Grain
                            | Good::Flour
                            | Good::Bread
                            | Good::Coal
                            | Good::Wood
                            | Good::Construction
                    ) =>
            {
                match market {
                    Market::Input(_) => 1,
                    _ => 2,
                }
            }
            _ => MATCHING_ROUNDS,
        }
    }

    fn observes_staple_requests(&self, market: Market) -> bool {
        self.economy.config.separate_stores
            == crate::simulation::economy::configuration::Feature::Enabled
            && matches!(market, Market::Household | Market::Input(Good::Flour))
    }

    fn records_market_feedback(&self, market: Market) -> bool {
        match (market, self.modes.provisioning) {
            (Market::Labor | Market::Payroll | Market::Distribution, _)
            | (_, Provisioning::Minimum) => false,
            (Market::Household, _) | (_, Provisioning::Choice) => true,
            _ => self.clock.matching_round + 1 >= self.matching_rounds(market),
        }
    }

    fn market_has_freight(&self, market: Market) -> bool {
        !self.scenario.config().railway.companies.is_empty()
            && market != Market::Input(Good::Construction)
            && matches!(market, Market::Input(_))
    }

    fn read_market_control(&mut self) -> Result<ControlLayout> {
        ControlWords::record(&self.device, &self.economy.control)?.layout()
    }

    fn record_market_decisions(
        &mut self,
        count: usize,
        evidence: &mut PhaseEvidence,
    ) -> Result<()> {
        let statuses = self.device.read_range(
            &self.market.work.scratch,
            orders::ScratchRegion::Statuses.start(count),
            count,
        )?;
        evidence.decisions.extend(
            statuses
                .into_iter()
                .map(|code| EventStatus::try_from(code)?.decision())
                .collect::<Result<Vec<_>>>()?
                .into_iter()
                .flatten(),
        );
        Ok(())
    }
}

impl<'a> MarketRound<'a> {
    fn consumer_reserves(&self, simulation: &Simulation) -> ConsumerReserves {
        match (
            simulation.modes.market_execution,
            simulation.modes.provisioning,
            self.trace,
            self.index,
        ) {
            (MarketExecution::Grouped, Provisioning::Nonfuel { reserves }, Trace::Discard, 0) => {
                reserves
            }
            (MarketExecution::Grouped, Provisioning::Nonfuel { .. }, Trace::Discard, _) => {
                ConsumerReserves::Cached
            }
            _ => ConsumerReserves::Ledger,
        }
    }

    fn new(
        simulation: &Simulation,
        market: Market,
        phase: Phase,
        trace: Trace,
        profile: &'a MarketProfile,
    ) -> Result<Self> {
        let count = simulation.metadata.actors.len();
        let mut parameters = simulation.parameters(phase, market, 0, count)?;
        parameters.discovery = Discovery::Indexed;
        if matches!(profile, MarketProfile::Commercial(_))
            && crate::simulation::economy::market::search::exchange::applies(
                simulation.economy.config.commercial_networks,
                market,
            )
        {
            parameters.commercial_metrics =
                crate::simulation::economy::configuration::Feature::Enabled;
        }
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
            index: simulation.clock.matching_round,
            resources: crate::simulation::settlement::ResourceSelection::MarketSuppliers,
            timing: StageTiming::of(simulation.stage_timer(ProfileChannel::Stages)),
            parameters,
            profile,
        })
    }

    fn open(
        simulation: &Simulation,
        market: Market,
        phase: Phase,
        trace: Trace,
        profile: &'a MarketProfile,
    ) -> Result<Self> {
        let mut round = Self::new(simulation, market, phase, trace, profile)?;
        round.initialize(simulation);
        round.parameters.clock = round.clock(simulation, simulation.modes.market_replay);
        Ok(round)
    }

    fn reopen_input(
        simulation: &Simulation,
        market: Market,
        profile: &'a MarketProfile,
    ) -> Result<Self> {
        let round = Self::new(
            simulation,
            market,
            Phase::ProvisionPurchase,
            Trace::Discard,
            profile,
        )?;
        profile.measure(&simulation.device, "SEARCH", "ContinueInput", || {
            crate::simulation::economy::market::MarketStart::ContinueInput
                .launch(simulation.market_buffers(), &round.parameters)
        });
        Ok(Self {
            parameters: EconomyParameters {
                clock: MarketClock::Device,
                ..round.parameters
            },
            ..round
        }
        .routed())
    }

    fn routed(self) -> Self {
        Self {
            resources: crate::simulation::settlement::ResourceSelection::RoutedInputs,
            ..self
        }
    }

    fn pools_checkout(&self, simulation: &Simulation) -> bool {
        self.count >= 4096
            && matches!(
                (
                    self.market,
                    self.trace,
                    simulation.modes.provisioning,
                    simulation.economy.config.separate_stores
                ),
                (
                    Market::Household,
                    Trace::Discard,
                    Provisioning::Minimum | Provisioning::Choice,
                    crate::simulation::economy::configuration::Feature::Enabled
                )
            )
    }

    fn initialize(&self, simulation: &Simulation) {
        use crate::simulation::economy::market::MarketStart;
        let start = match (self.market, self.index, self.trace) {
            (Market::Household, 0, _) if self.pools_checkout(simulation) => {
                MarketStart::PrepareCandidates
            }
            (Market::Input(_) | Market::Consumer(_), 0, Trace::Discard) => {
                MarketStart::PrepareCandidates
            }
            (Market::Input(_) | Market::Consumer(_), 0, Trace::Record) => {
                MarketStart::ResetCandidatesAndOrders
            }
            (Market::Input(_) | Market::Consumer(_), _, Trace::Record) => MarketStart::ResetOrders,
            _ => MarketStart::Standard,
        };
        self.profile
            .measure(&simulation.device, "SEARCH", "MarketStart", || {
                start.launch(simulation.market_buffers(), &self.parameters)
            });
    }

    fn launch_stage(&self, simulation: &Simulation, stage: EconomyStage, invocations: usize) {
        let started = Instant::now();
        self.profile
            .measure(&simulation.device, "MARKET", stage, || {
                self.dispatch_stage(simulation, stage, invocations)
            });
        self.report_stage(simulation, "MARKET", stage, started);
    }

    fn dispatch_stage(&self, simulation: &Simulation, stage: EconomyStage, invocations: usize) {
        use EconomyStage::*;
        let device = &simulation.device;
        let groups = invocations.div_ceil(device.workgroup as usize);
        let dispatch = match stage {
            GroupExecute => orders::dispatch(
                &simulation.market.searches.dispatches,
                orders::RANGE_DISPATCH,
                groups,
            ),
            GroupPrepare | GroupFinalize | FinalizeFixedWages | GroupRadixLocal
            | GroupRadixScatter | GroupRemainder | GroupRanges => orders::dispatch(
                &simulation.market.searches.dispatches,
                orders::SORT_DISPATCH,
                groups,
            ),
            _ => device.count(invocations).into(),
        };
        match stage {
            MarketBoundary => orders::prepare_dispatch(
                device,
                &simulation.economy.control,
                &simulation.market.searches.dispatches,
                self.count,
            ),
            GroupExecute | GroupPrepare | GroupFinalize | FinalizeFixedWages | GroupRemainder
            | GroupRanges
                if device.capabilities.metal() && groups > 256 =>
            {
                let offset = match stage {
                    GroupExecute => orders::RANGE_DISPATCH,
                    _ => orders::SORT_DISPATCH,
                };
                crate::simulation::economy::SettleBlocks::launch(
                    device,
                    LaunchShape::groups(device, 256),
                    crate::simulation::economy::BlockInputLaunch {
                        economy: simulation
                            .market_buffers()
                            .launch_input(stage, &self.parameters),
                        dispatches: crate::simulation::system::AsBufferArg::buffer_arg(
                            &simulation.market.searches.dispatches,
                        ),
                        offset: offset as u32,
                    },
                )
            }
            _ => EconomySystem::launch(
                device,
                LaunchShape::dispatched(device, dispatch),
                simulation
                    .market_buffers()
                    .launch_input(stage, &self.parameters),
            ),
        }
    }

    fn report_stage(
        &self,
        simulation: &Simulation,
        family: &str,
        stage: impl std::fmt::Debug,
        started: Instant,
    ) {
        self.timing
            .since(started)
            .synced(&simulation.device)
            .expect("stage profiling synchronization")
            .report(format_args!(
                "{family} {:?} {} {stage:?}",
                self.market, self.index
            ));
    }

    fn complete_matching(
        self,
        simulation: &mut Simulation,
        activity: Option<submission::InputActivity>,
    ) -> Result<MatchingState> {
        let matching = match (
            simulation.market_has_freight(self.market),
            self.trace,
            simulation.modes.freight_execution,
        ) {
            (true, Trace::Record, _) | (true, _, FreightExecution::Synchronous) => {
                self.finish_freight(simulation)?
            }
            _ => MatchingState::Searching,
        };
        match (
            self.trace,
            self.market,
            self.index + 1 < simulation.matching_rounds(self.market),
        ) {
            (_, Market::Household, _) => {
                let batch = match (self.pools_checkout(simulation), self.parameters.clock) {
                    (true, MarketClock::Device) => CheckoutBatch::Pooled,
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
                                words.word(flags::BREAD_INDEX_WORD)?,
                                orders,
                            ) {
                                (1, Backend::Metal, 1, 1..=search::MAX_CHECKOUT_ORDERS) => {
                                    CheckoutQueue::Tile
                                }
                                _ => CheckoutQueue::Bitmap,
                            },
                            capacity: submission::rounded_capacity(orders, self.count),
                        }
                    }
                    _ => MatchingState::Searching,
                })
            }
            (Trace::Discard, Market::Input(_), true) => {
                let count = match &activity {
                    Some(activity) => activity.orders.count,
                    None => ControlWords::single(
                        &simulation.device,
                        &simulation.economy.control,
                        flags::CONSTRUCTED_EVENTS_WORD,
                    )? as usize,
                };
                Ok(match (count, activity) {
                    (0, _) => MatchingState::Exhausted,
                    (_, Some(activity)) if self.parameters.clock == MarketClock::Device => {
                        MatchingState::DeviceInput {
                            capacity: submission::rounded_capacity(activity.candidates, self.count),
                        }
                    }
                    _ => matching,
                })
            }
            _ => Ok(matching),
        }
    }

    fn finish_commercial(self, simulation: &mut Simulation) -> Result<()> {
        use crate::simulation::economy::{configuration::Feature, market::search::exchange};
        if exchange::applies(simulation.economy.config.commercial_networks, self.market)
            && self.parameters.discovery.indexed()
        {
            let metrics = self.parameters.commercial_metrics;
            let recovery = match (self.index, simulation.modes.provisioning) {
                (0, Provisioning::Standard) => exchange::SellerRecovery::for_market(
                    simulation.economy.config.commercial_networks,
                    self.market,
                    simulation.matching_rounds(self.market),
                ),
                _ => exchange::SellerRecovery::Scheduled,
            };
            exchange::finish(
                simulation,
                &self.parameters,
                metrics,
                recovery,
                self.profile,
            );
            if metrics == Feature::Enabled {
                exchange::report(simulation, self.market, self.index)?;
            }
        }
        if matches!(self.profile, MarketProfile::Commercial(_)) {
            if let Some(profile) = &simulation.market.procurement_profile {
                profile.record(simulation, &self.parameters);
            }
            let volume = simulation
                .economy
                .config
                .commercial_orders
                .profile_fulfillment(simulation, &self.parameters)?;
            eprintln!(
                "FULFILLMENT {:?} {} constructed={} fulfilled={}",
                self.market, self.index, volume[0], volume[1]
            );
        }
        Ok(())
    }

    fn record_feedback(self, simulation: &Simulation, timing: FeedbackTiming) {
        let source = match (
            timing,
            simulation.records_market_feedback(self.market),
            simulation.observes_staple_requests(self.market),
        ) {
            (FeedbackTiming::Terminal, true, _) => Some(match self.parameters.empty_orders {
                EmptyOrderMode::Settle => orders::FeedbackSource::Constructed,
                EmptyOrderMode::FeedbackOnly => orders::FeedbackSource::Searches,
            }),
            (_, _, true) => Some(orders::FeedbackSource::ObserveStaples),
            _ => None,
        };
        if let Some(source) = source {
            self.record_feedback_from(simulation, source);
        }
    }

    fn record_feedback_from(mut self, simulation: &Simulation, source: orders::FeedbackSource) {
        self.parameters.status_start = orders::ScratchRegion::Statuses.start(self.count) as u32;
        self.profile.measure(
            &simulation.device,
            "MARKET",
            EconomyStage::RecordFeedback,
            || {
                orders::feedback_boundary(
                    &simulation.device,
                    &simulation.economy.control,
                    &simulation.market.work.feedback,
                    source,
                );
                simulation.feedback_operation(
                    EconomyStage::RecordFeedback,
                    self.count,
                    &self.parameters,
                );
            },
        );
    }
}
