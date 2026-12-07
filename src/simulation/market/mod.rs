use crate::simulation::economy::scratch;
mod batch;
pub(in crate::simulation) use batch::LaneStore;
mod feedback;
mod freight;
mod preparation;
mod provision;
mod settlement;
mod submission;
#[cfg(test)]
mod tests;

use crate::simulation::capabilities::Backend;
use crate::simulation::economy::market::producer_bids::{BidRound, SellerDirectory};
use crate::simulation::system::ITEMS;
use crate::{
    domain::{ActorRows, Good, Market, Phase, PhaseEvidence, Scenario, food::FoodIncome},
    simulation::{
        Device, Simulation, Trace,
        economy::{
            EconomyStage, EconomySystem, StageExtent,
            buffers::{EconomyBuffers, PhaseBuffers},
            configuration::Feature,
            flags::{self, EventStatus},
            market::{MarketStart, demand::ConsumerReserves, orders, search},
            parameters::{EconomyParameters, EmptyOrderMode, MarketClock},
            policy::MATCHING_ROUNDS,
            transport::railway::{RouteAvailability, freight::ResourceSelection},
        },
        gpu::control::ControlWords,
        parallel,
        storage::flags::{CONSTRUCTED_EVENTS_WORD, ControlLayout, FaultFlags},
        system::{System, Tiling},
    },
};
use anyhow::{Context, Result};
use burn_wgpu::CubeTensor;
use feedback::FeedbackTiming;

pub(super) use freight::{FreightActivity, FreightExecution};

pub(in crate::simulation) struct MarketWork {
    pub(in crate::simulation) work: PhaseBuffers,
    pub(in crate::simulation) searches: orders::SearchBuffers,
    pub(in crate::simulation) lanes: LaneStore,
}

impl MarketWork {
    pub(in crate::simulation) fn new(work: PhaseBuffers, searches: orders::SearchBuffers) -> Self {
        Self {
            work,
            searches,
            lanes: LaneStore::default(),
        }
    }

    pub(in crate::simulation) fn resized(
        &mut self,
        device: &Device,
        rows: &ActorRows,
        actors: usize,
        stores: Feature,
    ) -> Self {
        let searches = self.searches.resized(device, rows);
        Self {
            work: self.work.resized(device, actors, stores),
            searches,
            lanes: std::mem::take(&mut self.lanes),
        }
    }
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
pub(in crate::simulation) enum Provisioning {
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum MarketScale {
    Small,
    Large(LargeTier),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LargeTier {
    Batchable,
    Crossover,
    Regional,
}

impl MarketScale {
    const LARGE: usize = 4096;
    const REGIONAL: usize = 262_144;

    fn of(actors: usize) -> Self {
        match actors {
            ..Self::LARGE => Self::Small,
            Self::LARGE..Self::REGIONAL => Self::Large(LargeTier::Batchable),
            Self::REGIONAL => Self::Large(LargeTier::Crossover),
            _ => Self::Large(LargeTier::Regional),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::simulation) struct MatchingRound(usize);

impl MatchingRound {
    pub(in crate::simulation) const FIRST: Self = Self(0);
    pub(in crate::simulation) const LAST: Self = Self(MATCHING_ROUNDS - 1);

    pub(in crate::simulation) const fn new(index: usize) -> Self {
        Self(index)
    }

    const fn index(self) -> usize {
        self.0
    }

    const fn next(self) -> Self {
        self.after(1)
    }

    const fn after(self, rounds: usize) -> Self {
        Self(self.0 + rounds)
    }

    fn parameter(self, provisioning: Provisioning) -> u32 {
        match provisioning {
            Provisioning::Standard | Provisioning::Nonfuel { .. } => self.0 as u32,
            Provisioning::Minimum => Self::FIRST.0 as u32,
            Provisioning::Choice => Self::LAST.0 as u32,
        }
    }
}

#[derive(Clone, Copy)]
pub(in crate::simulation) struct MarketTurn {
    pub(in crate::simulation) market: Market,
    pub(in crate::simulation) phase: Phase,
    pub(in crate::simulation) trace: Trace,
    pub(in crate::simulation) round: MatchingRound,
    pub(in crate::simulation) provisioning: Provisioning,
}

impl MarketTurn {
    pub(in crate::simulation) fn standard(
        market: Market,
        phase: Phase,
        trace: Trace,
        round: MatchingRound,
    ) -> Self {
        Self {
            market,
            phase,
            trace,
            round,
            provisioning: Provisioning::Standard,
        }
    }

    fn provision(
        market: Market,
        trace: Trace,
        round: MatchingRound,
        provisioning: Provisioning,
    ) -> Self {
        Self {
            market,
            phase: Phase::ProvisionPurchase,
            trace,
            round,
            provisioning,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CheckoutPool {
    Pooled,
    Separate,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MarketFreight {
    Railed,
    Unrailed,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BreadIndex {
    Complete,
    Partial,
}

impl BreadIndex {
    fn read(words: &ControlWords) -> Result<Self> {
        Ok(match words.word(flags::BREAD_INDEX_WORD)? {
            1 => Self::Complete,
            _ => Self::Partial,
        })
    }
}

#[derive(Clone, Copy)]
struct MarketRound {
    market: Market,
    trace: Trace,
    count: usize,
    scale: MarketScale,
    freight: MarketFreight,
    checkout: CheckoutPool,
    round: MatchingRound,
    provisioning: Provisioning,
    resources: ResourceSelection,
    parameters: EconomyParameters,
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
pub(super) enum BidRequest {
    Open(MarketTurn),
    Continue(EconomyParameters),
}

impl BidRequest {
    fn round(self) -> BidRound {
        match self {
            Self::Open(_) => BidRound::Open,
            Self::Continue(_) => BidRound::Continue,
        }
    }
}

impl Simulation {
    pub(in crate::simulation) fn parameters(
        &self,
        phase: Phase,
        market: Market,
        count: usize,
        round: MatchingRound,
        provisioning: Provisioning,
    ) -> Result<EconomyParameters> {
        let day = u32::try_from(self.clock.day).context("day identity capacity exhausted")?;
        match phase {
            Phase::Audit => (),
            _ => {
                let _ = day
                    .checked_add(self.scenario.ring() as u32 + 1)
                    .context("delivery date capacity exhausted")?;
            }
        }
        Ok(EconomyParameters {
            day,
            matching_round: round.parameter(provisioning),
            settlement_rotation: (crate::arithmetic::DrawKey {
                seed: self.scenario.config().seed,
                day: self.clock.day,
                phase: phase as u32,
                actor: 0,
                purpose: crate::arithmetic::DrawPurpose::SettlementRotation,
                index: match (market, round.index()) {
                    (Market::Input(Good::Grain), index @ MATCHING_ROUNDS..) => {
                        ((u64::from(market.code()) + 1) << 32) | index as u64
                    }
                    (_, index) => u64::from(market.code()) * MATCHING_ROUNDS as u64 + index as u64,
                },
            }
            .draw()
                % self.metadata.actors.len().max(1) as u64) as u32,
            good: match market {
                Market::Input(good) | Market::Consumer(good) => good as u32,
                Market::Household => Good::Bread as u32,
                _ => 0,
            },
            count: count as u32,
            ..EconomyParameters::new(parallel::ScanMode::new(&self.device), phase, market.into())
        })
    }

    pub(in crate::simulation) fn phase_parameters(
        &self,
        phase: Phase,
        market: Market,
        count: usize,
    ) -> Result<EconomyParameters> {
        self.parameters(
            phase,
            market,
            count,
            MatchingRound::LAST,
            Provisioning::Standard,
        )
    }

    #[cfg(test)]
    pub(in crate::simulation) fn first_round_parameters(
        &self,
        phase: Phase,
        market: Market,
        count: usize,
    ) -> Result<EconomyParameters> {
        self.parameters(
            phase,
            market,
            count,
            MatchingRound::FIRST,
            Provisioning::Standard,
        )
    }

    fn turn_parameters(&self, turn: MarketTurn) -> Result<EconomyParameters> {
        self.parameters(
            turn.phase,
            turn.market,
            self.metadata.actors.len(),
            turn.round,
            turn.provisioning,
        )
    }

    pub(in crate::simulation) fn market_buffers(&self) -> EconomyBuffers<'_> {
        EconomyBuffers {
            economy: self.gpu(),
            spatial: &self.economy.spatial,
            proposals: &self.market.work.proposals,
            events: &self.market.work.scratch,
            control: &self.economy.control,
        }
    }

    pub(in crate::simulation) fn run_stage(
        &self,
        entry: EconomyStage,
        count: usize,
        parameters: &EconomyParameters,
        output: &CubeTensor,
    ) {
        EconomyBuffers {
            proposals: output,
            events: &self.market.work.events,
            ..self.market_buffers()
        }
        .run(entry, count, parameters);
    }

    pub(super) fn collect_producer_bids(&self, market: Market, request: BidRequest) -> Result<()> {
        SellerDirectory::for_market(
            self.economy.config.commercial_networks,
            market,
            self.economy.config.home_mode,
        )
        .map_or(Ok(()), |sellers| {
            let parameters = match request {
                BidRequest::Open(turn) => self.turn_parameters(turn)?,
                BidRequest::Continue(parameters) => parameters,
            };
            self.economy.config.producer_bids.collect(
                self.gpu(),
                &self.economy.spatial,
                &self.economy.control,
                &parameters,
                request.round(),
                sellers,
            );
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
        self.fault_result(FaultFlags::gather(&counters.faults)?)?;
        evidence.frontier_depth = evidence.frontier_depth.max(counters.progress as usize);
        evidence.events += counters.completed as usize;
        Ok(())
    }

    pub(super) fn run_market(
        &mut self,
        turn: MarketTurn,
        evidence: &mut PhaseEvidence,
    ) -> Result<MatchingState> {
        self.collect_producer_bids(turn.market, BidRequest::Open(turn))?;
        self.device_market(turn, evidence)
    }

    pub(super) fn device_market(
        &mut self,
        turn: MarketTurn,
        evidence: &mut PhaseEvidence,
    ) -> Result<MatchingState> {
        self.clear_device_market(turn, evidence, submission::MarketBuyers::All)
    }

    fn clear_device_market(
        &mut self,
        turn: MarketTurn,
        evidence: &mut PhaseEvidence,
        buyers: submission::MarketBuyers,
    ) -> Result<MatchingState> {
        let mut round = MarketRound::open(self, turn)?;
        let submission = round.submit(self, buyers)?;
        round.parameters.sort_source = submission.sort_source;
        let matching = round.complete_matching(self, submission.activity)?;
        round.finish_commercial(self);
        let feedback = match (turn.market, &matching) {
            (Market::Household, MatchingState::Exhausted) => FeedbackTiming::Terminal,
            (Market::Household, _) => FeedbackTiming::During,
            _ => FeedbackTiming::Terminal,
        };
        round.record_feedback(self, feedback);
        if let Trace::Record = turn.trace {
            self.fault_check()?;
            self.record_market_decisions(round.count, evidence)?;
        }
        Ok(matching)
    }

    fn continue_input(&mut self, turn: MarketTurn, capacity: usize) -> Result<MatchingState> {
        let mut round = MarketRound::reopen_input(self, turn)?;
        round.parameters.sort_source = round.submit_input_continuation(self, capacity)?;
        round.finish_commercial(self);
        round.record_feedback(self, FeedbackTiming::Terminal);
        Ok(MatchingState::DeviceInput { capacity })
    }

    fn matching_rounds(&self, market: Market) -> usize {
        match market {
            Market::Input(Good::Grain) => self.economy.config.grain_rounds as usize,
            Market::Input(good) | Market::Consumer(good)
                if self.economy.config.food.income == FoodIncome::PurchasingPower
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

    fn market_freight(&self, market: Market) -> MarketFreight {
        match (self.scenario.config().railway.companies.len(), market) {
            (0, _) | (_, Market::Input(Good::Construction)) => MarketFreight::Unrailed,
            (_, Market::Input(_)) => MarketFreight::Railed,
            _ => MarketFreight::Unrailed,
        }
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
            scratch::ScratchRegion::Statuses.start(count),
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

impl MarketRound {
    fn consumer_reserves(&self) -> ConsumerReserves {
        match (self.provisioning, self.trace, self.round.index()) {
            (Provisioning::Nonfuel { reserves }, Trace::Discard, 0) => reserves,
            (Provisioning::Nonfuel { .. }, Trace::Discard, _) => ConsumerReserves::Cached,
            _ => ConsumerReserves::Ledger,
        }
    }

    fn new(simulation: &Simulation, turn: MarketTurn) -> Result<Self> {
        let MarketTurn {
            market,
            trace,
            round,
            provisioning,
            ..
        } = turn;
        let count = simulation.metadata.actors.len();
        let scale = MarketScale::of(count);
        let mut parameters = simulation.turn_parameters(turn)?;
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
            freight: simulation.market_freight(market),
            checkout: match (
                scale,
                market,
                trace,
                provisioning,
                simulation.economy.config.separate_stores,
            ) {
                (
                    MarketScale::Large(_),
                    Market::Household,
                    Trace::Discard,
                    Provisioning::Minimum | Provisioning::Choice,
                    Feature::Enabled,
                ) => CheckoutPool::Pooled,
                _ => CheckoutPool::Separate,
            },
            round,
            provisioning,
            resources: ResourceSelection::MarketSuppliers,
            parameters,
        })
    }

    fn open(simulation: &Simulation, turn: MarketTurn) -> Result<Self> {
        let mut round = Self::new(simulation, turn)?;
        round.initialize(simulation);
        round.parameters.clock = round.clock(simulation);
        Ok(round)
    }

    fn reopen_input(simulation: &Simulation, turn: MarketTurn) -> Result<Self> {
        let round = Self::new(
            simulation,
            MarketTurn {
                phase: Phase::ProvisionPurchase,
                trace: Trace::Discard,
                ..turn
            },
        )?;
        MarketStart::ContinueInput.launch(simulation.market_buffers(), &round.parameters);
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
            resources: ResourceSelection::RoutedInputs,
            ..self
        }
    }

    fn initialize(&self, simulation: &Simulation) {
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
        start.launch(simulation.market_buffers(), &self.parameters);
    }

    fn launch_stage(&self, simulation: &Simulation, stage: EconomyStage, invocations: usize) {
        self.dispatch_stage(simulation, stage, invocations);
        stage.followups(invocations).iter().for_each(|&followup| {
            self.dispatch_stage(
                simulation,
                followup,
                match followup.extent() {
                    StageExtent::Invocations => invocations,
                    StageExtent::Workgroup => simulation.device.workgroup as usize,
                },
            )
        });
    }

    fn launch_boundary(
        &self,
        simulation: &Simulation,
        evidence: settlement::RangeEvidence,
    ) -> settlement::RangeEvidence {
        match evidence {
            settlement::RangeEvidence::Pending => orders::prepare_folded_dispatch(
                &simulation.device,
                &simulation.economy.control,
                &simulation.market.searches.dispatches,
                self.count,
                &simulation.market.work.scratch,
                self.parameters.count,
            ),
            settlement::RangeEvidence::Folded => self.launch_market_boundary(simulation),
        }
        settlement::RangeEvidence::Folded
    }

    fn launch_market_boundary(&self, simulation: &Simulation) {
        orders::prepare_dispatch(
            &simulation.device,
            &simulation.economy.control,
            &simulation.market.searches.dispatches,
            self.count,
        );
    }

    fn dispatch_stage(&self, simulation: &Simulation, stage: EconomyStage, invocations: usize) {
        use EconomyStage::*;
        let device = &simulation.device;
        let groups = invocations.div_ceil(device.workgroup as usize);
        let offset = match stage {
            GroupExecute => orders::RANGE_DISPATCH,
            _ => orders::SORT_DISPATCH,
        };
        let dispatch = match stage {
            GroupExecute | GroupPrepare | GroupFinalize | FinalizeFixedWages | GroupRemainder
            | GroupRanges | GroupRangesFill | GroupRangesJoin => {
                Tiling::whole(ITEMS, groups * device.workgroup as usize, device.workgroup)
                    .indirect(&simulation.market.searches.dispatches, offset)
            }
            _ => Tiling::whole(ITEMS, invocations, device.workgroup),
        };
        EconomySystem::launch_tiled(device, dispatch, |_| {
            simulation
                .market_buffers()
                .launch_input(stage, &self.parameters)
        });
    }

    fn complete_matching(
        self,
        simulation: &mut Simulation,
        activity: Option<submission::InputActivity>,
    ) -> Result<MatchingState> {
        let matching = match (self.freight, self.trace, simulation.modes.freight_execution) {
            (MarketFreight::Railed, Trace::Record, _)
            | (MarketFreight::Railed, _, FreightExecution::Synchronous) => {
                self.finish_freight(simulation)?
            }
            _ => MatchingState::Searching,
        };
        match (
            self.trace,
            self.market,
            self.round.next().index() < simulation.matching_rounds(self.market),
        ) {
            (_, Market::Household, _) => self.checkout_matching(simulation),
            (Trace::Discard, Market::Input(_), true) => {
                self.input_matching(simulation, activity, matching)
            }
            _ => Ok(matching),
        }
    }

    fn checkout_matching(&self, simulation: &Simulation) -> Result<MatchingState> {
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
                    capacity: submission::rounded_capacity(orders, self.count),
                }
            }
            _ => MatchingState::Searching,
        })
    }

    fn input_matching(
        &self,
        simulation: &Simulation,
        activity: Option<submission::InputActivity>,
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
                    capacity: submission::rounded_capacity(activity.candidates, self.count),
                }
            }
            _ => matching,
        })
    }

    fn finish_commercial(self, simulation: &Simulation) {
        use crate::simulation::economy::market::search::exchange;
        if exchange::applies(simulation.economy.config.commercial_networks, self.market) {
            let recovery = match (self.round.index(), self.provisioning) {
                (0, Provisioning::Standard) => exchange::SellerRecovery::for_market(
                    simulation.economy.config.commercial_networks,
                    self.market,
                    simulation.matching_rounds(self.market),
                ),
                _ => exchange::SellerRecovery::Scheduled,
            };
            exchange::finish(simulation, &self.parameters, recovery);
        }
    }
}
