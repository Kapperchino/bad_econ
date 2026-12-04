use super::{
    BidRequest, BidTiming, FeedbackTiming, InputOrders, MarketRound, MatchingState, Provisioning,
    RoundContext,
    preparation::{GrainSearch, Reservation},
    settlement::SettlementOrders,
    submission::{self, MarketSubmission},
};
use crate::simulation::capabilities::Backend;
use crate::simulation::storage::flags::{ConsumerMarket, MarketFlag};
use crate::{
    domain::{Good, Market, Phase, food::FoodIncome},
    simulation::{
        Device, Simulation, Trace,
        economy::configuration::LaneTable,
        economy::{
            EconomyStage,
            market::{
                farm_offers::CommercialOrders,
                orders::SearchBuffers,
                search::{ConsumerReserves, OrderCollection, exchange},
            },
            parameters::MarketClock,
            policy::MATCHING_ROUNDS,
            transport::railway::RouteAvailability,
        },
        gpu::{
            lanes::{LaneMode, LaneSlot},
            tensor,
        },
        market::{FreightExecution, MarketExecution},
        runtime::profiling::MarketProfile,
        storage::flags,
        system::{AsBufferArg, Kernel, System},
    },
};
use anyhow::{Result, anyhow};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

const LANE_ALIGNMENT: usize = 64;
const STAGED_COLLECTIONS: [OrderCollection; 3] = [
    OrderCollection::InputTile,
    OrderCollection::InputQueue,
    OrderCollection::Bitmap,
];

#[derive(CubeType, CubeLaunch)]
struct ControlTransfer {
    target: Box<[Atomic<u32>]>,
    source: Box<[Atomic<u32>]>,
}

struct InstallControl;

#[cube]
impl Kernel for InstallControl {
    type Input = ControlTransfer;

    fn execute(input: ControlTransfer) {
        if ABSOLUTE_POS == 0 {
            input.target[flags::FAULT_WORD].fetch_or(input.source[flags::FAULT_WORD].load());
            for word in comptime!([
                flags::CONSTRUCTED_EVENTS_WORD,
                flags::LATCH_WORD,
                flags::RANGE_SLOTS_WORD,
                flags::SEARCHES_WORD,
                flags::PREPARATION_ACTORS_WORD,
                flags::WIDE_ORDERS_WORD,
                flags::MINIMUM_QUOTE_WORD,
                flags::GRAIN_FIRMS_WORD,
                flags::UNMATCHED_WORD,
                flags::BREAD_FILLED_WORD
            ]) {
                input.target[word].store(input.source[word].load());
            }
        }
    }
}

fn install(simulation: &Simulation, target: &CubeTensor, source: &CubeTensor) {
    InstallControl::launch_single(
        &simulation.device,
        ControlTransferLaunch {
            target: target.buffer_arg(),
            source: source.buffer_arg(),
        },
    );
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BatchRole {
    Lead,
    Member,
    Outside,
}

enumerated! {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum BatchPlan {
        Input,
        Rounds,
        Consumer,
        Fuel,
    }
}

impl BatchPlan {
    fn market(self, good: Good) -> Market {
        match self {
            Self::Input | Self::Rounds => Market::Input(good),
            Self::Consumer | Self::Fuel => Market::Consumer(good),
        }
    }

    fn goods(self, simulation: &Simulation) -> Vec<Good> {
        let markets = simulation.scenario.goods_markets();
        match self {
            Self::Input => markets
                .into_iter()
                .filter_map(|market| match market {
                    Market::Input(good)
                        if exchange::SellerRecovery::for_market(
                            simulation.economy.config.commercial_networks,
                            market,
                            simulation.matching_rounds(market),
                        ) == exchange::SellerRecovery::Collect =>
                    {
                        Some(good)
                    }
                    _ => None,
                })
                .collect(),
            Self::Rounds => markets
                .into_iter()
                .filter_map(|market| match market {
                    Market::Input(good @ (Good::Coal | Good::Wood))
                        if simulation.matching_rounds(market) == MATCHING_ROUNDS =>
                    {
                        Some(good)
                    }
                    _ => None,
                })
                .collect(),
            Self::Consumer => markets
                .into_iter()
                .filter_map(|market| match (market, MarketFlag::from(market)) {
                    (Market::Consumer(Good::Bread), _) => None,
                    (
                        Market::Consumer(good),
                        MarketFlag::Consumer(ConsumerMarket::Other | ConsumerMarket::Luxury),
                    ) => Some(good),
                    _ => None,
                })
                .collect(),
            Self::Fuel => {
                let fuels = [Good::Coal, Good::Wood];
                fuels
                    .iter()
                    .all(|&good| markets.contains(&Market::Consumer(good)))
                    .then(|| fuels.to_vec())
                    .unwrap_or_default()
            }
        }
    }

    fn qualifies(self, simulation: &Simulation) -> Option<()> {
        match (
            self,
            simulation.modes.freight_execution,
            simulation.scenario.config().food.map(|food| food.income),
        ) {
            (Self::Input | Self::Rounds, FreightExecution::Buffered, _)
            | (Self::Consumer | Self::Fuel, _, Some(FoodIncome::PurchasingPower)) => Some(()),
            _ => None,
        }
    }

    fn provisioning(self, requested: Provisioning) -> Provisioning {
        match self {
            Self::Input | Self::Rounds => Provisioning::Standard,
            Self::Consumer => Provisioning::Nonfuel {
                reserves: ConsumerReserves::Capture,
            },
            Self::Fuel => requested,
        }
    }

    fn settle(self, simulation: &mut Simulation, search: LaneSearch<'_>) -> Result<MatchingState> {
        if let Self::Fuel = self {
            simulation.run_stage(
                EconomyStage::CapFuelOrders,
                simulation.economy.config.first_firm as usize,
                &search.round.parameters,
                &simulation.market.work.proposals,
            );
        }
        settle(simulation, search)
    }
}

pub(super) enum BatchAction<'b> {
    Clear(&'b LaneBatch),
    Skip,
    Market,
}

pub(super) struct Batches {
    plans: Vec<LaneBatch>,
}

impl Batches {
    pub(super) fn plan(simulation: &Simulation, trace: Trace) -> Self {
        Self {
            plans: BatchPlan::ALL
                .into_iter()
                .filter_map(|plan| LaneBatch::plan(plan, simulation, trace))
                .collect(),
        }
    }

    pub(super) fn action(&self, market: Market) -> BatchAction<'_> {
        self.plans
            .iter()
            .fold(BatchAction::Market, |action, batch| {
                match (action, batch.role(market)) {
                    (BatchAction::Clear(lead), _) => BatchAction::Clear(lead),
                    (_, BatchRole::Lead) => BatchAction::Clear(batch),
                    (_, BatchRole::Member) => BatchAction::Skip,
                    (action, BatchRole::Outside) => action,
                }
            })
    }
}

#[derive(Clone, Copy)]
enum RoundState {
    Opening,
    Continuing { capacity: usize },
    Exhausted,
}

impl RoundState {
    fn after(self, plan: BatchPlan, matching: MatchingState) -> Self {
        match (plan, self, matching) {
            (BatchPlan::Consumer | BatchPlan::Fuel, _, MatchingState::Searching) => Self::Opening,
            (BatchPlan::Consumer | BatchPlan::Fuel, _, _) => Self::Exhausted,
            (_, _, MatchingState::DeviceInput { capacity }) => Self::Continuing { capacity },
            (_, Self::Continuing { capacity }, MatchingState::Searching) => {
                Self::Continuing { capacity }
            }
            _ => Self::Exhausted,
        }
    }

    fn searching(self) -> bool {
        !matches!(self, Self::Exhausted)
    }
}

#[derive(Clone, Copy)]
enum CollectionOrder {
    Appearance,
    Staged,
}

impl CollectionOrder {
    fn collect(
        self,
        simulation: &mut Simulation,
        tables: &LaneTables,
        members: &[usize],
        searches: &[LaneSearch<'_>],
    ) -> Result<()> {
        let searches = searches.iter().collect::<Vec<_>>();
        match self {
            Self::Appearance => collect_batched(simulation, tables, members, &searches),
            Self::Staged => STAGED_COLLECTIONS.into_iter().try_for_each(|collection| {
                let (members, searches): (Vec<usize>, Vec<&LaneSearch<'_>>) = members
                    .iter()
                    .zip(&searches)
                    .filter(|(_, search)| search.settlement.collection() == collection)
                    .map(|(&member, &search)| (member, search))
                    .unzip();
                collect_batched(simulation, tables, &members, &searches)
            }),
        }
    }
}

pub(super) struct LaneBatch {
    plan: BatchPlan,
    goods: Vec<Good>,
}

impl LaneBatch {
    fn plan(plan: BatchPlan, simulation: &Simulation, trace: Trace) -> Option<Self> {
        let goods = plan.goods(simulation);
        match (
            trace,
            simulation.device.capabilities.backend,
            simulation.modes.market_execution,
            simulation.metadata.actors.len(),
            goods.len(),
            plan.qualifies(simulation),
        ) {
            (
                Trace::Discard,
                Backend::Metal,
                MarketExecution::Grouped,
                4096..=262_144,
                2..,
                Some(()),
            ) => Some(Self { plan, goods }),
            _ => None,
        }
    }

    fn role(&self, market: Market) -> BatchRole {
        match self.goods.first() {
            Some(&lead) if self.plan.market(lead) == market => BatchRole::Lead,
            _ if self
                .goods
                .iter()
                .any(|&good| self.plan.market(good) == market) =>
            {
                BatchRole::Member
            }
            _ => BatchRole::Outside,
        }
    }

    fn markets(&self, lanes: &[usize]) -> Vec<Market> {
        lanes
            .iter()
            .map(|&lane| self.plan.market(self.goods[lane]))
            .collect()
    }

    fn profiles(&self, simulation: &Simulation, lanes: &[usize]) -> Vec<MarketProfile> {
        self.markets(lanes)
            .into_iter()
            .map(|market| MarketProfile::new(&simulation.device, simulation.clock.day + 1, market))
            .collect()
    }

    fn everyone(&self) -> Vec<usize> {
        (0..self.goods.len()).collect()
    }

    pub(super) fn clear(
        &self,
        simulation: &mut Simulation,
        trace: Trace,
        requested: Provisioning,
    ) -> Result<()> {
        let mut group = LaneGroup::fitted(simulation, self.plan, &self.goods)?;
        let provisioning = self.plan.provisioning(requested);
        let profiles = match self.plan {
            BatchPlan::Input => self.clear_input(simulation, &mut group, trace)?,
            BatchPlan::Rounds => {
                self.clear_rounds(simulation, &mut group, trace)?;
                Vec::new()
            }
            BatchPlan::Consumer | BatchPlan::Fuel => {
                self.clear_staged(simulation, &mut group, trace, provisioning)?;
                Vec::new()
            }
        };
        group.release(simulation, self.plan);
        if let BatchPlan::Consumer = self.plan {
            simulation.modes.provisioning = Provisioning::Standard;
        }
        simulation.clock.matching_round = MATCHING_ROUNDS - 1;
        let markets = self.markets(&self.everyone());
        resolve_profiles(
            simulation,
            markets.iter().chain(&markets).copied(),
            profiles,
        )
    }

    fn clear_input(
        &self,
        simulation: &mut Simulation,
        group: &mut LaneGroup,
        trace: Trace,
    ) -> Result<Vec<MarketProfile>> {
        let everyone = self.everyone();
        let profiles = self.profiles(simulation, &everyone);
        group.wave(
            simulation,
            self.plan,
            &LaneTurn::aligned(&everyone, &profiles),
            CollectionOrder::Appearance,
            |simulation, turn| open_input(simulation, turn.good, turn.profile, trace),
        )?;
        let retries = group
            .lanes
            .iter_mut()
            .map(|lane| {
                lane.buffers.within(
                    simulation,
                    SwapScope::Market,
                    exchange::pending_seller_retries,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let recovery_profiles = self.profiles(simulation, &everyone);
        let recovering = everyone
            .iter()
            .copied()
            .filter(|&lane| retries[lane] > 0)
            .collect::<Vec<_>>();
        group.wave(
            simulation,
            self.plan,
            &recovering
                .iter()
                .map(|&lane| LaneTurn {
                    lane,
                    profile: &recovery_profiles[lane],
                })
                .collect::<Vec<_>>(),
            CollectionOrder::Staged,
            |simulation, turn| {
                recover_input(
                    simulation,
                    turn.good,
                    turn.profile,
                    trace,
                    retries[turn.lane],
                )
            },
        )?;
        Ok(profiles.into_iter().chain(recovery_profiles).collect())
    }

    fn clear_rounds(
        &self,
        simulation: &mut Simulation,
        group: &mut LaneGroup,
        trace: Trace,
    ) -> Result<()> {
        let everyone = self.everyone();
        let rounds = simulation.matching_rounds(self.plan.market(self.goods[0]));
        (0..rounds)
            .try_fold(
                vec![RoundState::Opening; self.goods.len()],
                |states, round| -> Result<Vec<RoundState>> {
                    RoundContext {
                        provisioning: Provisioning::Standard,
                        round,
                    }
                    .enter(simulation);
                    let profiles = self.profiles(simulation, &everyone);
                    let active = everyone
                        .iter()
                        .copied()
                        .filter(|&lane| states[lane].searching())
                        .collect::<Vec<_>>();
                    let matching = group.wave(
                        simulation,
                        self.plan,
                        &active
                            .iter()
                            .map(|&lane| LaneTurn {
                                lane,
                                profile: &profiles[lane],
                            })
                            .collect::<Vec<_>>(),
                        CollectionOrder::Staged,
                        |simulation, turn| {
                            open_round(
                                simulation,
                                turn.good,
                                turn.profile,
                                trace,
                                states[turn.lane],
                            )
                        },
                    )?;
                    let states = self.advanced(states, &active, matching);
                    resolve_profiles(simulation, self.markets(&active).into_iter(), profiles)?;
                    Ok(states)
                },
            )
            .map(|_| ())
    }

    fn clear_staged(
        &self,
        simulation: &mut Simulation,
        group: &mut LaneGroup,
        trace: Trace,
        provisioning: Provisioning,
    ) -> Result<()> {
        let rounds = self
            .goods
            .iter()
            .map(|&good| provisioning.rounds(simulation.matching_rounds(self.plan.market(good))))
            .collect::<Vec<_>>();
        let deepest = rounds.iter().copied().max().unwrap_or(0);
        self.stages()
            .into_iter()
            .flat_map(|stage| (0..deepest).map(move |round| (stage.clone(), round)))
            .try_fold(
                vec![RoundState::Opening; self.goods.len()],
                |states, (stage, round)| -> Result<Vec<RoundState>> {
                    RoundContext {
                        provisioning,
                        round,
                    }
                    .enter(simulation);
                    let members = stage
                        .into_iter()
                        .filter(|&lane| states[lane].searching() && round < rounds[lane])
                        .collect::<Vec<_>>();
                    let profiles = self.profiles(simulation, &members);
                    let matching = group.wave(
                        simulation,
                        self.plan,
                        &LaneTurn::aligned(&members, &profiles),
                        CollectionOrder::Appearance,
                        |simulation, turn| {
                            open_consumer(simulation, turn.good, turn.profile, trace)
                        },
                    )?;
                    let states = self.advanced(states, &members, matching);
                    resolve_profiles(simulation, self.markets(&members).into_iter(), profiles)?;
                    Ok(states)
                },
            )
            .map(|_| ())
    }

    fn stages(&self) -> Vec<Vec<usize>> {
        match self.plan {
            BatchPlan::Consumer => [ConsumerMarket::Other, ConsumerMarket::Luxury]
                .into_iter()
                .map(|group| {
                    self.everyone()
                        .into_iter()
                        .filter(|&lane| {
                            MarketFlag::from(self.plan.market(self.goods[lane]))
                                == MarketFlag::Consumer(group)
                        })
                        .collect::<Vec<_>>()
                })
                .filter(|stage| !stage.is_empty())
                .collect(),
            _ => vec![self.everyone()],
        }
    }

    fn advanced(
        &self,
        states: Vec<RoundState>,
        members: &[usize],
        matching: Vec<MatchingState>,
    ) -> Vec<RoundState> {
        members
            .iter()
            .zip(matching)
            .fold(states, |mut states, (&lane, matching)| {
                states[lane] = states[lane].after(self.plan, matching);
                states
            })
    }
}

fn resolve_profiles(
    simulation: &Simulation,
    markets: impl Iterator<Item = Market>,
    profiles: Vec<MarketProfile>,
) -> Result<()> {
    markets.zip(profiles).try_for_each(|(market, profile)| {
        profile.resolve(
            market,
            simulation.clock.matching_round,
            &simulation.economy.config,
            &simulation.economy.control,
        )
    })
}

#[derive(Clone, Copy)]
enum Settlement {
    Queue {
        routing: RouteAvailability,
    },
    Observed,
    Recovery {
        capacity: usize,
        routing: RouteAvailability,
    },
    Continuation {
        capacity: usize,
        routing: RouteAvailability,
    },
    Full {
        collection: OrderCollection,
    },
}

impl Settlement {
    fn collection(self) -> OrderCollection {
        match self {
            Self::Queue { .. } => OrderCollection::InputQueue,
            Self::Observed => OrderCollection::InputTile,
            Self::Recovery { capacity, .. } | Self::Continuation { capacity, .. } => {
                submission::bounded_collection(capacity)
            }
            Self::Full { collection } => collection,
        }
    }
}

struct LaneSearch<'p> {
    round: MarketRound<'p>,
    settlement: Settlement,
    grain: GrainSearch,
}

impl<'p> LaneSearch<'p> {
    fn prepared(
        simulation: &mut Simulation,
        round: MarketRound<'p>,
        settlement: Settlement,
    ) -> Result<Self> {
        let grain = round.prepare_supply(simulation, settlement.collection())?;
        Ok(Self {
            round,
            settlement,
            grain,
        })
    }
}

#[derive(Clone, Copy)]
struct LaneTurn<'p> {
    lane: usize,
    profile: &'p MarketProfile,
}

impl<'p> LaneTurn<'p> {
    fn aligned(lanes: &[usize], profiles: &'p [MarketProfile]) -> Vec<Self> {
        lanes
            .iter()
            .zip(profiles)
            .map(|(&lane, profile)| Self { lane, profile })
            .collect()
    }
}

#[derive(Clone, Copy)]
struct OpenedTurn<'p> {
    lane: usize,
    good: Good,
    profile: &'p MarketProfile,
}

#[derive(Default)]
pub(in crate::simulation) struct LaneStore {
    tables: [Option<LaneTables>; BatchPlan::ALL.len()],
    installed: Option<Vec<LaneBuffers>>,
}

#[derive(Clone, Copy)]
enum SwapScope {
    Search,
    Market,
    Settlement,
}

impl Simulation {
    pub(super) fn each_lane(
        &mut self,
        mut operation: impl FnMut(&mut Simulation) -> Result<()>,
    ) -> Result<()> {
        match self.market.lanes.installed.take() {
            None => operation(self),
            Some(mut lanes) => {
                let batched = self.economy.config.lanes.clone();
                self.economy.config.lanes = LaneTable {
                    mode: LaneMode::Single,
                    ..batched.clone()
                };
                let result = lanes.iter_mut().try_for_each(|lane| {
                    lane.within(self, SwapScope::Search, |simulation| operation(simulation))
                });
                self.economy.config.lanes = batched;
                self.market.lanes.installed = Some(lanes);
                result
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Contents {
    Fresh,
    Kept,
}

struct LaneBacking {
    stride: usize,
    backing: CubeTensor,
    contents: Contents,
}

impl LaneBacking {
    fn fitted(kept: Option<Self>, device: &Device, lanes: usize, words: usize) -> Self {
        match kept {
            Some(slot) if words <= slot.stride => Self {
                contents: Contents::Kept,
                ..slot
            },
            _ => {
                let stride = (words + words / 4).next_multiple_of(LANE_ALIGNMENT);
                Self {
                    stride,
                    backing: device.empty(stride * lanes),
                    contents: Contents::Fresh,
                }
            }
        }
    }

    fn view(&self, lane: usize, words: usize) -> CubeTensor {
        tensor::word_slice(&self.backing, lane * self.stride, words)
    }
}

struct LaneTables {
    lanes: usize,
    slots: Vec<LaneBacking>,
}

impl LaneTables {
    fn fitted(kept: Option<Self>, device: &Device, lanes: usize, sources: &[&CubeTensor]) -> Self {
        let mut kept = kept
            .filter(|tables| tables.lanes == lanes)
            .map_or_else(Vec::new, |tables| tables.slots)
            .into_iter();
        Self {
            lanes,
            slots: sources
                .iter()
                .map(|source| {
                    LaneBacking::fitted(kept.next(), device, lanes, source.meta.num_elements())
                })
                .collect(),
        }
    }

    fn layout(&self, sources: &[&CubeTensor], lanes: &[usize]) -> Vec<u32> {
        self.slots
            .iter()
            .zip(sources)
            .flat_map(|(slot, source)| [slot.stride as u32, source.meta.num_elements() as u32])
            .chain(lanes.iter().map(|&lane| lane as u32))
            .collect()
    }

    fn backings(&self) -> Vec<CubeTensor> {
        self.slots.iter().map(|slot| slot.backing.clone()).collect()
    }

    fn views(&self, sources: &[&CubeTensor], lane: usize) -> Vec<CubeTensor> {
        self.slots
            .iter()
            .zip(sources)
            .map(|(slot, source)| slot.view(lane, source.meta.num_elements()))
            .collect()
    }
}

#[derive(CubeType, CubeLaunch)]
struct BroadcastInput {
    source: Box<[u32]>,
    backing: Box<[u32]>,
    stride: u32,
    lanes: u32,
}

struct BroadcastWords;

#[cube]
impl Kernel for BroadcastWords {
    type Input = BroadcastInput;

    fn execute(mut input: BroadcastInput) {
        let index = ABSOLUTE_POS as u32;
        if index < input.source.len() as u32 {
            let value = input.source[index as usize];
            for lane in 0..input.lanes {
                input.backing[(lane * input.stride + index) as usize] = value;
            }
        }
    }
}

fn broadcast(device: &Device, source: &CubeTensor, backing: &LaneBacking, lanes: usize) {
    let words = source.meta.num_elements();
    if words > 0 {
        BroadcastWords::launch_elements(
            device,
            words,
            BroadcastInputLaunch {
                source: source.buffer_arg(),
                backing: backing.backing.buffer_arg(),
                stride: backing.stride as u32,
                lanes: lanes as u32,
            },
        );
    }
}

fn sources(simulation: &Simulation) -> Vec<&CubeTensor> {
    let mut tensors = vec![
        &simulation.economy.control,
        &simulation.market.work.proposals,
        &simulation.market.work.scratch,
        &simulation.market.searches.requests,
        &simulation.market.searches.successes,
        &simulation.market.searches.dispatches,
        &simulation.economy.spatial,
        &simulation.economy.config.price_table,
        &simulation.economy.config.market_table,
        &simulation.economy.config.broker_table,
    ];
    tensors.extend(simulation.economy.config.commercial_orders.tensors());
    tensors.extend(simulation.economy.config.producer_orders.tensors());
    tensors
}

struct LaneBuffers {
    control: CubeTensor,
    proposals: CubeTensor,
    scratch: CubeTensor,
    searches: SearchBuffers,
    spatial: CubeTensor,
    price_table: CubeTensor,
    market_table: CubeTensor,
    broker_table: CubeTensor,
    commercial_orders: exchange::BrokerOrders,
    producer_orders: CommercialOrders,
}

impl LaneBuffers {
    fn viewed(simulation: &Simulation, tables: &LaneTables, lane: usize) -> Result<Self> {
        Self::from_tensors(simulation, tables.views(&sources(simulation), lane))
    }

    fn backing(simulation: &Simulation, tables: &LaneTables) -> Result<Self> {
        Self::from_tensors(simulation, tables.backings())
    }

    fn from_tensors(simulation: &Simulation, tensors: Vec<CubeTensor>) -> Result<Self> {
        let views: [CubeTensor; LaneSlot::COUNT] = tensors
            .try_into()
            .map_err(|_| anyhow!("lane tables cover every market buffer"))?;
        let [
            control,
            proposals,
            scratch,
            requests,
            successes,
            dispatches,
            spatial,
            price_table,
            market_table,
            broker_table,
            commercial_scratch,
            commercial_prefixes,
            commercial_control,
            commercial_dispatches,
            commercial_amounts,
            producer_firms,
            producer_bids,
            producer_sellers,
        ] = views;
        Ok(Self {
            control,
            proposals,
            scratch,
            searches: SearchBuffers {
                requests,
                successes,
                dispatches,
            },
            spatial,
            price_table,
            market_table,
            broker_table,
            commercial_orders: exchange::BrokerOrders::from_tensors([
                commercial_scratch,
                commercial_prefixes,
                commercial_control,
                commercial_dispatches,
                commercial_amounts,
            ]),
            producer_orders: simulation.economy.config.producer_orders.with_tensors([
                producer_firms,
                producer_bids,
                producer_sellers,
            ]),
        })
    }

    fn refreshed(self, simulation: &Simulation, good: Good) -> Self {
        Self {
            broker_table: own_brokers(simulation, good, self.broker_table),
            ..self
        }
    }

    fn swap_market(&mut self, simulation: &mut Simulation) {
        std::mem::swap(&mut self.proposals, &mut simulation.market.work.proposals);
        std::mem::swap(&mut self.scratch, &mut simulation.market.work.scratch);
        std::mem::swap(&mut self.searches, &mut simulation.market.searches);
        std::mem::swap(&mut self.spatial, &mut simulation.economy.spatial);
        std::mem::swap(
            &mut self.price_table,
            &mut simulation.economy.config.price_table,
        );
        std::mem::swap(
            &mut self.market_table,
            &mut simulation.economy.config.market_table,
        );
        std::mem::swap(
            &mut self.broker_table,
            &mut simulation.economy.config.broker_table,
        );
        std::mem::swap(
            &mut self.commercial_orders,
            &mut simulation.economy.config.commercial_orders,
        );
        std::mem::swap(
            &mut self.producer_orders,
            &mut simulation.economy.config.producer_orders,
        );
    }

    fn swap_search(&mut self, simulation: &mut Simulation) {
        self.swap_market(simulation);
        std::mem::swap(&mut self.control, &mut simulation.economy.control);
    }

    fn enter(&mut self, simulation: &mut Simulation, scope: SwapScope) {
        match scope {
            SwapScope::Search => self.swap_search(simulation),
            SwapScope::Market => self.swap_market(simulation),
            SwapScope::Settlement => {
                self.swap_market(simulation);
                install(simulation, &simulation.economy.control, &self.control);
            }
        }
    }

    fn leave(&mut self, simulation: &mut Simulation, scope: SwapScope) {
        match scope {
            SwapScope::Search => self.swap_search(simulation),
            SwapScope::Market => self.swap_market(simulation),
            SwapScope::Settlement => {
                install(simulation, &self.control, &simulation.economy.control);
                self.swap_market(simulation);
            }
        }
    }

    fn within<T>(
        &mut self,
        simulation: &mut Simulation,
        scope: SwapScope,
        operation: impl FnOnce(&mut Simulation) -> T,
    ) -> T {
        self.enter(simulation, scope);
        let result = operation(simulation);
        self.leave(simulation, scope);
        result
    }
}

fn own_brokers(simulation: &Simulation, good: Good, target: CubeTensor) -> CubeTensor {
    let source = &simulation.economy.config.broker_table;
    let own = exchange::route_books(&simulation.economy.config, good);
    tensor::copy_contiguous(
        &simulation.device,
        &tensor::word_slice(source, own.start, own.end - own.start),
        &tensor::word_slice(&target, own.start, own.end - own.start),
    );
    target
}

impl LaneTables {
    fn broadcast(&self, simulation: &Simulation) {
        let device = &simulation.device;
        let sources = sources(simulation);
        let prefix = exchange::route_books(&simulation.economy.config, Good::Grain).start;
        let copied = [
            LaneSlot::Control,
            LaneSlot::Dispatches,
            LaneSlot::Spatial,
            LaneSlot::Prices,
            LaneSlot::Markets,
            LaneSlot::CommercialScratch,
            LaneSlot::CommercialPrefixes,
            LaneSlot::CommercialControl,
            LaneSlot::CommercialDispatches,
            LaneSlot::CommercialAmounts,
            LaneSlot::ProducerFirms,
            LaneSlot::ProducerBids,
            LaneSlot::ProducerSellers,
        ];
        copied
            .into_iter()
            .filter(|&slot| refreshed_daily(slot, self.slots[slot as usize].contents))
            .for_each(|slot| {
                broadcast(
                    device,
                    sources[slot as usize],
                    &self.slots[slot as usize],
                    self.lanes,
                )
            });
        broadcast(
            device,
            &tensor::word_slice(sources[LaneSlot::Brokers as usize], 0, prefix),
            &self.slots[LaneSlot::Brokers as usize],
            self.lanes,
        );
    }
}

fn refreshed_daily(slot: LaneSlot, contents: Contents) -> bool {
    match (slot, contents) {
        (
            LaneSlot::CommercialScratch
            | LaneSlot::CommercialPrefixes
            | LaneSlot::CommercialControl
            | LaneSlot::CommercialDispatches
            | LaneSlot::CommercialAmounts,
            Contents::Kept,
        ) => false,
        _ => true,
    }
}

fn collect_batched(
    simulation: &mut Simulation,
    tables: &LaneTables,
    members: &[usize],
    searches: &[&LaneSearch<'_>],
) -> Result<()> {
    let groups = members
        .iter()
        .zip(searches)
        .map(|(&member, search)| CollectGroup::of(member, search))
        .fold(Vec::new(), |mut groups: Vec<CollectGroup>, key| {
            if !groups.contains(&key) {
                groups.push(key);
            }
            groups
        });
    groups.into_iter().try_for_each(|key| {
        let (group, grouped): (Vec<usize>, Vec<&LaneSearch<'_>>) = members
            .iter()
            .zip(searches)
            .filter(|&(&member, search)| CollectGroup::of(member, search) == key)
            .map(|(&member, search)| (member, *search))
            .unzip();
        collect_group(simulation, tables, &group, &grouped)
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ParameterSource {
    MarketTable,
    Launch(usize),
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct CollectGroup {
    collection: OrderCollection,
    grain: GrainSearch,
    flag: MarketFlag,
    parameters: ParameterSource,
}

impl CollectGroup {
    fn of(member: usize, search: &LaneSearch<'_>) -> Self {
        Self {
            collection: search.settlement.collection(),
            grain: search.grain,
            flag: MarketFlag::from(search.round.market),
            parameters: match search.round.parameters.clock {
                MarketClock::Device => ParameterSource::MarketTable,
                MarketClock::Scalars => ParameterSource::Launch(member),
            },
        }
    }
}

fn collect_group(
    simulation: &mut Simulation,
    tables: &LaneTables,
    members: &[usize],
    searches: &[&LaneSearch<'_>],
) -> Result<()> {
    match searches.first() {
        None => Ok(()),
        Some(template) => {
            let sources = sources(simulation);
            let layout = tables.layout(&sources, members);
            let views = members
                .iter()
                .map(|&member| LaneBuffers::viewed(simulation, tables, member))
                .collect::<Result<Vec<_>>>()?;
            let mut backing = LaneBuffers::backing(simulation, tables)?;
            let table = simulation.device.tensor(&layout);
            backing.within(simulation, SwapScope::Search, |simulation| {
                let previous = std::mem::replace(
                    &mut simulation.economy.config.lanes,
                    LaneTable::batched(table, members.len() as u32),
                );
                simulation.market.lanes.installed = Some(views);
                let collected = template.round.collect_orders(
                    simulation,
                    template.settlement.collection(),
                    Reservation::Deferred,
                    template.grain,
                );
                simulation.market.lanes.installed = None;
                simulation.economy.config.lanes = previous;
                collected
            })
        }
    }
}

struct Lane {
    good: Good,
    buffers: LaneBuffers,
}

impl Lane {
    fn new(simulation: &Simulation, tables: &LaneTables, index: usize, good: Good) -> Result<Self> {
        Ok(Self {
            good,
            buffers: LaneBuffers::viewed(simulation, tables, index)?.refreshed(simulation, good),
        })
    }

    fn merge(&self, simulation: &Simulation) {
        let range = exchange::route_books(&simulation.economy.config, self.good);
        let words = range.end - range.start;
        tensor::copy_contiguous(
            &simulation.device,
            &tensor::word_slice(&self.buffers.broker_table, range.start, words),
            &tensor::word_slice(&simulation.economy.config.broker_table, range.start, words),
        );
    }
}

struct LaneGroup {
    tables: LaneTables,
    lanes: Vec<Lane>,
}

impl LaneGroup {
    fn fitted(simulation: &mut Simulation, plan: BatchPlan, goods: &[Good]) -> Result<Self> {
        let tables = LaneTables::fitted(
            simulation.market.lanes.tables[plan as usize].take(),
            &simulation.device,
            goods.len(),
            &sources(simulation),
        );
        tables.broadcast(simulation);
        let lanes = goods
            .iter()
            .enumerate()
            .map(|(index, &good)| Lane::new(simulation, &tables, index, good))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { tables, lanes })
    }

    fn wave<'p>(
        &mut self,
        simulation: &mut Simulation,
        plan: BatchPlan,
        turns: &[LaneTurn<'p>],
        order: CollectionOrder,
        mut open: impl FnMut(&mut Simulation, OpenedTurn<'p>) -> Result<LaneSearch<'p>>,
    ) -> Result<Vec<MatchingState>> {
        let searches = turns
            .iter()
            .map(|turn| {
                let lane = &mut self.lanes[turn.lane];
                let opened = OpenedTurn {
                    lane: turn.lane,
                    good: lane.good,
                    profile: turn.profile,
                };
                lane.buffers
                    .within(simulation, SwapScope::Search, |simulation| {
                        open(simulation, opened)
                    })
            })
            .collect::<Result<Vec<_>>>()?;
        let members = turns.iter().map(|turn| turn.lane).collect::<Vec<_>>();
        order.collect(simulation, &self.tables, &members, &searches)?;
        members
            .iter()
            .zip(searches)
            .map(|(&lane, search)| {
                self.lanes[lane]
                    .buffers
                    .within(simulation, SwapScope::Settlement, |simulation| {
                        plan.settle(simulation, search)
                    })
            })
            .collect()
    }

    fn release(self, simulation: &mut Simulation, plan: BatchPlan) {
        if let BatchPlan::Input | BatchPlan::Rounds = plan {
            self.lanes.iter().for_each(|lane| lane.merge(simulation));
            exchange::invalidate_topology_everywhere(simulation);
        }
        simulation.market.lanes.tables[plan as usize] = Some(self.tables);
    }
}

fn open_input<'p>(
    simulation: &mut Simulation,
    good: Good,
    profile: &'p MarketProfile,
    trace: Trace,
) -> Result<LaneSearch<'p>> {
    let market = Market::Input(good);
    RoundContext {
        provisioning: Provisioning::Standard,
        round: 0,
    }
    .enter(simulation);
    simulation.collect_producer_bids(
        market,
        BidRequest::Open(Phase::ProvisionPurchase),
        BidTiming::Untimed,
    )?;
    let round = MarketRound::open(simulation, market, Phase::ProvisionPurchase, trace, profile)?;
    let routing = simulation.economy.config.railway.route_availability();
    let (round, settlement) = match (round.parameters.clock, routing) {
        (MarketClock::Device, RouteAvailability::Dormant) => {
            (round.routed(), Settlement::Queue { routing })
        }
        _ => (round, Settlement::Observed),
    };
    LaneSearch::prepared(simulation, round, settlement)
}

fn recover_input<'p>(
    simulation: &mut Simulation,
    good: Good,
    profile: &'p MarketProfile,
    trace: Trace,
    retries: usize,
) -> Result<LaneSearch<'p>> {
    exchange::schedule_seller_retries(simulation, retries);
    simulation.clock.matching_round = 1;
    let round = MarketRound::open(
        simulation,
        Market::Input(good),
        Phase::ProvisionPurchase,
        trace,
        profile,
    )?;
    let routing = simulation.economy.config.railway.route_availability();
    let (round, settlement) = match round.parameters.clock {
        MarketClock::Device => (
            round.routed(),
            Settlement::Recovery {
                capacity: submission::input_capacity(retries, round.count),
                routing,
            },
        ),
        MarketClock::Scalars => (round, Settlement::Observed),
    };
    LaneSearch::prepared(simulation, round, settlement)
}

fn open_round<'p>(
    simulation: &mut Simulation,
    good: Good,
    profile: &'p MarketProfile,
    trace: Trace,
    state: RoundState,
) -> Result<LaneSearch<'p>> {
    let market = Market::Input(good);
    let routing = simulation.economy.config.railway.route_availability();
    let (round, settlement, bids) = match state {
        RoundState::Continuing { capacity } => {
            let round = MarketRound::reopen_input(simulation, market, profile)?;
            (
                round,
                Settlement::Continuation { capacity, routing },
                BidRequest::Continue(round.parameters),
            )
        }
        _ => (
            MarketRound::open(simulation, market, Phase::ProvisionPurchase, trace, profile)?,
            Settlement::Observed,
            BidRequest::Open(Phase::ProvisionPurchase),
        ),
    };
    simulation.collect_producer_bids(market, bids, BidTiming::Untimed)?;
    LaneSearch::prepared(simulation, round, settlement)
}

fn open_consumer<'p>(
    simulation: &mut Simulation,
    good: Good,
    profile: &'p MarketProfile,
    trace: Trace,
) -> Result<LaneSearch<'p>> {
    let round = MarketRound::open(
        simulation,
        Market::Consumer(good),
        Phase::ProvisionPurchase,
        trace,
        profile,
    )?;
    let collection = round.order_collection(simulation);
    LaneSearch::prepared(simulation, round, Settlement::Full { collection })
}

fn settle(simulation: &mut Simulation, search: LaneSearch<'_>) -> Result<MatchingState> {
    let mut round = search.round;
    let collection = search.settlement.collection();
    round.finish_collection(simulation, collection)?;
    round.reserve_broker_capacity(simulation, collection);
    let submission = match search.settlement {
        Settlement::Queue { routing } => MarketSubmission::settled(round.settle_orders(
            simulation,
            SettlementOrders::InputQueue(InputOrders {
                count: round.count,
                routing,
            }),
        )?),
        Settlement::Observed => round.settle_observed_input(simulation)?,
        Settlement::Recovery { capacity, routing }
        | Settlement::Continuation { capacity, routing } => {
            MarketSubmission::settled(round.settle_bounded_input(simulation, capacity, routing)?)
        }
        Settlement::Full { .. } => MarketSubmission::settled(
            round.settle_orders(simulation, SettlementOrders::FullMarket)?,
        ),
    };
    round.parameters.sort_source = submission.sort_source;
    let matching = match search.settlement {
        Settlement::Continuation { capacity, .. } => MatchingState::DeviceInput { capacity },
        _ => round.complete_matching(simulation, submission.activity)?,
    };
    round.finish_commercial(simulation)?;
    round.record_feedback(simulation, FeedbackTiming::Terminal);
    simulation.retail_feedback(round.market)?;
    Ok(matching)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::{Experiment, Scenario};
    use crate::simulation::market::FreightActivity;

    #[test]
    fn lanes_with_launch_parameters_reset_their_own_good_on_gpu() -> Result<()> {
        let device = crate::simulation::tests::device(64)?;
        let scenario = Scenario::industrial(4097, 42, Experiment::Baseline)?;
        let mut simulation = Simulation::new(scenario, device)?;
        simulation.modes.freight_execution = FreightExecution::Buffered;
        simulation.modes.freight_activity = FreightActivity::Unconditional;
        [
            Phase::Opening,
            Phase::Observation,
            Phase::Proposal,
            Phase::Commitment,
            Phase::WorkPayment,
            Phase::ProvisionPurchase,
        ]
        .into_iter()
        .try_for_each(|phase| simulation.phase(phase, Trace::Discard).map(|_| ()))?;
        let goods = LaneBatch::plan(BatchPlan::Input, &simulation, Trace::Discard)
            .map(|batch| batch.goods)
            .ok_or_else(|| anyhow!("industrial input markets clear as one batch"))?;
        let tables = simulation.market.lanes.tables[BatchPlan::Input as usize]
            .as_ref()
            .ok_or_else(|| anyhow!("the input batch keeps its lane tables"))?;
        let word = exchange::market_good_word(&simulation.economy.config);
        let sources = sources(&simulation);
        let recorded = (0..goods.len())
            .map(|lane| {
                simulation
                    .device
                    .read_range(
                        &tables.views(&sources, lane)[LaneSlot::Prices as usize],
                        word,
                        1,
                    )
                    .map(|words| words[0])
            })
            .collect::<Result<Vec<_>>>()?;
        assert_eq!(
            recorded,
            goods.iter().map(|&good| good as u32).collect::<Vec<_>>()
        );
        Ok(())
    }
}
