use super::{
    BidRequest, BidTiming, FeedbackTiming, MarketRound, MatchingState, Provisioning,
    preparation::{GrainSearch, Reservation},
    settlement::SettlementOrders,
    submission::{self, MarketSubmission},
};
use crate::simulation::capabilities::Backend;
use crate::simulation::storage::flags::{ConsumerMarket, MarketFlag};
use crate::simulation::storage::tiles::Words;
use crate::simulation::system::ITEMS;
use crate::simulation::system::Members;
use crate::simulation::system::Partitioning;
use crate::simulation::system::Tiling;
use crate::{
    domain::{Good, Market, Phase, enterprise::CommercialNetworks, food::FoodIncome},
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

    fn execute(input: ControlTransfer, space: &Partitioning) {
        for group in space {
            for unit in &group {
                if Members::of(space, &unit).item == 0 {
                    input.target[flags::FAULT_WORD]
                        .fetch_or(input.source[flags::FAULT_WORD].load());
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
    }
}

fn install(simulation: &Simulation, target: &CubeTensor, source: &CubeTensor) {
    InstallControl::launch_tiled(&simulation.device, Tiling::whole(ITEMS, 1, 1), |_| {
        ControlTransferLaunch {
            target: target.buffer_arg(),
            source: source.buffer_arg(),
        }
    });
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
        Rounds,
        Consumer,
        Fuel,
    }
}

impl BatchPlan {
    fn market(self, good: Good) -> Market {
        match self {
            Self::Rounds => Market::Input(good),
            Self::Consumer | Self::Fuel => Market::Consumer(good),
        }
    }

    fn goods(self, simulation: &Simulation) -> Vec<Good> {
        let markets = simulation.scenario.goods_markets();
        match self {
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
            simulation.economy.config.commercial_networks,
            simulation.scenario.config().food.map(|food| food.income),
        ) {
            (
                Self::Rounds,
                FreightExecution::Buffered,
                CommercialNetworks::Disabled
                | CommercialNetworks::Relationships
                | CommercialNetworks::Information,
                _,
            )
            | (Self::Consumer | Self::Fuel, _, _, Some(FoodIncome::PurchasingPower)) => Some(()),
            _ => None,
        }
    }

    fn provisioning(self, requested: Provisioning) -> Provisioning {
        match self {
            Self::Rounds => Provisioning::Standard,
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

    fn collect(
        self,
        simulation: &mut Simulation,
        tables: &LaneTables,
        members: &[usize],
        searches: &[LaneSearch<'_>],
    ) -> Result<()> {
        let searches = searches.iter().collect::<Vec<_>>();
        match self {
            Self::Consumer | Self::Fuel => collect_batched(simulation, tables, members, &searches),
            Self::Rounds => STAGED_COLLECTIONS.into_iter().try_for_each(|collection| {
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
        match self.plan {
            BatchPlan::Rounds => self.clear_rounds(simulation, &mut group, trace),
            BatchPlan::Consumer | BatchPlan::Fuel => {
                self.clear_staged(simulation, &mut group, trace, provisioning)
            }
        }?;
        group.release(simulation, self.plan);
        if let BatchPlan::Consumer = self.plan {
            simulation.modes.provisioning = Provisioning::Standard;
        }
        simulation.clock.matching_round = MATCHING_ROUNDS - 1;
        Ok(())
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
                    simulation.modes.provisioning = Provisioning::Standard;
                    simulation.clock.matching_round = round;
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
                        |simulation, turn, good| {
                            open_round(simulation, good, turn.profile, trace, states[turn.lane])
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
                    simulation.modes.provisioning = provisioning;
                    simulation.clock.matching_round = round;
                    let members = stage
                        .into_iter()
                        .filter(|&lane| states[lane].searching() && round < rounds[lane])
                        .collect::<Vec<_>>();
                    let profiles = self.profiles(simulation, &members);
                    let matching = group.wave(
                        simulation,
                        self.plan,
                        &LaneTurn::aligned(&members, &profiles),
                        |simulation, turn, good| {
                            open_consumer(simulation, good, turn.profile, trace)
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
    Observed,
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
            Self::Observed => OrderCollection::InputTile,
            Self::Continuation { capacity, .. } => submission::bounded_collection(capacity),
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

#[derive(Default)]
pub(in crate::simulation) struct LaneStore {
    tables: [Option<LaneTables>; BatchPlan::ALL.len()],
    installed: Option<Vec<LaneBuffers>>,
}

#[derive(Clone, Copy)]
enum SwapScope {
    Search,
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

    fn views(&self, sources: &[&CubeTensor], lane: usize) -> Vec<CubeTensor> {
        self.slots
            .iter()
            .zip(sources)
            .map(|(slot, source)| slot.view(lane, source.meta.num_elements()))
            .collect()
    }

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
            .filter(|&slot| {
                !matches!(
                    (slot, self.slots[slot as usize].contents),
                    (
                        LaneSlot::CommercialScratch
                            | LaneSlot::CommercialPrefixes
                            | LaneSlot::CommercialControl
                            | LaneSlot::CommercialDispatches
                            | LaneSlot::CommercialAmounts,
                        Contents::Kept,
                    )
                )
            })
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

#[derive(CubeType, CubeLaunch)]
struct BroadcastInput {
    source: Box<[u32]>,
    backing: Box<[u32]>,
    stride: u32,
    lanes: u32,
}

#[derive(CubeType)]
struct BroadcastTiles {
    source: Words,
    backing: Words,
    stride: u32,
    lanes: u32,
}

#[cube]
impl BroadcastTiles {
    fn of(input: BroadcastInput) -> BroadcastTiles {
        BroadcastTiles {
            source: Words::buffer(&input.source),
            backing: Words::buffer(&input.backing),
            stride: input.stride,
            lanes: input.lanes,
        }
    }
}

struct BroadcastWords;

#[cube]
impl Kernel for BroadcastWords {
    type Input = BroadcastInput;

    fn execute(input: BroadcastInput, space: &Partitioning) {
        let mut input = BroadcastTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let index = members.item;
                if index < input.source.len() as u32 {
                    let value = input.source.get(index);
                    for lane in 0..input.lanes {
                        input.backing.set(lane * input.stride + index, value);
                    }
                }
            }
        }
    }
}

fn broadcast(device: &Device, source: &CubeTensor, backing: &LaneBacking, lanes: usize) {
    let words = source.meta.num_elements();
    if words > 0 {
        BroadcastWords::launch_tiled(
            device,
            Tiling::whole(ITEMS, words, device.workgroup),
            |_| BroadcastInputLaunch {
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
        copy_books(
            simulation,
            good,
            &simulation.economy.config.broker_table,
            &self.broker_table,
        );
        self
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
            SwapScope::Settlement => {
                self.swap_market(simulation);
                install(simulation, &simulation.economy.control, &self.control);
            }
        }
    }

    fn leave(&mut self, simulation: &mut Simulation, scope: SwapScope) {
        match scope {
            SwapScope::Search => self.swap_search(simulation),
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

fn copy_books(simulation: &Simulation, good: Good, source: &CubeTensor, target: &CubeTensor) {
    let books = exchange::route_books(&simulation.economy.config, good);
    let words = books.end - books.start;
    tensor::copy_contiguous(
        &simulation.device,
        &tensor::word_slice(source, books.start, words),
        &tensor::word_slice(target, books.start, words),
    );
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
            let mut backing = LaneBuffers::from_tensors(
                simulation,
                tables
                    .slots
                    .iter()
                    .map(|slot| slot.backing.clone())
                    .collect(),
            )?;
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
        copy_books(
            simulation,
            self.good,
            &self.buffers.broker_table,
            &simulation.economy.config.broker_table,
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
        mut open: impl FnMut(&mut Simulation, LaneTurn<'p>, Good) -> Result<LaneSearch<'p>>,
    ) -> Result<Vec<MatchingState>> {
        let searches = turns
            .iter()
            .map(|&turn| {
                let Lane { good, buffers } = &mut self.lanes[turn.lane];
                buffers.within(simulation, SwapScope::Search, |simulation| {
                    open(simulation, turn, *good)
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let members = turns.iter().map(|turn| turn.lane).collect::<Vec<_>>();
        plan.collect(simulation, &self.tables, &members, &searches)?;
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
        if let BatchPlan::Rounds = plan {
            self.lanes.iter().for_each(|lane| lane.merge(simulation));
            exchange::invalidate_topology_everywhere(simulation);
        }
        simulation.market.lanes.tables[plan as usize] = Some(self.tables);
    }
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
        Settlement::Observed => round.settle_observed_input(simulation)?,
        Settlement::Continuation { capacity, routing } => {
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

    fn batched_markets(networks: CommercialNetworks) -> Result<Vec<Market>> {
        let mut config = Scenario::industrial(4097, 42, Experiment::Baseline)?
            .config()
            .clone();
        config.commercial_networks = networks;
        let scenario = Scenario::new(config)?;
        let markets = scenario.goods_markets();
        let mut simulation = Simulation::new(scenario, crate::simulation::tests::device(64)?)?;
        simulation.modes.freight_execution = FreightExecution::Buffered;
        let batches = Batches::plan(&simulation, Trace::Discard);
        Ok(markets
            .into_iter()
            .filter(|&market| !matches!(batches.action(market), BatchAction::Market))
            .collect())
    }

    #[test]
    fn paid_brokerage_clears_input_markets_one_at_a_time_on_gpu() -> Result<()> {
        let batched = batched_markets(CommercialNetworks::Enabled)?;
        assert!(
            batched
                .iter()
                .all(|market| !matches!(market, Market::Input(_))),
            "brokers commit labor shared across goods, so input lanes cannot allocate it concurrently: {batched:?}"
        );
        assert!(
            batched
                .iter()
                .any(|market| matches!(market, Market::Consumer(_))),
            "consumer lanes still batch: {batched:?}"
        );
        Ok(())
    }

    #[test]
    fn relationship_networks_batch_coal_and_wood_input_rounds_on_gpu() -> Result<()> {
        let batched = batched_markets(CommercialNetworks::Relationships)?;
        assert!(batched.contains(&Market::Input(Good::Coal)), "{batched:?}");
        assert!(batched.contains(&Market::Input(Good::Wood)), "{batched:?}");
        Ok(())
    }
}
