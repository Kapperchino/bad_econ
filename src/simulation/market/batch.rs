use super::{
    FeedbackTiming, InputOrders, MarketRound, Provisioning,
    preparation::{GrainSearch, Reservation},
    settlement::SettlementOrders,
    submission::{self, MarketSubmission},
};
use crate::{
    domain::{Good, Market, Phase},
    simulation::{
        Device, Simulation, Trace,
        economy::{
            EconomyStage,
            market::{
                farm_offers::{BidRound, CommercialOrders, SellerDirectory},
                orders::{self, SearchBuffers},
                search::{self, OrderCollection, exchange},
            },
            parameters::MarketClock,
            policy::MATCHING_ROUNDS,
            transport::railway::RouteAvailability,
        },
        economy::configuration::LaneTable,
        gpu::{
            lanes::{LaneMode, LaneSlot},
            tensor,
        },
        market::{FreightExecution, MarketExecution},
        runtime::profiling::MarketProfile,
        settlement::ResourceSelection,
        storage::flags,
        system::AsBufferArg,
    },
};
use crate::simulation::storage::flags::{ConsumerMarket, MarketFlag};
use anyhow::{Result, anyhow};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

const LANE_ALIGNMENT: usize = 64;

#[cube(launch)]
fn install_control(target: &[Atomic<u32>], source: &[Atomic<u32>]) {
    if ABSOLUTE_POS == 0 {
        target[flags::FAULT_WORD].fetch_or(source[flags::FAULT_WORD].load());
        for word in comptime!([
            flags::CONSTRUCTED_EVENTS_WORD,
            orders::LATCH_WORD,
            orders::RANGE_SLOTS_WORD,
            orders::SEARCHES_WORD,
            orders::PREPARATION_ACTORS_WORD,
            orders::WIDE_ORDERS_WORD,
            search::MINIMUM_QUOTE_WORD,
            search::GRAIN_FIRMS_WORD,
            search::UNMATCHED_WORD,
            orders::BREAD_FILLED_WORD
        ]) {
            target[word].store(source[word].load());
        }
    }
}

fn install(simulation: &Simulation, target: &CubeTensor, source: &CubeTensor) {
    install_control::launch(
        &simulation.device.client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(1),
        target.buffer_arg(),
        source.buffer_arg(),
    );
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum BatchRole {
    Lead,
    Member,
    Outside,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum BatchKind {
    SingleRound,
    MultiRound,
    Consumer,
    Fuel(Provisioning),
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum BatchAction {
    Clear(BatchKind),
    Skip,
    Market,
}

pub(super) struct Batches {
    single: Option<InputBatch>,
    rounds: Option<RoundBatch>,
    consumers: Option<ConsumerBatch>,
    fuel: Option<FuelBatch>,
}

impl Batches {
    pub(super) fn plan(simulation: &Simulation, trace: Trace) -> Self {
        Self {
            single: InputBatch::plan(simulation, trace),
            rounds: RoundBatch::plan(simulation, trace),
            consumers: ConsumerBatch::plan(simulation, trace),
            fuel: FuelBatch::plan(simulation, trace),
        }
    }

    pub(super) fn action(&self, market: Market, provisioning: Provisioning) -> BatchAction {
        let single = self
            .single
            .as_ref()
            .map_or(BatchRole::Outside, |batch| batch.role(market));
        let rounds = self
            .rounds
            .as_ref()
            .map_or(BatchRole::Outside, |batch| batch.role(market));
        let consumer = self
            .consumers
            .as_ref()
            .map_or(BatchRole::Outside, |batch| batch.role(market));
        let fuel = self
            .fuel
            .as_ref()
            .map_or(BatchRole::Outside, |batch| batch.role(market));
        match (single, rounds, consumer, fuel) {
            (BatchRole::Lead, _, _, _) => BatchAction::Clear(BatchKind::SingleRound),
            (_, BatchRole::Lead, _, _) => BatchAction::Clear(BatchKind::MultiRound),
            (_, _, BatchRole::Lead, _) => BatchAction::Clear(BatchKind::Consumer),
            (_, _, _, BatchRole::Lead) => BatchAction::Clear(BatchKind::Fuel(provisioning)),
            (BatchRole::Member, _, _, _)
            | (_, BatchRole::Member, _, _)
            | (_, _, BatchRole::Member, _)
            | (_, _, _, BatchRole::Member) => BatchAction::Skip,
            _ => BatchAction::Market,
        }
    }

    pub(super) fn clear(&self, kind: BatchKind, simulation: &mut Simulation, trace: Trace) -> Result<()> {
        match (kind, &self.single, &self.rounds) {
            (BatchKind::SingleRound, Some(batch), _) => batch.clear(simulation, trace),
            (BatchKind::MultiRound, _, Some(batch)) => batch.clear(simulation, trace),
            (BatchKind::Consumer, _, _) => self
                .consumers
                .as_ref()
                .map_or(Ok(()), |batch| batch.clear(simulation, trace)),
            (BatchKind::Fuel(provisioning), _, _) => self
                .fuel
                .as_ref()
                .map_or(Ok(()), |batch| batch.clear(simulation, trace, provisioning)),
            _ => Ok(()),
        }
    }
}

pub(super) struct InputBatch {
    goods: Vec<Good>,
}

impl InputBatch {
    pub(super) fn plan(simulation: &Simulation, trace: Trace) -> Option<Self> {
        let networks = simulation.config.commercial_networks;
        let goods = simulation
            .scenario
            .goods_markets()
            .into_iter()
            .filter_map(|market| match market {
                Market::Input(good)
                    if exchange::SellerRecovery::for_market(
                        networks,
                        market,
                        simulation.matching_rounds(market),
                    ) == exchange::SellerRecovery::Collect =>
                {
                    Some(good)
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        match (
            trace,
            &simulation.device.cube,
            simulation.freight_execution,
            simulation.market_execution,
            simulation.metadata.actors.len(),
            goods.len(),
        ) {
            (
                Trace::Discard,
                cubecl::Device::Metal(_),
                FreightExecution::Buffered,
                MarketExecution::Grouped,
                4096..=262_144,
                2..,
            ) => Some(Self { goods }),
            _ => None,
        }
    }

    pub(super) fn role(&self, market: Market) -> BatchRole {
        match market {
            Market::Input(good) if self.goods.first() == Some(&good) => BatchRole::Lead,
            Market::Input(good) if self.goods.contains(&good) => BatchRole::Member,
            _ => BatchRole::Outside,
        }
    }

    pub(super) fn clear(&self, simulation: &mut Simulation, trace: Trace) -> Result<()> {
        let tables = LaneTables::fitted(
            simulation.lanes.tables.take(),
            &simulation.device,
            self.goods.len(),
            &sources(simulation),
        );
        tables.broadcast(simulation);
        let mut lanes = self
            .goods
            .iter()
            .enumerate()
            .map(|(index, &good)| Lane::new(simulation, &tables, index, good))
            .collect::<Result<Vec<_>>>()?;
        let profiles = self.profiles(simulation);
        let searches = lanes
            .iter_mut()
            .zip(&profiles)
            .map(|(lane, profile)| lane.search(simulation, profile, trace))
            .collect::<Result<Vec<_>>>()?;
        let everyone = (0..lanes.len()).collect::<Vec<_>>();
        collect_batched(
            simulation,
            &tables,
            &everyone,
            &searches.iter().collect::<Vec<_>>(),
            Reservation::Deferred,
        )?;
        lanes
            .iter_mut()
            .zip(searches)
            .try_for_each(|(lane, search)| lane.settle(simulation, search))?;
        let retries = lanes
            .iter_mut()
            .map(|lane| lane.pending(simulation))
            .collect::<Result<Vec<_>>>()?;
        let recovery_profiles = self.profiles(simulation);
        let recoveries = lanes
            .iter_mut()
            .enumerate()
            .zip(retries)
            .zip(&recovery_profiles)
            .filter(|((_, retries), _)| *retries > 0)
            .map(|(((index, lane), retries), profile)| {
                lane.recover(simulation, profile, trace, retries, retries)
                    .map(|search| (index, search))
            })
            .collect::<Result<Vec<_>>>()?;
        let (recovering, recovery_searches): (Vec<usize>, Vec<LaneSearch<'_>>) =
            recoveries.into_iter().unzip();
        [
            OrderCollection::InputTile,
            OrderCollection::InputQueue,
            OrderCollection::Bitmap,
        ]
        .into_iter()
        .try_for_each(|collection| {
            let (members, searches): (Vec<usize>, Vec<&LaneSearch<'_>>) = recovering
                .iter()
                .zip(&recovery_searches)
                .filter(|(_, search)| search.settlement.collection() == collection)
                .map(|(&member, search)| (member, search))
                .unzip();
            collect_batched(
                simulation,
                &tables,
                &members,
                &searches,
                Reservation::Deferred,
            )
        })?;
        recovering
            .into_iter()
            .zip(recovery_searches)
            .try_for_each(|(index, search)| lanes[index].settle(simulation, search))?;
        lanes.iter().for_each(|lane| lane.merge(simulation));
        exchange::invalidate_topology_everywhere(simulation);
        simulation.lanes.tables = Some(tables);
        simulation.matching_round = MATCHING_ROUNDS - 1;
        profiles
            .into_iter()
            .chain(recovery_profiles)
            .zip(self.goods.iter().chain(&self.goods))
            .try_for_each(|(profile, &good)| {
                simulation.readback_bytes += profile.resolve(
                    Market::Input(good),
                    simulation.matching_round,
                    &simulation.config,
                    &simulation.control,
                )?;
                Ok(())
            })
    }

    fn profiles(&self, simulation: &Simulation) -> Vec<MarketProfile> {
        self.goods
            .iter()
            .map(|&good| MarketProfile::new(&simulation.device, simulation.day + 1, Market::Input(good)))
            .collect()
    }
}

#[derive(Clone, Copy)]
enum Settlement {
    Queue { routing: RouteAvailability },
    Observed,
    Bounded { capacity: usize, routing: RouteAvailability },
    Full { collection: OrderCollection },
}

impl Settlement {
    fn collection(self) -> OrderCollection {
        match self {
            Self::Queue { .. } => OrderCollection::InputQueue,
            Self::Observed => OrderCollection::InputTile,
            Self::Bounded { capacity, .. } => submission::bounded_collection(capacity),
            Self::Full { collection } => collection,
        }
    }
}

struct LaneSearch<'p> {
    round: MarketRound<'p>,
    settlement: Settlement,
    grain: GrainSearch,
}

#[derive(Default)]
pub(in crate::simulation) struct LaneStore {
    tables: Option<LaneTables>,
    round_tables: Option<LaneTables>,
    consumer_tables: Option<LaneTables>,
    fuel_tables: Option<LaneTables>,
    installed: Option<Vec<LaneBuffers>>,
}

impl Simulation {
    pub(super) fn each_lane(
        &mut self,
        mut operation: impl FnMut(&mut Simulation) -> Result<()>,
    ) -> Result<()> {
        match self.lanes.installed.take() {
            None => operation(self),
            Some(mut lanes) => {
                let batched = self.config.lanes.clone();
                self.config.lanes = crate::simulation::economy::configuration::LaneTable {
                    mode: LaneMode::Single,
                    ..batched.clone()
                };
                let result = lanes.iter_mut().try_for_each(|lane| {
                    lane.swap_search(self);
                    let outcome = operation(self);
                    lane.swap_search(self);
                    outcome
                });
                self.config.lanes = batched;
                self.lanes.installed = Some(lanes);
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

#[cube(launch)]
fn broadcast_words(source: &[u32], backing: &mut [u32], stride: u32, lanes: u32) {
    let index = ABSOLUTE_POS as u32;
    if index < source.len() as u32 {
        let value = source[index as usize];
        for lane in 0..lanes {
            backing[(lane * stride + index) as usize] = value;
        }
    }
}

fn broadcast(device: &Device, source: &CubeTensor, backing: &LaneBacking, lanes: usize) {
    let words = source.meta.num_elements();
    if words > 0 {
        broadcast_words::launch(
            &device.client,
            device.count(words),
            CubeDim::new_1d(device.workgroup),
            source.buffer_arg(),
            backing.backing.buffer_arg(),
            backing.stride as u32,
            lanes as u32,
        );
    }
}

fn sources(simulation: &Simulation) -> Vec<&CubeTensor> {
    let mut tensors = vec![
        &simulation.control,
        &simulation.work.proposals,
        &simulation.work.scratch,
        &simulation.searches.requests,
        &simulation.searches.successes,
        &simulation.searches.dispatches,
        &simulation.spatial,
        &simulation.config.price_table,
        &simulation.config.market_table,
        &simulation.config.broker_table,
    ];
    tensors.extend(simulation.config.commercial_orders.tensors());
    tensors.extend(simulation.config.producer_orders.tensors());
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
            producer_orders: simulation.config.producer_orders.with_tensors([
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
        std::mem::swap(&mut self.proposals, &mut simulation.work.proposals);
        std::mem::swap(&mut self.scratch, &mut simulation.work.scratch);
        std::mem::swap(&mut self.searches, &mut simulation.searches);
        std::mem::swap(&mut self.spatial, &mut simulation.spatial);
        std::mem::swap(&mut self.price_table, &mut simulation.config.price_table);
        std::mem::swap(&mut self.market_table, &mut simulation.config.market_table);
        std::mem::swap(&mut self.broker_table, &mut simulation.config.broker_table);
        std::mem::swap(
            &mut self.commercial_orders,
            &mut simulation.config.commercial_orders,
        );
        std::mem::swap(
            &mut self.producer_orders,
            &mut simulation.config.producer_orders,
        );
    }

    fn swap_search(&mut self, simulation: &mut Simulation) {
        self.swap_market(simulation);
        std::mem::swap(&mut self.control, &mut simulation.control);
    }
}

fn own_brokers(simulation: &Simulation, good: Good, target: CubeTensor) -> CubeTensor {
    let source = &simulation.config.broker_table;
    let own = exchange::route_books(&simulation.config, good);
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
        let prefix = exchange::route_books(&simulation.config, Good::Grain).start;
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
                broadcast(device, sources[slot as usize], &self.slots[slot as usize], self.lanes)
            });
        broadcast(
            device,
            &tensor::word_slice(sources[LaneSlot::Brokers as usize], 0, prefix),
            &self.slots[LaneSlot::Brokers as usize],
            self.lanes,
        );
    }
}

fn collect_batched(
    simulation: &mut Simulation,
    tables: &LaneTables,
    members: &[usize],
    searches: &[&LaneSearch<'_>],
    reservation: Reservation,
) -> Result<()> {
    let mut groups: Vec<CollectGroup> = Vec::new();
    members.iter().zip(searches).for_each(|(&member, search)| {
        let key = CollectGroup::of(member, search);
        if !groups.contains(&key) {
            groups.push(key);
        }
    });
    groups.into_iter().try_for_each(|key| {
        let (group, grouped): (Vec<usize>, Vec<&LaneSearch<'_>>) = members
            .iter()
            .zip(searches)
            .filter(|&(&member, search)| CollectGroup::of(member, search) == key)
            .map(|(&member, search)| (member, *search))
            .unzip();
        collect_group(simulation, tables, &group, &grouped, reservation)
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
    reservation: Reservation,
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
            backing.swap_search(simulation);
            let previous = std::mem::replace(
                &mut simulation.config.lanes,
                LaneTable::batched(table, members.len() as u32),
            );
            simulation.lanes.installed = Some(views);
            let collected = template.round.collect_orders(
                simulation,
                template.settlement.collection(),
                reservation,
                template.grain,
            );
            simulation.lanes.installed = None;
            simulation.config.lanes = previous;
            backing.swap_search(simulation);
            collected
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
    fn search<'p>(
        &mut self,
        simulation: &mut Simulation,
        profile: &'p MarketProfile,
        trace: Trace,
    ) -> Result<LaneSearch<'p>> {
        self.buffers.swap_search(simulation);
        let search = open(simulation, self.good, profile, trace);
        self.buffers.swap_search(simulation);
        search
    }

    fn recover<'p>(
        &mut self,
        simulation: &mut Simulation,
        profile: &'p MarketProfile,
        trace: Trace,
        retries: usize,
        capacity: usize,
    ) -> Result<LaneSearch<'p>> {
        self.buffers.swap_search(simulation);
        let search = recovery(simulation, self.good, profile, trace, retries, capacity);
        self.buffers.swap_search(simulation);
        search
    }

    fn settle(&mut self, simulation: &mut Simulation, search: LaneSearch<'_>) -> Result<()> {
        let good = self.good;
        self.settling(simulation, |simulation| settle(simulation, good, search))
    }

    fn settling<T>(
        &mut self,
        simulation: &mut Simulation,
        operation: impl FnOnce(&mut Simulation) -> Result<T>,
    ) -> Result<T> {
        self.buffers.swap_market(simulation);
        install(simulation, &simulation.control, &self.buffers.control);
        let settled = operation(simulation);
        install(simulation, &self.buffers.control, &simulation.control);
        self.buffers.swap_market(simulation);
        settled
    }

    fn searching<T>(
        &mut self,
        simulation: &mut Simulation,
        operation: impl FnOnce(&mut Simulation) -> Result<T>,
    ) -> Result<T> {
        self.buffers.swap_search(simulation);
        let searched = operation(simulation);
        self.buffers.swap_search(simulation);
        searched
    }

    fn pending(&mut self, simulation: &mut Simulation) -> Result<usize> {
        self.buffers.swap_market(simulation);
        let pending = exchange::pending_seller_retries(simulation);
        self.buffers.swap_market(simulation);
        pending
    }

    fn merge(&self, simulation: &Simulation) {
        let range = exchange::route_books(&simulation.config, self.good);
        let words = range.end - range.start;
        tensor::copy_contiguous(
            &simulation.device,
            &tensor::word_slice(&self.buffers.broker_table, range.start, words),
            &tensor::word_slice(&simulation.config.broker_table, range.start, words),
        );
    }
}

fn open<'p>(
    simulation: &mut Simulation,
    good: Good,
    profile: &'p MarketProfile,
    trace: Trace,
) -> Result<LaneSearch<'p>> {
    let market = Market::Input(good);
    simulation.provisioning = Provisioning::Standard;
    simulation.matching_round = 0;
    if let Some(sellers) = SellerDirectory::for_market(
        simulation.config.commercial_networks,
        market,
        simulation.config.home_mode,
    ) {
        let parameters = simulation.parameters(
            Phase::ProvisionPurchase,
            market,
            0,
            simulation.metadata.actors.len(),
        )?;
        simulation.config.producer_orders.collect(
            simulation.gpu(),
            &simulation.spatial,
            &simulation.control,
            &parameters,
            BidRound::Open,
            sellers,
        );
    }
    let mut round = MarketRound::new(simulation, market, Phase::ProvisionPurchase, trace, profile)?;
    round.initialize(simulation);
    round.parameters.clock = round.clock(simulation, simulation.market_replay);
    let routing = simulation.config.railway.route_availability();
    let (round, settlement) = match (round.parameters.clock, routing) {
        (MarketClock::Device, RouteAvailability::Dormant) => (
            MarketRound {
                resources: ResourceSelection::RoutedInputs,
                ..round
            },
            Settlement::Queue { routing },
        ),
        _ => (round, Settlement::Observed),
    };
    let grain = round.prepare_supply(simulation, settlement.collection())?;
    Ok(LaneSearch {
        round,
        settlement,
        grain,
    })
}

fn recovery<'p>(
    simulation: &mut Simulation,
    good: Good,
    profile: &'p MarketProfile,
    trace: Trace,
    retries: usize,
    capacity: usize,
) -> Result<LaneSearch<'p>> {
    let market = Market::Input(good);
    exchange::schedule_seller_retries(simulation, retries);
    simulation.matching_round = 1;
    let mut round = MarketRound::new(simulation, market, Phase::ProvisionPurchase, trace, profile)?;
    round.initialize(simulation);
    round.parameters.clock = round.clock(simulation, simulation.market_replay);
    let routing = simulation.config.railway.route_availability();
    let (round, settlement) = match round.parameters.clock {
        MarketClock::Device => (
            MarketRound {
                resources: ResourceSelection::RoutedInputs,
                ..round
            },
            Settlement::Bounded {
                capacity: submission::input_capacity(capacity, round.count),
                routing,
            },
        ),
        MarketClock::Scalars => (round, Settlement::Observed),
    };
    let grain = round.prepare_supply(simulation, settlement.collection())?;
    Ok(LaneSearch {
        round,
        settlement,
        grain,
    })
}

fn settle(simulation: &mut Simulation, good: Good, search: LaneSearch<'_>) -> Result<()> {
    let mut round = search.round;
    round.finish_collection(simulation, search.settlement.collection())?;
    round.reserve_broker_capacity(simulation, search.settlement.collection());
    let submission = match search.settlement {
        Settlement::Queue { routing } => MarketSubmission::settled(round.settle_orders(
            simulation,
            SettlementOrders::InputQueue(InputOrders {
                count: round.count,
                routing,
            }),
        )?),
        Settlement::Observed => round.settle_observed_input(simulation)?,
        Settlement::Bounded { capacity, routing } => MarketSubmission::settled(
            round.settle_bounded_input(simulation, capacity, routing)?,
        ),
        Settlement::Full { .. } => {
            MarketSubmission::settled(round.settle_orders(simulation, SettlementOrders::FullMarket)?)
        }
    };
    round.parameters.sort_source = submission.sort_source;
    round.complete_matching(simulation, submission.activity)?;
    round.finish_commercial(simulation)?;
    round.record_feedback(simulation, FeedbackTiming::Terminal);
    retail_feedback(simulation, Market::Input(good))
}

fn retail_feedback(simulation: &Simulation, market: Market) -> Result<()> {
    let parameters = simulation.parameters(
        Phase::ProvisionPurchase,
        market,
        0,
        simulation.metadata.actors.len(),
    )?;
    simulation.feedback_operation(
        EconomyStage::RetailOrders,
        simulation.metadata.actors.len() - simulation.config.first_firm as usize,
        &parameters,
    );
    Ok(())
}


#[derive(Clone, Copy)]
enum RoundState {
    Opening,
    Continuing { capacity: usize },
    Exhausted,
}

impl RoundState {
    fn after(self, matching: super::MatchingState) -> Self {
        match (self, matching) {
            (_, super::MatchingState::DeviceInput { capacity }) => Self::Continuing { capacity },
            (Self::Continuing { capacity }, super::MatchingState::Searching) => {
                Self::Continuing { capacity }
            }
            _ => Self::Exhausted,
        }
    }
}

pub(super) struct RoundBatch {
    goods: Vec<Good>,
}

impl RoundBatch {
    pub(super) fn plan(simulation: &Simulation, trace: Trace) -> Option<Self> {
        let goods = simulation
            .scenario
            .goods_markets()
            .into_iter()
            .filter_map(|market| match market {
                Market::Input(good @ (Good::Coal | Good::Wood))
                    if simulation.matching_rounds(market) == MATCHING_ROUNDS =>
                {
                    Some(good)
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        match (
            trace,
            &simulation.device.cube,
            simulation.freight_execution,
            simulation.market_execution,
            simulation.metadata.actors.len(),
            goods.len(),
        ) {
            (
                Trace::Discard,
                cubecl::Device::Metal(_),
                FreightExecution::Buffered,
                MarketExecution::Grouped,
                4096..=262_144,
                2..,
            ) => Some(Self { goods }),
            _ => None,
        }
    }

    pub(super) fn role(&self, market: Market) -> BatchRole {
        match market {
            Market::Input(good) if self.goods.first() == Some(&good) => BatchRole::Lead,
            Market::Input(good) if self.goods.contains(&good) => BatchRole::Member,
            _ => BatchRole::Outside,
        }
    }

    pub(super) fn clear(&self, simulation: &mut Simulation, trace: Trace) -> Result<()> {
        let tables = LaneTables::fitted(
            simulation.lanes.round_tables.take(),
            &simulation.device,
            self.goods.len(),
            &sources(simulation),
        );
        tables.broadcast(simulation);
        let mut lanes = self
            .goods
            .iter()
            .enumerate()
            .map(|(index, &good)| Lane::new(simulation, &tables, index, good))
            .collect::<Result<Vec<_>>>()?;
        let mut states = vec![RoundState::Opening; lanes.len()];
        let rounds = simulation.matching_rounds(Market::Input(self.goods[0]));
        (0..rounds).try_for_each(|round| -> Result<()> {
            simulation.provisioning = Provisioning::Standard;
            simulation.matching_round = round;
            let profiles = self.profiles(simulation);
            let active = states
                .iter()
                .enumerate()
                .filter(|(_, state)| !matches!(state, RoundState::Exhausted))
                .map(|(index, _)| index)
                .collect::<Vec<_>>();
            let searches = active
                .iter()
                .map(|&index| {
                    let good = lanes[index].good;
                    let state = states[index];
                    let profile = &profiles[index];
                    lanes[index].searching(simulation, |simulation| {
                        open_round(simulation, good, profile, trace, state)
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            [
                OrderCollection::InputTile,
                OrderCollection::InputQueue,
                OrderCollection::Bitmap,
            ]
            .into_iter()
            .try_for_each(|collection| {
                let (members, grouped): (Vec<usize>, Vec<&LaneSearch<'_>>) = active
                    .iter()
                    .zip(&searches)
                    .filter(|(_, search)| search.settlement.collection() == collection)
                    .map(|(&member, search)| (member, search))
                    .unzip();
                collect_batched(
                    simulation,
                    &tables,
                    &members,
                    &grouped,
                    Reservation::Deferred,
                )
            })?;
            active.iter().zip(searches).try_for_each(|(&index, search)| {
                let matching = lanes[index]
                    .settling(simulation, |simulation| settle_round(simulation, search))?;
                states[index] = states[index].after(matching);
                Ok::<(), anyhow::Error>(())
            })?;
            resolve_profiles(simulation, &active, profiles, |index| Market::Input(self.goods[index]))
        })?;
        lanes.iter().for_each(|lane| lane.merge(simulation));
        exchange::invalidate_topology_everywhere(simulation);
        simulation.lanes.round_tables = Some(tables);
        simulation.matching_round = MATCHING_ROUNDS - 1;
        Ok(())
    }

    fn profiles(&self, simulation: &Simulation) -> Vec<MarketProfile> {
        self.goods
            .iter()
            .map(|&good| MarketProfile::new(&simulation.device, simulation.day + 1, Market::Input(good)))
            .collect()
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
    let sellers = SellerDirectory::for_market(
        simulation.config.commercial_networks,
        market,
        simulation.config.home_mode,
    );
    let routing = simulation.config.railway.route_availability();
    let (round, settlement, bids) = match state {
        RoundState::Continuing { capacity } => {
            let mut round =
                MarketRound::new(simulation, market, Phase::ProvisionPurchase, Trace::Discard, profile)?;
            crate::simulation::economy::market::MarketStart::ContinueInput
                .launch(simulation.market_buffers(), &round.parameters);
            round.parameters.clock = MarketClock::Device;
            round.resources = ResourceSelection::RoutedInputs;
            (round, Settlement::Bounded { capacity, routing }, BidRound::Continue)
        }
        _ => {
            let mut round = MarketRound::new(simulation, market, Phase::ProvisionPurchase, trace, profile)?;
            round.initialize(simulation);
            round.parameters.clock = round.clock(simulation, simulation.market_replay);
            (round, Settlement::Observed, BidRound::Open)
        }
    };
    if let Some(sellers) = sellers {
        let parameters = match bids {
            BidRound::Open => simulation.parameters(
                Phase::ProvisionPurchase,
                market,
                0,
                simulation.metadata.actors.len(),
            )?,
            BidRound::Continue => round.parameters,
        };
        simulation.config.producer_orders.collect(
            simulation.gpu(),
            &simulation.spatial,
            &simulation.control,
            &parameters,
            bids,
            sellers,
        );
    }
    let grain = round.prepare_supply(simulation, settlement.collection())?;
    Ok(LaneSearch {
        round,
        settlement,
        grain,
    })
}

fn settle_round(simulation: &mut Simulation, search: LaneSearch<'_>) -> Result<super::MatchingState> {
    let mut round = search.round;
    round.finish_collection(simulation, search.settlement.collection())?;
    round.reserve_broker_capacity(simulation, search.settlement.collection());
    let (submission, continuing) = match search.settlement {
        Settlement::Bounded { capacity, routing } => (
            MarketSubmission::settled(round.settle_bounded_input(simulation, capacity, routing)?),
            Some(capacity),
        ),
        Settlement::Queue { routing } => (
            MarketSubmission::settled(round.settle_orders(
                simulation,
                SettlementOrders::InputQueue(InputOrders {
                    count: round.count,
                    routing,
                }),
            )?),
            None,
        ),
        Settlement::Observed => (round.settle_observed_input(simulation)?, None),
        Settlement::Full { .. } => (
            MarketSubmission::settled(round.settle_orders(simulation, SettlementOrders::FullMarket)?),
            None,
        ),
    };
    round.parameters.sort_source = submission.sort_source;
    let matching = match continuing {
        Some(capacity) => super::MatchingState::DeviceInput { capacity },
        None => round.complete_matching(simulation, submission.activity)?,
    };
    round.finish_commercial(simulation)?;
    round.record_feedback(simulation, FeedbackTiming::Terminal);
    retail_feedback(simulation, round.market)?;
    Ok(matching)
}

pub(super) struct ConsumerBatch {
    goods: Vec<Good>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LaneActivity {
    Searching,
    Exhausted,
}

impl ConsumerBatch {
    fn plan(simulation: &Simulation, trace: Trace) -> Option<Self> {
        let goods = simulation
            .scenario
            .goods_markets()
            .into_iter()
            .filter_map(|market| match (market, MarketFlag::from(market)) {
                (Market::Consumer(Good::Bread), _) => None,
                (Market::Consumer(good), MarketFlag::Consumer(ConsumerMarket::Other | ConsumerMarket::Luxury)) => {
                    Some(good)
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        match (
            trace,
            &simulation.device.cube,
            simulation.market_execution,
            simulation.metadata.actors.len(),
            goods.len(),
            simulation.scenario.config().food.map(|food| food.income),
        ) {
            (
                Trace::Discard,
                cubecl::Device::Metal(_),
                MarketExecution::Grouped,
                4096..=262_144,
                2..,
                Some(crate::domain::food::FoodIncome::PurchasingPower),
            ) => Some(Self { goods }),
            _ => None,
        }
    }

    fn stages(&self) -> Vec<Vec<usize>> {
        [ConsumerMarket::Other, ConsumerMarket::Luxury]
            .into_iter()
            .map(|group| {
                (0..self.goods.len())
                    .filter(|&index| {
                        MarketFlag::from(Market::Consumer(self.goods[index]))
                            == MarketFlag::Consumer(group)
                    })
                    .collect::<Vec<_>>()
            })
            .filter(|stage| !stage.is_empty())
            .collect()
    }

    fn role(&self, market: Market) -> BatchRole {
        match market {
            Market::Consumer(good) if self.goods.first() == Some(&good) => BatchRole::Lead,
            Market::Consumer(good) if self.goods.contains(&good) => BatchRole::Member,
            _ => BatchRole::Outside,
        }
    }

    fn clear(&self, simulation: &mut Simulation, trace: Trace) -> Result<()> {
        let tables = LaneTables::fitted(
            simulation.lanes.consumer_tables.take(),
            &simulation.device,
            self.goods.len(),
            &sources(simulation),
        );
        tables.broadcast(simulation);
        let mut lanes = self
            .goods
            .iter()
            .enumerate()
            .map(|(index, &good)| Lane::new(simulation, &tables, index, good))
            .collect::<Result<Vec<_>>>()?;
        let provisioning = Provisioning::Nonfuel {
            reserves: crate::simulation::economy::market::search::ConsumerReserves::Capture,
        };
        let rounds = self
            .goods
            .iter()
            .map(|&good| provisioning.rounds(simulation.matching_rounds(Market::Consumer(good))))
            .collect::<Vec<_>>();
        let mut activity = vec![LaneActivity::Searching; lanes.len()];
        let deepest = rounds.iter().copied().max().unwrap_or(0);
        let schedule = self
            .stages()
            .into_iter()
            .flat_map(|stage| (0..deepest).map(move |round| (stage.clone(), round)))
            .collect::<Vec<_>>();
        schedule.into_iter().try_for_each(|(stage, round)| -> Result<()> {
            simulation.provisioning = provisioning;
            simulation.matching_round = round;
            let members = stage
                .into_iter()
                .filter(|&index| activity[index] == LaneActivity::Searching && round < rounds[index])
                .collect::<Vec<_>>();
            let profiles = members
                .iter()
                .map(|&index| {
                    MarketProfile::new(
                        &simulation.device,
                        simulation.day + 1,
                        Market::Consumer(self.goods[index]),
                    )
                })
                .collect::<Vec<_>>();
            let searches = members
                .iter()
                .zip(&profiles)
                .map(|(&index, profile)| {
                    let good = lanes[index].good;
                    lanes[index].searching(simulation, |simulation| {
                        open_consumer(simulation, good, profile, trace)
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            collect_batched(
                simulation,
                &tables,
                &members,
                &searches.iter().collect::<Vec<_>>(),
                Reservation::Deferred,
            )?;
            members.iter().zip(searches).try_for_each(|(&index, search)| {
                let matching = lanes[index]
                    .settling(simulation, |simulation| settle_round(simulation, search))?;
                activity[index] = match matching {
                    super::MatchingState::Searching => LaneActivity::Searching,
                    _ => LaneActivity::Exhausted,
                };
                Ok::<(), anyhow::Error>(())
            })?;
            resolve_profiles(simulation, &members, profiles, |index| {
                Market::Consumer(self.goods[index])
            })
        })?;
        simulation.lanes.consumer_tables = Some(tables);
        simulation.provisioning = Provisioning::Standard;
        simulation.matching_round = MATCHING_ROUNDS - 1;
        Ok(())
    }
}

fn open_consumer<'p>(
    simulation: &mut Simulation,
    good: Good,
    profile: &'p MarketProfile,
    trace: Trace,
) -> Result<LaneSearch<'p>> {
    let market = Market::Consumer(good);
    let mut round = MarketRound::new(simulation, market, Phase::ProvisionPurchase, trace, profile)?;
    round.initialize(simulation);
    round.parameters.clock = round.clock(simulation, simulation.market_replay);
    let collection = round.order_collection(simulation);
    let grain = round.prepare_supply(simulation, collection)?;
    Ok(LaneSearch {
        round,
        settlement: Settlement::Full { collection },
        grain,
    })
}

fn resolve_profiles(
    simulation: &mut Simulation,
    members: &[usize],
    profiles: Vec<MarketProfile>,
    market: impl Fn(usize) -> Market,
) -> Result<()> {
    members.iter().zip(profiles).try_for_each(|(&index, profile)| {
        simulation.readback_bytes += profile.resolve(
            market(index),
            simulation.matching_round,
            &simulation.config,
            &simulation.control,
        )?;
        Ok(())
    })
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

pub(super) struct FuelBatch {
    goods: [Good; 2],
}

impl FuelBatch {
    fn plan(simulation: &Simulation, trace: Trace) -> Option<Self> {
        let markets = simulation.scenario.goods_markets();
        let goods = [Good::Coal, Good::Wood];
        match (
            trace,
            &simulation.device.cube,
            simulation.market_execution,
            simulation.metadata.actors.len(),
            goods
                .iter()
                .all(|&good| markets.contains(&Market::Consumer(good))),
            simulation.scenario.config().food.map(|food| food.income),
        ) {
            (
                Trace::Discard,
                cubecl::Device::Metal(_),
                MarketExecution::Grouped,
                4096..=262_144,
                true,
                Some(crate::domain::food::FoodIncome::PurchasingPower),
            ) => Some(Self { goods }),
            _ => None,
        }
    }

    fn role(&self, market: Market) -> BatchRole {
        match market {
            Market::Consumer(good) if good == self.goods[0] => BatchRole::Lead,
            Market::Consumer(good) if good == self.goods[1] => BatchRole::Member,
            _ => BatchRole::Outside,
        }
    }

    fn clear(&self, simulation: &mut Simulation, trace: Trace, provisioning: Provisioning) -> Result<()> {
        let tables = LaneTables::fitted(
            simulation.lanes.fuel_tables.take(),
            &simulation.device,
            self.goods.len(),
            &sources(simulation),
        );
        tables.broadcast(simulation);
        let mut lanes = self
            .goods
            .iter()
            .enumerate()
            .map(|(index, &good)| Lane::new(simulation, &tables, index, good))
            .collect::<Result<Vec<_>>>()?;
        let rounds = provisioning.rounds(simulation.matching_rounds(Market::Consumer(self.goods[0])));
        let mut activity = vec![LaneActivity::Searching; lanes.len()];
        (0..rounds).try_for_each(|round| -> Result<()> {
            simulation.provisioning = provisioning;
            simulation.matching_round = round;
            let members = (0..lanes.len())
                .filter(|&index| activity[index] == LaneActivity::Searching)
                .collect::<Vec<_>>();
            let profiles = members
                .iter()
                .map(|&index| {
                    MarketProfile::new(
                        &simulation.device,
                        simulation.day + 1,
                        Market::Consumer(self.goods[index]),
                    )
                })
                .collect::<Vec<_>>();
            let searches = members
                .iter()
                .zip(&profiles)
                .map(|(&index, profile)| {
                    let good = lanes[index].good;
                    lanes[index].searching(simulation, |simulation| {
                        open_consumer(simulation, good, profile, trace)
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            collect_batched(
                simulation,
                &tables,
                &members,
                &searches.iter().collect::<Vec<_>>(),
                Reservation::Deferred,
            )?;
            members.iter().zip(searches).try_for_each(|(&index, search)| {
                let matching = lanes[index]
                    .settling(simulation, |simulation| settle_fuel(simulation, search))?;
                activity[index] = match matching {
                    super::MatchingState::Searching => LaneActivity::Searching,
                    _ => LaneActivity::Exhausted,
                };
                Ok::<(), anyhow::Error>(())
            })?;
            resolve_profiles(simulation, &members, profiles, |index| {
                Market::Consumer(self.goods[index])
            })
        })?;
        simulation.lanes.fuel_tables = Some(tables);
        simulation.matching_round = MATCHING_ROUNDS - 1;
        Ok(())
    }
}

fn settle_fuel(simulation: &mut Simulation, search: LaneSearch<'_>) -> Result<super::MatchingState> {
    simulation.economy(
        EconomyStage::CapFuelOrders,
        simulation.config.first_firm as usize,
        &search.round.parameters,
        &simulation.work.proposals,
    );
    settle_round(simulation, search)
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
        simulation.freight_execution = FreightExecution::Buffered;
        simulation.freight_activity = FreightActivity::Unconditional;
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
        let goods = InputBatch::plan(&simulation, Trace::Discard)
            .map(|batch| batch.goods)
            .ok_or_else(|| anyhow!("industrial input markets clear as one batch"))?;
        let tables = simulation
            .lanes
            .tables
            .as_ref()
            .ok_or_else(|| anyhow!("the input batch keeps its lane tables"))?;
        let word = exchange::market_good_word(&simulation.config);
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
