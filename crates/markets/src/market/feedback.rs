use crate::{search::BuyerDemand, *};
use bad_econ_compute::gpu::device::MAX_WORKGROUP_SIZE;
use bad_econ_compute::parallel::group::{Grouped, clear_key, store_key};
use bad_econ_compute::parallel::workgroup::{TreeStorage, TreeStorageExpand, WorkgroupTree};
use bad_econ_compute::storage::{flags::CONTROL_WORDS, rows::word_layout};
use bad_econ_compute::system::{Partitioning, active_walk};
use bad_econ_core::{system, system::Config};
use bad_econ_domain::enterprise::FoodAccess;
use bad_econ_domain::ledger::TickLayout;
use bad_econ_world::{
    host::{Books, Control},
    tables::{actor, firm},
};

const ABSENT_KEY: u32 = u32::MAX;
const RUN_HEAD: u32 = 1;
const UNFILLED_OVERFLOW: u32 = 2;
const OBSERVED_OVERFLOW: u32 = 4;
const STARTS_TILE: u32 = 8;
const ENDS_TILE: u32 = 16;

word_layout!(
    pub(super) struct FeedbackEntry {
        key: u32 => KEY,
        unfilled: TickLayout => UNFILLED,
        observed: TickLayout => OBSERVED,
        observations: u32 => OBSERVATIONS,
        edges: u32 => EDGES,
        request: u32 => REQUEST,
        actor: u32 => ACTOR,
        seller: u32 => SELLER,
        shortage: TickLayout => SHORTAGE,
    }
);

impl FeedbackEntry {
    const UNFILLED_LOW: usize = Self::UNFILLED + TickLayout::LOW;
    const OBSERVED_LOW: usize = Self::OBSERVED + TickLayout::LOW;
    pub(super) const SHORTAGE_LOW: usize = Self::SHORTAGE + TickLayout::LOW;
    pub(super) const SHORTAGE_HIGH: usize = Self::SHORTAGE + TickLayout::HIGH;
}

word_layout!(
    struct JournalHeader {
        snapshot: u32 => SNAPSHOT,
        events: u32 => EVENTS,
    }
);

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum FeedbackSource {
    Constructed,
    ObserveStaples,
}

pub fn journal_tiles(ids: usize, lanes: usize) -> usize {
    ids.div_ceil(lanes).max(1)
}

pub fn journal_words(ids: usize, lanes: usize) -> usize {
    let tiles = journal_tiles(ids, lanes);
    JournalHeader::WORDS + 2 * tiles + tiles * lanes * FeedbackEntry::WORDS
}

pub(crate) fn journal_capacity(actors: usize) -> usize {
    journal_words(actors + MAX_WORKGROUP_SIZE as usize, 1)
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum StapleRequests {
    Observed,
    Unobserved,
}

impl StapleRequests {
    pub fn of(stores: StoreNetwork, market: MarketFlag) -> Self {
        match (stores, market) {
            (
                StoreNetwork::Separate,
                MarketFlag::Household | MarketFlag::Input(InputMarket::Flour),
            ) => Self::Observed,
            _ => Self::Unobserved,
        }
    }
}

#[derive(CubeType, Clone, Copy)]
struct FeedbackOutcome {
    key: u32,
    unfilled: u64,
    observed: u32,
}

#[cube]
impl FeedbackOutcome {
    fn absent() -> FeedbackOutcome {
        FeedbackOutcome {
            key: ABSENT_KEY.runtime(),
            unfilled: 0u64.runtime(),
            observed: 0u32.runtime(),
        }
    }

    fn replace(&mut self, other: &FeedbackOutcome) {
        self.key = other.key;
        self.unfilled = other.unfilled;
        self.observed = other.observed;
    }
}

#[derive(CubeType, Clone, Copy)]
struct FirmFeedback {
    key: u32,
    unfilled: SegmentTotal,
    observed: SegmentTotal,
    observations: u32,
    owner: bool,
}

#[cube]
impl FirmFeedback {
    fn merge(&mut self, other: &FirmFeedback) {
        self.unfilled.merge(&other.unfilled);
        self.observed.merge(&other.observed);
        self.observations += other.observations;
    }

    fn of(outcome: &FeedbackOutcome, owner: bool) -> FirmFeedback {
        FirmFeedback {
            key: outcome.key,
            unfilled: SegmentTotal {
                value: outcome.unfilled,
                overflow: false.runtime(),
            },
            observed: SegmentTotal {
                value: select(outcome.observed != 0, outcome.unfilled, 0u64),
                overflow: false.runtime(),
            },
            observations: outcome.observed,
            owner,
        }
    }

    fn after(&self, carried: &FirmFeedback) -> FirmFeedback {
        let unfilled = carried.unfilled.joined(&self.unfilled);
        let observed = carried.observed.joined(&self.observed);
        FirmFeedback {
            key: self.key,
            unfilled: SegmentTotal {
                value: select(self.owner, self.unfilled.value, unfilled.value),
                overflow: (self.owner && self.unfilled.overflow)
                    || (!self.owner && unfilled.overflow),
            },
            observed: SegmentTotal {
                value: select(self.owner, self.observed.value, observed.value),
                overflow: (self.owner && self.observed.overflow)
                    || (!self.owner && observed.overflow),
            },
            observations: select(
                self.owner,
                self.observations,
                carried.observations + self.observations,
            ),
            owner: self.owner,
        }
    }

    fn flags(&self) -> u32 {
        select(self.owner, RUN_HEAD, 0u32)
            | select(self.unfilled.overflow, UNFILLED_OVERFLOW, 0u32)
            | select(self.observed.overflow, OBSERVED_OVERFLOW, 0u32)
    }

    fn fold(&self, feedback: &mut [u32], staple: &StapleJournal, #[comptime] stores: StoreNetwork) {
        if self.owner && (self.unfilled.value > 0 || self.unfilled.overflow) {
            add_count(feedback, unfilled_offset(self.key - 1), &self.unfilled);
        }
        if comptime!(stores == StoreNetwork::Separate) && self.owner && self.observations > 0 {
            add_count(
                feedback,
                staple.terminal_offset(self.key - 1),
                &self.observed,
            );
        }
    }
}

#[derive(CubeType)]
struct RunTree {
    unfilled: Shared<[u64]>,
    observed: Shared<[u64]>,
    observations: Shared<[u32]>,
    flags: Shared<[u32]>,
}

#[cube]
impl RunTree {
    fn lanes(run: &FirmFeedback, members: &Members) -> RunTree {
        RunTree {
            unfilled: WorkgroupTree::lanes::<u64>(run.unfilled.value, members),
            observed: WorkgroupTree::lanes::<u64>(run.observed.value, members),
            observations: WorkgroupTree::lanes::<u32>(run.observations, members),
            flags: WorkgroupTree::lanes::<u32>(run.flags(), members),
        }
    }

    fn carried(&self, members: &Members) -> FirmFeedback {
        let lane = (max(members.unit, 1) - 1) as usize;
        let leading = members.unit == 0;
        let flags = self.flags[lane];
        FirmFeedback {
            key: ABSENT_KEY.runtime(),
            unfilled: SegmentTotal {
                value: select(leading, 0u64, self.unfilled[lane]),
                overflow: !leading && (flags & UNFILLED_OVERFLOW) != 0,
            },
            observed: SegmentTotal {
                value: select(leading, 0u64, self.observed[lane]),
                overflow: !leading && (flags & OBSERVED_OVERFLOW) != 0,
            },
            observations: select(leading, 0u32, self.observations[lane]),
            owner: false.runtime(),
        }
    }
}

#[cube]
impl TreeStorage for RunTree {
    fn merge(&mut self, destination: usize, source: usize) {
        let flags = self.flags[destination];
        let open = (flags & RUN_HEAD) == 0;
        let unfilled = self.unfilled[destination] + self.unfilled[source];
        let observed = self.observed[destination] + self.observed[source];
        let wraps = select(
            unfilled < self.unfilled[destination],
            UNFILLED_OVERFLOW,
            0u32,
        ) | select(
            observed < self.observed[destination],
            OBSERVED_OVERFLOW,
            0u32,
        );
        self.unfilled[destination] = select(open, unfilled, self.unfilled[destination]);
        self.observed[destination] = select(open, observed, self.observed[destination]);
        self.observations[destination] = select(
            open,
            self.observations[destination] + self.observations[source],
            self.observations[destination],
        );
        self.flags[destination] = select(open, flags | self.flags[source] | wraps, flags);
    }
}

#[derive(CubeType)]
pub struct FeedbackJournal {
    words: Words,
    tiles: u32,
    slots: u32,
}

#[cube]
impl FeedbackJournal {
    fn new(words: Words, tiles: u32, lanes: u32) -> FeedbackJournal {
        FeedbackJournal {
            words,
            tiles,
            slots: tiles * lanes,
        }
    }

    fn header(&self, #[comptime] field: usize) -> u32 {
        self.words.get(comptime!(field as u32))
    }

    fn set_header(&mut self, #[comptime] field: usize, value: u32) {
        self.words.set(comptime!(field as u32), value);
    }

    fn tile_requests(&self, tile: u32) -> u32 {
        self.words
            .get(comptime!(JournalHeader::WORDS as u32) + tile)
    }

    fn set_tile_requests(&mut self, tile: u32, requests: u32) {
        self.words
            .set(comptime!(JournalHeader::WORDS as u32) + tile, requests);
    }

    fn run_count(&self, tile: u32) -> u32 {
        self.words
            .get(comptime!(JournalHeader::WORDS as u32) + self.tiles + tile)
    }

    fn set_run_count(&mut self, tile: u32, runs: u32) {
        self.words.set(
            comptime!(JournalHeader::WORDS as u32) + self.tiles + tile,
            runs,
        );
    }

    fn entry(&self, slot: u32, #[comptime] field: usize) -> u32 {
        comptime!(JournalHeader::WORDS as u32)
            + 2 * self.tiles
            + comptime!(field as u32) * self.slots
            + slot
    }

    pub(super) fn field(&self, slot: u32, #[comptime] field: usize) -> u32 {
        self.words.get(self.entry(slot, field))
    }

    fn store(&mut self, slot: u32, #[comptime] field: usize, value: u32) {
        let at = self.entry(slot, field);
        self.words.set(at, value);
    }

    fn store_wide(&mut self, slot: u32, #[comptime] field: usize, value: u64) {
        self.store(slot, field, value as u32);
        self.store(slot, comptime!(field + 1), (value >> 32) as u32);
    }

    fn wide(&self, slot: u32, #[comptime] field: usize) -> u64 {
        u64::cast_from(self.field(slot, field))
            | (u64::cast_from(self.field(slot, comptime!(field + 1))) << 32)
    }

    pub(super) fn request_record(&mut self, id: u32, order: &StapleOrder, shortage: Ticks) {
        self.store(id, comptime!(FeedbackEntry::REQUEST), 1u32);
        self.store(id, comptime!(FeedbackEntry::ACTOR), order.actor);
        self.store(id, comptime!(FeedbackEntry::SELLER), order.seller);
        self.store(
            id,
            comptime!(FeedbackEntry::SHORTAGE_LOW),
            shortage.extract(LOW_WORD),
        );
        self.store(
            id,
            comptime!(FeedbackEntry::SHORTAGE_HIGH),
            shortage.extract(HIGH_WORD),
        );
    }

    fn store_run(&mut self, slot: u32, run: &FirmFeedback, edges: u32) {
        self.store(slot, comptime!(FeedbackEntry::KEY), run.key);
        self.store_wide(
            slot,
            comptime!(FeedbackEntry::UNFILLED_LOW),
            run.unfilled.value,
        );
        self.store_wide(
            slot,
            comptime!(FeedbackEntry::OBSERVED_LOW),
            run.observed.value,
        );
        self.store(
            slot,
            comptime!(FeedbackEntry::OBSERVATIONS),
            run.observations,
        );
        self.store(
            slot,
            comptime!(FeedbackEntry::EDGES),
            (run.flags() & (UNFILLED_OVERFLOW | OBSERVED_OVERFLOW)) | edges,
        );
    }

    fn edges(&self, slot: u32) -> u32 {
        self.field(slot, comptime!(FeedbackEntry::EDGES))
    }

    fn run(&self, slot: u32) -> FirmFeedback {
        let edges = self.edges(slot);
        FirmFeedback {
            key: self.field(slot, comptime!(FeedbackEntry::KEY)),
            unfilled: SegmentTotal {
                value: self.wide(slot, comptime!(FeedbackEntry::UNFILLED_LOW)),
                overflow: (edges & UNFILLED_OVERFLOW) != 0,
            },
            observed: SegmentTotal {
                value: self.wide(slot, comptime!(FeedbackEntry::OBSERVED_LOW)),
                overflow: (edges & OBSERVED_OVERFLOW) != 0,
            },
            observations: self.field(slot, comptime!(FeedbackEntry::OBSERVATIONS)),
            owner: false.runtime(),
        }
    }

    fn collect(&mut self, outcome: &FeedbackOutcome, members: &Members) {
        let lane = members.unit;
        let last = members.width - 1;
        let key = outcome.key;
        let mut keys = Shared::<[u32]>::new_slice(MAX_WORKGROUP_SIZE as usize);
        keys[lane as usize] = key;
        sync_cube();
        let head = lane == 0 || keys[(max(lane, 1) - 1) as usize] != key;
        let tail = lane == last || keys[min(lane + 1, last) as usize] != key;
        let run = FirmFeedback::of(outcome, head);
        let mut tree = RunTree::lanes(&run, members);
        WorkgroupTree::inclusive_scan::<RunTree>(&mut tree, members);
        let carried = tree.carried(members);
        let listed = tail && key != ABSENT_KEY;
        let ranks = parallel::prefix_sum::<u32>(u32::cast_from(listed), members);
        if listed {
            let edges = select(keys[0usize] == key, STARTS_TILE, 0u32)
                | select(lane == last, ENDS_TILE, 0u32);
            self.store_run(
                members.group * members.width + ranks.inclusive - 1,
                &run.after(&carried),
                edges,
            );
        }
        if lane == 0 {
            self.set_run_count(members.group, ranks.total);
        }
    }

    fn continues(&self, tile: u32, key: u32, lanes: u32) -> bool {
        let previous = max(tile, 1) - 1;
        let count = self.run_count(previous);
        let slot = previous * lanes + max(count, 1) - 1;
        tile > 0
            && count > 0
            && self.field(slot, comptime!(FeedbackEntry::KEY)) == key
            && (self.edges(slot) & ENDS_TILE) != 0
    }

    fn fold_runs(
        &self,
        feedback: &mut [u32],
        staple: &StapleJournal,
        tiles: u32,
        #[comptime] stores: StoreNetwork,
        members: &Members,
    ) {
        let span = members.width;
        let tile = members.group;
        let index = members.unit;
        let count = self.run_count(tile);
        if index < count {
            let slot = tile * span + index;
            let mut run = self.run(slot);
            let edges = self.edges(slot);
            run.owner =
                !(index == 0 && (edges & STARTS_TILE) != 0 && self.continues(tile, run.key, span));
            let mut open = run.owner && index + 1 == count && (edges & ENDS_TILE) != 0;
            let mut next = tile + 1;
            while open && next < tiles {
                let follower = next * span;
                let followers = self.run_count(next);
                let joined = followers > 0
                    && self.field(follower, comptime!(FeedbackEntry::KEY)) == run.key
                    && (self.edges(follower) & STARTS_TILE) != 0;
                if joined {
                    run.merge(&self.run(follower));
                }
                open = joined && followers == 1 && (self.edges(follower) & ENDS_TILE) != 0;
                next += 1;
            }
            run.fold(feedback, staple, stores);
        }
    }

    fn allocate_requests(
        &self,
        feedback: &mut [u32],
        staple: &StapleJournal,
        tiles: u32,
        members: &Members,
    ) {
        let requests = self.tile_requests(members.group);
        let last = members.group + 1 == tiles;
        if requests > 0 || last {
            let mut preceding = 0u32;
            let mut other = members.unit;
            while other < members.group {
                preceding += self.tile_requests(other);
                other += members.width;
            }
            let base = self.header(comptime!(JournalHeader::SNAPSHOT))
                + parallel::reduce::<u32>(preceding, comptime!(Reduction::Sum), members);
            let id = members.item;
            let requested = self.field(id, comptime!(FeedbackEntry::REQUEST));
            let prefix = parallel::prefix_sum::<u32>(requested, members);
            if requested != 0 {
                staple.allocate(feedback, self, id, base + prefix.inclusive - requested);
            }
            if last && members.unit == 0 {
                staple.advance_to(feedback, base + prefix.total);
            }
        }
    }
}

#[cube]
fn record_feedback(
    tables: &MarketTables,
    economy: &mut EconomyView<'_>,
    requests: &Words,
    proposals: &mut Words,
    outcomes: &mut Words,
    feedback: &mut [u32],
    journal: &mut FeedbackJournal,
    parameters: &EconomyParameters,
    id: u32,
    #[comptime] source: FeedbackSource,
    #[comptime] staples: StapleRequests,
) -> FeedbackOutcome {
    let actor = outcomes.get(SortedOrders::of(parameters).buyer(id));
    let firm = proposals.get(proposal_word(actor, ProposalLayout::ACTOR));
    let status = KernelEventStatus::load(outcomes, parameters.status_start + actor);
    let observed = comptime!(staples == StapleRequests::Observed)
        && firm != NO_ACTOR
        && economy.actors.kind(actor).is_household()
        && pricing::merchant(&economy.ledger, firm);
    if observed && KernelFaults::load(&*feedback).is_empty() {
        observe_staple(
            &*economy,
            requests,
            &*proposals,
            feedback,
            journal,
            parameters,
            &StaplePurchase {
                id,
                actor,
                seller: firm,
            },
            &status,
        );
    }
    let ledger = &mut economy.ledger;
    let terminal = comptime!(source == FeedbackSource::Constructed);
    let mut unfilled = zero();
    if terminal
        && firm != NO_ACTOR
        && status.contains(comptime!(EventStatus::Accepted))
        && market::exchange::commercial_input(ledger.config, parameters, actor)
    {
        unfilled = market::exchange::SellerShortage::missing(ledger.config, tables, actor, firm);
    }
    if terminal && firm != NO_ACTOR && status.contains(comptime!(EventStatus::Rejected)) {
        unfilled = proposal_quantity(&*proposals, actor);

        if comptime!(parameters.market == MarketFlag::Household)
            && ledger.code::<FoodAccess>(actor).is(FoodAccess::Satisfied)
        {
            ledger.set_code(actor, Code::<FoodAccess>::of(FoodAccess::MatchingFailure));
        }
    }
    let filled = !equal(unfilled, zero());
    FeedbackOutcome {
        key: select(terminal && firm != NO_ACTOR, firm + 1, ABSENT_KEY),
        unfilled: native(unfilled),
        observed: u32::cast_from(observed && filled),
    }
}

#[derive(CubeType)]
struct StaplePurchase {
    id: u32,
    actor: u32,
    seller: u32,
}

#[cube]
fn observe_staple(
    economy: &EconomyView<'_>,
    requests: &Words,
    proposals: &Words,
    feedback: &mut [u32],
    journal: &mut FeedbackJournal,
    parameters: &EconomyParameters,
    purchase: &StaplePurchase,
    status: &KernelEventStatus,
) {
    let actor = purchase.actor;
    let seller = purchase.seller;
    if status.contains(comptime!(EventStatus::Accepted))
        || status.contains(comptime!(EventStatus::Rejected))
    {
        let actors = economy.ledger.config.actors;
        let price = pricing::posted_price(economy, seller, parameters.traded_good());
        let demand = BuyerDemand::load(requests, actors, actor);
        let filled = select(
            status.contains(comptime!(EventStatus::Accepted)),
            proposal_quantity(proposals, actor),
            zero(),
        );
        let cash = economy.ledger.value(Field::Cash, actor);
        let authorized = plus(cash, times(filled, price).record(feedback)).record(feedback);
        let funded = minimum(
            demand.wanted,
            divide(minimum(demand.purchasing_power, authorized), max(price, 1)),
        );
        if price > 0 && !equal(funded, zero()) {
            StapleJournal::new(actors).observe(
                feedback,
                journal,
                purchase.id,
                &StapleOrder {
                    actor,
                    seller,
                    funded,
                    filled,
                },
            );
        }
    }
}

#[cube]
pub(super) fn add_count(feedback: &mut [u32], base: u32, amount: &SegmentTotal) {
    let count = FeedbackRecord::at(base);
    let previous = native(count.count(&*feedback));
    let total = previous + amount.value;
    feedback[count.word(LOW_WORD)] = total as u32;
    feedback[count.word(HIGH_WORD)] = (total >> 32) as u32;
    if amount.overflow || total < previous {
        KernelFaults::new(comptime!(FaultFlags::DEMAND_OVERFLOW)).record(feedback);
    }
}

#[derive(CubeType, Clone, Copy)]
pub(super) struct SegmentTotal {
    pub value: u64,
    pub overflow: bool,
}

#[cube]
impl SegmentTotal {
    pub(super) fn add(&mut self, amount: u64) {
        let total = self.value + amount;
        self.overflow |= total < self.value;
        self.value = total;
    }

    pub(super) fn merge(&mut self, other: &SegmentTotal) {
        self.add(other.value);
        self.overflow |= other.overflow;
    }

    fn joined(&self, other: &SegmentTotal) -> SegmentTotal {
        let mut total = SegmentTotal {
            value: self.value,
            overflow: self.overflow,
        };
        total.merge(other);
        total
    }
}

#[derive(CubeType, CubeLaunch)]
pub struct RecordFeedbackInput {
    pub tables: MarketTables,
    pub requests: Words,
    pub proposals: Words,
    pub outcomes: Words,
    pub feedback: Box<[u32]>,
    pub journal: Words,
    pub tiles: u32,
    pub ids: u32,
    pub parameters: EconomyParameters,
    #[cube(comptime)]
    pub source: FeedbackSource,
    #[cube(comptime)]
    pub staples: StapleRequests,
}

#[system(raw)]
#[access(
    reads(
        Actor::cash,
        Actor::enterprise_model,
        Actor::grain_quote,
        Actor::grain_sales,
        Actor::inventory,
        Actor::pipeline,
        Actor::price,
        Firm::retail_quote,
        Actor::sales
    ),
    writes(Actor::food_access)
)]
pub fn record_order_feedback(
    mut books: Books,
    control: Control,
    input: Config<RecordFeedbackInput>,
    space: &Partitioning,
) {
    let mut input = input.value;
    let mut parameters = input.parameters;
    parameters.refresh(&mut books.config);
    let mut view = EconomyView::of(&books);
    let requests = input.requests;
    let mut proposals = input.proposals;
    let mut outcomes = input.outcomes;
    let staples = comptime!(input.staples);
    let work = comptime!(space.levels()[0].dimensions()[0]);
    let width = comptime!(space.levels()[0].tile(work).unwrap_or(1) as u32);
    let mut journal = FeedbackJournal::new(input.journal, input.tiles, width);
    let events = min(control.words[CONSTRUCTED_EVENTS_WORD], input.ids);
    let open = KernelFaults::load(&control.words).is_empty();
    for group in active_walk(space, max(ceildiv(events, width), 1)) {
        for unit in &group {
            let members = Members::of(space, &unit);
            let id = members.item;
            if id == 0 {
                journal.set_header(comptime!(JournalHeader::EVENTS), events);
                if comptime!(staples == StapleRequests::Observed) {
                    journal.set_header(
                        comptime!(JournalHeader::SNAPSHOT),
                        StapleJournal::new(books.config.actors).records(&input.feedback),
                    );
                }
            }
            if members.group * width < events {
                journal.store(id, comptime!(FeedbackEntry::REQUEST), 0u32);
                let mut outcome = FeedbackOutcome::absent();
                if id < events && open {
                    outcome.replace(&record_feedback(
                        &input.tables,
                        &mut view,
                        &requests,
                        &mut proposals,
                        &mut outcomes,
                        &mut input.feedback,
                        &mut journal,
                        &parameters,
                        id,
                        comptime!(input.source),
                        staples,
                    ));
                }
                let requested = journal.field(id, comptime!(FeedbackEntry::REQUEST));
                if comptime!(input.source == FeedbackSource::Constructed) {
                    journal.collect(&outcome, &members);
                }
                if comptime!(staples == StapleRequests::Observed) {
                    let total =
                        parallel::reduce::<u32>(requested, comptime!(Reduction::Sum), &members);
                    if members.unit == 0 {
                        journal.set_tile_requests(members.group, total);
                    }
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub struct FoldFeedbackInput {
    pub feedback: Box<[u32]>,
    pub journal: Words,
    pub tiles: u32,
    pub actors: u32,
    #[cube(comptime)]
    pub source: FeedbackSource,
    #[cube(comptime)]
    pub stores: StoreNetwork,
    #[cube(comptime)]
    pub staples: StapleRequests,
}

#[system(raw)]
pub fn fold_order_feedback(input: Config<FoldFeedbackInput>, space: &Partitioning) {
    let mut input = input.value;
    let work = comptime!(space.levels()[0].dimensions()[0]);
    let width = comptime!(space.levels()[0].tile(work).unwrap_or(1) as u32);
    let journal = FeedbackJournal::new(input.journal, input.tiles, width);
    let staple = StapleJournal::new(input.actors);
    let tiles = ceildiv(journal.header(comptime!(JournalHeader::EVENTS)), width);
    for group in active_walk(space, tiles) {
        for unit in &group {
            let members = Members::of(space, &unit);
            if members.group < tiles {
                if comptime!(input.source == FeedbackSource::Constructed) {
                    journal.fold_runs(
                        &mut input.feedback,
                        &staple,
                        tiles,
                        comptime!(input.stores),
                        &members,
                    );
                }
                if comptime!(input.staples == StapleRequests::Observed) {
                    journal.allocate_requests(&mut input.feedback, &staple, tiles, &members);
                }
            }
        }
    }
}

#[cube]
pub fn apply_feedback(ledger: &mut Ledger<'_>, feedback: &[u32], id: u32) {
    let config = ledger.config;
    if id < config.actors {
        let unfilled = FeedbackRecord::at(unfilled_offset(id)).count(feedback);
        ledger.set(Field::Unfilled, id, unfilled);
    }
}

word_layout!(
    struct StapleRecord {
        next: u32 => NEXT,
        seller: u32 => SELLER,
        unmet: TickLayout => UNMET,
    }
);

impl StapleRecord {
    const UNMET_LOW: usize = Self::UNMET + TickLayout::LOW;
    const UNMET_HIGH: usize = Self::UNMET + TickLayout::HIGH;
}

pub const RECORD_WORDS: usize = StapleRecord::WORDS;

pub fn fixed_words(actors: usize) -> usize {
    CONTROL_WORDS + 6 * actors
}

#[cube]
pub(crate) fn unfilled_offset(firm: u32) -> u32 {
    comptime!(CONTROL_WORDS as u32) + firm * comptime!(TICK_WORDS as u32)
}

pub fn record_start(actors: usize) -> usize {
    fixed_words(actors) + 2 * actors + 1
}

pub fn record_capacity(words: usize, actors: usize) -> usize {
    words.saturating_sub(record_start(actors)) / RECORD_WORDS
}

pub(crate) fn initial_words(actors: usize) -> usize {
    record_start(actors) + 2 * actors * RECORD_WORDS
}

#[derive(CubeType, Clone, Copy)]
pub struct FeedbackRecord {
    at: u32,
}

#[cube]
impl FeedbackRecord {
    pub(super) fn at(at: u32) -> FeedbackRecord {
        FeedbackRecord { at }
    }

    pub(super) fn word(&self, #[comptime] offset: usize) -> usize {
        offset_word(self.at, offset) as usize
    }

    pub(super) fn count(&self, feedback: &[u32]) -> Ticks {
        ticks(
            feedback[self.word(LOW_WORD)],
            feedback[self.word(HIGH_WORD)],
        )
    }

    fn take_count(&self, feedback: &mut [u32]) -> Ticks {
        let count = self.count(&*feedback);
        feedback[self.word(LOW_WORD)] = 0;
        feedback[self.word(HIGH_WORD)] = 0;
        count
    }
}

#[derive(CubeType)]
pub struct StapleJournal {
    terminal: u32,
    observations: u32,
    heads: u32,
    firsts: u32,
    cursor: u32,
    records: u32,
}

#[derive(CubeType)]
pub struct StapleOrder {
    pub actor: u32,
    pub seller: u32,
    pub funded: Ticks,
    pub filled: Ticks,
}

#[cube]
impl StapleJournal {
    pub fn new(actors: u32) -> Self {
        let terminal = comptime!(CONTROL_WORDS as u32) + 2 * actors;
        let observations = terminal + 2 * actors;
        let heads = observations + 2 * actors;
        let firsts = heads + actors;
        let cursor = firsts + actors;
        StapleJournal {
            terminal,
            observations,
            heads,
            firsts,
            cursor,
            records: cursor + 1,
        }
    }

    pub fn terminal_offset(&self, seller: u32) -> u32 {
        self.terminal + 2 * seller
    }

    fn observation_offset(&self, seller: u32) -> u32 {
        self.observations + 2 * seller
    }

    fn entry(&self, record: u32) -> FeedbackRecord {
        FeedbackRecord::at(self.records + record * comptime!(RECORD_WORDS as u32))
    }

    fn earliest_link(&self, feedback: &[u32], seller: u32) -> u32 {
        let first = feedback[(self.firsts + seller) as usize];
        select(first == 0, u32::MAX, first)
    }

    pub fn observe(
        &self,
        feedback: &mut [u32],
        journal: &mut FeedbackJournal,
        id: u32,
        order: &StapleOrder,
    ) {
        let shortage = positive(order.funded, order.filled);
        let head = self.heads + order.actor;
        let earliest = self.earliest_link(&*feedback, order.seller);
        let mut link = feedback[head as usize];
        let mut record = 0;
        while link >= earliest && record == 0 {
            let entry = self.entry(link - 1);
            if feedback[entry.word(StapleRecord::SELLER)] == order.seller {
                record = link;
            }
            link = feedback[entry.word(StapleRecord::NEXT)];
        }
        if record == 0 && !equal(shortage, zero()) {
            journal.request_record(id, order, shortage);
        }
        if record > 0 {
            let entry = self.entry(record - 1);
            let previous = ticks(
                feedback[entry.word(StapleRecord::UNMET_LOW)],
                feedback[entry.word(StapleRecord::UNMET_HIGH)],
            );
            let visible = maximum(positive(previous, order.filled), shortage);
            feedback[entry.word(StapleRecord::UNMET_LOW)] = visible.extract(LOW_WORD);
            feedback[entry.word(StapleRecord::UNMET_HIGH)] = visible.extract(HIGH_WORD);
        }
    }

    pub fn allocate(&self, feedback: &mut [u32], journal: &FeedbackJournal, id: u32, next: u32) {
        let capacity = (feedback.len() as u32 - self.records) / comptime!(RECORD_WORDS as u32);
        if next < capacity {
            let actor = journal.field(id, comptime!(FeedbackEntry::ACTOR));
            let head = self.heads + actor;
            let entry = self.entry(next);
            feedback[entry.word(StapleRecord::SELLER)] =
                journal.field(id, comptime!(FeedbackEntry::SELLER));
            feedback[entry.word(StapleRecord::UNMET_LOW)] =
                journal.field(id, comptime!(FeedbackEntry::SHORTAGE_LOW));
            feedback[entry.word(StapleRecord::UNMET_HIGH)] =
                journal.field(id, comptime!(FeedbackEntry::SHORTAGE_HIGH));
            feedback[entry.word(StapleRecord::NEXT)] = feedback[head as usize];
            feedback[head as usize] = next + 1;
            let first =
                (self.firsts + journal.field(id, comptime!(FeedbackEntry::SELLER))) as usize;
            feedback[first] = select(
                feedback[first] == 0,
                journal.header(comptime!(JournalHeader::SNAPSHOT)) + 1,
                feedback[first],
            );
        } else {
            KernelFaults::new(comptime!(FaultFlags::STAPLE_OBSERVATION_CAPACITY)).record(feedback);
        }
    }

    pub fn records(&self, feedback: &[u32]) -> u32 {
        feedback[self.cursor as usize]
    }

    pub fn advance_to(&self, feedback: &mut [u32], records: u32) {
        feedback[self.cursor as usize] = records;
    }

    pub fn corrected(&self, feedback: &mut [u32], seller: u32, legacy: Ticks) -> Ticks {
        let terminal = FeedbackRecord::at(self.terminal_offset(seller));
        let observed = FeedbackRecord::at(self.observation_offset(seller));
        let exclude = terminal.take_count(feedback);
        let include = observed.take_count(feedback);
        plus(positive(legacy, exclude), include).record(feedback)
    }
}

#[derive(CubeType, CubeLaunch)]
pub struct ObservationInput {
    pub feedback: Box<[u32]>,
    pub keys: Words,
    pub actors: u32,
}

#[system(threads)]
pub fn publish_staple_observations(input: Config<ObservationInput>, members: Members) {
    let feedback = &input.value.feedback;
    let mut keys = input.value.keys;
    let journal = StapleJournal::new(input.value.actors);
    let record = members.item;
    let count = feedback[journal.cursor as usize];
    clear_key(&mut keys, record);
    if record < count && KernelFaults::load(feedback).is_empty() {
        let entry = journal.entry(record);
        let seller = feedback[entry.word(StapleRecord::SELLER)];
        let quantity = ticks(
            feedback[entry.word(StapleRecord::UNMET_LOW)],
            feedback[entry.word(StapleRecord::UNMET_HIGH)],
        );
        if !equal(quantity, zero()) {
            store_key(&mut keys, record, seller);
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub struct FoldObservationsInput {
    pub feedback: Box<[u32]>,
    pub groups: Words,
    pub items: u32,
    pub region: u32,
    pub actors: u32,
}

#[derive(CubeType)]
struct RunTotals {
    values: Shared<[u64]>,
    flags: Shared<[u32]>,
}

#[cube]
impl TreeStorage for RunTotals {
    fn merge(&mut self, destination: usize, source: usize) {
        let flags = self.flags[destination];
        let previous = self.values[destination];
        let sum = self.values[source] + previous;
        let open = (flags & 1) == 0;
        self.values[destination] = select(open, sum, previous);
        self.flags[destination] = select(
            open,
            flags | self.flags[source] | (u32::cast_from(sum < previous) << 1),
            flags,
        );
    }
}

#[derive(CubeType, Clone, Copy)]
struct ObservationRun {
    seller: u32,
    position: u32,
    total: SegmentTotal,
}

#[cube]
impl ObservationRun {
    fn scan(
        feedback: &[u32],
        groups: &Words,
        grouped: &Grouped,
        journal: &StapleJournal,
        members: &Members,
    ) -> ObservationRun {
        let position = members.item;
        let count = grouped.count(groups);
        let mut seller = u32::MAX.runtime();
        let mut unmet = 0u64.runtime();
        let mut head = members.unit == 0;
        if position < count {
            let entry = journal.entry(grouped.item(groups, position));
            seller = grouped.key(groups, position);
            unmet = native(ticks(
                feedback[entry.word(StapleRecord::UNMET_LOW)],
                feedback[entry.word(StapleRecord::UNMET_HIGH)],
            ));
            head |= grouped.first(groups, position);
        }
        let mut tree = RunTotals {
            values: WorkgroupTree::lanes::<u64>(unmet, members),
            flags: WorkgroupTree::lanes::<u32>(u32::cast_from(head), members),
        };
        WorkgroupTree::inclusive_scan::<RunTotals>(&mut tree, members);
        let flags = tree.flags[members.unit as usize];
        ObservationRun {
            seller,
            position,
            total: SegmentTotal {
                value: tree.values[members.unit as usize],
                overflow: (flags & 2) != 0,
            },
        }
    }
}

#[cube]
fn store_partial(groups: &mut Words, grouped: &Grouped, group: u32, run: &ObservationRun) {
    groups.set(grouped.spare(3 * group), run.total.value as u32);
    groups.set(grouped.spare(3 * group + 1), (run.total.value >> 32) as u32);
    groups.set(
        grouped.spare(3 * group + 2),
        u32::cast_from(run.total.overflow),
    );
}

#[cube]
fn load_partial(groups: &Words, grouped: &Grouped, group: u32) -> SegmentTotal {
    SegmentTotal {
        value: u64::cast_from(groups.get(grouped.spare(3 * group)))
            | (u64::cast_from(groups.get(grouped.spare(3 * group + 1))) << 32),
        overflow: groups.get(grouped.spare(3 * group + 2)) != 0,
    }
}

#[system(threads)]
pub fn carry_staple_totals(input: Config<FoldObservationsInput>, members: Members) {
    let mut groups = input.value.groups;
    let grouped = Grouped::new(input.value.items, input.value.region);
    let journal = StapleJournal::new(input.value.actors);
    let run = ObservationRun::scan(&input.value.feedback, &groups, &grouped, &journal, &members);
    if members.unit + 1 == members.width
        && (members.group + 1) * members.width < grouped.count(&groups)
    {
        store_partial(&mut groups, &grouped, members.group, &run);
    }
}

#[system(threads)]
pub fn fold_staple_totals(input: Config<FoldObservationsInput>, members: Members) {
    let mut feedback = input.value.feedback;
    let groups = input.value.groups;
    let grouped = Grouped::new(input.value.items, input.value.region);
    let journal = StapleJournal::new(input.value.actors);
    let run = ObservationRun::scan(&feedback, &groups, &grouped, &journal, &members);
    if run.seller != u32::MAX && grouped.last(&groups, run.position) {
        let mut total = run.total;
        let mut start = members.group * members.width;
        while start > 0
            && grouped.key(&groups, start) == run.seller
            && grouped.key(&groups, start - 1) == run.seller
        {
            let previous = start / members.width - 1;
            total.merge(&load_partial(&groups, &grouped, previous));
            start = previous * members.width;
        }
        add_count(
            &mut feedback,
            journal.observation_offset(run.seller),
            &total,
        );
    }
}
