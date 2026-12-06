use super::staple_feedback::{FeedbackRecord, StapleJournal, StapleOrder, unfilled_offset};
use crate::domain::enterprise::FoodAccess;
use crate::ledger::TickLayout;
use crate::simulation::economy::{
    market::sorting::sort_pairs, parameters::EmptyOrderMode, search::SearchColumn, *,
};
use crate::simulation::storage::tiles::{SharedWords, SharedWordsExpand};
use crate::simulation::storage::{codes::code_word, rows::Columns, rows::word_layout};
use crate::simulation::system::{Kernel, Partitioning};

const ABSENT_KEY: u32 = u32::MAX;
const SCATTERED_LANES: u32 = 256;
const SCATTERED_ITEMS: u32 = 4;

word_layout!(
    pub(super) struct FeedbackEntry {
        key: u32 => KEY,
        unfilled: TickLayout => UNFILLED,
        observed: TickLayout => OBSERVED,
        observations: u32 => OBSERVATIONS,
        length: u32 => LENGTH,
        overflow: u32 => OVERFLOW,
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
        source: u32 => SOURCE,
        recorded: u32 => RECORDED,
        latched: u32 => LATCHED,
    }
);

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(in crate::simulation) enum FeedbackOrder {
    Grouped,
    Scattered,
}

impl FeedbackOrder {
    pub(in crate::simulation) fn of(parameters: &EconomyParameters) -> Self {
        match (parameters.discovery, parameters.empty_orders) {
            (Discovery::Indexed, EmptyOrderMode::Settle) => Self::Grouped,
            _ => Self::Scattered,
        }
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(in crate::simulation) struct FeedbackTile {
    pub lanes: u32,
    pub items: u32,
}

impl FeedbackTile {
    pub(in crate::simulation) fn of(order: FeedbackOrder, workgroup: u32) -> Self {
        match order {
            FeedbackOrder::Grouped => Self {
                lanes: workgroup,
                items: 1,
            },
            FeedbackOrder::Scattered => Self {
                lanes: SCATTERED_LANES,
                items: SCATTERED_ITEMS,
            },
        }
    }

    pub(in crate::simulation) fn entries(self) -> u32 {
        self.lanes * self.items
    }

    pub(in crate::simulation) fn tiles(self, ids: usize) -> usize {
        ids.div_ceil(self.entries() as usize).max(1)
    }

    pub(in crate::simulation) fn words(self, ids: usize) -> usize {
        let tiles = self.tiles(ids);
        JournalHeader::WORDS + tiles + tiles * self.entries() as usize * FeedbackEntry::WORDS
    }
}

pub(in crate::simulation) fn staple_tracking(
    discovery: Discovery,
    stores: Feature,
    market: MarketFlag,
) -> Feature {
    match (discovery, stores, market) {
        (
            Discovery::Indexed,
            Feature::Enabled,
            MarketFlag::Household | MarketFlag::Input(InputMarket::Flour),
        ) => Feature::Enabled,
        _ => Feature::Disabled,
    }
}

pub(in crate::simulation) fn journal_capacity(actors: usize) -> usize {
    let entries = (SCATTERED_LANES * SCATTERED_ITEMS) as usize;
    let slots = actors + entries;
    JournalHeader::WORDS + slots + slots * FeedbackEntry::WORDS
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
    fn none() -> FirmFeedback {
        FirmFeedback {
            key: ABSENT_KEY.runtime(),
            unfilled: SegmentTotal::zero(),
            observed: SegmentTotal::zero(),
            observations: 0u32.runtime(),
            owner: false.runtime(),
        }
    }

    fn merge(&mut self, other: &FirmFeedback) {
        self.unfilled.merge(&other.unfilled);
        self.observed.merge(&other.observed);
        self.observations += other.observations;
    }

    fn fold(&self, feedback: &[u32], staple: &StapleJournal, #[comptime] stores: Feature) {
        if self.owner && (self.unfilled.value > 0 || self.unfilled.overflow) {
            add_count(feedback, unfilled_offset(self.key - 1), &self.unfilled);
        }
        if comptime!(stores == Feature::Enabled) && self.owner && self.observations > 0 {
            add_count(
                feedback,
                staple.terminal_offset(self.key - 1),
                &self.observed,
            );
        }
    }
}

#[derive(CubeType)]
struct TileEntries {
    keys: Shared<[u64]>,
    amounts: Shared<[u64]>,
    flags: Shared<[u32]>,
}

#[cube]
impl TileEntries {
    fn new(#[comptime] tile: FeedbackTile) -> TileEntries {
        let entries = comptime!(tile.entries() as usize);
        TileEntries {
            keys: Shared::<[u64]>::new_slice(entries),
            amounts: Shared::<[u64]>::new_slice(entries),
            flags: Shared::<[u32]>::new_slice(entries),
        }
    }

    fn stash(&mut self, local: u32, outcome: &FeedbackOutcome) {
        self.keys[local as usize] = (u64::cast_from(outcome.key) << 32) | u64::cast_from(local);
        self.amounts[local as usize] = outcome.unfilled;
        self.flags[local as usize] = outcome.observed;
    }

    fn key(&self, position: u32) -> u32 {
        (self.keys[position as usize] >> 32) as u32
    }

    fn local(&self, position: u32) -> u32 {
        self.keys[position as usize] as u32
    }
}

#[derive(CubeType)]
pub(super) struct FeedbackJournal {
    words: Words,
    tiles: u32,
    slots: u32,
}

#[cube]
impl FeedbackJournal {
    fn new(words: Words, tiles: u32, #[comptime] tile: FeedbackTile) -> FeedbackJournal {
        FeedbackJournal {
            words,
            tiles,
            slots: tiles * comptime!(tile.entries()),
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

    fn entry(&self, slot: u32, #[comptime] field: usize) -> u32 {
        comptime!(JournalHeader::WORDS as u32)
            + self.tiles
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

    fn store_run(&mut self, slot: u32, run: &FirmFeedback, length: u32) {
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
        self.store(slot, comptime!(FeedbackEntry::LENGTH), length);
        self.store(
            slot,
            comptime!(FeedbackEntry::OVERFLOW),
            u32::cast_from(run.unfilled.overflow) | (u32::cast_from(run.observed.overflow) << 1),
        );
    }

    fn run(&self, slot: u32) -> FirmFeedback {
        let overflow = self.field(slot, comptime!(FeedbackEntry::OVERFLOW));
        FirmFeedback {
            key: ABSENT_KEY.runtime(),
            unfilled: SegmentTotal {
                value: self.wide(slot, comptime!(FeedbackEntry::UNFILLED_LOW)),
                overflow: (overflow & 1) != 0,
            },
            observed: SegmentTotal {
                value: self.wide(slot, comptime!(FeedbackEntry::OBSERVED_LOW)),
                overflow: (overflow & 2) != 0,
            },
            observations: self.field(slot, comptime!(FeedbackEntry::OBSERVATIONS)),
            owner: false.runtime(),
        }
    }

    fn collect(
        &mut self,
        entries: &mut TileEntries,
        #[comptime] order: FeedbackOrder,
        #[comptime] tile: FeedbackTile,
        members: &Members,
    ) {
        let span = comptime!(tile.entries());
        if comptime!(order == FeedbackOrder::Scattered) {
            sort_pairs(&mut entries.keys, span, members);
        }
        sync_cube();
        #[unroll]
        for item in 0..comptime!(tile.items) {
            let position = item * comptime!(tile.lanes) + members.unit;
            let key = entries.key(position);
            let slot = members.group * span + position;
            self.store(slot, comptime!(FeedbackEntry::KEY), key);
            let previous = entries.key(max(position, 1) - 1);
            if key != ABSENT_KEY && (position == 0 || previous != key) {
                let mut run = FirmFeedback::none();
                let mut cursor = position;
                while cursor < span && entries.key(cursor) == key {
                    let local = entries.local(cursor);
                    let amount = entries.amounts[local as usize];
                    let flag = entries.flags[local as usize];
                    run.unfilled.add(amount);
                    run.observed.add(select(flag != 0, amount, 0u64));
                    run.observations += flag;
                    cursor += 1;
                }
                self.store_run(slot, &run, cursor - position);
            }
        }
    }

    fn grouped_run(
        &self,
        events: u32,
        #[comptime] tile: FeedbackTile,
        members: &Members,
    ) -> FirmFeedback {
        let span = comptime!(tile.entries());
        let id = members.item;
        let mut run = FirmFeedback::none();
        if id < events {
            let key = self.field(id, comptime!(FeedbackEntry::KEY));
            let previous = self.field(max(id, 1) - 1, comptime!(FeedbackEntry::KEY));
            if key != ABSENT_KEY && (id == 0 || previous != key) {
                run.key = key;
                run.owner = true;
                run.merge(&self.run(id));
                let mut next = id + self.field(id, comptime!(FeedbackEntry::LENGTH));
                while next < events
                    && next % span == 0
                    && self.field(next, comptime!(FeedbackEntry::KEY)) == key
                {
                    run.merge(&self.run(next));
                    next += self.field(next, comptime!(FeedbackEntry::LENGTH));
                }
            }
        }
        run
    }

    fn scattered_runs(
        &self,
        feedback: &[u32],
        staple: &StapleJournal,
        tiles: u32,
        #[comptime] tile: FeedbackTile,
        #[comptime] stores: Feature,
        members: &Members,
    ) {
        let span = comptime!(tile.entries());
        let mut keys = Shared::<[u32]>::new_slice(comptime!(tile.entries() as usize));
        let mut heads = HeadRuns::new(comptime!(tile.items));
        #[unroll]
        for item in 0..comptime!(tile.items) {
            let slot = members.group * span + item * comptime!(tile.lanes) + members.unit;
            let key = self.field(slot, comptime!(FeedbackEntry::KEY));
            let previous = self.field(max(slot, 1) - 1, comptime!(FeedbackEntry::KEY));
            let mut run = FirmFeedback::none();
            run.key = key;
            run.owner = key != ABSENT_KEY && (slot % span == 0 || previous != key);
            if run.owner {
                run.merge(&self.run(slot));
            }
            heads.set(item, &run);
        }
        for other in 0..tiles {
            #[unroll]
            for item in 0..comptime!(tile.items) {
                let local = item * comptime!(tile.lanes) + members.unit;
                keys[local as usize] =
                    self.field(other * span + local, comptime!(FeedbackEntry::KEY));
            }
            sync_cube();
            if other != members.group {
                #[unroll]
                for item in 0..comptime!(tile.items) {
                    let mut run = heads.get(item);
                    let mut low = 0u32;
                    let mut high = span.runtime();
                    while low < high {
                        let middle = low + (high - low) / 2;
                        let before = keys[middle as usize] < run.key;
                        low = select(before, middle + 1, low);
                        high = select(before, high, middle);
                    }
                    let found =
                        run.owner && low < span && keys[min(low, span - 1) as usize] == run.key;
                    if found && other < members.group {
                        run.owner = false;
                    }
                    if found && other > members.group {
                        run.merge(&self.run(other * span + low));
                    }
                    heads.set(item, &run);
                }
            }
            sync_cube();
        }
        #[unroll]
        for item in 0..comptime!(tile.items) {
            heads.get(item).fold(feedback, staple, stores);
        }
    }

    fn allocate_requests(
        &self,
        feedback: &[u32],
        staple: &StapleJournal,
        tiles: u32,
        #[comptime] tile: FeedbackTile,
        members: &Members,
    ) {
        let span = comptime!(tile.entries());
        let requests = self.tile_requests(members.group);
        let last = members.group + 1 == tiles;
        if requests > 0 || last {
            let mut preceding = 0u32;
            let mut other = members.unit;
            while other < members.group {
                preceding += self.tile_requests(other);
                other += members.width;
            }
            let mut base = self.header(comptime!(JournalHeader::SNAPSHOT))
                + parallel::reduce::<u32>(preceding, comptime!(Reduction::Sum), members);
            #[unroll]
            for item in 0..comptime!(tile.items) {
                let id = members.group * span + item * comptime!(tile.lanes) + members.unit;
                let requested = self.field(id, comptime!(FeedbackEntry::REQUEST));
                let prefix = parallel::prefix_sum::<u32>(requested, members);
                if requested != 0 {
                    staple.allocate(feedback, self, id, base + prefix.inclusive - requested);
                }
                base += prefix.total;
            }
            if last && members.unit == 0 {
                staple.advance_to(feedback, base);
            }
        }
    }
}

#[derive(CubeType)]
struct HeadRuns {
    firms: Array<u32>,
    unfilled: Array<u64>,
    observed: Array<u64>,
    observations: Array<u32>,
    states: Array<u32>,
}

#[cube]
impl HeadRuns {
    fn new(#[comptime] items: u32) -> HeadRuns {
        HeadRuns {
            firms: Array::<u32>::new(comptime!(items as usize)),
            unfilled: Array::<u64>::new(comptime!(items as usize)),
            observed: Array::<u64>::new(comptime!(items as usize)),
            observations: Array::<u32>::new(comptime!(items as usize)),
            states: Array::<u32>::new(comptime!(items as usize)),
        }
    }

    fn set(&mut self, item: u32, run: &FirmFeedback) {
        let at = item as usize;
        self.firms[at] = run.key;
        self.unfilled[at] = run.unfilled.value;
        self.observed[at] = run.observed.value;
        self.observations[at] = run.observations;
        self.states[at] = u32::cast_from(run.owner)
            | (u32::cast_from(run.unfilled.overflow) << 1)
            | (u32::cast_from(run.observed.overflow) << 2);
    }

    fn get(&self, item: u32) -> FirmFeedback {
        let at = item as usize;
        let state = self.states[at];
        FirmFeedback {
            key: self.firms[at],
            unfilled: SegmentTotal {
                value: self.unfilled[at],
                overflow: (state & 2) != 0,
            },
            observed: SegmentTotal {
                value: self.observed[at],
                overflow: (state & 4) != 0,
            },
            observations: self.observations[at],
            owner: (state & 1) != 0,
        }
    }
}

#[cube]
fn feedback_events(context: &orders::FeedbackContext, parameters: &EconomyParameters) -> u32 {
    match comptime!(parameters.discovery) {
        Discovery::Indexed => context.events,
        #[cfg(test)]
        _ => parameters.count,
    }
}

#[cube]
fn record_feedback(
    economy: &mut EconomyView<'_>,
    requests: &Words,
    proposals: &mut Words,
    outcomes: &mut Words,
    feedback: &[u32],
    journal: &mut FeedbackJournal,
    parameters: &EconomyParameters,
    context: &orders::FeedbackContext,
    id: u32,
    #[comptime] order: FeedbackOrder,
) -> FeedbackOutcome {
    let count = feedback_events(context, parameters);
    let mut outcome = FeedbackOutcome::absent();
    if id < count && context.latched == 0 {
        let source = context.source;
        let index = match comptime!(parameters.discovery) {
            Discovery::Indexed => {
                if source == code_word::<orders::FeedbackSource>(orders::FeedbackSource::Searches) {
                    requests.get(id)
                } else {
                    outcomes.get(SortedOrders::of(parameters).buyer(id) as u32)
                }
            }
            #[cfg(test)]
            _ => id,
        };
        let actor = parameters.offset + index;
        let firm = proposals.get(proposal_word(actor, ProposalLayout::ACTOR));
        let status = KernelEventStatus::load(outcomes, parameters.status_start + index);
        let tracked = comptime!(
            staple_tracking(
                parameters.discovery,
                economy.ledger.config.separate_stores,
                parameters.market,
            ) == Feature::Enabled
        );
        let observed = tracked
            && firm != NO_ACTOR
            && economy.actors.kind(actor).is_household()
            && pricing::merchant(&economy.ledger, firm);
        if observed && KernelFaults::load(feedback).is_empty() {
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
        let mut unfilled = zero();
        let terminal =
            source != code_word::<orders::FeedbackSource>(orders::FeedbackSource::ObserveStaples);
        if terminal
            && firm != NO_ACTOR
            && status.contains(comptime!(EventStatus::Accepted))
            && market::search::exchange::commercial_input(ledger.config, parameters, actor)
        {
            unfilled = market::search::exchange::unfilled_units(ledger.config, actor, firm);
        }
        if terminal && firm != NO_ACTOR && status.contains(comptime!(EventStatus::Rejected)) {
            let at = actor as usize * ProposalLayout::WORDS;
            unfilled = ticks(
                proposals.get((at + ProposalLayout::QUANTITY_LOW) as u32),
                proposals.get((at + ProposalLayout::QUANTITY_HIGH) as u32),
            );

            if comptime!(parameters.market == MarketFlag::Household)
                && ledger.code::<FoodAccess>(actor).is(FoodAccess::Satisfied)
            {
                ledger.set_code(actor, Code::<FoodAccess>::of(FoodAccess::MatchingFailure));
            }
        }
        let filled = !equal(unfilled, zero());
        let listed = match comptime!(order) {
            FeedbackOrder::Grouped => terminal && firm != NO_ACTOR,
            FeedbackOrder::Scattered => filled,
        };
        outcome.key = select(listed, firm + 1, ABSENT_KEY);
        outcome.unfilled = native(unfilled);
        outcome.observed = u32::cast_from(observed && filled);
    }
    outcome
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
    feedback: &[u32],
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
        let demand = Columns::<SearchColumn>::new(requests, actors);
        let wanted = ticks(
            demand.get(SearchColumn::WantedLow, actor),
            demand.get(SearchColumn::WantedHigh, actor),
        );
        let budget = ticks(
            demand.get(SearchColumn::PowerLow, actor),
            demand.get(SearchColumn::PowerHigh, actor),
        );
        let at = actor as usize * ProposalLayout::WORDS;
        let filled = select(
            status.contains(comptime!(EventStatus::Accepted)),
            ticks(
                proposals.get((at + ProposalLayout::QUANTITY_LOW) as u32),
                proposals.get((at + ProposalLayout::QUANTITY_HIGH) as u32),
            ),
            zero(),
        );
        let cash = economy.ledger.value(Field::Cash, actor);
        let authorized = plus(cash, times(filled, price).record(feedback)).record(feedback);
        let funded = minimum(wanted, divide(minimum(budget, authorized), max(price, 1)));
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
pub(super) fn add_count(feedback: &[u32], base: u32, amount: &SegmentTotal) {
    let count = FeedbackRecord::at(base);
    let previous = native(count.count(feedback));
    let total = previous + amount.value;
    feedback.store_word(count.word(LOW_WORD), total as u32);
    feedback.store_word(count.word(HIGH_WORD), (total >> 32) as u32);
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
    pub(super) fn zero() -> SegmentTotal {
        SegmentTotal {
            value: 0u64.runtime(),
            overflow: false.runtime(),
        }
    }

    pub(super) fn add(&mut self, amount: u64) {
        let total = self.value + amount;
        self.overflow |= total < self.value;
        self.value = total;
    }

    pub(super) fn merge(&mut self, other: &SegmentTotal) {
        self.add(other.value);
        self.overflow |= other.overflow;
    }
}

#[derive(CubeType, CubeLaunch)]
pub(in crate::simulation) struct RecordFeedbackInput {
    pub state: Box<[u32]>,
    pub actors: Box<[u32]>,
    pub config: EconomySettings,
    pub requests: Box<[u32]>,
    pub proposals: Box<[u32]>,
    pub outcomes: Box<[u32]>,
    pub feedback: Box<[u32]>,
    pub control: Box<[u32]>,
    pub journal: Box<[u32]>,
    pub tiles: u32,
    pub ids: u32,
    pub parameters: EconomyParameters,
    #[cube(comptime)]
    pub origin: orders::FeedbackOrigin,
    #[cube(comptime)]
    pub order: FeedbackOrder,
    #[cube(comptime)]
    pub tile: FeedbackTile,
}

pub(in crate::simulation) struct RecordFeedback;

#[cube]
impl Kernel for RecordFeedback {
    type Input = RecordFeedbackInput;

    fn execute(input: RecordFeedbackInput, space: &Partitioning) {
        let mut config = EconomyConfig::of(input.config);
        let mut parameters = input.parameters;
        parameters.refresh(&mut config);
        let state = Words::buffer(&input.state);
        let actors = ActorTable::buffer(&input.actors);
        let mut view = EconomyView::new(&state, &actors, &config);
        let requests = Words::buffer(&input.requests);
        let mut proposals = Words::buffer(&input.proposals);
        let mut outcomes = Words::buffer(&input.outcomes);
        let control = Words::buffer(&input.control);
        let tile = comptime!(input.tile);
        let mut journal = FeedbackJournal::new(Words::buffer(&input.journal), input.tiles, tile);
        let span = comptime!(tile.entries());
        let tracking = comptime!(staple_tracking(
            parameters.discovery,
            config.separate_stores,
            parameters.market,
        ));
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let context =
                    orders::FeedbackContext::of(&input.feedback, &control, comptime!(input.origin));
                let events = min(feedback_events(&context, &parameters), input.ids);
                if members.item == 0 {
                    journal.set_header(comptime!(JournalHeader::EVENTS), events);
                    journal.set_header(comptime!(JournalHeader::SOURCE), context.source);
                    journal.set_header(comptime!(JournalHeader::RECORDED), context.events);
                    journal.set_header(comptime!(JournalHeader::LATCHED), context.latched);
                    if comptime!(tracking == Feature::Enabled) {
                        journal.set_header(
                            comptime!(JournalHeader::SNAPSHOT),
                            StapleJournal::new(config.actors).records(&input.feedback),
                        );
                    }
                }
                if members.group * span < events {
                    let mut entries = TileEntries::new(tile);
                    let mut requested = 0u32;
                    #[unroll]
                    for item in 0..comptime!(tile.items) {
                        let local = item * comptime!(tile.lanes) + members.unit;
                        let id = members.group * span + local;
                        journal.store(id, comptime!(FeedbackEntry::REQUEST), 0u32);
                        let outcome = record_feedback(
                            &mut view,
                            &requests,
                            &mut proposals,
                            &mut outcomes,
                            &input.feedback,
                            &mut journal,
                            &parameters,
                            &context,
                            id,
                            comptime!(input.order),
                        );
                        entries.stash(local, &outcome);
                        requested += journal.field(id, comptime!(FeedbackEntry::REQUEST));
                    }
                    journal.collect(&mut entries, comptime!(input.order), tile, &members);
                    if comptime!(tracking == Feature::Enabled) {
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
}

#[derive(CubeType, CubeLaunch)]
pub(in crate::simulation) struct FoldFeedbackInput {
    pub feedback: Box<[u32]>,
    pub journal: Box<[u32]>,
    pub tiles: u32,
    pub actors: u32,
    #[cube(comptime)]
    pub origin: orders::FeedbackOrigin,
    #[cube(comptime)]
    pub order: FeedbackOrder,
    #[cube(comptime)]
    pub tile: FeedbackTile,
    #[cube(comptime)]
    pub stores: Feature,
    #[cube(comptime)]
    pub tracking: Feature,
}

pub(in crate::simulation) struct FoldFeedback;

#[cube]
impl Kernel for FoldFeedback {
    type Input = FoldFeedbackInput;

    fn execute(input: FoldFeedbackInput, space: &Partitioning) {
        let tile = comptime!(input.tile);
        let journal = FeedbackJournal::new(Words::buffer(&input.journal), input.tiles, tile);
        let staple = StapleJournal::new(input.actors);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let events = journal.header(comptime!(JournalHeader::EVENTS));
                let tiles = ceildiv(events, comptime!(tile.entries()));
                if comptime!(input.origin != orders::FeedbackOrigin::Header) && members.item == 0 {
                    orders::FeedbackContext {
                        source: journal.header(comptime!(JournalHeader::SOURCE)),
                        events: journal.header(comptime!(JournalHeader::RECORDED)),
                        latched: journal.header(comptime!(JournalHeader::LATCHED)),
                    }
                    .store(&input.feedback);
                }
                if members.group < tiles {
                    match comptime!(input.order) {
                        FeedbackOrder::Grouped => journal.grouped_run(events, tile, &members).fold(
                            &input.feedback,
                            &staple,
                            comptime!(input.stores),
                        ),
                        FeedbackOrder::Scattered => journal.scattered_runs(
                            &input.feedback,
                            &staple,
                            tiles,
                            tile,
                            comptime!(input.stores),
                            &members,
                        ),
                    }
                    if comptime!(input.tracking == Feature::Enabled) {
                        journal.allocate_requests(&input.feedback, &staple, tiles, tile, &members);
                    }
                }
            }
        }
    }
}

#[cube]
pub(in crate::simulation::economy) fn apply_feedback(
    ledger: &mut Ledger<'_>,
    feedback: &[u32],
    id: u32,
) {
    let config = ledger.config;
    if id < config.actors {
        let unfilled = FeedbackRecord::at(unfilled_offset(id)).count(feedback);
        ledger.set(Field::Unfilled, id, unfilled);
    }
}
