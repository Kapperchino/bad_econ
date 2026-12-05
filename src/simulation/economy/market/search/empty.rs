use super::*;
use crate::domain::SupplierCacheLayout;
use crate::simulation::parallel::bits::next_power_of_two;
use crate::simulation::storage::rows::{RecordView, RecordViewMut, word_layout};
use crate::simulation::storage::tiles::{LocalWords, WordStore, WordStoreExpand};
use spatial::Bounds;

pub(super) const BLOCK: u32 = 8;
pub(super) const LIMIT: u32 = SupplierCacheLayout::SUPPLIER_LIMIT as u32;
const INLINE_WORDS: u32 = SupplierCacheLayout::INLINE_WORDS as u32;
const FIELDS: u32 = BoundRecord::WORDS as u32;
const CACHE_STATE_BITS: u32 = 4;
const CACHE_STATE_MASK: u32 = (1 << CACHE_STATE_BITS) - 1;
const CACHE_STOCKED_MASK: u32 = (1 << 12) - 1;
const CACHE_SUMMARY_SHIFT: u32 = 16;
const CACHE_SUMMARY_MASK: u32 = u32::MAX << CACHE_SUMMARY_SHIFT;
const CACHE_ENTRIES_SHIFT: u32 = 30;
const CACHE_WORD_MASK: u32 = LIMIT / 32 - 1;

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CacheEntries {
    Empty = 0,
    SingleWord = 1,
    MultipleWords = 2,
}
}

impl CacheEntries {
    const EMPTY_WORD: u32 = Self::Empty as u32;
    const SINGLE_WORD: u32 = Self::SingleWord as u32;
}

word_layout!(struct BoundRecord {
    price: u32 => PRICE,
    min_x: u32 => MIN_X,
    max_x: u32 => MAX_X,
    min_y: u32 => MIN_Y,
    max_y: u32 => MAX_Y,
    stocked: u32 => STOCKED,
    minimum_quote: u32 => MINIMUM_QUOTE,
});

#[cube]
fn bound_record(config: &EconomyConfig, node: u32) -> usize {
    scratch_slot(ScratchRegion::BoundsTree, config.actors, node * FIELDS) as usize
}

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NodeState {
    Branch = 0,
    Leaf = 1,
    Pruned = 2,
}
}

impl NodeState {
    const BRANCH_WORD: u32 = Self::Branch as u32;
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CacheMode {
    Discard,
    Capture,
}

#[derive(CubeType)]
pub(super) struct Offer {
    pub actor: u32,
    pub trip: u32,
}

#[derive(CubeType)]
struct Winner {
    actor: u32,
    trip: u32,
    score: u32,
    cell: u32,
    rank: u32,
    summary: u32,
}

#[derive(CubeType)]
pub(super) struct Buyer {
    actor: u32,
    location: BuyerLocation,
    cash: Ticks,
    rotation: u32,
}

#[cube]
impl Buyer {
    pub(super) fn new(
        actor: u32,
        location: BuyerLocation,
        cash: Ticks,
        settlement_rotation: u32,
    ) -> Self {
        Buyer {
            actor,
            location,
            cash,
            rotation: settlement_rotation + actor,
        }
    }
}

#[derive(CubeType)]
pub(super) struct EmptySuppliers<'a> {
    config: &'a EconomyConfig,
    spatial: &'a Words,
    scratch: &'a Words,
    count: u32,
}

#[cube]
fn cache_word(config: &EconomyConfig, buyer: u32, word: u32) -> u32 {
    select(
        word < INLINE_WORDS,
        column_word::<ConsumerColumn>(
            ConsumerColumn::Cache,
            config.actors,
            INLINE_WORDS * buyer + word,
        ),
        (comptime!(ConsumerColumn::CacheOverflow.column()) + word - INLINE_WORDS) * config.actors
            + buyer,
    )
}

#[cube]
fn clear_cache<S: WordStore>(config: &EconomyConfig, cache: &mut S, buyer: u32, count: u32) {
    for word in 0..ceildiv(max(count, 1), 32) {
        cache.put(cache_word(config, buyer, word), 0);
    }
}

#[cube]
fn record_word(summary: u32, word: u32) -> u32 {
    let entries = Code::<CacheEntries>::load(summary >> CACHE_ENTRIES_SHIFT);
    let first = (summary >> CACHE_SUMMARY_SHIFT) & CACHE_WORD_MASK;
    let updated = match entries.bits() {
        CacheEntries::EMPTY_WORD => code_word::<CacheEntries>(CacheEntries::SingleWord),
        CacheEntries::SINGLE_WORD => Code::<CacheEntries>::select(
            first == word,
            Code::<CacheEntries>::of(CacheEntries::SingleWord),
            Code::<CacheEntries>::of(CacheEntries::MultipleWords),
        )
        .bits(),
        _ => code_word::<CacheEntries>(CacheEntries::MultipleWords),
    };
    let first = select(entries.is(CacheEntries::Empty), word, first);
    (summary & !CACHE_SUMMARY_MASK)
        | (updated << CACHE_ENTRIES_SHIFT)
        | (first << CACHE_SUMMARY_SHIFT)
}

#[cube]
pub(super) fn key(config: &EconomyConfig, x: u32, y: u32) -> u32 {
    let tile = ceildiv(config.map_size, 128);
    let x = x / tile;
    let y = y / tile;
    let mut key = 0u32;
    #[unroll]
    for bit in 0..7u32 {
        key |= ((x >> bit) & 1) << (2 * bit);
        key |= ((y >> bit) & 1) << (2 * bit + 1);
    }
    key
}

#[cube]
fn leaves(count: u32) -> u32 {
    next_power_of_two(ceildiv(count, BLOCK))
}

#[cube]
fn tree(config: &EconomyConfig, count: u32) -> bool {
    2 * leaves(count) * FIELDS <= config.actors + 512
}

#[cube]
pub(super) fn sort(
    config: &EconomyConfig,
    spatial: &Words,
    scratch: &mut Words,
    searches: &mut Words,
    #[comptime] mode: parallel::ScanMode,
    #[comptime] directory: ShopDirectory,
    members: &Members,
) {
    let count = SpatialView::new(spatial, config).seller_count();
    if members.group == 0 && count > 0 && count <= LIMIT {
        let chunk = LIMIT / members.width;
        let start = members.unit * chunk;
        let end = min(start + chunk, count);
        let mut offered = 0u32;
        for member in start..end {
            offered += u32::cast_from(index::Supply::load(&*scratch, member).offered);
        }
        let prefix = parallel::scan_prefix(offered, comptime!(mode), members);
        let mut target = prefix.inclusive - offered;
        for member in start..end {
            if index::Supply::load(&*scratch, member).offered {
                ColumnsMut::<ConsumerColumn>::new(searches, config.actors).set(
                    ConsumerColumn::StockedMembers,
                    target,
                    member,
                );
                target += 1;
            }
        }
        if members.unit == 0 {
            ColumnsMut::<ScratchRegion>::new(scratch, config.actors).set(
                ScratchRegion::SORTED_MEMBERS,
                count,
                prefix.total,
            );
        }
        if comptime!(directory == ShopDirectory::Reuse) {
            let mut position = members.unit;
            while position < count {
                let saved = Columns::<ConsumerColumn>::new(&*searches, config.actors)
                    .get(ConsumerColumn::SAVED_DIRECTORY, position);
                ColumnsMut::<ScratchRegion>::new(scratch, config.actors).set(
                    ScratchRegion::SORTED_MEMBERS,
                    position,
                    saved,
                );
                position += members.width;
            }
        } else {
            let mut sorted = Shared::<[u32]>::new_slice(LIMIT as usize);
            let length = 1u32 << (32 - (count - 1).leading_zeros());
            let mut position = members.unit;
            while position < length {
                let mut packed = max_word();
                if position < count {
                    packed = (Columns::<ScratchRegion>::new(&*scratch, config.actors)
                        .get(ScratchRegion::EMPTY_KEYS, position)
                        << 11)
                        | position;
                }
                sorted[position as usize] = packed;
                position += members.width;
            }
            sync_cube();
            let mut width = 2u32;
            while width <= length {
                let mut stride = width / 2;
                while stride > 0 {
                    let mut position = members.unit;
                    while position < length {
                        let other = position ^ stride;
                        if other > position {
                            let low = min(sorted[position as usize], sorted[other as usize]);
                            let high = max(sorted[position as usize], sorted[other as usize]);
                            let ascending = position & width == 0;
                            sorted[position as usize] = select(ascending, low, high);
                            sorted[other as usize] = select(ascending, high, low);
                        }
                        position += members.width;
                    }
                    sync_cube();
                    stride /= 2;
                }
                width *= 2;
            }
            let mut position = members.unit;
            while position < count {
                let member = sorted[position as usize] & (LIMIT - 1);
                ColumnsMut::<ScratchRegion>::new(scratch, config.actors).set(
                    ScratchRegion::SORTED_MEMBERS,
                    position,
                    member,
                );
                if comptime!(directory == ShopDirectory::Save) {
                    ColumnsMut::<ConsumerColumn>::new(searches, config.actors).set(
                        ConsumerColumn::SAVED_DIRECTORY,
                        position,
                        member,
                    );
                }
                position += members.width;
            }
        }
    }
}

#[cfg(test)]
#[cube]
pub(super) fn sort_scalar(
    config: &EconomyConfig,
    spatial: &Words,
    scratch: &mut Words,
    searches: &mut Words,
    members: &Members,
) {
    let count = SpatialView::new(spatial, config).seller_count();
    let member = members.item;
    if member < count && count <= LIMIT {
        let keys = Columns::<ScratchRegion>::new(&*scratch, config.actors);
        let key = keys.get(ScratchRegion::EMPTY_KEYS, member);
        let mut rank = 0u32;
        let mut stocked_rank = 0u32;
        for other in 0..count {
            let other_key = keys.get(ScratchRegion::EMPTY_KEYS, other);
            rank += u32::cast_from(other_key < key || other_key == key && other < member);
            stocked_rank +=
                u32::cast_from(other < member && index::Supply::load(&*scratch, other).offered);
        }
        ColumnsMut::<ScratchRegion>::new(scratch, config.actors).set(
            ScratchRegion::SORTED_MEMBERS,
            rank,
            member,
        );
        if index::Supply::load(&*scratch, member).offered {
            ColumnsMut::<ConsumerColumn>::new(searches, config.actors).set(
                ConsumerColumn::StockedMembers,
                stocked_rank,
                member,
            );
        }
        if member == 0 {
            let mut total = 0u32;
            for other in 0..count {
                total += u32::cast_from(index::Supply::load(&*scratch, other).offered);
            }
            ColumnsMut::<ScratchRegion>::new(scratch, config.actors).set(
                ScratchRegion::SORTED_MEMBERS,
                count,
                total,
            );
        }
    }
}

#[cube]
fn write_bound(
    actors: &ActorTable,
    config: &EconomyConfig,
    spatial: &Words,
    scratch: &mut Words,
    node: u32,
    start: u32,
    end: u32,
    #[comptime] mode: parallel::ScanMode,
) {
    let sellers = SpatialView::new(spatial, config);
    let mut price = max_word();
    let mut bounds = Bounds::starting(max_word());
    let mut stocked = 0u32;
    let mut minimum_quote = max_word();
    let mut position = start;
    let mut stride = 1u32;
    let mut writer = true;
    if comptime!(mode == parallel::ScanMode::Plane) && PLANE_DIM == 32 {
        position += UNIT_POS_PLANE;
        stride = 32;
        writer = UNIT_POS_PLANE == 0;
    }
    while position < end {
        let member = Columns::<ScratchRegion>::new(&*scratch, config.actors)
            .get(ScratchRegion::SORTED_MEMBERS, position);
        let supply = index::Supply::load(&*scratch, member);
        stocked += u32::cast_from(supply.offered);
        if (supply.offered || supply.producer) && supply.quote > 0 {
            minimum_quote = min(minimum_quote, supply.quote);
        }
        if supply.empty_listing() {
            let actor = sellers.seller(member);
            let x = actors.x(actor);
            let y = actors.y(actor);
            price = min(price, supply.quote);
            bounds.include(x, y);
        }
        position += stride;
    }
    if comptime!(mode == parallel::ScanMode::Plane) && PLANE_DIM == 32 {
        price = plane_min(price);
        bounds.min_x = plane_min(bounds.min_x);
        bounds.max_x = plane_max(bounds.max_x);
        bounds.min_y = plane_min(bounds.min_y);
        bounds.max_y = plane_max(bounds.max_y);
        stocked = plane_sum(stocked);
        minimum_quote = plane_min(minimum_quote);
    }
    if writer {
        let mut record = RecordViewMut::at(scratch, bound_record(config, node));
        record.set_number(BoundRecord::PRICE, price);
        record.set_number(BoundRecord::MIN_X, bounds.min_x);
        record.set_number(BoundRecord::MAX_X, bounds.max_x);
        record.set_number(BoundRecord::MIN_Y, bounds.min_y);
        record.set_number(BoundRecord::MAX_Y, bounds.max_y);
        record.set_number(BoundRecord::STOCKED, stocked);
        record.set_number(BoundRecord::MINIMUM_QUOTE, minimum_quote);
    }
}

#[cube]
pub(super) fn bounds(
    actors: &ActorTable,
    config: &EconomyConfig,
    spatial: &Words,
    scratch: &mut Words,
    #[comptime] mode: parallel::ScanMode,
    members: &Members,
) {
    let count = SpatialView::new(spatial, config).seller_count();
    if count <= LIMIT {
        let mut invocation = members.item;
        if comptime!(mode == parallel::ScanMode::Plane) && PLANE_DIM == 32 {
            invocation /= 32;
        }
        let leaves = leaves(count);
        if tree(config, count) {
            for node in 4 * invocation + 1..min(4 * invocation + 5, 2 * leaves) {
                let level = 1u32 << (31 - node.leading_zeros());
                let width = leaves / level * BLOCK;
                let start = (node - level) * width;
                let end = min(start + width, count);
                write_bound(
                    actors,
                    config,
                    spatial,
                    scratch,
                    node,
                    min(start, end),
                    end,
                    comptime!(mode),
                );
            }
        } else if invocation < ceildiv(count, BLOCK) {
            write_bound(
                actors,
                config,
                spatial,
                scratch,
                invocation,
                invocation * BLOCK,
                min((invocation + 1) * BLOCK, count),
                comptime!(mode),
            );
        }
    }
}

#[cube]
impl<'a> EmptySuppliers<'a> {
    pub(super) fn new(
        config: &'a EconomyConfig,
        spatial: &'a Words,
        scratch: &'a Words,
        count: u32,
    ) -> Self {
        EmptySuppliers::<'a> {
            config,
            spatial,
            scratch,
            count,
        }
    }

    pub(super) fn cache_fits(&self, searches: &Words) -> bool {
        let config = self.config;
        let extra = max(ceildiv(self.count, 32), INLINE_WORDS) - INLINE_WORDS;
        let fields = comptime!(ConsumerColumn::CacheOverflow.column() as usize) + extra as usize;
        fields * config.actors as usize <= searches.len() as usize
    }

    pub(super) fn compacted(&self) -> bool {
        self.config.spatial_side == 1 && self.count <= LIMIT
    }

    pub(super) fn stock_cursor(&self, searches: &Words, stocked: u32, target: u32) -> u32 {
        let mut low = 0u32;
        let mut high = stocked;
        while low < high {
            let middle = (low + high) / 2;
            let member = Columns::<ConsumerColumn>::new(searches, self.config.actors)
                .get(ConsumerColumn::StockedMembers, middle);
            if member < target {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        select(low < stocked, low, 0)
    }

    pub(super) fn affordable(&self, cash: Ticks) -> bool {
        let mut affordable = true;
        if tree(self.config, self.count) {
            let quote = RecordView::at(self.scratch, bound_record(self.config, 1u32))
                .number(BoundRecord::MINIMUM_QUOTE);
            affordable = !lt(cash, ticks(quote, 0));
        }
        affordable
    }

    pub(super) fn stocked_count(&self) -> u32 {
        let count = self.count;
        let mut stocked = count;
        if count <= LIMIT {
            stocked = select(
                count == 0,
                0u32,
                Columns::<ScratchRegion>::new(self.scratch, self.config.actors)
                    .get(ScratchRegion::SORTED_MEMBERS, count),
            );
        }
        stocked
    }

    fn first_block(&self, target: u32) -> u32 {
        let count = self.count;
        let mut low = 0u32;
        let mut high = count;
        while low < high {
            let middle = (low + high) / 2;
            let regions = Columns::<ScratchRegion>::new(self.scratch, self.config.actors);
            let member = regions.get(ScratchRegion::SORTED_MEMBERS, middle);
            let key = regions.get(ScratchRegion::EMPTY_KEYS, member);
            if key < target {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        min(low, max(count, 1) - 1) / BLOCK
    }

    fn possible(&self, node: u32, buyer: &Buyer, winner: &Winner) -> bool {
        let config = self.config;
        let record = RecordView::at(self.scratch, bound_record(config, node));
        let price = record.number(BoundRecord::PRICE);
        let mut possible = false;
        if price != u32::MAX && !lt(buyer.cash, ticks(price, 0)) {
            let distance = buyer.location.distance_to_bounds(&Bounds {
                min_x: record.number(BoundRecord::MIN_X),
                max_x: record.number(BoundRecord::MAX_X),
                min_y: record.number(BoundRecord::MIN_Y),
                max_y: record.number(BoundRecord::MAX_Y),
            });
            possible = distance <= config.search_radius && price <= winner.score;
        }
        possible
    }

    fn visit<S: WordStore>(
        &self,
        actors: &ActorTable,
        cache: &mut S,
        buyer: &Buyer,
        winner: &mut Winner,
        block: u32,
        #[comptime] cache_mode: CacheMode,
    ) {
        let config = self.config;
        let sellers = SpatialView::new(self.spatial, config);
        let scratch = self.scratch;
        let grid = indexing::market_grid(config);
        let cells = grid.cell_count();
        let count = self.count;
        let rotation = buyer.rotation % max(count, 1);
        for position in block * BLOCK..min((block + 1) * BLOCK, count) {
            let member = Columns::<ScratchRegion>::new(scratch, config.actors)
                .get(ScratchRegion::SORTED_MEMBERS, position);
            let supply = index::Supply::load(scratch, member);
            let seller = sellers.seller(member);
            let empty_listing = supply.empty_listing();
            if empty_listing && seller != buyer.actor && !lt(buyer.cash, ticks(supply.quote, 0)) {
                let sx = actors.x(seller);
                let sy = actors.y(seller);
                let distance = buyer.location.distance_to(sx, sy);
                let mut cell = 0u32;
                let mut relative = member;
                let mut length = count;
                let mut cell_rotation = rotation;
                if cells > 1 {
                    cell = grid.cell_at(sx, sy);
                    let begin = sellers.cell_start(cell);
                    length = sellers.cell_end(cell) - begin;
                    relative = member - begin;
                    cell_rotation = buyer.rotation % max(length, 1);
                }
                let rank = select(
                    relative >= cell_rotation,
                    relative - cell_rotation,
                    relative + length - cell_rotation,
                );
                let preceding = cell < winner.cell || cell == winner.cell && rank < winner.rank;
                let score = supply.quote;
                let improves = score < winner.score
                    || score == winner.score
                        && (preceding || comptime!(cache_mode == CacheMode::Capture));
                if distance <= config.search_radius && improves {
                    if comptime!(cache_mode == CacheMode::Capture) {
                        if score < winner.score {
                            clear_cache::<S>(config, cache, buyer.actor, count);
                            winner.summary &= !CACHE_SUMMARY_MASK;
                        }
                        if score <= winner.score {
                            let word = cache_word(config, buyer.actor, member / 32);
                            cache.put(word, cache.word(word) | (1 << (member % 32)));
                            winner.summary = record_word(winner.summary, member / 32);
                        }
                    }
                    if score < winner.score || score == winner.score && preceding {
                        winner.actor = seller;
                        winner.trip = distance;
                        winner.score = score;
                        winner.cell = cell;
                        winner.rank = rank;
                    }
                }
            }
        }
    }

    fn query_with_cache<S: WordStore>(
        &self,
        actors: &ActorTable,
        cache: &mut S,
        buyer: &Buyer,
        cache_header: u32,
        #[comptime] cache_mode: CacheMode,
    ) -> Offer {
        let config = self.config;
        let count = self.count;
        let blocks = ceildiv(count, BLOCK);
        let first = self.first_block(key(config, buyer.location.x, buyer.location.y));
        let mut winner = Winner {
            actor: no_actor(),
            trip: 0u32,
            score: max_word(),
            cell: max_word(),
            rank: max_word(),
            summary: cache_header,
        };
        if tree(config, count) {
            self.visit::<S>(actors, cache, buyer, &mut winner, first, cache_mode);
            let leaves = leaves(count);
            let mut node = 1u32;
            while node < 2 * leaves {
                let possible = self.possible(node, buyer, &winner);
                let state = Code::<NodeState>::select(
                    possible,
                    Code::<NodeState>::select(
                        node < leaves,
                        Code::<NodeState>::of(NodeState::Branch),
                        Code::<NodeState>::of(NodeState::Leaf),
                    ),
                    Code::<NodeState>::of(NodeState::Pruned),
                );
                match state.bits() {
                    NodeState::BRANCH_WORD => node *= 2,
                    _ => {
                        if state.is(NodeState::Leaf) && node != leaves + first {
                            self.visit::<S>(
                                actors,
                                cache,
                                buyer,
                                &mut winner,
                                node - leaves,
                                cache_mode,
                            );
                        }
                        let mut ancestor = node;
                        while ancestor > 1 && ancestor & 1 == 1 {
                            ancestor /= 2;
                        }
                        node = select(ancestor > 1, ancestor + 1, 2 * leaves);
                    }
                }
            }
        } else {
            for step in 0..blocks {
                let position = first + step;
                let block = select(position < blocks, position, position - blocks);
                if self.possible(block, buyer, &winner) {
                    self.visit::<S>(actors, cache, buyer, &mut winner, block, cache_mode);
                }
            }
        }
        if comptime!(cache_mode == CacheMode::Capture) {
            cache.put(
                column_word::<ConsumerColumn>(
                    ConsumerColumn::CacheSummary,
                    config.actors,
                    buyer.actor,
                ),
                winner.summary,
            );
        }
        Offer {
            actor: winner.actor,
            trip: winner.trip,
        }
    }

    pub(super) fn query(&self, actors: &ActorTable, buyer: &Buyer) -> Offer {
        let mut cache = LocalWords::new(1usize);
        self.query_with_cache::<LocalWords>(
            actors,
            &mut cache,
            buyer,
            0u32,
            comptime!(CacheMode::Discard),
        )
    }

    fn cached_offer(
        &self,
        actors: &ActorTable,
        cache: &Words,
        buyer: &Buyer,
        captured: u32,
    ) -> Offer {
        let config = self.config;
        let stores = SpatialView::single_cell(self.spatial, config);
        let count = stores.seller_count();
        let entries = Code::<CacheEntries>::load(captured >> CACHE_ENTRIES_SHIFT);
        let mut chosen = no_actor();
        match entries.bits() {
            CacheEntries::EMPTY_WORD => (),
            CacheEntries::SINGLE_WORD => {
                let rotation = buyer.rotation % max(count, 1);
                let word = (captured >> CACHE_SUMMARY_SHIFT) & CACHE_WORD_MASK;
                let mask = cache.get(cache_word(config, buyer.actor, word));
                let start = select(word == rotation / 32, rotation % 32, 0);
                let after = mask & (u32::MAX << start);
                if mask != 0 {
                    chosen = word * 32
                        + select(after != 0, after.trailing_zeros(), mask.trailing_zeros());
                }
            }
            _ => {
                let rotation = buyer.rotation % max(count, 1);
                let words = ceildiv(max(count, 1), 32);
                let first = rotation / 32;
                let mask = cache.get(cache_word(config, buyer.actor, first));
                let after = mask & (u32::MAX << (rotation % 32));
                if after != 0 {
                    chosen = first * 32 + after.trailing_zeros();
                }
                let mut step = 1u32;
                while chosen == NO_ACTOR && step < words {
                    let shifted = first + step;
                    let word = select(shifted < words, shifted, shifted - words);
                    let current = cache.get(cache_word(config, buyer.actor, word));
                    if current != 0 {
                        chosen = word * 32 + current.trailing_zeros();
                    }
                    step += 1;
                }
                if chosen == NO_ACTOR && mask != 0 {
                    chosen = first * 32 + mask.trailing_zeros();
                }
            }
        }
        let mut actor = no_actor();
        let mut trip = 0u32;
        if chosen < count {
            actor = stores.seller(chosen);
            trip = actors.distance(buyer.actor, actor);
        }
        Offer { actor, trip }
    }

    pub(super) fn cached_query(
        &self,
        actors: &ActorTable,
        cache: &mut Words,
        buyer: &Buyer,
        good: u32,
    ) -> Offer {
        let config = self.config;
        let valid =
            column_word::<ConsumerColumn>(ConsumerColumn::CacheSummary, config.actors, buyer.actor);
        let cash_low =
            column_word::<ConsumerColumn>(ConsumerColumn::CashLow, config.actors, buyer.actor);
        let cash_high =
            column_word::<ConsumerColumn>(ConsumerColumn::CashHigh, config.actors, buyer.actor);
        let count = SpatialView::single_cell(self.spatial, config).seller_count();
        let stocked = self.stocked_count();
        let captured = cache.get(valid);
        let prior_stocked = (captured >> CACHE_STATE_BITS) & CACHE_STOCKED_MASK;
        let unchanged = select(
            good == good_word(Good::Bread),
            stocked == prior_stocked,
            stocked <= prior_stocked,
        );
        let cached = captured & CACHE_STATE_MASK > 0
            && unchanged
            && cache.get(cash_low) == buyer.cash.extract(LOW_WORD)
            && cache.get(cash_high) == buyer.cash.extract(HIGH_WORD);
        let mut offer = Offer {
            actor: no_actor(),
            trip: 0u32,
        };
        if cached {
            let selected = self.cached_offer(actors, &*cache, buyer, captured);
            offer.actor = selected.actor;
            offer.trip = selected.trip;
            cache.set(
                valid,
                (captured & CACHE_SUMMARY_MASK) | 1 | (stocked << CACHE_STATE_BITS),
            );
        } else {
            clear_cache::<Words>(config, cache, buyer.actor, count);
            cache.set(valid, 0);
            let selected = self.query_with_cache::<Words>(
                actors,
                cache,
                buyer,
                1 | (stocked << CACHE_STATE_BITS),
                comptime!(CacheMode::Capture),
            );
            offer.actor = selected.actor;
            offer.trip = selected.trip;
            cache.set(cash_low, buyer.cash.extract(LOW_WORD));
            cache.set(cash_high, buyer.cash.extract(HIGH_WORD));
        }
        offer
    }
}
