use super::*;
use bad_econ_compute::gpu::device::MAX_WORKGROUP_SIZE;
use bad_econ_compute::parallel::bits::{next_power_of_two, pack_pair};

const SORTED: usize = 2048;
const BATCH: usize = MAX_WORKGROUP_SIZE as usize;
const SPAN: u32 = 8;
const RING: usize = BATCH * (SPAN as usize + 1);

#[derive(CubeType)]
pub struct ShopAllotment<'a> {
    state: Words,
    actors: ActorTable,
    config: &'a EconomyConfig,
    spatial: Words,
    searches: Words,
    scratch: Words,
    control: Box<[u32]>,
    parameters: &'a EconomyParameters,
}

#[derive(CubeType)]
struct Queue {
    open: u32,
    head: u32,
    held: u32,
}

#[cube]
impl Queue {
    fn slot(&self, offset: u32) -> u32 {
        (self.head + offset) % comptime!(RING as u32)
    }

    fn tail(&self) -> u32 {
        self.slot(self.held)
    }
}

#[derive(CubeType, Clone, Copy)]
struct ShopList {
    count: u32,
    stores: u32,
    sorted: bool,
}

#[derive(CubeType)]
struct Shopper {
    id: u32,
    priority: u32,
    wanted: Ticks,
    budget: Ticks,
    location: BuyerLocation,
    knowledge: ShopKnowledge,
    cursor: u32,
}

#[derive(CubeType, Clone, Copy)]
struct Pick {
    entry: u32,
    quote: u32,
    rank: u32,
}

#[derive(CubeType, Clone, Copy)]
struct Claim {
    entry: u32,
    take: u32,
    quote: u32,
}

#[cube]
impl Pick {
    fn none(stores: u32) -> Pick {
        Pick {
            entry: NO_ACTOR,
            quote: max_word(),
            rank: stores,
        }
    }

    fn consider(&mut self, entry: u32, quote: u32, rank: u32) {
        let better = quote < self.quote || (quote == self.quote && rank < self.rank);
        self.entry = select(better, entry, self.entry);
        self.quote = select(better, quote, self.quote);
        self.rank = select(better, rank, self.rank);
    }

    fn or(&self, other: &Pick) -> Pick {
        let chosen = self.entry != NO_ACTOR;
        Pick {
            entry: select(chosen, self.entry, other.entry),
            quote: select(chosen, self.quote, other.quote),
            rank: select(chosen, self.rank, other.rank),
        }
    }
}

#[cube]
impl<'a> ShopAllotment<'a> {
    pub(crate) fn new(input: &'a SearchInput) -> Self {
        ShopAllotment::<'a> {
            state: input.state.clone(),
            actors: input.actors.clone(),
            config: &input.config,
            spatial: input.spatial.clone(),
            searches: input.searches.clone(),
            scratch: input.scratch.clone(),
            control: input.control.clone(),
            parameters: &input.parameters,
        }
    }

    pub(super) fn rank(&mut self, members: &Members) {
        let actors = self.config.actors;
        let jobs = self.control[SEARCHES_WORD];
        let job = min(members.item, max(jobs, 1) - 1);
        let buyer =
            Columns::<SearchColumn>::new(&self.searches, actors).get(SearchColumn::Jobs, job);
        let priority = Columns::<BreadColumn>::new(&self.searches, actors)
            .get(BreadColumn::Priority, min(buyer, actors - 1));
        if members.item < jobs && buyer < actors && priority != 0 {
            ColumnsMut::<BreadColumn>::new(&self.searches, actors).set(
                BreadColumn::ByPriority,
                priority - 1,
                buyer + 1,
            );
        }
        if members.item < jobs && buyer < actors {
            let misses =
                Columns::<BreadColumn>::new(&self.searches, actors).get(BreadColumn::Misses, buyer);
            ColumnsMut::<BreadColumn>::new(&self.searches, actors).set(
                BreadColumn::Misses,
                buyer,
                misses + 1,
            );
        }
    }

    pub(super) fn allot(&mut self, members: &Members) {
        let actors = self.config.actors;
        let jobs = self.control[SEARCHES_WORD];
        let mut keys = Shared::<[u64]>::new_slice(SORTED);
        let list = self.list_shops(jobs, &mut keys, members);
        let mut ring = Shared::<[u32]>::new_slice(RING);
        let mut entries = Shared::<[u32]>::new_slice(BATCH);
        let mut takes = Shared::<[u32]>::new_slice(BATCH);
        let mut queue = Queue {
            open: 0u32,
            head: 0u32,
            held: 0u32,
        };
        let sparse = jobs <= comptime!(SORTED as u32);
        if sparse {
            queue.held = self.sort_jobs(jobs, &mut keys, &mut ring, members);
        }
        let mut walked = 0u32;
        let mut base = select(sparse, actors, 0u32);
        while base < actors && walked < jobs && queue.open < list.count {
            let count = self.stage(base, queue.tail(), &mut ring, members);
            queue.held += count;
            walked += count;
            while queue.held >= members.width {
                self.drain(&list, &mut queue, &ring, &mut entries, &mut takes, members);
            }
            base += members.width * comptime!(SPAN);
        }
        while queue.held > 0 && queue.open < list.count {
            self.drain(&list, &mut queue, &ring, &mut entries, &mut takes, members);
        }
    }

    fn drain(
        &mut self,
        list: &ShopList,
        queue: &mut Queue,
        ring: &Shared<[u32]>,
        entries: &mut Shared<[u32]>,
        takes: &mut Shared<[u32]>,
        members: &Members,
    ) {
        let batch = min(queue.held, members.width);
        let buyer = select(
            members.unit < batch,
            ring[queue.slot(members.unit) as usize],
            NO_ACTOR,
        );
        sync_cube();
        queue.open = self.settle(list, queue.open, buyer, entries, takes, members);
        queue.head = queue.slot(batch);
        queue.held -= batch;
    }

    fn stage(&self, base: u32, tail: u32, ring: &mut Shared<[u32]>, members: &Members) -> u32 {
        let actors = self.config.actors;
        let order = Columns::<BreadColumn>::new(&self.searches, actors);
        let first = base + members.unit * comptime!(SPAN);
        let mut found = 0u32;
        let mut offset = 0u32;
        while offset < comptime!(SPAN) {
            let slot = first + offset;
            found += u32::cast_from(
                slot < actors && order.get(BreadColumn::ByPriority, min(slot, actors - 1)) != 0,
            );
            offset += 1;
        }
        let prefix = parallel::scan_prefix(found, comptime!(self.parameters.scan), members);
        let mut at = tail + prefix.inclusive - found;
        offset = 0u32;
        while offset < comptime!(SPAN) {
            let slot = first + offset;
            let value = select(
                slot < actors,
                order.get(BreadColumn::ByPriority, min(slot, actors - 1)),
                0u32,
            );
            if value != 0 {
                ring[(at % comptime!(RING as u32)) as usize] = value - 1;
            }
            at += u32::cast_from(value != 0);
            offset += 1;
        }
        sync_cube();
        prefix.total
    }

    fn settle(
        &mut self,
        list: &ShopList,
        open: u32,
        buyer: u32,
        entries: &mut Shared<[u32]>,
        takes: &mut Shared<[u32]>,
        members: &Members,
    ) -> u32 {
        let actors = self.config.actors;
        let unit = members.unit;
        let mut shopper = self.shopper(min(buyer, actors - 1), list.stores);
        let mut pending = buyer != NO_ACTOR;
        let mut served = false;
        let mut first = open;
        let mut settling = true;
        while settling {
            let claim = self.choose(&shopper, list, first, pending);
            entries[unit as usize] = claim.entry;
            takes[unit as usize] = claim.take;
            sync_cube();
            let claimed = claimed_before(&*entries, &*takes, unit, claim.entry);
            let remaining = Columns::<BreadColumn>::new(&self.searches, actors).get(
                BreadColumn::Remaining,
                min(claim.entry, max(list.count, 1) - 1),
            );
            let conflict = claim.entry != NO_ACTOR && claimed >= remaining;
            let room = select(conflict, 0u32, remaining - min(claimed, remaining));
            let obtained = min(claim.take, room);
            let rest = positive(shopper.wanted, ticks(obtained, 0u32));
            let continues = pending
                && claim.entry != NO_ACTOR
                && !conflict
                && claim.take >= room
                && !equal(rest, zero());
            let event = parallel::scan_minimum(
                select(
                    conflict,
                    unit,
                    select(continues, members.width, members.width + 1),
                ),
                comptime!(self.parameters.scan),
                members,
            );
            let stop = min(event, members.width);
            let commits = pending && unit < stop;
            if commits && claim.entry != NO_ACTOR {
                self.exhaust(&claim, claimed, remaining, shopper.priority);
            }
            if commits && claim.entry != NO_ACTOR && last_claim(&*entries, unit, stop, claim.entry)
            {
                self.consume(&claim, claimed, remaining);
            }
            sync_storage();
            sync_cube();
            if commits && continues {
                shopper.wanted = rest;
                shopper.budget = positive(shopper.budget, times32(obtained, claim.quote));
            }
            served = served || (commits && obtained > 0);
            pending = (pending && !commits) || (commits && continues);
            first = self.first_open(list, first);
            settling = event <= members.width;
        }
        if buyer != NO_ACTOR && served {
            ColumnsMut::<BreadColumn>::new(&self.searches, actors).set(
                BreadColumn::Misses,
                buyer,
                0u32,
            );
        }
        first
    }

    fn exhaust(&mut self, claim: &Claim, claimed: u32, remaining: u32, priority: u32) {
        let actors = self.config.actors;
        if claim.take >= remaining - claimed {
            let member = Columns::<BreadColumn>::new(&self.searches, actors)
                .get(BreadColumn::Shops, claim.entry);
            ColumnsMut::<BreadColumn>::new(&self.searches, actors).set(
                BreadColumn::Threshold,
                member,
                priority,
            );
        }
    }

    fn consume(&mut self, claim: &Claim, claimed: u32, remaining: u32) {
        let room = remaining - claimed;
        ColumnsMut::<BreadColumn>::new(&self.searches, self.config.actors).set(
            BreadColumn::Remaining,
            claim.entry,
            room - min(claim.take, room),
        );
    }

    fn first_open(&self, list: &ShopList, open: u32) -> u32 {
        let remaining = Columns::<BreadColumn>::new(&self.searches, self.config.actors);
        let mut first = open;
        while first < list.count && remaining.get(BreadColumn::Remaining, first) == 0 {
            first += 1;
        }
        first
    }

    fn shopper(&self, id: u32, stores: u32) -> Shopper {
        let economy = EconomyView::new(&self.state, &self.actors, self.config);
        let priority = Columns::<BreadColumn>::new(&self.searches, self.config.actors)
            .get(BreadColumn::Priority, id);
        let demand = BuyerDemand::load(&self.searches, self.config.actors, id);
        Shopper {
            id,
            priority,
            wanted: demand.wanted,
            budget: demand.purchasing_power,
            location: BuyerLocation::new(&self.actors, self.config, id),
            knowledge: ShopKnowledge::in_market(&economy.ledger, self.parameters, id),
            cursor: (self.parameters.settlement_rotation + id) % max(stores, 1),
        }
    }

    fn choose(&self, shopper: &Shopper, list: &ShopList, open: u32, pending: bool) -> Claim {
        let actors = self.config.actors;
        let sellers = SpatialView::new(&self.spatial, self.config);
        let shops = Columns::<ShopColumn>::new(&self.searches, actors);
        let bread = Columns::<BreadColumn>::new(&self.searches, actors);
        let mut known = Pick::none(list.stores);
        let mut any = Pick::none(list.stores);
        let mut entry = select(pending && !equal(shopper.wanted, zero()), open, list.count);
        while entry < list.count {
            let member = bread.get(BreadColumn::Shops, entry);
            let supply = index::Supply::load(&self.scratch, member);
            let seller = sellers.seller(member);
            let trip = shopper.location.distance_to(
                shops.get(ShopColumn::X, member),
                shops.get(ShopColumn::Y, member),
            );
            let affordable = !lt(shopper.budget, ticks(supply.quote, 0));
            let rank = select(
                member >= shopper.cursor,
                member - shopper.cursor,
                member + list.stores - shopper.cursor,
            );
            let eligible = bread.get(BreadColumn::Remaining, entry) > 0
                && trip <= self.config.search_radius
                && affordable
                && supply.quote > 0
                && seller != shopper.id;
            if eligible {
                any.consider(entry, supply.quote, rank);
            }
            if eligible && shopper.knowledge.knows(seller) {
                known.consider(entry, supply.quote, rank);
            }
            let settled = known.entry != NO_ACTOR
                && (supply.quote > known.quote || known.rank < list.stores - shopper.cursor);
            let done = list.sorted && (!affordable || settled);
            entry = select(done, list.count, entry + 1);
        }
        let pick = known.or(&any);
        let supply = index::Supply::load(
            &self.scratch,
            bread.get(BreadColumn::Shops, min(pick.entry, max(list.count, 1) - 1)),
        );
        let wanted = minimum(
            minimum(shopper.wanted, divide(shopper.budget, max(supply.quote, 1))),
            supply.available,
        );
        Claim {
            entry: pick.entry,
            quote: pick.quote,
            take: select(
                wanted.extract(HIGH_WORD) != 0,
                max_word(),
                wanted.extract(LOW_WORD),
            ),
        }
    }

    fn list_shops(&mut self, jobs: u32, keys: &mut Shared<[u64]>, members: &Members) -> ShopList {
        let actors = self.config.actors;
        let stores = SpatialView::new(&self.spatial, self.config).seller_count();
        let mut member = members.unit;
        while member < stores {
            ColumnsMut::<BreadColumn>::new(&self.searches, actors).set(
                BreadColumn::Threshold,
                member,
                max_word(),
            );
            member += members.width;
        }
        let sorted = stores <= comptime!(SORTED as u32);
        let considered = select(jobs == 0, 0u32, stores);
        let count = if sorted {
            self.sort_shops(considered, keys, members)
        } else {
            self.gather_shops(considered, members)
        };
        sync_storage();
        sync_cube();
        ShopList {
            count,
            stores,
            sorted,
        }
    }

    fn sort_shops(&mut self, stores: u32, keys: &mut Shared<[u64]>, members: &Members) -> u32 {
        let length = next_power_of_two(stores);
        let mut stocked = 0u32;
        let mut slot = members.unit;
        while slot < length {
            let supply = index::Supply::load(&self.scratch, min(slot, max(stores, 1) - 1));
            let listed = slot < stores && supply.offered;
            keys[slot as usize] =
                select(listed, pack_pair(supply.quote, slot), u64::cast_from(-1i64));
            stocked += u32::cast_from(listed);
            slot += members.width;
        }
        let count = parallel::scan_prefix(stocked, comptime!(self.parameters.scan), members).total;
        bad_econ_compute::parallel::sort::sort_pairs(keys, length, members);
        let mut entry = members.unit;
        while entry < count {
            self.list_shop(entry, u32::cast_from(keys[entry as usize]));
            entry += members.width;
        }
        count
    }

    fn sort_jobs(
        &self,
        jobs: u32,
        keys: &mut Shared<[u64]>,
        ring: &mut Shared<[u32]>,
        members: &Members,
    ) -> u32 {
        let actors = self.config.actors;
        let length = next_power_of_two(jobs);
        let mut slot = members.unit;
        while slot < length {
            let buyer = Columns::<SearchColumn>::new(&self.searches, actors)
                .get(SearchColumn::Jobs, min(slot, max(jobs, 1) - 1));
            let priority = Columns::<BreadColumn>::new(&self.searches, actors)
                .get(BreadColumn::Priority, min(buyer, actors - 1));
            let listed = slot < jobs && buyer < actors && priority != 0;
            keys[slot as usize] = select(listed, pack_pair(priority, buyer), u64::cast_from(-1i64));
            slot += members.width;
        }
        sync_cube();
        bad_econ_compute::parallel::sort::sort_pairs(keys, length, members);
        slot = members.unit;
        while slot < jobs {
            ring[slot as usize] = u32::cast_from(keys[slot as usize]);
            slot += members.width;
        }
        sync_cube();
        jobs
    }

    fn gather_shops(&mut self, stores: u32, members: &Members) -> u32 {
        let mut count = 0u32;
        let mut base = 0u32;
        while base < stores {
            let member = base + members.unit;
            let supply = index::Supply::load(&self.scratch, min(member, stores - 1));
            let listed = member < stores && supply.offered;
            let prefix = parallel::scan_prefix(
                u32::cast_from(listed),
                comptime!(self.parameters.scan),
                members,
            );
            if listed {
                self.list_shop(count + prefix.inclusive - 1, member);
            }
            count += prefix.total;
            base += members.width;
        }
        count
    }

    fn list_shop(&mut self, entry: u32, member: u32) {
        let mut columns = ColumnsMut::<BreadColumn>::new(&self.searches, self.config.actors);
        columns.set(BreadColumn::Shops, entry, member);
        columns.set(
            BreadColumn::Remaining,
            entry,
            index::Supply::load(&self.scratch, member)
                .available
                .extract(LOW_WORD),
        );
    }
}

#[cube]
fn last_claim(entries: &Shared<[u32]>, unit: u32, stop: u32, entry: u32) -> bool {
    let mut last = true;
    let mut later = unit + 1;
    while later < stop {
        last = last && entries[later as usize] != entry;
        later += 1;
    }
    last
}

#[cube]
fn claimed_before(entries: &Shared<[u32]>, takes: &Shared<[u32]>, unit: u32, entry: u32) -> u32 {
    let mut claimed = 0u32;
    let mut earlier = 0u32;
    let bound = select(entry != NO_ACTOR, unit, 0u32);
    while earlier < bound {
        let take = select(
            entries[earlier as usize] == entry,
            takes[earlier as usize],
            0u32,
        );
        let total = claimed + take;
        claimed = select(total < claimed, max_word(), total);
        earlier += 1;
    }
    claimed
}
